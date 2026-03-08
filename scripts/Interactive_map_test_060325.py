"""
Quick test to create interactive maps of Cash Economy Index
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

def create_simple_interactive_maps():
    """
    Create simple interactive maps for visual inspection
    """
    print("CREATING INTERACTIVE CASH ECONOMY MAPS")
    print("=" * 50)
    
    base_path = Path(r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad")
    cash_economy_path = base_path / "phase6_cash_economy_analysis"
    
    # Check if folium is available
    try:
        import folium
        print("✓ Folium is available")
    except ImportError:
        print("✗ Folium not available - installing...")
        import subprocess
        subprocess.check_call(["conda", "install", "-c", "conda-forge", "folium", "-y"])
        import folium
        print("✓ Folium installed and imported")
    
    msa_names = ['austin_msa', 'dfw_msa', 'houston_msa', 'san_antonio_msa']
    
    for msa_name in msa_names:
        print(f"\nCreating map for {msa_name}...")
        
        # Load the cash economy analysis data
        csv_file = cash_economy_path / f"{msa_name}_cash_economy_analysis.csv"
        
        if not csv_file.exists():
            print(f"  ✗ CSV file not found: {csv_file}")
            continue
        
        # Load the original geojson for geometry
        geojson_path = base_path / "phase2_outputs" / msa_name / f"{msa_name}_banks_accessibility.geojson"
        
        if not geojson_path.exists():
            print(f"  ✗ GeoJSON file not found: {geojson_path}")
            continue
        
        try:
            # Load data
            csv_data = pd.read_csv(csv_file)
            geo_data = gpd.read_file(geojson_path)
            
            print(f"  ✓ Loaded {len(csv_data)} CSV records and {len(geo_data)} geographic features")
            
            # Check if cash_economy_index exists
            if 'cash_economy_index' not in csv_data.columns:
                print(f"  ✗ cash_economy_index not found in CSV. Available columns:")
                print(f"    {list(csv_data.columns)}")
                continue
            
            # Merge data (assuming same order or using index)
            if len(csv_data) == len(geo_data):
                # Simple index-based merge
                geo_data['cash_economy_index'] = csv_data['cash_economy_index'].values
                
                # Add other useful columns if available
                for col in ['pct_hispanic_any_race', 'construction', 'retail', 'transportation']:
                    if col in csv_data.columns:
                        geo_data[col] = csv_data[col].values
            else:
                print(f"  ✗ Row count mismatch: CSV={len(csv_data)}, GeoJSON={len(geo_data)}")
                continue
            
            # Convert to WGS84 for folium
            if geo_data.crs != 'EPSG:4326':
                geo_data = geo_data.to_crs('EPSG:4326')
            
            # Calculate center point
            bounds = geo_data.total_bounds
            center_lat = (bounds[1] + bounds[3]) / 2
            center_lon = (bounds[0] + bounds[2]) / 2
            
            print(f"  Map center: {center_lat:.4f}, {center_lon:.4f}")
            
            # Create base map
            m = folium.Map(
                location=[center_lat, center_lon],
                zoom_start=10,
                tiles='OpenStreetMap'
            )
            
            # Check cash economy index statistics
            cash_values = geo_data['cash_economy_index'].dropna()
            if len(cash_values) > 0:
                print(f"  Cash Economy Index: Min={cash_values.min():.2f}%, Max={cash_values.max():.2f}%, Mean={cash_values.mean():.2f}%")
                
                # Create color breaks
                quantiles = np.percentile(cash_values, [0, 20, 40, 60, 80, 100])
                
                # Prepare data for choropleth - need to create a proper ID column
                geo_data_for_map = geo_data.copy()
                geo_data_for_map['map_id'] = geo_data_for_map.index
                
                # Add choropleth
                folium.Choropleth(
                    geo_data=geo_data_for_map,
                    name='Cash Economy Index',
                    data=geo_data_for_map,
                    columns=['map_id', 'cash_economy_index'],
                    key_on='feature.id',
                    fill_color='YlOrRd',
                    fill_opacity=0.7,
                    line_opacity=0.2,
                    legend_name='Cash Economy Index (%)',
                    bins=quantiles.tolist()
                ).add_to(m)
                
                # Add detailed tooltip
                tooltip_fields = ['cash_economy_index']
                tooltip_aliases = ['Cash Economy %']
                
                # Add other fields if available
                for field, alias in [('pct_hispanic_any_race', 'Hispanic %'), 
                                   ('construction', 'Construction Jobs'),
                                   ('retail', 'Retail Jobs'),
                                   ('transportation', 'Transport Jobs')]:
                    if field in geo_data.columns:
                        tooltip_fields.append(field)
                        tooltip_aliases.append(alias)
                
                folium.features.GeoJson(
                    geo_data,
                    style_function=lambda x: {
                        'fillColor': 'transparent',
                        'color': 'transparent',
                        'weight': 0
                    },
                    tooltip=folium.features.GeoJsonTooltip(
                        fields=tooltip_fields,
                        aliases=tooltip_aliases,
                        localize=True,
                        sticky=True,
                        labels=True,
                        style="""
                            background-color: #F0EFEF;
                            border: 2px solid black;
                            border-radius: 3px;
                            box-shadow: 3px;
                        """,
                        max_width=800,
                    )
                ).add_to(m)
                
                # Add layer control
                folium.LayerControl().add_to(m)
                
                # Save map
                map_path = cash_economy_path / f"{msa_name}_cash_economy_interactive_map.html"
                m.save(str(map_path))
                
                print(f"  ✓ Interactive map saved: {map_path}")
                
            else:
                print(f"  ✗ No valid cash economy index values found")
                
        except Exception as e:
            print(f"  ✗ Error creating map for {msa_name}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print(f"\nMap creation completed!")

if __name__ == "__main__":
    create_simple_interactive_maps()