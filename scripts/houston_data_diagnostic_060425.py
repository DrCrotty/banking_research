"""
Houston Employment Data Diagnostic
Investigating why Houston MSA shows zero employment values when other MSAs have data
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

def investigate_houston_employment_data():
    """
    Diagnostic function to understand Houston employment data issue
    """
    base_path = Path(r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad")
    output_path = base_path / "phase2_outputs"
    
    print("HOUSTON EMPLOYMENT DATA DIAGNOSTIC")
    print("=" * 60)
    
    # Load Houston data
    houston_file = output_path / "houston_msa" / "houston_msa_banks_accessibility.geojson"
    
    if not houston_file.exists():
        print(f"ERROR: Houston file not found at {houston_file}")
        return
    
    houston_gdf = gpd.read_file(houston_file)
    print(f"Houston MSA: {len(houston_gdf)} census tracts loaded")
    print(f"Houston CRS: {houston_gdf.crs}")
    
    # Get employment columns
    employment_cols = [col for col in houston_gdf.columns 
                      if any(term in col.lower() for term in 
                            ['employ', 'industry', 'construction', 'retail', 'transport', 'agriculture'])]
    
    print(f"\nEMPLOYMENT COLUMNS FOUND: {len(employment_cols)}")
    print("-" * 40)
    
    for col in sorted(employment_cols):
        values = houston_gdf[col]
        
        print(f"\n{col}:")
        print(f"  Data type: {values.dtype}")
        print(f"  Total values: {len(values)}")
        print(f"  Non-null values: {values.notna().sum()}")
        print(f"  Null values: {values.isna().sum()}")
        print(f"  Zero values: (values == 0).sum() if numeric else 'N/A'")
        
        if pd.api.types.is_numeric_dtype(values):
            clean_values = values.dropna()
            if len(clean_values) > 0:
                print(f"  Min: {clean_values.min()}")
                print(f"  Max: {clean_values.max()}")
                print(f"  Mean: {clean_values.mean():.2f}")
                print(f"  Sum: {clean_values.sum()}")
                print(f"  Non-zero count: {(clean_values > 0).sum()}")
                
                # Show some actual values
                sample_values = clean_values.head(10).tolist()
                print(f"  Sample values: {sample_values}")
            else:
                print(f"  No valid numeric values found")
        else:
            # Show sample string values
            sample_values = values.dropna().head(5).tolist()
            print(f"  Sample values: {sample_values}")
    
    # Compare with other MSAs
    print(f"\n\nCOMPARISON WITH OTHER MSAS")
    print("=" * 50)
    
    msa_names = ['austin_msa', 'dfw_msa', 'san_antonio_msa']
    
    for msa_name in msa_names:
        msa_file = output_path / msa_name / f"{msa_name}_banks_accessibility.geojson"
        
        if msa_file.exists():
            msa_gdf = gpd.read_file(msa_file)
            print(f"\n{msa_name.upper()}: {len(msa_gdf)} tracts")
            
            # Check construction column as example
            if 'construction' in msa_gdf.columns:
                construction = msa_gdf['construction']
                if pd.api.types.is_numeric_dtype(construction):
                    clean_construction = construction.dropna()
                    if len(clean_construction) > 0:
                        print(f"  Construction - Sum: {clean_construction.sum()}, Mean: {clean_construction.mean():.2f}")
                        print(f"  Construction - Non-zero: {(clean_construction > 0).sum()}/{len(clean_construction)}")
                    else:
                        print(f"  Construction - No valid values")
                else:
                    print(f"  Construction - Non-numeric data")
            else:
                print(f"  Construction column not found")
    
    # Check if Houston has different column names
    print(f"\n\nCOLUMN NAME COMPARISON")
    print("-" * 40)
    
    # Load another MSA for comparison
    austin_file = output_path / "austin_msa" / "austin_msa_banks_accessibility.geojson"
    if austin_file.exists():
        austin_gdf = gpd.read_file(austin_file)
        
        houston_cols = set(houston_gdf.columns)
        austin_cols = set(austin_gdf.columns)
        
        print(f"Houston columns: {len(houston_cols)}")
        print(f"Austin columns: {len(austin_cols)}")
        
        common_cols = houston_cols.intersection(austin_cols)
        houston_only = houston_cols - austin_cols
        austin_only = austin_cols - houston_cols
        
        print(f"Common columns: {len(common_cols)}")
        print(f"Houston-only columns: {len(houston_only)}")
        print(f"Austin-only columns: {len(austin_only)}")
        
        if houston_only:
            print(f"\nHouston-only columns: {sorted(list(houston_only))[:10]}...")
        
        if austin_only:
            print(f"\nAustin-only columns: {sorted(list(austin_only))[:10]}...")
    
    # Check for potential data corruption patterns
    print(f"\n\nDATA CORRUPTION ANALYSIS")
    print("-" * 40)
    
    # Check if all numeric columns are zero
    numeric_cols = houston_gdf.select_dtypes(include=[np.number]).columns
    
    all_zero_cols = []
    for col in numeric_cols:
        if (houston_gdf[col].fillna(0) == 0).all():
            all_zero_cols.append(col)
    
    print(f"Columns that are ALL zeros: {len(all_zero_cols)}")
    if all_zero_cols:
        print(f"All-zero columns: {all_zero_cols[:10]}...")
    
    # Check for systematic nulls
    high_null_cols = []
    for col in houston_gdf.columns:
        null_pct = houston_gdf[col].isna().sum() / len(houston_gdf) * 100
        if null_pct > 90:  # More than 90% null
            high_null_cols.append((col, null_pct))
    
    print(f"\nColumns with >90% null values: {len(high_null_cols)}")
    if high_null_cols:
        for col, null_pct in high_null_cols[:10]:
            print(f"  {col}: {null_pct:.1f}% null")
    
    # Check specific employment total
    if 'total_emp' in houston_gdf.columns:
        total_emp = houston_gdf['total_emp']
        print(f"\nTotal Employment Analysis:")
        print(f"  Data type: {total_emp.dtype}")
        print(f"  Non-null values: {total_emp.notna().sum()}")
        print(f"  Sum of total employment: {total_emp.sum()}")
        print(f"  Mean employment per tract: {total_emp.mean():.2f}")
        
        # Show some sample values
        sample_tracts = houston_gdf[['total_emp', 'total_pop']].head(10)
        print(f"\nSample Houston tracts (employment vs population):")
        print(sample_tracts)

if __name__ == "__main__":
    investigate_houston_employment_data()