"""
Phase 1: Data Loading and Cleaning for Texas Financial Accessibility Analysis
Replicating Pardue-Shelton (2024) methodology for Texas MSAs

This script handles:
1. Loading all geospatial datasets
2. Cleaning Census placeholder values
3. Data validation and quality checks
4. Initial data exploration and summary statistics
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class TexasFinancialDataLoader:
    """
    Class to handle loading and cleaning of all datasets for Texas financial accessibility analysis
    """
    
    def __init__(self, base_path: str):
        """
        Initialize with base path to data directory
        
        Parameters:
        -----------
        base_path : str
            Base path to the data directory
        """
        self.base_path = Path(base_path)
        self.data = {}
        
        # Census placeholder values to remove (standard ACS placeholders)
        self.census_placeholders = [
            -666666666.66,  # User specified
            -999999999,     # ACS null placeholder
            -888888888,     # ACS suppressed data
            -555555555,     # ACS unreliable estimate
            -333333333,     # ACS not applicable
            -222222222,     # ACS logical edit failure
            np.inf,         # Infinity values
            -np.inf,        # Negative infinity
        ]
        
        # Define file paths
        self.file_paths = {
            'traditional_banks': 'inputs/traditional_banks_2022_clean.geojson',
            'afs_locations': 'inputs/TX_predatory_lenders_locations.geojson',
            'census_tracts': 'inputs/tx_acs_tracts_2022.geojson',
            'census_blockgroups': 'inputs/tx_acs_blockgroups_2022.geojson',
            'austin_msa': 'inputs/msa_boundaries/austin_msa_boundary.geojson',
            'dfw_msa': 'inputs/msa_boundaries/dfw_msa_boundary.geojson',
            'houston_msa': 'inputs/msa_boundaries/houston_msa_boundary.geojson',
            'san_antonio_msa': 'inputs/msa_boundaries/san_antonio_msa_boundary.geojson',
            'tx_boundary': 'inputs/TX_boundary'  # Shapefile folder
        }
    
    def clean_census_placeholders(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Clean Census placeholder values from numeric columns
        
        Parameters:
        -----------
        gdf : gpd.GeoDataFrame
            GeoDataFrame with potential placeholder values
            
        Returns:
        --------
        gpd.GeoDataFrame
            Cleaned GeoDataFrame
        """
        logger.info(f"Cleaning placeholder values from dataset with {len(gdf)} rows")
        
        # Get numeric columns (excluding geometry)
        numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
        
        original_nulls = gdf[numeric_cols].isnull().sum().sum()
        
        for col in numeric_cols:
            # Replace placeholder values with NaN
            for placeholder in self.census_placeholders:
                gdf[col] = gdf[col].replace(placeholder, np.nan)
            
            # Also remove any negative values (as noted - no negative demographic counts)
            if col != 'geometry':  # Don't modify geometry column
                mask = gdf[col] < 0
                if mask.any():
                    logger.warning(f"Found {mask.sum()} negative values in column '{col}' - replacing with NaN")
                    gdf.loc[mask, col] = np.nan
        
        new_nulls = gdf[numeric_cols].isnull().sum().sum()
        logger.info(f"Replaced {new_nulls - original_nulls} placeholder/negative values with NaN")
        
        return gdf
    
    def load_geojson_file(self, file_key: str) -> Optional[gpd.GeoDataFrame]:
        """
        Load a GeoJSON file with error handling
        
        Parameters:
        -----------
        file_key : str
            Key for file path in self.file_paths
            
        Returns:
        --------
        gpd.GeoDataFrame or None
            Loaded GeoDataFrame or None if error
        """
        try:
            file_path = self.base_path / self.file_paths[file_key]
            logger.info(f"Loading {file_key} from {file_path}")
            
            gdf = gpd.read_file(file_path)
            logger.info(f"Successfully loaded {file_key}: {len(gdf)} features, CRS: {gdf.crs}")
            
            # Clean census data
            if 'census' in file_key:
                gdf = self.clean_census_placeholders(gdf)
            
            return gdf
            
        except Exception as e:
            logger.error(f"Error loading {file_key}: {str(e)}")
            return None
    
    def load_shapefile(self, file_key: str) -> Optional[gpd.GeoDataFrame]:
        """
        Load shapefile with error handling
        
        Parameters:
        -----------
        file_key : str
            Key for file path in self.file_paths
            
        Returns:
        --------
        gpd.GeoDataFrame or None
            Loaded GeoDataFrame or None if error
        """
        try:
            file_path = self.base_path / self.file_paths[file_key]
            logger.info(f"Loading {file_key} from {file_path}")
            
            # Find .shp file in directory
            shp_files = list(file_path.glob("*.shp"))
            if not shp_files:
                logger.error(f"No .shp file found in {file_path}")
                return None
            
            gdf = gpd.read_file(shp_files[0])
            logger.info(f"Successfully loaded {file_key}: {len(gdf)} features, CRS: {gdf.crs}")
            
            return gdf
            
        except Exception as e:
            logger.error(f"Error loading {file_key}: {str(e)}")
            return None
    
    def load_all_data(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Load all datasets
        
        Returns:
        --------
        Dict[str, gpd.GeoDataFrame]
            Dictionary of loaded datasets
        """
        logger.info("Starting to load all datasets...")
        
        # Load GeoJSON files
        geojson_keys = [k for k in self.file_paths.keys() if k != 'tx_boundary']
        for key in geojson_keys:
            self.data[key] = self.load_geojson_file(key)
        
        # Load shapefile
        self.data['tx_boundary'] = self.load_shapefile('tx_boundary')
        
        # Remove None values (failed loads)
        self.data = {k: v for k, v in self.data.items() if v is not None}
        
        logger.info(f"Successfully loaded {len(self.data)} datasets")
        return self.data
    
    def standardize_crs(self, target_crs: str = "EPSG:3857") -> None:
        """
        Standardize CRS for all datasets
        
        Parameters:
        -----------
        target_crs : str
            Target CRS for all datasets (default: Web Mercator for distance calculations)
        """
        logger.info(f"Standardizing all datasets to {target_crs}")
        
        for key, gdf in self.data.items():
            if gdf.crs != target_crs:
                logger.info(f"Reprojecting {key} from {gdf.crs} to {target_crs}")
                self.data[key] = gdf.to_crs(target_crs)
    
    def validate_data_quality(self) -> Dict[str, Dict]:
        """
        Perform data quality checks
        
        Returns:
        --------
        Dict[str, Dict]
            Quality check results for each dataset
        """
        logger.info("Performing data quality validation...")
        
        quality_report = {}
        
        for key, gdf in self.data.items():
            report = {
                'total_features': len(gdf),
                'null_geometries': gdf.geometry.isnull().sum(),
                'invalid_geometries': (~gdf.geometry.is_valid).sum(),
                'duplicate_rows': gdf.duplicated().sum(),
                'crs': str(gdf.crs),
                'bounds': gdf.total_bounds.tolist(),
                'columns': list(gdf.columns)
            }
            
            # For datasets with numeric columns, check for remaining issues
            numeric_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                report['numeric_columns'] = numeric_cols
                report['null_values_by_column'] = gdf[numeric_cols].isnull().sum().to_dict()
                report['infinite_values'] = {}
                for col in numeric_cols:
                    inf_count = np.isinf(gdf[col]).sum()
                    if inf_count > 0:
                        report['infinite_values'][col] = inf_count
            
            quality_report[key] = report
            
            # Log summary
            logger.info(f"{key}: {report['total_features']} features, "
                       f"{report['null_geometries']} null geometries, "
                       f"{report['invalid_geometries']} invalid geometries")
        
        return quality_report
    
    def generate_data_summary(self) -> str:
        """
        Generate a comprehensive data summary
        
        Returns:
        --------
        str
            Formatted summary report
        """
        quality_report = self.validate_data_quality()
        
        summary = "=" * 80 + "\n"
        summary += "TEXAS FINANCIAL ACCESSIBILITY DATA SUMMARY\n"
        summary += "=" * 80 + "\n\n"
        
        summary += f"Total datasets loaded: {len(self.data)}\n\n"
        
        for key, report in quality_report.items():
            summary += f"{key.upper().replace('_', ' ')}\n"
            summary += "-" * 40 + "\n"
            summary += f"Features: {report['total_features']:,}\n"
            summary += f"CRS: {report['crs']}\n"
            summary += f"Null geometries: {report['null_geometries']}\n"
            summary += f"Invalid geometries: {report['invalid_geometries']}\n"
            summary += f"Duplicate rows: {report['duplicate_rows']}\n"
            
            if 'numeric_columns' in report:
                summary += f"Numeric columns: {len(report['numeric_columns'])}\n"
                if any(report['null_values_by_column'].values()):
                    summary += "Null values by column:\n"
                    for col, nulls in report['null_values_by_column'].items():
                        if nulls > 0:
                            summary += f"  {col}: {nulls:,}\n"
                
                if report['infinite_values']:
                    summary += "Infinite values:\n"
                    for col, infs in report['infinite_values'].items():
                        summary += f"  {col}: {infs:,}\n"
            
            summary += f"Bounds: {report['bounds']}\n\n"
        
        return summary
    
    def explore_demographic_variables(self) -> None:
        """
        Explore demographic variables in census data for analysis planning
        """
        logger.info("Exploring demographic variables...")
        
        for dataset_name in ['census_tracts', 'census_blockgroups']:
            if dataset_name in self.data:
                gdf = self.data[dataset_name]
                
                print(f"\n{dataset_name.upper()} - Available Columns:")
                print("=" * 50)
                
                # Look for key demographic variables mentioned in the project
                key_patterns = [
                    ('income', ['income', 'median']),
                    ('race_ethnicity', ['white', 'black', 'hispanic', 'latino', 'race', 'ethnicity']),
                    ('transportation', ['transport', 'commute', 'transit', 'public']),
                    ('population', ['pop', 'total']),
                    ('housing', ['housing', 'units', 'households'])
                ]
                
                for category, patterns in key_patterns:
                    matching_cols = []
                    for col in gdf.columns:
                        if any(pattern.lower() in col.lower() for pattern in patterns):
                            matching_cols.append(col)
                    
                    if matching_cols:
                        print(f"\n{category.upper()}:")
                        for col in matching_cols:
                            print(f"  {col}")

def main():
    """
    Main function to execute Phase 1 data loading and cleaning
    """
    # Initialize data loader
    base_path = r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad"
    loader = TexasFinancialDataLoader(base_path)
    
    # Load all data
    data = loader.load_all_data()
    
    if not data:
        logger.error("No data loaded successfully. Check file paths and data integrity.")
        return
    
    # Standardize CRS
    loader.standardize_crs()
    
    # Generate and save summary report
    summary = loader.generate_data_summary()
    print(summary)
    
    # Save summary to file
    output_path = Path(base_path) / "phase1_data_summary.txt"
    with open(output_path, 'w') as f:
        f.write(summary)
    logger.info(f"Data summary saved to {output_path}")
    
    # Explore demographic variables
    loader.explore_demographic_variables()
    
    # Quick visualization of MSA boundaries for validation
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    if 'tx_boundary' in data:
        data['tx_boundary'].plot(ax=ax, color='lightgray', alpha=0.5, edgecolor='black')
    
    colors = ['red', 'blue', 'green', 'orange']
    msa_names = ['austin_msa', 'dfw_msa', 'houston_msa', 'san_antonio_msa']
    
    for i, msa in enumerate(msa_names):
        if msa in data:
            data[msa].plot(ax=ax, color=colors[i], alpha=0.7, label=msa.replace('_', ' ').title())
    
    ax.set_title('Texas MSA Boundaries')
    ax.legend()
    ax.set_axis_off()
    
    plt.tight_layout()
    plt.savefig(Path(base_path) / "phase1_msa_boundaries.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info("Phase 1 completed successfully!")
    
    return loader, data

if __name__ == "__main__":
    loader, data = main()