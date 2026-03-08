#!/usr/bin/env python3
"""
Bank Analysis Core Module
========================

Core class definition and data loading functionality for bank branch spatial clustering analysis.

This module handles:
- Class initialization and configuration
- Data loading and validation
- CRS management
- Basic data cleaning
- Large bank identification

Author: [Your Name]
Date: June 2025
"""

import os
import sys
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


class BankClusteringAnalysis:
    """
    Core class for comprehensive spatial clustering analysis of bank branch location strategies.
    
    This class implements multiple catchment area definitions and clustering 
    approaches to identify distinct bank branch types and location strategies.
    """
    
    def __init__(self, base_path: str, output_dir: str = "clustering_outputs"):
        """
        Initialize the clustering analysis.
        
        Parameters:
        -----------
        base_path : str
            Base directory path for data files
        output_dir : str
            Directory for output files (created if doesn't exist)
        """
        self.base_path = Path(base_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        # Data containers
        self.banks_data = {}
        self.census_data = None
        self.msa_boundaries = {}
        
        # Analysis parameters
        self.catchment_methods = [
            'points_in_polygons',
            'polygon_buffers', 
            'centroid_buffers',
            'travel_time_buffers',
            'two_step_fca'
        ]
        
        # Buffer distances (meters) - based on previous analysis
        self.buffer_distances = {
            'polygon_buffers': 1000,    # 1km
            'centroid_buffers': 1500,   # 1.5km
            'travel_time_buffers': 2000 # 2km (proxy for travel time)
        }
        
        # MSA names
        self.msa_names = ['austin', 'dfw', 'houston', 'san_antonio']
        
        # Big 4 banks for subset analysis
        self.big_4_banks = ['JPMorgan Chase', 'Bank of America', 'Wells Fargo', 'Citibank']
        
        self.logger.info("BankClusteringAnalysis initialized")
        
    def setup_logging(self):
        """Setup comprehensive logging system."""
        log_file = self.output_dir / f"clustering_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def clean_census_data_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean census data by removing placeholder/null values and invalid data.
        
        Common placeholder values in census data:
        - -666666666.66 (and variants)
        - -999999999.99 (and variants) 
        - Very large negative numbers
        - Values that are clearly impossible (e.g., negative populations)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with potentially problematic values
            
        Returns:
        --------
        pd.DataFrame
            Cleaned DataFrame with placeholder values replaced by NaN
        """
        df_clean = df.copy()
        
        # Define placeholder patterns to remove
        placeholder_patterns = [
            -666666666.66, -666666666, -999999999.99, -999999999,
            -888888888.88, -777777777.77, -555555555.55
        ]
        
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            # Remove exact placeholder matches
            for placeholder in placeholder_patterns:
                df_clean.loc[df_clean[col] == placeholder, col] = np.nan
            
            # Remove very large negative numbers (likely placeholders)
            df_clean.loc[df_clean[col] < -1000000, col] = np.nan
            
            # Remove negative values for inherently positive variables
            positive_indicators = ['total_', 'pop_', 'households_', 'housing_units', 
                                 'median_income', 'median_age', 'pct_']
            if any(indicator in col.lower() for indicator in positive_indicators):
                df_clean.loc[df_clean[col] < 0, col] = np.nan
            
            # Remove impossible percentages (>100% or <0%)
            if 'pct_' in col.lower() or 'percent' in col.lower():
                df_clean.loc[(df_clean[col] < 0) | (df_clean[col] > 100), col] = np.nan
                
        return df_clean
        
    def load_data(self):
        """Load all required data files with comprehensive error handling."""
        self.logger.info("Loading data files...")
        
        try:
            # Load traditional banks
            banks_file = self.base_path / "inputs" / "traditional_banks_2022_clean.geojson"
            self.logger.info(f"Loading traditional banks from {banks_file}")
            self.banks_data['traditional'] = gpd.read_file(banks_file)
            self.logger.info(f"Loaded {len(self.banks_data['traditional'])} traditional bank branches")
            
            # Load census tracts
            census_file = self.base_path / "inputs" / "tx_acs_tracts_2022.geojson"
            self.logger.info(f"Loading census data from {census_file}")
            self.census_data = gpd.read_file(census_file)
            self.logger.info(f"Loaded {len(self.census_data)} census tracts")
            
            # Clean census data immediately after loading
            self.logger.info("Cleaning census data...")
            self.census_data = self.clean_census_data_values(self.census_data)
            self.logger.info("Census data cleaning completed")
            
            # Load MSA boundaries
            for msa in self.msa_names:
                msa_file = self.base_path / "inputs" / "msa_boundaries" / f"{msa}_boundary.geojson"
                if msa_file.exists():
                    self.msa_boundaries[msa] = gpd.read_file(msa_file)
                    self.logger.info(f"Loaded {msa.upper()} MSA boundary")
                else:
                    self.logger.warning(f"MSA boundary file not found: {msa_file}")
                    
            # Validate CRS consistency
            self.validate_crs()
            
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise
            
    def validate_crs(self):
        """Ensure all data uses EPSG:3857 (Web Mercator)."""
        target_crs = 'EPSG:3857'
        
        # Check and convert traditional banks
        if self.banks_data['traditional'].crs != target_crs:
            self.logger.info(f"Converting traditional banks from {self.banks_data['traditional'].crs} to {target_crs}")
            self.banks_data['traditional'] = self.banks_data['traditional'].to_crs(target_crs)
            
        # Check and convert census data
        if self.census_data.crs != target_crs:
            self.logger.info(f"Converting census data from {self.census_data.crs} to {target_crs}")
            self.census_data = self.census_data.to_crs(target_crs)
            
        # Check and convert MSA boundaries
        for msa_name, msa_gdf in self.msa_boundaries.items():
            if msa_gdf.crs != target_crs:
                self.logger.info(f"Converting {msa_name} MSA from {msa_gdf.crs} to {target_crs}")
                self.msa_boundaries[msa_name] = msa_gdf.to_crs(target_crs)
                
    def identify_large_banks(self, min_branches: int = 5) -> Dict[str, int]:
        """
        Identify banks with more than min_branches locations in Texas.
        
        Parameters:
        -----------
        min_branches : int
            Minimum number of branches to be considered a "large" bank
            
        Returns:
        --------
        Dict[str, int]
            Dictionary of bank names and their branch counts
        """
        self.logger.info(f"Identifying banks with {min_branches}+ branches...")
        
        # Assuming there's a bank name column - adjust field name as needed
        bank_name_fields = ['bank_name', 'name', 'institution', 'brand']
        bank_name_field = None
        
        for field in bank_name_fields:
            if field in self.banks_data['traditional'].columns:
                bank_name_field = field
                break
                
        if bank_name_field is None:
            self.logger.error("No bank name field found in data")
            raise ValueError("Cannot identify bank names in the dataset")
            
        bank_counts = self.banks_data['traditional'][bank_name_field].value_counts()
        large_banks = bank_counts[bank_counts >= min_branches].to_dict()
        
        self.logger.info(f"Found {len(large_banks)} banks with {min_branches}+ branches")
        self.logger.info(f"Largest banks: {dict(list(large_banks.items())[:10])}")
        
        return large_banks
        
    def get_bank_name_field(self) -> str:
        """
        Identify the bank name field in the dataset.
        
        Returns:
        --------
        str
            Name of the bank name field
        """
        bank_name_fields = ['bank_name', 'name', 'institution', 'brand']
        
        for field in bank_name_fields:
            if field in self.banks_data['traditional'].columns:
                return field
                
        raise ValueError("Cannot identify bank names in the dataset")
        
    def filter_banks_by_msa(self, msa_name: str) -> gpd.GeoDataFrame:
        """
        Filter banks to those within a specific MSA.
        
        Parameters:
        -----------
        msa_name : str
            Name of the MSA (e.g., 'austin', 'dfw')
            
        Returns:
        --------
        gpd.GeoDataFrame
            Banks within the specified MSA
        """
        if msa_name not in self.msa_boundaries:
            raise ValueError(f"MSA {msa_name} not found in loaded boundaries")
            
        msa_boundary = self.msa_boundaries[msa_name]
        banks_in_msa = gpd.sjoin(self.banks_data['traditional'], msa_boundary, 
                               predicate='within', how='inner')
        
        self.logger.info(f"Found {len(banks_in_msa)} banks in {msa_name.upper()} MSA")
        return banks_in_msa
        
    def filter_banks_by_name(self, bank_names: List[str], fuzzy: bool = True) -> gpd.GeoDataFrame:
        """
        Filter banks by bank name(s).
        
        Parameters:
        -----------
        bank_names : List[str]
            List of bank names to filter for
        fuzzy : bool
            Whether to use fuzzy matching (contains) or exact matching
            
        Returns:
        --------
        gpd.GeoDataFrame
            Banks matching the specified names
        """
        bank_name_field = self.get_bank_name_field()
        
        if fuzzy:
            # Use fuzzy matching (contains)
            matching_banks = []
            for bank_name in bank_names:
                matches = self.banks_data['traditional'][
                    self.banks_data['traditional'][bank_name_field].str.contains(
                        bank_name, case=False, na=False
                    )
                ]
                if len(matches) > 0:
                    matching_banks.append(matches)
                    
            if matching_banks:
                result = pd.concat(matching_banks).drop_duplicates()
                self.logger.info(f"Found {len(result)} branches matching bank names with fuzzy matching")
                return result
            else:
                self.logger.warning("No banks found with fuzzy matching")
                return gpd.GeoDataFrame()
        else:
            # Use exact matching
            matching_banks = self.banks_data['traditional'][
                self.banks_data['traditional'][bank_name_field].isin(bank_names)
            ]
            self.logger.info(f"Found {len(matching_banks)} branches with exact name matching")
            return matching_banks
            
    def get_small_banks(self, large_banks_dict: Dict[str, int]) -> gpd.GeoDataFrame:
        """
        Get banks that are not in the large banks dictionary (i.e., small/independent banks).
        
        Parameters:
        -----------
        large_banks_dict : Dict[str, int]
            Dictionary of large bank names and their counts
            
        Returns:
        --------
        gpd.GeoDataFrame
            Small/independent banks
        """
        bank_name_field = self.get_bank_name_field()
        
        small_banks = self.banks_data['traditional'][
            ~self.banks_data['traditional'][bank_name_field].isin(large_banks_dict.keys())
        ]
        
        self.logger.info(f"Found {len(small_banks)} small/independent bank branches")
        return small_banks