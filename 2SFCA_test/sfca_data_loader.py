#!/usr/bin/env python3
"""
2SFCA Test - Data Loader
========================

Simple data loading for 2SFCA analysis.

Author: [Your Name]
Date: June 2025
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path


class SFCADataLoader:
    """Simple data loader for 2SFCA analysis."""
    
    def __init__(self, base_path: str):
        """Initialize with base path."""
        self.base_path = Path(base_path)
        self.banks_data = None
        self.census_data = None
        
    def load_data(self):
        """Load bank and census data."""
        print("Loading data files...")
        
        # Load bank data
        banks_file = self.base_path / "inputs" / "traditional_banks_2022_clean.geojson"
        print(f"Loading banks from: {banks_file}")
        self.banks_data = gpd.read_file(banks_file)
        print(f"Loaded {len(self.banks_data)} bank branches")
        
        # Load census data  
        census_file = self.base_path / "inputs" / "tx_acs_tracts_2022.geojson"
        print(f"Loading census from: {census_file}")
        self.census_data = gpd.read_file(census_file)
        print(f"Loaded {len(self.census_data)} census tracts")
        
        # Ensure consistent CRS
        target_crs = 'EPSG:3857'
        if self.banks_data.crs != target_crs:
            print(f"Converting banks CRS to {target_crs}")
            self.banks_data = self.banks_data.to_crs(target_crs)
            
        if self.census_data.crs != target_crs:
            print(f"Converting census CRS to {target_crs}")
            self.census_data = self.census_data.to_crs(target_crs)
        
        print("Data loading complete!")
        
        # Show bank data columns
        print("\nBank data columns:")
        for i, col in enumerate(self.banks_data.columns):
            print(f"  {i+1:2d}. {col}")
            
        # Show census data columns  
        print("\nCensus data columns:")
        for i, col in enumerate(self.census_data.columns):
            print(f"  {i+1:2d}. {col}")
            
        return self.banks_data, self.census_data
        
    def get_sample_data(self, n_banks: int = 100):
        """Get a sample of banks for testing."""
        if self.banks_data is None:
            self.load_data()
            
        sample_banks = self.banks_data.sample(n=min(n_banks, len(self.banks_data)), random_state=42)
        print(f"Created sample of {len(sample_banks)} banks for testing")
        
        return sample_banks, self.census_data