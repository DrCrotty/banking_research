"""
Phase 5: Bank Deposits Analysis - Testing Young Professionals Customer Acquisition Hypothesis
Analyzing which demographic characteristics best explain variation in bank deposit values

This script:
1. Uses the same 5 spatial accessibility methods to aggregate deposits by neighborhood
2. Tests correlation between deposits and demographic variables (especially young professionals)
3. Examines whether banks target young professionals for customer acquisition
4. Compares deposit patterns vs simple bank count patterns
5. Tests the hypothesis that young professionals drive deposit location strategies
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import warnings
from typing import List, Dict, Tuple, Optional
import logging
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import statsmodels.api as sm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class BankDepositsAnalyzer:
    """
    Class to analyze bank deposits using the same spatial methods as accessibility analysis
    """
    
    def __init__(self, base_path: str, banks_file: Optional[str] = None):
        """
        Initialize deposits analyzer
        
        Parameters:
        -----------
        base_path : str
            Base path to project directory
        """
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "phase2_outputs"
        self.deposits_path = self.base_path / "phase5_deposits_analysis"
        self.deposits_path.mkdir(exist_ok=True)
        self.banks_file = Path(banks_file) if banks_file else None
        
        # MSA names and display names
        self.msa_info = {
            'austin_msa': 'Austin',
            'dfw_msa': 'Dallas-Fort Worth', 
            'houston_msa': 'Houston',
            'san_antonio_msa': 'San Antonio'
        }
        
        # Load data
        self.tract_data = {}  # Census tracts with demographics from Phase 2
        self.bank_data = {}   # Original bank point data with deposits
        self.results = {}     # Analysis results
        
        self.load_data()
    
    def load_data(self) -> None:
        """
        Load census tract demographics and original bank point data
        """
        logger.info("Loading data for deposits analysis...")
        
        # Load census tracts with demographics from Phase 2
        for msa_name in self.msa_info.keys():
            msa_path = self.output_path / msa_name
            banks_file = msa_path / f"{msa_name}_banks_accessibility.geojson"
            
            if banks_file.exists():
                self.tract_data[msa_name] = gpd.read_file(banks_file)
                logger.info(f"Loaded tract data for {msa_name}: {len(self.tract_data[msa_name])} tracts")
        
        # Load original bank point data with deposits
        # Prefer explicitly passed banks file; otherwise prefer deduped file if present.
        if self.banks_file:
            banks_file = self.banks_file
            if not banks_file.is_absolute():
                banks_file = self.base_path / banks_file
        else:
            deduped = self.base_path / "data" / "processed" / "inputs_clean" / "traditional_banks_2022_clean_dedup.geojson"
            raw = self.base_path / "inputs" / "traditional_banks_2022_clean.geojson"
            banks_file = deduped if deduped.exists() else raw

        if banks_file.exists():
            self.original_banks = gpd.read_file(banks_file)
            logger.info(f"Loaded original bank data: {len(self.original_banks)} bank locations")
            
            # Check for deposits column
            deposits_cols = [col for col in self.original_banks.columns 
                           if 'deposit' in col.lower() or 'deposits' in col.lower()]
            
            if deposits_cols:
                logger.info(f"Found deposits columns: {deposits_cols}")
                self.deposits_column = deposits_cols[0]  # Use first match
            else:
                # Check for other potential columns
                financial_cols = [col for col in self.original_banks.columns 
                                if any(term in col.lower() for term in ['total', 'amount', 'volume', 'value'])]
                logger.info(f"Available financial columns: {financial_cols}")
                logger.info(f"All columns: {list(self.original_banks.columns)}")
                
                if financial_cols:
                    self.deposits_column = financial_cols[0]
                    logger.info(f"Using column as deposits proxy: {self.deposits_column}")
                else:
                    logger.error("No deposits column found in bank data")
                    self.deposits_column = None
        else:
            logger.error("Original bank data file not found")
    
    def examine_deposits_data(self) -> None:
        """
        Examine the deposits data to understand its structure and quality
        """
        if self.deposits_column is None:
            logger.error("No deposits column available for analysis")
            return
        
        logger.info("Examining deposits data...")
        
        deposits = self.original_banks[self.deposits_column]
        
        print("\nDEPOSITS DATA SUMMARY")
        print("=" * 50)
        print(f"Column name: {self.deposits_column}")
        print(f"Total banks: {len(deposits)}")
        print(f"Non-null values: {deposits.notna().sum()}")
        print(f"Null values: {deposits.isna().sum()}")
        print(f"Data type: {deposits.dtype}")
        
        # Basic statistics
        if deposits.notna().any():
            clean_deposits = deposits.dropna()
            if pd.api.types.is_numeric_dtype(clean_deposits):
                print(f"\nNUMERIC STATISTICS:")
                print(f"Mean: ${clean_deposits.mean():,.2f}")
                print(f"Median: ${clean_deposits.median():,.2f}")
                print(f"Min: ${clean_deposits.min():,.2f}")
                print(f"Max: ${clean_deposits.max():,.2f}")
                print(f"Std Dev: ${clean_deposits.std():,.2f}")
                
                # Check for zeros or negative values
                zeros = (clean_deposits == 0).sum()
                negatives = (clean_deposits < 0).sum()
                print(f"Zero values: {zeros}")
                print(f"Negative values: {negatives}")
                
                # Percentiles
                percentiles = [10, 25, 50, 75, 90, 95, 99]
                print(f"\nPERCENTILES:")
                for p in percentiles:
                    val = np.percentile(clean_deposits, p)
                    print(f"{p}th percentile: ${val:,.2f}")
            else:
                print(f"Non-numeric data type. Sample values:")
                print(clean_deposits.head(10).tolist())
    
    def aggregate_deposits_method1(self, tracts_gdf: gpd.GeoDataFrame, 
                                  banks_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Method 1: Sum deposits within tract polygons
        """
        logger.info("Method 1: Aggregating deposits within tract polygons...")
        
        result_gdf = tracts_gdf.copy()
        
        # Ensure CRS match
        if banks_gdf.crs != tracts_gdf.crs:
            banks_gdf = banks_gdf.to_crs(tracts_gdf.crs)
        
        # Spatial join
        joined = gpd.sjoin(banks_gdf, tracts_gdf, how='inner', predicate='within')
        
        # Sum deposits per tract
        if self.deposits_column in joined.columns:
            deposits_sum = joined.groupby(joined.index_right)[self.deposits_column].sum()
            result_gdf['deposits_sum_method1'] = deposits_sum.reindex(result_gdf.index, fill_value=0)
            
            # Also count number of banks for comparison
            bank_count = joined.groupby(joined.index_right).size()
            result_gdf['bank_count_method1'] = bank_count.reindex(result_gdf.index, fill_value=0)
        else:
            logger.error(f"Deposits column {self.deposits_column} not found in joined data")
            result_gdf['deposits_sum_method1'] = 0
            result_gdf['bank_count_method1'] = 0
        
        return result_gdf
    
    def aggregate_deposits_method2(self, tracts_gdf: gpd.GeoDataFrame, 
                                  banks_gdf: gpd.GeoDataFrame, 
                                  buffer_distance: float = 402.34) -> gpd.GeoDataFrame:
        """
        Method 2: Sum deposits within buffered tract polygons (0.25 mile)
        """
        logger.info(f"Method 2: Aggregating deposits within {buffer_distance}m buffered tracts...")
        
        result_gdf = tracts_gdf.copy()
        
        # Create buffered tracts
        buffered_tracts = tracts_gdf.copy()
        buffered_tracts.geometry = buffered_tracts.geometry.buffer(buffer_distance)
        
        # Ensure CRS match
        if banks_gdf.crs != buffered_tracts.crs:
            banks_gdf = banks_gdf.to_crs(buffered_tracts.crs)
        
        # Spatial join
        joined = gpd.sjoin(banks_gdf, buffered_tracts, how='inner', predicate='within')
        
        # Sum deposits per tract
        if self.deposits_column in joined.columns:
            deposits_sum = joined.groupby(joined.index_right)[self.deposits_column].sum()
            result_gdf['deposits_sum_method2'] = deposits_sum.reindex(result_gdf.index, fill_value=0)
            
            bank_count = joined.groupby(joined.index_right).size()
            result_gdf['bank_count_method2'] = bank_count.reindex(result_gdf.index, fill_value=0)
        else:
            result_gdf['deposits_sum_method2'] = 0
            result_gdf['bank_count_method2'] = 0
        
        return result_gdf
    
    def aggregate_deposits_method3(self, tracts_gdf: gpd.GeoDataFrame, 
                                  banks_gdf: gpd.GeoDataFrame, 
                                  buffer_distance: float = 8046.72) -> gpd.GeoDataFrame:
        """
        Method 3: Sum deposits within distance buffer of population-weighted centroids (5 miles)
        """
        logger.info(f"Method 3: Aggregating deposits within {buffer_distance}m of tract centroids...")
        
        result_gdf = tracts_gdf.copy()
        
        # Use population-weighted centroids if available, otherwise geometric centroids
        if 'pop_weighted_centroid_wkt' in result_gdf.columns:
            # Convert WKT back to geometry
            from shapely import wkt
            centroids = result_gdf['pop_weighted_centroid_wkt'].apply(wkt.loads)
        else:
            centroids = result_gdf.geometry.centroid
        
        # Create GeoDataFrame of centroids
        centroids_gdf = gpd.GeoDataFrame(
            result_gdf.drop(columns=['geometry']),
            geometry=centroids,
            crs=result_gdf.crs
        )
        
        # Buffer centroids
        buffered_centroids = centroids_gdf.copy()
        buffered_centroids.geometry = buffered_centroids.geometry.buffer(buffer_distance)
        
        # Ensure CRS match
        if banks_gdf.crs != buffered_centroids.crs:
            banks_gdf = banks_gdf.to_crs(buffered_centroids.crs)
        
        # Spatial join
        joined = gpd.sjoin(banks_gdf, buffered_centroids, how='inner', predicate='within')
        
        # Sum deposits per tract
        if self.deposits_column in joined.columns:
            deposits_sum = joined.groupby(joined.index_right)[self.deposits_column].sum()
            result_gdf['deposits_sum_method3'] = deposits_sum.reindex(result_gdf.index, fill_value=0)
            
            bank_count = joined.groupby(joined.index_right).size()
            result_gdf['bank_count_method3'] = bank_count.reindex(result_gdf.index, fill_value=0)
        else:
            result_gdf['deposits_sum_method3'] = 0
            result_gdf['bank_count_method3'] = 0
        
        return result_gdf
    
    def aggregate_deposits_method4(self, tracts_gdf: gpd.GeoDataFrame, 
                                  banks_gdf: gpd.GeoDataFrame, 
                                  travel_time_minutes: int = 30) -> gpd.GeoDataFrame:
        """
        Method 4: Sum deposits within travel time buffer (30 minutes approximated as distance)
        """
        # Convert travel time to approximate distance
        avg_speed_mph = 35
        distance_miles = (travel_time_minutes / 60) * avg_speed_mph
        distance_meters = distance_miles * 1609.34
        
        logger.info(f"Method 4: Aggregating deposits within {travel_time_minutes}-minute travel time (~{distance_meters:.0f}m)...")
        
        result_gdf = tracts_gdf.copy()
        
        # Use centroids (same as method 3 but larger buffer)
        if 'pop_weighted_centroid_wkt' in result_gdf.columns:
            from shapely import wkt
            centroids = result_gdf['pop_weighted_centroid_wkt'].apply(wkt.loads)
        else:
            centroids = result_gdf.geometry.centroid
        
        centroids_gdf = gpd.GeoDataFrame(
            result_gdf.drop(columns=['geometry']),
            geometry=centroids,
            crs=result_gdf.crs
        )
        
        # Buffer with travel time distance
        buffered_centroids = centroids_gdf.copy()
        buffered_centroids.geometry = buffered_centroids.geometry.buffer(distance_meters)
        
        # Ensure CRS match
        if banks_gdf.crs != buffered_centroids.crs:
            banks_gdf = banks_gdf.to_crs(buffered_centroids.crs)
        
        # Spatial join
        joined = gpd.sjoin(banks_gdf, buffered_centroids, how='inner', predicate='within')
        
        # Sum deposits per tract
        if self.deposits_column in joined.columns:
            deposits_sum = joined.groupby(joined.index_right)[self.deposits_column].sum()
            result_gdf['deposits_sum_method4'] = deposits_sum.reindex(result_gdf.index, fill_value=0)
            
            bank_count = joined.groupby(joined.index_right).size()
            result_gdf['bank_count_method4'] = bank_count.reindex(result_gdf.index, fill_value=0)
        else:
            result_gdf['deposits_sum_method4'] = 0
            result_gdf['bank_count_method4'] = 0
        
        return result_gdf
    
    def aggregate_deposits_method5_simplified(self, tracts_gdf: gpd.GeoDataFrame, 
                                            banks_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Method 5: Simplified deposit aggregation with distance weighting
        (Simplified version of 2SFCA focusing on deposit sums rather than per-capita rates)
        """
        logger.info("Method 5: Deposit aggregation with distance weighting...")
        
        result_gdf = tracts_gdf.copy()

        # Distance calculations must happen in a shared projected CRS.
        if banks_gdf.crs != result_gdf.crs:
            banks_gdf = banks_gdf.to_crs(result_gdf.crs)
        
        # Use method 4 results but add distance weighting
        # For simplicity, use inverse distance weighting within 30-minute catchment
        
        # Get centroids
        if 'pop_weighted_centroid_wkt' in result_gdf.columns:
            from shapely import wkt
            centroids = result_gdf['pop_weighted_centroid_wkt'].apply(wkt.loads)
        else:
            centroids = result_gdf.geometry.centroid
        
        # Calculate weighted deposits for each tract
        max_distance = 17.5 * 1609.34  # 30 minutes at 35 mph in meters
        weighted_deposits = []
        
        for idx, tract_centroid in enumerate(centroids):
            # Calculate distances to all banks
            distances = banks_gdf.geometry.distance(tract_centroid)
            
            # Find banks within catchment
            within_catchment = distances <= max_distance
            
            if within_catchment.any() and self.deposits_column in banks_gdf.columns:
                catchment_banks = banks_gdf[within_catchment]
                catchment_distances = distances[within_catchment]
                catchment_deposits = catchment_banks[self.deposits_column].fillna(0)
                
                # Apply distance decay weights (inverse distance)
                weights = 1 / (1 + catchment_distances / 1000)  # Inverse distance in km
                weighted_deposit_sum = (catchment_deposits * weights).sum()
                weighted_deposits.append(weighted_deposit_sum)
            else:
                weighted_deposits.append(0)
        
        result_gdf['deposits_weighted_method5'] = weighted_deposits
        
        return result_gdf
    
    def process_msa_deposits(self, msa_name: str) -> gpd.GeoDataFrame:
        """
        Process deposits aggregation for a single MSA using all 5 methods
        """
        logger.info(f"Processing deposits for {msa_name}...")
        
        if msa_name not in self.tract_data:
            logger.error(f"No tract data available for {msa_name}")
            return None
        
        # Get tract data
        tracts_gdf = self.tract_data[msa_name].copy()
        
        # Clip banks to MSA area (with buffer for edge effects)
        # Load MSA boundary
        msa_boundary_file = self.base_path / "inputs" / "msa_boundaries" / f"{msa_name}_boundary.geojson"
        if msa_boundary_file.exists():
            msa_boundary = gpd.read_file(msa_boundary_file)
            if msa_boundary.crs != self.original_banks.crs:
                msa_boundary = msa_boundary.to_crs(self.original_banks.crs)
            
            # Buffer in projected CRS so 20,000 means 20 km, then return to banks CRS for clip.
            buffer_crs = "EPSG:3857"
            msa_buffered = msa_boundary.to_crs(buffer_crs)
            msa_buffered.geometry = msa_buffered.geometry.buffer(20000)  # 20km buffer
            msa_buffered = msa_buffered.to_crs(self.original_banks.crs)
            
            # Clip banks
            banks_clipped = gpd.clip(self.original_banks, msa_buffered)
            logger.info(f"{msa_name}: {len(banks_clipped)} banks with deposits data")
        else:
            logger.warning(f"MSA boundary not found for {msa_name}, using all banks")
            banks_clipped = self.original_banks.copy()
        
        # Apply all 5 methods
        result_gdf = tracts_gdf.copy()
        
        if self.deposits_column is not None:
            # Method 1: Points in polygons
            result_gdf = self.aggregate_deposits_method1(result_gdf, banks_clipped)
            
            # Method 2: Polygon buffers
            result_gdf = self.aggregate_deposits_method2(result_gdf, banks_clipped)
            
            # Method 3: Centroid buffers
            result_gdf = self.aggregate_deposits_method3(result_gdf, banks_clipped)
            
            # Method 4: Travel time buffers
            result_gdf = self.aggregate_deposits_method4(result_gdf, banks_clipped)
            
            # Method 5: Weighted aggregation
            result_gdf = self.aggregate_deposits_method5_simplified(result_gdf, banks_clipped)
        
        return result_gdf
    
    def analyze_deposits_correlations(self, msa_name: str, deposits_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """
        Analyze correlations between deposits and demographic variables
        """
        logger.info(f"Analyzing deposits correlations for {msa_name}...")
        
        # Define key demographic variables to test
        demographic_vars = [
            # Age groups (focus on young professionals)
            'pct_pop_25_34',  # Key hypothesis variable
            'pct_pop_18_24',
            'pct_pop_35_44',
            'pct_pop_45_64',
            'pct_pop_65_plus',
            
            # Income measures
            'median_household_income',
            'per_capita_income',
            'median_home_value',
            'pct_high_income',
            'pct_low_income',
            
            # Race/ethnicity
            'pct_white_alone',
            'pct_black_alone',
            'pct_hispanic_any_race',
            
            # Housing and urban characteristics
            'pop_density_per_sq_mile',
            'housing_density_per_sq_mile',
            'pct_renter_occupied',
            
            # Transportation
            'pct_commute_public_transit',
            'pct_commute_drive_alone',
            
            # Employment
            'employment_rate'
        ]
        
        # Deposits measures
        deposits_vars = [
            'deposits_sum_method1',
            'deposits_sum_method2', 
            'deposits_sum_method3',
            'deposits_sum_method4',
            'deposits_weighted_method5'
        ]
        
        # Filter to existing columns
        existing_demo_vars = [var for var in demographic_vars if var in deposits_gdf.columns]
        existing_deposits_vars = [var for var in deposits_vars if var in deposits_gdf.columns]
        
        if not existing_demo_vars or not existing_deposits_vars:
            logger.warning(f"Insufficient variables for correlation analysis in {msa_name}")
            return pd.DataFrame()
        
        # Create correlation matrix
        all_vars = existing_demo_vars + existing_deposits_vars
        corr_data = deposits_gdf[all_vars].fillna(0)
        
        # Calculate correlations
        correlation_matrix = corr_data.corr()
        
        # Extract deposits vs demographics correlations
        deposits_demo_corr = correlation_matrix.loc[existing_demo_vars, existing_deposits_vars]
        
        return deposits_demo_corr
    
    def run_deposits_regression(self, msa_name: str, deposits_gdf: gpd.GeoDataFrame, 
                               deposits_var: str) -> Dict:
        """
        Run regression analysis for deposits
        """
        logger.info(f"Running regression for {msa_name} - {deposits_var}...")
        
        # Prepare variables
        demographic_vars = [
            'pct_pop_25_34', 'pct_pop_18_24', 'pct_pop_35_44',
            'median_household_income', 'per_capita_income', 'median_home_value',
            'pct_white_alone', 'pct_black_alone', 'pct_hispanic_any_race',
            'pop_density_per_sq_mile', 'pct_renter_occupied',
            'pct_commute_public_transit', 'employment_rate'
        ]
        
        existing_vars = [var for var in demographic_vars if var in deposits_gdf.columns]
        
        if len(existing_vars) == 0:
            return {'error': 'No valid predictor variables'}
        
        # Prepare data
        y = deposits_gdf[deposits_var].fillna(0)
        X_data = deposits_gdf[existing_vars].fillna(0)
        
        # Remove zero variance variables
        variance_mask = X_data.var() > 0
        X_data = X_data.loc[:, variance_mask]
        
        if X_data.shape[1] == 0:
            return {'error': 'No variables with variance'}
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_data)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X_data.columns, index=X_data.index)
        
        results = {}
        
        try:
            # OLS Regression
            X_with_const = sm.add_constant(X_scaled_df)
            ols_model = sm.OLS(y, X_with_const).fit()
            
            results['ols'] = {
                'r_squared': ols_model.rsquared,
                'adj_r_squared': ols_model.rsquared_adj,
                'coefficients': ols_model.params.to_dict(),
                'pvalues': ols_model.pvalues.to_dict(),
                'significant_vars': ols_model.pvalues[ols_model.pvalues < 0.05].index.tolist()
            }
            
            # Random Forest for feature importance
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_scaled, y)
            
            results['random_forest'] = {
                'r_squared': rf.score(X_scaled, y),
                'feature_importance': dict(zip(X_data.columns, rf.feature_importances_)),
                'top_features': sorted(zip(X_data.columns, rf.feature_importances_), 
                                     key=lambda x: x[1], reverse=True)
            }
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def run_complete_deposits_analysis(self) -> None:
        """
        Run complete deposits analysis for all MSAs
        """
        logger.info("Starting complete deposits analysis...")
        
        if self.deposits_column is None:
            logger.error("Cannot run analysis without deposits data")
            return
        
        # Examine deposits data first
        self.examine_deposits_data()
        
        # Process each MSA
        for msa_name in self.msa_info.keys():
            logger.info(f"Processing {msa_name}...")
            
            # Aggregate deposits by all methods
            deposits_gdf = self.process_msa_deposits(msa_name)
            
            if deposits_gdf is not None:
                # Store results
                self.results[msa_name] = {
                    'data': deposits_gdf,
                    'correlations': {},
                    'regressions': {}
                }
                
                # Run correlations
                corr_matrix = self.analyze_deposits_correlations(msa_name, deposits_gdf)
                self.results[msa_name]['correlations'] = corr_matrix
                
                # Run regressions for each deposits measure
                deposits_vars = [col for col in deposits_gdf.columns if 'deposits' in col]
                for deposits_var in deposits_vars:
                    regression_result = self.run_deposits_regression(msa_name, deposits_gdf, deposits_var)
                    self.results[msa_name]['regressions'][deposits_var] = regression_result
                
                # Save data
                output_file = self.deposits_path / f"{msa_name}_deposits_analysis.csv"
                # Save key columns
                save_cols = [col for col in deposits_gdf.columns 
                           if any(term in col for term in ['deposits', 'pct_', 'median_', 'pop_density', 'employment'])]
                if 'GEOID' in deposits_gdf.columns and 'GEOID' not in save_cols:
                    save_cols = ['GEOID'] + save_cols
                if save_cols:
                    deposits_gdf[save_cols].to_csv(output_file, index=False)
        
        # Generate summary report
        self.generate_deposits_report()
    
    def generate_deposits_report(self) -> None:
        """
        Generate comprehensive deposits analysis report
        """
        logger.info("Generating deposits analysis report...")
        
        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append("BANK DEPOSITS ANALYSIS - TESTING YOUNG PROFESSIONALS HYPOTHESIS")
        report_lines.append("=" * 100)
        report_lines.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Deposits Column: {self.deposits_column}")
        report_lines.append("")
        
        report_lines.append("HYPOTHESIS: Banks target young professionals (ages 25-34) for customer acquisition")
        report_lines.append("PREDICTION: Deposits should correlate positively with % population aged 25-34")
        report_lines.append("")
        
        # Young professionals correlation summary
        report_lines.append("YOUNG PROFESSIONALS (Ages 25-34) CORRELATION RESULTS")
        report_lines.append("-" * 60)
        
        for msa_name in self.results.keys():
            if 'correlations' in self.results[msa_name] and not self.results[msa_name]['correlations'].empty:
                corr_matrix = self.results[msa_name]['correlations']
                
                if 'pct_pop_25_34' in corr_matrix.index:
                    report_lines.append(f"\n{self.msa_info[msa_name]}:")
                    
                    for deposits_col in corr_matrix.columns:
                        corr_val = corr_matrix.loc['pct_pop_25_34', deposits_col]
                        if not np.isnan(corr_val):
                            report_lines.append(f"  {deposits_col}: r = {corr_val:.3f}")
        
        # Detailed results by MSA
        report_lines.append("\n\nDETAILED RESULTS BY MSA")
        report_lines.append("=" * 50)
        
        for msa_name in self.results.keys():
            report_lines.append(f"\n{self.msa_info[msa_name].upper()}")
            report_lines.append("-" * 30)
            
            if 'correlations' in self.results[msa_name] and not self.results[msa_name]['correlations'].empty:
                corr_matrix = self.results[msa_name]['correlations']
                
                # Find strongest correlations overall
                all_correlations = []
                for deposits_col in corr_matrix.columns:
                    for demo_var in corr_matrix.index:
                        corr_val = corr_matrix.loc[demo_var, deposits_col]
                        if not np.isnan(corr_val):
                            all_correlations.append({
                                'method': deposits_col,
                                'variable': demo_var,
                                'correlation': corr_val
                            })
                
                # Sort by absolute correlation
                all_correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
                
                report_lines.append("\nTop 10 Correlations with Bank Deposits:")
                for i, corr_info in enumerate(all_correlations[:10]):
                    report_lines.append(f"  {i+1}. {corr_info['variable']} with {corr_info['method']}: r={corr_info['correlation']:.3f}")
                
                # Focus on key age groups
                age_groups = ['pct_pop_25_34', 'pct_pop_18_24', 'pct_pop_35_44']
                report_lines.append(f"\nAge Group Correlations (Testing Young Professionals Hypothesis):")
                
                for age_var in age_groups:
                    if age_var in corr_matrix.index:
                        # Find strongest correlation for this age group
                        age_corrs = corr_matrix.loc[age_var]
                        strongest_method = age_corrs.abs().idxmax()
                        strongest_corr = age_corrs[strongest_method]
                        
                        age_label = {
                            'pct_pop_25_34': 'Young Professionals (25-34)',
                            'pct_pop_18_24': 'Young Adults (18-24)', 
                            'pct_pop_35_44': 'Established Adults (35-44)'
                        }[age_var]
                        
                        report_lines.append(f"  {age_label}: r={strongest_corr:.3f} (strongest with {strongest_method})")
                
                # Regression results for best deposits measure
                deposits_vars = list(corr_matrix.columns)
                if deposits_vars and msa_name in self.results and 'regressions' in self.results[msa_name]:
                    # Use Method 3 (5-mile buffer) as it's often most representative
                    method3_var = [var for var in deposits_vars if 'method3' in var]
                    if method3_var and method3_var[0] in self.results[msa_name]['regressions']:
                        reg_results = self.results[msa_name]['regressions'][method3_var[0]]
                        
                        if 'ols' in reg_results:
                            ols_results = reg_results['ols']
                            report_lines.append(f"\nRegression Results (Method 3 - 5-mile buffer):")
                            report_lines.append(f"  R-squared: {ols_results['r_squared']:.3f}")
                            report_lines.append(f"  Adjusted R-squared: {ols_results['adj_r_squared']:.3f}")
                            
                            if 'significant_vars' in ols_results:
                                sig_vars = [var for var in ols_results['significant_vars'] if var != 'const']
                                if sig_vars:
                                    report_lines.append(f"  Significant predictors (p<0.05):")
                                    for var in sig_vars[:7]:  # Top 7
                                        coef = ols_results['coefficients'].get(var, 0)
                                        p_val = ols_results['pvalues'].get(var, 1)
                                        report_lines.append(f"    {var}: coef={coef:.3f}, p={p_val:.3f}")
        
        # Summary of hypothesis testing
        report_lines.append("\n\nHYPOTHESIS TESTING SUMMARY")
        report_lines.append("=" * 50)
        
        young_prof_correlations = []
        for msa_name in self.results.keys():
            if 'correlations' in self.results[msa_name] and not self.results[msa_name]['correlations'].empty:
                corr_matrix = self.results[msa_name]['correlations']
                
                if 'pct_pop_25_34' in corr_matrix.index:
                    # Get strongest correlation for young professionals
                    age_corrs = corr_matrix.loc['pct_pop_25_34']
                    strongest_corr = age_corrs.abs().max()
                    strongest_method = age_corrs.abs().idxmax()
                    actual_corr = age_corrs[strongest_method]
                    
                    young_prof_correlations.append({
                        'msa': self.msa_info[msa_name],
                        'correlation': actual_corr,
                        'method': strongest_method
                    })
        
        if young_prof_correlations:
            report_lines.append("Young Professionals (25-34) - Strongest Correlations by MSA:")
            for result in young_prof_correlations:
                support = "SUPPORTS" if result['correlation'] > 0.2 else "WEAK SUPPORT" if result['correlation'] > 0.1 else "DOES NOT SUPPORT"
                report_lines.append(f"  {result['msa']}: r={result['correlation']:.3f} ({result['method']}) - {support} hypothesis")
            
            # Overall assessment
            avg_correlation = np.mean([r['correlation'] for r in young_prof_correlations])
            positive_correlations = sum(1 for r in young_prof_correlations if r['correlation'] > 0)
            strong_correlations = sum(1 for r in young_prof_correlations if r['correlation'] > 0.2)
            
            report_lines.append(f"\nOVERALL ASSESSMENT:")
            report_lines.append(f"  Average correlation across MSAs: {avg_correlation:.3f}")
            report_lines.append(f"  MSAs with positive correlations: {positive_correlations}/{len(young_prof_correlations)}")
            report_lines.append(f"  MSAs with strong correlations (>0.2): {strong_correlations}/{len(young_prof_correlations)}")
            
            if avg_correlation > 0.2:
                conclusion = "STRONGLY SUPPORTS"
            elif avg_correlation > 0.1:
                conclusion = "MODERATELY SUPPORTS" 
            elif avg_correlation > 0:
                conclusion = "WEAKLY SUPPORTS"
            else:
                conclusion = "DOES NOT SUPPORT"
            
            report_lines.append(f"\nCONCLUSION: The data {conclusion} the young professionals targeting hypothesis.")
        
        # Save report
        report_path = self.deposits_path / "deposits_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Deposits analysis report saved to {report_path}")
        
        # Print summary to console
        print("\n" + "="*80)
        print("BANK DEPOSITS ANALYSIS - YOUNG PROFESSIONALS HYPOTHESIS")
        print("="*80)
        
        if young_prof_correlations:
            print("Young Professionals (25-34) Correlations with Bank Deposits:")
            for result in young_prof_correlations:
                print(f"  {result['msa']}: r = {result['correlation']:.3f}")
            
            avg_corr = np.mean([r['correlation'] for r in young_prof_correlations])
            print(f"\nAverage correlation: {avg_corr:.3f}")
            
            if avg_corr > 0.2:
                print("CONCLUSION: Strong evidence supporting young professionals targeting hypothesis!")
            elif avg_corr > 0.1:
                print("CONCLUSION: Moderate evidence supporting young professionals targeting hypothesis.")
            elif avg_corr > 0:
                print("CONCLUSION: Weak evidence supporting young professionals targeting hypothesis.")
            else:
                print("CONCLUSION: No evidence supporting young professionals targeting hypothesis.")
        
        print(f"\nFull report saved to: {report_path}")


def main():
    """
    Main function to execute Phase 5 deposits analysis
    """
    parser = argparse.ArgumentParser(description="Run Phase 5 bank deposits analysis.")
    parser.add_argument(
        "--base-path",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root directory containing phase2_outputs.",
    )
    parser.add_argument(
        "--banks-file",
        default=None,
        help="Optional path to bank point file. Defaults to deduped file when available.",
    )
    args = parser.parse_args()
    base_path = args.base_path
    
    # Initialize analyzer
    analyzer = BankDepositsAnalyzer(base_path=base_path, banks_file=args.banks_file)
    
    # Run complete analysis
    analyzer.run_complete_deposits_analysis()
    
    return analyzer


if __name__ == "__main__":
    analyzer = main()
