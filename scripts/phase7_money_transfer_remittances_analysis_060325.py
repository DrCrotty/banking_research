"""
Phase 7: Money Transfer Services & Remittances Analysis
Testing hypothesis that money transfer services explain lower bank deposits

This script:
1. Applies same 5 spatial accessibility methods to money transfer services
2. Tests correlation with all race/ethnicity/ancestry variables
3. Analyzes relationship to bank deposits (remittances vs savings)
4. Controls for cash economy and other demographic factors
5. Identifies which immigrant/ethnic communities drive patterns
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
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

class MoneyTransferAnalyzer:
    """
    Class to analyze money transfer services and their relationship to deposits and demographics
    """
    
    def __init__(self, base_path: str):
        """
        Initialize money transfer analyzer
        
        Parameters:
        -----------
        base_path : str
            Base path to project directory
        """
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "phase2_outputs"
        self.deposits_path = self.base_path / "phase5_deposits_analysis"
        self.cash_economy_path = self.base_path / "phase6_cash_economy_analysis"
        self.money_transfer_path = self.base_path / "phase7_money_transfer_analysis"
        self.money_transfer_path.mkdir(exist_ok=True)
        
        # MSA names
        self.msa_info = {
            'austin_msa': 'Austin',
            'dfw_msa': 'Dallas-Fort Worth', 
            'houston_msa': 'Houston',
            'san_antonio_msa': 'San Antonio'
        }
        
        # Load data
        self.tract_data = {}
        self.money_transfer_data = None
        self.deposits_data = {}
        self.cash_economy_data = {}
        self.results = {}
        
        self.load_data()
    
    def load_data(self) -> None:
        """
        Load census tract data and money transfer services data
        """
        logger.info("Loading data for money transfer analysis...")
        
        # Load money transfer services
        money_transfer_file = self.base_path / "inputs" / "TX_money_transfer_services.geojson"
        
        if money_transfer_file.exists():
            self.money_transfer_data = gpd.read_file(money_transfer_file)
            logger.info(f"Loaded money transfer services: {len(self.money_transfer_data)} locations")
            
            # Check CRS and convert if needed
            if self.money_transfer_data.crs != 'EPSG:3857':
                self.money_transfer_data = self.money_transfer_data.to_crs('EPSG:3857')
                logger.info("Converted money transfer data to EPSG:3857")
        else:
            logger.error(f"Money transfer file not found: {money_transfer_file}")
            return
        
        # Load census tract data with demographics from Phase 2
        for msa_name in self.msa_info.keys():
            msa_path = self.output_path / msa_name
            banks_file = msa_path / f"{msa_name}_banks_accessibility.geojson"
            
            if banks_file.exists():
                self.tract_data[msa_name] = gpd.read_file(banks_file)
                logger.info(f"Loaded {msa_name}: {len(self.tract_data[msa_name])} tracts")
                
                # Ensure CRS consistency
                if self.tract_data[msa_name].crs != 'EPSG:3857':
                    self.tract_data[msa_name] = self.tract_data[msa_name].to_crs('EPSG:3857')

        # Load deposits outputs from Phase 5 (if present)
        for msa_name in self.msa_info.keys():
            deposits_file = self.deposits_path / f"{msa_name}_deposits_analysis.csv"
            if deposits_file.exists():
                self.deposits_data[msa_name] = pd.read_csv(deposits_file)
                logger.info(f"Loaded deposits data for {msa_name}: {len(self.deposits_data[msa_name])} rows")

        # Load cash economy outputs from Phase 6 (if present)
        for msa_name in self.msa_info.keys():
            cash_file = self.cash_economy_path / f"{msa_name}_cash_economy_analysis.csv"
            if cash_file.exists():
                self.cash_economy_data[msa_name] = pd.read_csv(cash_file)
                logger.info(f"Loaded cash economy data for {msa_name}: {len(self.cash_economy_data[msa_name])} rows")

    def merge_external_covariates(self, msa_name: str, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Merge Phase 5 deposits and Phase 6 cash-economy covariates into Phase 7 tract data.
        Prefer GEOID merge; fall back to index alignment only when row counts match.
        """
        result = gdf.copy()

        def _merge_or_align(source_df: pd.DataFrame, cols: List[str], source_label: str) -> None:
            nonlocal result
            if not cols:
                return

            if 'GEOID' in result.columns and 'GEOID' in source_df.columns:
                merge_value_cols = [c for c in cols if c not in result.columns]
                if merge_value_cols:
                    left = result.copy()
                    right = source_df[['GEOID'] + merge_value_cols].copy()

                    # Normalize tract IDs so string/int GEOID encodings merge consistently.
                    left['_GEOID_KEY'] = left['GEOID'].astype(str).str.replace(r'\\.0$', '', regex=True).str.zfill(11)
                    right['_GEOID_KEY'] = right['GEOID'].astype(str).str.replace(r'\\.0$', '', regex=True).str.zfill(11)
                    right = right.drop(columns=['GEOID']).drop_duplicates(subset=['_GEOID_KEY'])

                    result = left.merge(right, on='_GEOID_KEY', how='left').drop(columns=['_GEOID_KEY'])
                    logger.info(f"{msa_name}: merged {len(merge_value_cols)} {source_label} columns by GEOID")
            elif len(source_df) == len(result):
                added = 0
                src = source_df.reset_index(drop=True)
                for c in cols:
                    if c not in result.columns and c in src.columns:
                        result[c] = src[c].values
                        added += 1
                if added > 0:
                    logger.warning(
                        f"{msa_name}: aligned {added} {source_label} columns by row order "
                        f"(GEOID unavailable in source)"
                    )
            else:
                logger.warning(
                    f"{msa_name}: could not merge {source_label} data "
                    f"(row mismatch {len(source_df)} vs {len(result)} and no GEOID key)"
                )

        # Deposits from Phase 5
        if msa_name in self.deposits_data:
            dep_df = self.deposits_data[msa_name]
            dep_cols = [c for c in dep_df.columns if 'deposits' in c]
            _merge_or_align(dep_df, dep_cols, "deposits")

        # Cash economy from Phase 6
        if msa_name in self.cash_economy_data:
            cash_df = self.cash_economy_data[msa_name]
            cash_cols = [
                c for c in cash_df.columns
                if c in ['cash_economy_index', 'cash_employment_count', 'pct_cash_employment']
            ]
            _merge_or_align(cash_df, cash_cols, "cash-economy")

        return result
    
    def identify_demographic_variables(self, gdf: gpd.GeoDataFrame) -> Dict[str, List[str]]:
        """
        Identify all race, ethnicity, and ancestry variables in the data
        
        Parameters:
        -----------
        gdf : gpd.GeoDataFrame
            Census tract data
            
        Returns:
        --------
        Dict[str, List[str]]
            Categorized demographic variables
        """
        logger.info("Identifying demographic variables...")
        
        all_cols = gdf.columns.tolist()
        
        demographic_categories = {
            'race_ethnicity': [],
            'ancestry': [],
            'language': [],
            'nativity': [],
            'other_demographic': []
        }
        
        # Race and ethnicity patterns
        race_patterns = [
            'white', 'black', 'hispanic', 'latino', 'asian', 'pacific', 'islander',
            'american_indian', 'native', 'chinese', 'filipino', 'japanese', 'korean',
            'vietnamese', 'other_asian', 'two_or_more_races', 'other_race'
        ]
        
        # Ancestry patterns
        ancestry_patterns = [
            'german', 'irish', 'english', 'italian', 'polish', 'mexican', 'arab',
            'subsaharan_african', 'european', 'african', 'scottish', 'french',
            'dutch', 'norwegian', 'swedish', 'russian', 'ukrainian', 'greek',
            'portuguese', 'spanish', 'brazilian', 'colombian', 'salvadoran',
            'guatemalan', 'honduran', 'nicaraguan', 'costa_rican', 'panamanian',
            'cuban', 'dominican', 'puerto_rican', 'jamaican', 'haitian',
            'indian', 'pakistani', 'bangladeshi', 'sri_lankan', 'iranian',
            'lebanese', 'syrian', 'turkish', 'armenian'
        ]
        
        # Language patterns
        language_patterns = [
            'speaks_english', 'speaks_spanish', 'speaks_only_english',
            'speaks_asian', 'speaks_other', 'language'
        ]
        
        # Nativity patterns
        nativity_patterns = [
            'foreign_born', 'native_born', 'naturalized', 'not_citizen',
            'born_abroad', 'immigrated'
        ]
        
        # Categorize columns
        for col in all_cols:
            col_lower = col.lower()
            
            if any(pattern in col_lower for pattern in race_patterns):
                demographic_categories['race_ethnicity'].append(col)
            elif any(pattern in col_lower for pattern in ancestry_patterns):
                demographic_categories['ancestry'].append(col)
            elif any(pattern in col_lower for pattern in language_patterns):
                demographic_categories['language'].append(col)
            elif any(pattern in col_lower for pattern in nativity_patterns):
                demographic_categories['nativity'].append(col)
        
        # Log findings
        for category, vars_list in demographic_categories.items():
            if vars_list:
                logger.info(f"{category}: {len(vars_list)} variables found")
                for var in vars_list:
                    logger.info(f"  {var}")
        
        return demographic_categories
    
    def aggregate_money_transfer_method1(self, tracts_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Method 1: Count money transfer services within tract polygons
        """
        logger.info("Method 1: Counting money transfer services within tract polygons...")
        
        result_gdf = tracts_gdf.copy()
        
        # Spatial join
        joined = gpd.sjoin(self.money_transfer_data, tracts_gdf, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        result_gdf['money_transfer_count_method1'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 1 complete: {result_gdf['money_transfer_count_method1'].sum()} total money transfer services")
        
        return result_gdf
    
    def aggregate_money_transfer_method2(self, tracts_gdf: gpd.GeoDataFrame, 
                                        buffer_distance: float = 402.34) -> gpd.GeoDataFrame:
        """
        Method 2: Count services within buffered tract polygons (0.25 mile)
        """
        logger.info(f"Method 2: Counting money transfer services within {buffer_distance}m buffered tracts...")
        
        result_gdf = tracts_gdf.copy()
        
        # Create buffered tracts
        buffered_tracts = tracts_gdf.copy()
        buffered_tracts.geometry = buffered_tracts.geometry.buffer(buffer_distance)
        
        # Spatial join
        joined = gpd.sjoin(self.money_transfer_data, buffered_tracts, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        result_gdf['money_transfer_count_method2'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 2 complete: {result_gdf['money_transfer_count_method2'].sum()} total services")
        
        return result_gdf
    
    def aggregate_money_transfer_method3(self, tracts_gdf: gpd.GeoDataFrame, 
                                        buffer_distance: float = 8046.72) -> gpd.GeoDataFrame:
        """
        Method 3: Count services within distance buffer of population-weighted centroids (5 miles)
        """
        logger.info(f"Method 3: Counting money transfer services within {buffer_distance}m of tract centroids...")
        
        result_gdf = tracts_gdf.copy()
        
        # Use population-weighted centroids if available, otherwise geometric centroids
        if 'pop_weighted_centroid_wkt' in result_gdf.columns:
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
        
        # Spatial join
        joined = gpd.sjoin(self.money_transfer_data, buffered_centroids, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        result_gdf['money_transfer_count_method3'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 3 complete: {result_gdf['money_transfer_count_method3'].sum()} total services")
        
        return result_gdf
    
    def aggregate_money_transfer_method4(self, tracts_gdf: gpd.GeoDataFrame, 
                                        travel_time_minutes: int = 30) -> gpd.GeoDataFrame:
        """
        Method 4: Count services within travel time buffer (30 minutes approximated as distance)
        """
        # Convert travel time to approximate distance
        avg_speed_mph = 35
        distance_miles = (travel_time_minutes / 60) * avg_speed_mph
        distance_meters = distance_miles * 1609.34
        
        logger.info(f"Method 4: Counting money transfer services within {travel_time_minutes}-minute travel time (~{distance_meters:.0f}m)...")
        
        result_gdf = tracts_gdf.copy()
        
        # Use centroids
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
        
        # Spatial join
        joined = gpd.sjoin(self.money_transfer_data, buffered_centroids, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        result_gdf['money_transfer_count_method4'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 4 complete: {result_gdf['money_transfer_count_method4'].sum()} total services")
        
        return result_gdf
    
    def aggregate_money_transfer_method5_2sfca(self, tracts_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Method 5: Two-Step Floating Catchment Area for money transfer services
        """
        logger.info("Method 5: Computing 2SFCA accessibility for money transfer services...")
        
        result_gdf = tracts_gdf.copy()
        
        # Convert travel time to distance (same as Method 4)
        max_distance = 17.5 * 1609.34  # 30 minutes at 35 mph in meters
        
        # Get centroids and population
        if 'pop_weighted_centroid_wkt' in result_gdf.columns:
            from shapely import wkt
            centroids = result_gdf['pop_weighted_centroid_wkt'].apply(wkt.loads)
        else:
            centroids = result_gdf.geometry.centroid
            
        tract_coords = np.array([[pt.x, pt.y] for pt in centroids])
        service_coords = np.array([[pt.x, pt.y] for pt in self.money_transfer_data.geometry])
        tract_pop = result_gdf['total_pop'].fillna(0).values
        
        # Step 1: Calculate service-to-population ratios
        logger.info("Step 1: Computing service-to-population ratios...")
        service_ratios = np.zeros(len(self.money_transfer_data))
        
        for j, service_coord in enumerate(service_coords):
            # Calculate distances from service j to all tract centroids
            distances = np.sqrt(np.sum((tract_coords - service_coord)**2, axis=1))
            
            # Find tracts within catchment
            within_catchment = distances <= max_distance
            
            if within_catchment.any():
                # Calculate distance decay weights
                catchment_distances = distances[within_catchment]
                weights = 1 / (1 + catchment_distances / 1000)  # Inverse distance decay
                
                # Calculate weighted population served
                weighted_pop = np.sum(weights * tract_pop[within_catchment])
                
                # Service ratio (services per 10,000 people)
                if weighted_pop > 0:
                    service_ratios[j] = 10000 / weighted_pop
        
        # Step 2: Calculate accessibility for each tract
        logger.info("Step 2: Computing tract accessibility scores...")
        accessibility_scores = np.zeros(len(result_gdf))
        
        for i, tract_coord in enumerate(tract_coords):
            # Calculate distances from tract i to all services
            distances = np.sqrt(np.sum((service_coords - tract_coord)**2, axis=1))
            
            # Find services within catchment
            within_catchment = distances <= max_distance
            
            if within_catchment.any():
                # Calculate distance decay weights
                catchment_distances = distances[within_catchment]
                weights = 1 / (1 + catchment_distances / 1000)
                
                # Sum weighted service ratios
                weighted_ratios = weights * service_ratios[within_catchment]
                accessibility_scores[i] = np.sum(weighted_ratios)
        
        # Add accessibility scores to result
        result_gdf['money_transfer_2sfca_method5'] = accessibility_scores
        
        logger.info(f"Method 5 complete: Mean accessibility = {np.mean(accessibility_scores):.2f}")
        
        return result_gdf
    
    def process_msa_money_transfer(self, msa_name: str) -> gpd.GeoDataFrame:
        """
        Process money transfer accessibility for a single MSA using all 5 methods
        """
        logger.info(f"Processing money transfer accessibility for {msa_name}...")
        
        if msa_name not in self.tract_data:
            logger.error(f"No tract data available for {msa_name}")
            return None
        
        # Get tract data
        tracts_gdf = self.tract_data[msa_name].copy()
        
        # Clip money transfer services to MSA area (with buffer for edge effects)
        msa_boundary_file = self.base_path / "inputs" / "msa_boundaries" / f"{msa_name}_boundary.geojson"
        if msa_boundary_file.exists():
            msa_boundary = gpd.read_file(msa_boundary_file)
            if msa_boundary.crs != self.money_transfer_data.crs:
                msa_boundary = msa_boundary.to_crs(self.money_transfer_data.crs)
            
            # Buffer MSA for edge effects
            msa_buffered = msa_boundary.copy()
            msa_buffered.geometry = msa_buffered.geometry.buffer(20000)  # 20km buffer
            
            # Clip money transfer services
            mt_clipped = gpd.clip(self.money_transfer_data, msa_buffered)
            logger.info(f"{msa_name}: {len(mt_clipped)} money transfer services")
        else:
            logger.warning(f"MSA boundary not found for {msa_name}, using all services")
            mt_clipped = self.money_transfer_data.copy()
        
        # Temporarily replace money transfer data for this MSA
        original_mt_data = self.money_transfer_data
        self.money_transfer_data = mt_clipped
        
        # Apply all 5 methods
        result_gdf = tracts_gdf.copy()
        
        # Method 1: Points in polygons
        result_gdf = self.aggregate_money_transfer_method1(result_gdf)
        
        # Method 2: Polygon buffers
        result_gdf = self.aggregate_money_transfer_method2(result_gdf)
        
        # Method 3: Centroid buffers
        result_gdf = self.aggregate_money_transfer_method3(result_gdf)
        
        # Method 4: Travel time buffers
        result_gdf = self.aggregate_money_transfer_method4(result_gdf)
        
        # Method 5: 2SFCA
        result_gdf = self.aggregate_money_transfer_method5_2sfca(result_gdf)

        # Merge downstream covariates needed for remittances/deposits tests
        result_gdf = self.merge_external_covariates(msa_name, result_gdf)
        
        # Restore original money transfer data
        self.money_transfer_data = original_mt_data
        
        return result_gdf
    
    def analyze_money_transfer_correlations(self, msa_name: str, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """
        Analyze correlations between money transfer services and all demographic variables
        """
        logger.info(f"Analyzing money transfer correlations for {msa_name}...")
        
        # Get demographic variables
        demographic_categories = self.identify_demographic_variables(gdf)
        
        # Money transfer measures
        mt_vars = [
            'money_transfer_count_method1',
            'money_transfer_count_method2', 
            'money_transfer_count_method3',
            'money_transfer_count_method4',
            'money_transfer_2sfca_method5'
        ]
        
        # Combine all demographic variables
        all_demo_vars = []
        for var_list in demographic_categories.values():
            all_demo_vars.extend(var_list)
        
        # Add key economic variables
        economic_vars = [
            'median_household_income', 'per_capita_income', 'median_home_value',
            'pct_low_income', 'pct_high_income', 'pop_density_per_sq_mile'
        ]
        all_demo_vars.extend(economic_vars)
        
        # Add cash economy if available
        if 'cash_economy_index' in gdf.columns:
            all_demo_vars.append('cash_economy_index')
        
        # Add deposits measures if available
        deposits_cols = [col for col in gdf.columns if 'deposits' in col]
        all_demo_vars.extend(deposits_cols[:3])  # Top 3 deposits measures
        
        # Filter to existing columns
        existing_vars = [var for var in all_demo_vars if var in gdf.columns]
        existing_mt_vars = [var for var in mt_vars if var in gdf.columns]
        
        if len(existing_vars) < 5 or len(existing_mt_vars) == 0:
            logger.warning(f"Insufficient variables for correlation analysis in {msa_name}")
            return pd.DataFrame()
        
        # Calculate correlations
        all_vars = existing_vars + existing_mt_vars
        corr_data = gdf[all_vars].fillna(0)
        correlation_matrix = corr_data.corr()
        
        # Extract money transfer vs demographics correlations
        mt_demo_corr = correlation_matrix.loc[existing_vars, existing_mt_vars]
        
        return mt_demo_corr
    
    def test_remittances_deposits_relationship(self, msa_name: str, gdf: gpd.GeoDataFrame) -> Dict:
        """
        Test if money transfer accessibility explains lower deposits (remittances hypothesis)
        """
        logger.info(f"Testing remittances-deposits relationship for {msa_name}...")
        
        # Get deposits data if available
        deposits_cols = [col for col in gdf.columns if 'deposits' in col and 'method3' in col]
        if not deposits_cols:
            return {'error': 'No deposits data available'}
        
        deposits_var = deposits_cols[0]
        
        # Get money transfer variable (Method 3 - 5 mile buffer)
        mt_cols = [col for col in gdf.columns if 'money_transfer' in col and 'method3' in col]
        if not mt_cols:
            return {'error': 'No money transfer data available'}
        
        mt_var = mt_cols[0]
        
        # Prepare regression variables
        predictor_vars = [
            mt_var,  # Key hypothesis variable
            'pct_hispanic_any_race',
            'median_household_income',
            'cash_economy_index',
            'pop_density_per_sq_mile'
        ]
        
        # Add ancestry variables that might explain remittances
        ancestry_vars = [col for col in gdf.columns 
                        if any(term in col.lower() for term in 
                              ['mexican', 'salvadoran', 'guatemalan', 'honduran', 'colombian', 
                               'filipino', 'chinese', 'vietnamese', 'korean'])]
        predictor_vars.extend(ancestry_vars[:5])  # Add top 5 ancestry variables
        
        # Filter to existing variables
        existing_vars = [var for var in predictor_vars if var in gdf.columns]
        
        if len(existing_vars) < 3:
            return {'error': 'Insufficient predictor variables'}
        
        # Prepare regression data
        y = gdf[deposits_var].fillna(0)
        X_data = gdf[existing_vars].fillna(0)
        
        # Remove zero variance variables
        variance_mask = X_data.var() > 0
        X_data = X_data.loc[:, variance_mask]
        
        if X_data.shape[1] == 0:
            return {'error': 'No variables with variance'}
        
        # Standardize variables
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
            
            # Focus on money transfer effect
            if mt_var in results['ols']['coefficients']:
                mt_coef = results['ols']['coefficients'][mt_var]
                mt_pval = results['ols']['pvalues'][mt_var]
                
                results['money_transfer_effect'] = {
                    'coefficient': mt_coef,
                    'p_value': mt_pval,
                    'significant': mt_pval < 0.05,
                    'interpretation': 'negative_on_deposits' if mt_coef < 0 else 'positive_on_deposits'
                }
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def run_complete_money_transfer_analysis(self) -> None:
        """
        Run complete money transfer analysis for all MSAs
        """
        logger.info("Starting complete money transfer analysis...")
        
        if self.money_transfer_data is None:
            logger.error("No money transfer data loaded")
            return
        
        results = {}
        
        # Process each MSA
        for msa_name in self.tract_data.keys():
            logger.info(f"Processing {msa_name}...")
            
            # Calculate money transfer accessibility
            mt_gdf = self.process_msa_money_transfer(msa_name)
            
            if mt_gdf is not None:
                # Analyze correlations
                correlations = self.analyze_money_transfer_correlations(msa_name, mt_gdf)
                
                # Test remittances-deposits relationship
                remittances_analysis = self.test_remittances_deposits_relationship(msa_name, mt_gdf)
                
                # Store results
                results[msa_name] = {
                    'data': mt_gdf,
                    'correlations': correlations,
                    'remittances_analysis': remittances_analysis
                }
                
                # Save data
                output_file = self.money_transfer_path / f"{msa_name}_money_transfer_analysis.csv"
                save_cols = [col for col in mt_gdf.columns 
                            if any(term in col for term in ['money_transfer', 'pct_', 'median_', 'deposits', 'cash_economy'])]
                if 'GEOID' in mt_gdf.columns and 'GEOID' not in save_cols:
                    save_cols = ['GEOID'] + save_cols
                if save_cols:
                    mt_gdf[save_cols].to_csv(output_file, index=False)
        
        # Generate report
        self.generate_money_transfer_report(results)
        
        return results
    
    def generate_money_transfer_report(self, results: Dict) -> None:
        """
        Generate comprehensive money transfer analysis report
        """
        logger.info("Generating money transfer analysis report...")
        
        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append("MONEY TRANSFER SERVICES & REMITTANCES ANALYSIS")
        report_lines.append("=" * 100)
        report_lines.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        report_lines.append("HYPOTHESIS: Money transfer services explain lower bank deposits")
        report_lines.append("THEORY: Residents send money abroad (remittances) rather than depositing locally")
        report_lines.append("PREDICTION: High money transfer accessibility -> Lower bank deposits")
        report_lines.append("")
        
        # Results by MSA
        report_lines.append("RESULTS BY MSA")
        report_lines.append("=" * 50)
        
        for msa_name in results.keys():
            if 'correlations' in results[msa_name] and not results[msa_name]['correlations'].empty:
                corr_matrix = results[msa_name]['correlations']
                
                report_lines.append(f"\n{self.msa_info[msa_name].upper()}")
                report_lines.append("-" * 30)
                
                # Find strongest demographic correlations with money transfer services
                if not corr_matrix.empty:
                    # Get Method 3 money transfer (5-mile buffer) as main measure
                    mt_method3_cols = [col for col in corr_matrix.columns if 'method3' in col]
                    
                    if mt_method3_cols:
                        mt_col = mt_method3_cols[0]
                        mt_corrs = corr_matrix[mt_col]
                        
                        # Top 10 correlations
                        abs_corrs = mt_corrs.abs().sort_values(ascending=False)
                        top_correlations = abs_corrs.head(10)
                        
                        report_lines.append("Top 10 Demographic Correlations with Money Transfer Services:")
                        for i, (var, abs_corr) in enumerate(top_correlations.items()):
                            actual_corr = mt_corrs[var]
                            report_lines.append(f"  {i+1}. {var}: r = {actual_corr:.3f}")
                
                # Remittances-deposits relationship
                if 'remittances_analysis' in results[msa_name] and 'money_transfer_effect' in results[msa_name]['remittances_analysis']:
                    mt_effect = results[msa_name]['remittances_analysis']['money_transfer_effect']
                    significance = "SIGNIFICANT" if mt_effect['significant'] else "NOT SIGNIFICANT"
                    direction = "NEGATIVE" if mt_effect['interpretation'] == 'negative_on_deposits' else "POSITIVE"
                    
                    report_lines.append("\nRemittances -> Deposits Relationship:")
                    report_lines.append(f"  Effect: {direction}, p = {mt_effect['p_value']:.3f} ({significance})")
                    
                    if 'ols' in results[msa_name]['remittances_analysis']:
                        ols_results = results[msa_name]['remittances_analysis']['ols']
                        report_lines.append(f"  Model R-squared: {ols_results['r_squared']:.3f}")
        
        # Overall conclusions
        report_lines.append("\n\nOVERALL CONCLUSIONS")
        report_lines.append("=" * 50)
        
        # Test remittances hypothesis across MSAs
        mt_effects = []
        significant_negative = 0
        
        for msa_name in results.keys():
            if 'remittances_analysis' in results[msa_name] and 'money_transfer_effect' in results[msa_name]['remittances_analysis']:
                mt_effect = results[msa_name]['remittances_analysis']['money_transfer_effect']
                mt_effects.append({
                    'msa': self.msa_info[msa_name],
                    'coefficient': mt_effect['coefficient'],
                    'p_value': mt_effect['p_value'],
                    'significant': mt_effect['significant'],
                    'negative': mt_effect['coefficient'] < 0
                })
                
                if mt_effect['significant'] and mt_effect['coefficient'] < 0:
                    significant_negative += 1
        
        if mt_effects:
            report_lines.append("Remittances Hypothesis Testing:")
            for effect in mt_effects:
                direction = "Negative" if effect['negative'] else "Positive"
                significance = "Significant" if effect['significant'] else "Not Significant"
                report_lines.append(f"  {effect['msa']}: {direction} effect, p={effect['p_value']:.3f} ({significance})")
            
            # Overall assessment
            total_msas = len(mt_effects)
            negative_effects = sum(1 for e in mt_effects if e['negative'])
            
            report_lines.append(f"\nOverall Assessment:")
            report_lines.append(f"  MSAs with negative effects: {negative_effects}/{total_msas}")
            report_lines.append(f"  MSAs with significant negative effects: {significant_negative}/{total_msas}")
            
            if significant_negative >= total_msas * 0.5:
                conclusion = "SUPPORTS the remittances hypothesis"
            elif negative_effects >= total_msas * 0.75:
                conclusion = "WEAKLY SUPPORTS the remittances hypothesis"
            else:
                conclusion = "DOES NOT SUPPORT the remittances hypothesis"
            
            report_lines.append(f"\nCONCLUSION: The data {conclusion}")
        
        # Demographic patterns
        report_lines.append(f"\nKey Demographic Patterns:")
        
        # Aggregate top correlations across MSAs
        all_demographic_corrs = {}
        
        for msa_name in results.keys():
            if 'correlations' in results[msa_name] and not results[msa_name]['correlations'].empty:
                corr_matrix = results[msa_name]['correlations']
                mt_method3_cols = [col for col in corr_matrix.columns if 'method3' in col]
                
                if mt_method3_cols:
                    mt_col = mt_method3_cols[0]
                    mt_corrs = corr_matrix[mt_col]
                    
                    for var, corr in mt_corrs.items():
                        if not np.isnan(corr) and 'money_transfer' not in var:
                            if var not in all_demographic_corrs:
                                all_demographic_corrs[var] = []
                            all_demographic_corrs[var].append(corr)
        
        # Find most consistent demographic correlations
        avg_correlations = {}
        for var, corrs in all_demographic_corrs.items():
            if len(corrs) >= 3:  # Must appear in at least 3 MSAs
                avg_correlations[var] = np.mean(corrs)
        
        if avg_correlations:
            # Sort by absolute correlation
            sorted_corrs = sorted(avg_correlations.items(), key=lambda x: abs(x[1]), reverse=True)
            
            report_lines.append("Strongest Demographic Predictors (avg correlation across MSAs):")
            for var, avg_corr in sorted_corrs[:10]:
                report_lines.append(f"  {var}: r = {avg_corr:.3f}")
        
        # Save report
        report_path = self.money_transfer_path / "money_transfer_analysis_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Money transfer analysis report saved to {report_path}")
        
        # Print summary to console
        print("\n" + "="*80)
        print("MONEY TRANSFER SERVICES & REMITTANCES ANALYSIS")
        print("="*80)
        
        if mt_effects:
            print("Money Transfer -> Deposits Effects:")
            for effect in mt_effects:
                direction = "down" if effect['negative'] else "up"
                significance = "*" if effect['significant'] else ""
                print(f"  {effect['msa']}: {direction} {significance}")
            
            print(f"\nSignificant negative effects: {significant_negative}/{total_msas}")
            print(f"Conclusion: {conclusion}")
        
        print(f"\nFull report: {report_path}")


def create_interactive_money_transfer_map(msa_name: str, gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    """
    Create interactive map of money transfer accessibility
    """
    try:
        import folium
        
        # Convert to WGS84 for folium
        if gdf.crs != 'EPSG:4326':
            gdf = gdf.to_crs('EPSG:4326')
        
        # Calculate center point
        bounds = gdf.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=10,
            tiles='OpenStreetMap'
        )
        
        # Add choropleth for money transfer accessibility
        mt_cols = [col for col in gdf.columns if 'money_transfer' in col and 'method3' in col]
        if mt_cols:
            mt_col = mt_cols[0]
            mt_values = gdf[mt_col].dropna()
            
            if len(mt_values) > 0:
                quantiles = np.percentile(mt_values, [0, 20, 40, 60, 80, 100])
                
                gdf_for_map = gdf.copy()
                gdf_for_map['map_id'] = gdf_for_map.index
                
                folium.Choropleth(
                    geo_data=gdf_for_map,
                    name='Money Transfer Accessibility',
                    data=gdf_for_map,
                    columns=['map_id', mt_col],
                    key_on='feature.id',
                    fill_color='Purples',
                    fill_opacity=0.7,
                    line_opacity=0.2,
                    legend_name='Money Transfer Services (5-mile access)',
                    bins=quantiles.tolist()
                ).add_to(m)
        
        # Add tooltip
        tooltip_fields = [mt_col, 'pct_hispanic_any_race']
        tooltip_aliases = ['Money Transfer Access', 'Hispanic %']
        
        # Add ancestry fields if available
        ancestry_fields = [col for col in gdf.columns 
                          if any(term in col.lower() for term in ['mexican', 'salvadoran', 'guatemalan'])]
        tooltip_fields.extend(ancestry_fields[:3])
        tooltip_aliases.extend([field.replace('_', ' ').title() for field in ancestry_fields[:3]])
        
        folium.features.GeoJson(
            gdf_for_map,
            style_function=lambda x: {'fillColor': 'transparent', 'color': 'transparent', 'weight': 0},
            tooltip=folium.features.GeoJsonTooltip(
                fields=tooltip_fields,
                aliases=tooltip_aliases,
                localize=True,
                sticky=True,
                labels=True,
                style="background-color: #F0EFEF; border: 2px solid black; border-radius: 3px;",
                max_width=800,
            )
        ).add_to(m)
        
        folium.LayerControl().add_to(m)
        
        # Save map
        map_path = output_path / f"{msa_name}_money_transfer_map.html"
        m.save(str(map_path))
        
        logger.info(f"Interactive map saved: {map_path}")
        
    except ImportError:
        logger.warning("Folium not available - skipping interactive map")
    except Exception as e:
        logger.error(f"Error creating map: {str(e)}")


def main():
    """
    Main function to execute Phase 7 money transfer analysis
    """
    parser = argparse.ArgumentParser(description="Run Phase 7 money transfer/remittances analysis.")
    parser.add_argument(
        "--base-path",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root directory containing phase2/phase5/phase6 outputs.",
    )
    args = parser.parse_args()
    base_path = args.base_path
    
    # Initialize analyzer
    analyzer = MoneyTransferAnalyzer(base_path)
    
    # Run complete analysis
    results = analyzer.run_complete_money_transfer_analysis()
    
    # Create interactive maps
    for msa_name in results.keys():
        if 'data' in results[msa_name]:
            create_interactive_money_transfer_map(
                msa_name, 
                results[msa_name]['data'], 
                analyzer.money_transfer_path
            )
    
    return analyzer, results


if __name__ == "__main__":
    analyzer, results = main()
