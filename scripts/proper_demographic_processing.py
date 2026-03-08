#!/usr/bin/env python3
"""
PROPER Demographic Processing Module
===================================

Correct approach for calculating catchment area demographics:
1. Aggregate raw counts for each bank's catchment area
2. Calculate percentages from aggregated totals
3. Focus on meaningful demographic variables
4. Include deposit levels as key outcome variable

Author: [Your Name]
Date: June 2025
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from typing import Dict, List, Tuple
from tqdm import tqdm


class DemographicProcessor:
    """Proper demographic calculations with correct percentage aggregation."""
    
    def __init__(self, core_analyzer):
        """Initialize with reference to core analyzer."""
        self.core = core_analyzer
        self.logger = core_analyzer.logger
        
    def define_demographic_variables(self) -> Dict[str, List[str]]:
        """
        Define the demographic variables we want to calculate based on your census data.
        """
        
        # COUNT VARIABLES (to be aggregated then converted to percentages)
        count_vars = {
            # Age groups
            'age_groups': ['pop_under_18', 'pop_18_24', 'pop_25_34', 'pop_35_44', 'pop_45_64', 'pop_65_plus'],
            
            # Race/ethnicity
            'race_ethnicity': ['white_alone', 'black_alone', 'american_indian_alone', 'asian_alone', 
                              'pacific_islander_alone', 'other_race_alone', 'two_or_more_races', 'hispanic_any_race'],
            
            # Education (adults 25+)
            'education': ['less_than_hs', 'hs_graduate', 'some_college', 'associates', 'bachelors', 
                         'masters', 'professional', 'doctorate'],
            
            # Income brackets (households)
            'income_brackets': ['income_less_10k', 'income_10k_15k', 'income_15k_25k', 'income_25k_35k',
                               'income_35k_50k', 'income_50k_75k', 'income_75k_100k', 'income_100k_150k',
                               'income_150k_200k', 'income_200k_plus'],
            
            # Employment status
            'employment': ['in_labor_force', 'employed', 'unemployed', 'not_in_labor_force'],
            
            # Industries
            'industries': ['agriculture_mining', 'construction', 'manufacturing', 'wholesale', 'retail',
                          'transportation', 'information', 'finance_insurance', 'professional_scientific',
                          'education_healthcare', 'arts_entertainment', 'other_services', 'public_admin'],
            
            # Housing
            'housing': ['occupied_units', 'vacant_units', 'owner_occupied', 'renter_occupied'],
            
            # Commuting
            'commuting': ['commute_drive_alone', 'commute_carpool', 'commute_public_transit', 
                         'commute_walk', 'commute_other', 'work_from_home'],
            
            # Ancestry (if available)
            'ancestry': ['chinese', 'filipino', 'japanese', 'korean', 'vietnamese', 'other_asian',
                        'german', 'irish', 'english', 'italian', 'polish', 'mexican', 'arab', 'subsaharan_african']
        }
        
        # TOTALS (denominators for percentage calculations)
        total_vars = {
            'population_total': 'total_pop',
            'households_total': 'total_households', 
            'housing_units_total': 'total_housing_units',
            'employment_total': 'total_emp'
        }
        
        # MEDIAN VARIABLES (meaningful as-is, area-weighted)
        median_vars = ['median_age', 'median_household_income', 'median_home_value', 'median_rent']
        
        # FINANCIAL VARIABLES (from bank data)
        financial_vars = ['deposits', 'asset_size']
        
        return {
            'count_vars': count_vars,
            'total_vars': total_vars,
            'median_vars': median_vars,
            'financial_vars': financial_vars
        }
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean census data - remove obvious bad values."""
        df_clean = df.copy()
        
        # Convert string columns that should be numeric
        for col in df_clean.columns:
            if df_clean[col].dtype == 'object' and col not in ['GEOID']:
                # Try to convert to numeric, set errors to NaN
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        # Remove negative values (shouldn't exist in census counts)
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'GEOID':  # Keep GEOID as-is
                df_clean.loc[df_clean[col] < 0, col] = np.nan
        
        return df_clean
        
    def calculate_catchment_demographics(self, banks_subset: gpd.GeoDataFrame, 
                                       method: str) -> pd.DataFrame:
        """Calculate demographics using the specified method."""
        self.logger.info(f"Calculating demographics using {method}")
        
        # Clean census data
        census_clean = self.clean_data(self.core.census_data)
        
        # Get variable definitions
        var_defs = self.define_demographic_variables()
        
        if method == 'points_in_polygons':
            return self._points_in_polygons(banks_subset, census_clean, var_defs)
        elif method in ['polygon_buffers', 'centroid_buffers', 'travel_time_buffers']:
            return self._buffer_method(banks_subset, census_clean, var_defs, method)
        elif method == 'two_step_fca':
            return self._two_step_fca(banks_subset, census_clean, var_defs)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _points_in_polygons(self, banks_subset: gpd.GeoDataFrame, 
                          census_clean: gpd.GeoDataFrame, 
                          var_defs: Dict) -> pd.DataFrame:
        """Points in polygons - use tract values directly."""
        
        # Spatial join
        joined = gpd.sjoin(banks_subset, census_clean, how='left', predicate='within')
        
        result_data = []
        
        for idx, bank in banks_subset.iterrows():
            bank_data = {'bank_id': idx}
            
            # Get bank's financial data
            for var in var_defs['financial_vars']:
                if var in bank.index:
                    bank_data[var] = bank[var]
                else:
                    bank_data[var] = np.nan
            
            # Find the tract this bank is in
            bank_tract = joined[joined.index == idx]
            
            if len(bank_tract) > 0:
                tract = bank_tract.iloc[0]
                
                # Get totals for percentage calculations
                totals = {}
                for total_name, total_var in var_defs['total_vars'].items():
                    if total_var in tract.index and not pd.isna(tract[total_var]):
                        totals[total_name] = tract[total_var]
                    else:
                        totals[total_name] = np.nan
                
                # Calculate percentages for count variables
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        if var in tract.index and not pd.isna(tract[var]):
                            count = tract[var]
                            
                            # Determine appropriate denominator
                            if category in ['age_groups', 'race_ethnicity', 'ancestry']:
                                denominator = totals['population_total']
                            elif category in ['income_brackets']:
                                denominator = totals['households_total']
                            elif category in ['housing']:
                                denominator = totals['housing_units_total']
                            elif category in ['employment', 'industries', 'commuting']:
                                denominator = totals['employment_total']
                            elif category == 'education':
                                # Education is typically for adults 25+, use total_pop as approximation
                                denominator = totals['population_total']
                            else:
                                denominator = totals['population_total']
                            
                            # Calculate percentage
                            if not pd.isna(denominator) and denominator > 0 and count <= denominator:
                                percentage = (count / denominator) * 100
                                bank_data[f'{var}_pct'] = percentage
                            else:
                                bank_data[f'{var}_pct'] = np.nan
                        else:
                            bank_data[f'{var}_pct'] = np.nan
                
                # Get median variables directly
                for var in var_defs['median_vars']:
                    if var in tract.index:
                        bank_data[var] = tract[var]
                    else:
                        bank_data[var] = np.nan
                        
            else:
                # No tract found - set all to NaN
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        bank_data[f'{var}_pct'] = np.nan
                
                for var in var_defs['median_vars']:
                    bank_data[var] = np.nan
                    
            result_data.append(bank_data)
        
        # Convert to DataFrame and merge with original bank data
        demo_df = pd.DataFrame(result_data)
        demo_df.set_index('bank_id', inplace=True)
        
        result = banks_subset.drop('geometry', axis=1).join(demo_df)
        
        self.logger.info(f"Calculated demographics for {len(result)} banks using points-in-polygons")
        
        return result
    
    def _buffer_method(self, banks_subset: gpd.GeoDataFrame, 
                      census_clean: gpd.GeoDataFrame, 
                      var_defs: Dict, method: str) -> pd.DataFrame:
        """Buffer method - aggregate counts then calculate percentages."""
        
        buffer_dist = self.core.buffer_distances[method]
        
        # Create buffers
        if method == 'polygon_buffers':
            buffers = banks_subset.geometry.buffer(buffer_dist)
        elif method == 'centroid_buffers':
            buffers = banks_subset.geometry.centroid.buffer(buffer_dist)
        else:  # travel_time_buffers
            buffers = banks_subset.geometry.buffer(buffer_dist)
        
        result_data = []
        
        for idx, bank in tqdm(banks_subset.iterrows(), desc=f"Processing {method}"):
            bank_data = {'bank_id': idx}
            buffer_geom = buffers.loc[idx]
            
            # Get bank's financial data
            for var in var_defs['financial_vars']:
                if var in bank.index:
                    bank_data[var] = bank[var]
                else:
                    bank_data[var] = np.nan
            
            # Find intersecting tracts
            intersecting = census_clean[census_clean.geometry.intersects(buffer_geom)]
            
            if len(intersecting) > 0:
                # Calculate intersection areas for weighting
                intersecting = intersecting.copy()
                intersecting['intersection_area'] = intersecting.geometry.apply(
                    lambda x: x.intersection(buffer_geom).area
                )
                intersecting['tract_area'] = intersecting.geometry.area
                intersecting['area_weight'] = intersecting['intersection_area'] / intersecting['tract_area']
                
                # Aggregate counts (weighted by intersection area)
                aggregated_counts = {}
                aggregated_totals = {}
                
                # Aggregate total variables first
                for total_name, total_var in var_defs['total_vars'].items():
                    if total_var in intersecting.columns:
                        valid_data = intersecting[~intersecting[total_var].isna()]
                        if len(valid_data) > 0:
                            weighted_total = (valid_data[total_var] * valid_data['area_weight']).sum()
                            aggregated_totals[total_name] = weighted_total
                        else:
                            aggregated_totals[total_name] = np.nan
                    else:
                        aggregated_totals[total_name] = np.nan
                
                # Aggregate count variables
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        if var in intersecting.columns:
                            valid_data = intersecting[~intersecting[var].isna()]
                            if len(valid_data) > 0:
                                weighted_count = (valid_data[var] * valid_data['area_weight']).sum()
                                aggregated_counts[var] = weighted_count
                            else:
                                aggregated_counts[var] = np.nan
                        else:
                            aggregated_counts[var] = np.nan
                
                # Calculate percentages from aggregated counts
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        if var in aggregated_counts and not pd.isna(aggregated_counts[var]):
                            count = aggregated_counts[var]
                            
                            # Determine appropriate denominator
                            if category in ['age_groups', 'race_ethnicity', 'ancestry']:
                                denominator = aggregated_totals['population_total']
                            elif category in ['income_brackets']:
                                denominator = aggregated_totals['households_total']
                            elif category in ['housing']:
                                denominator = aggregated_totals['housing_units_total']
                            elif category in ['employment', 'industries', 'commuting']:
                                denominator = aggregated_totals['employment_total']
                            elif category == 'education':
                                denominator = aggregated_totals['population_total']
                            else:
                                denominator = aggregated_totals['population_total']
                            
                            # Calculate percentage
                            if not pd.isna(denominator) and denominator > 0 and count <= denominator:
                                percentage = (count / denominator) * 100
                                bank_data[f'{var}_pct'] = percentage
                            else:
                                bank_data[f'{var}_pct'] = np.nan
                        else:
                            bank_data[f'{var}_pct'] = np.nan
                
                # Calculate area-weighted medians
                for var in var_defs['median_vars']:
                    if var in intersecting.columns:
                        valid_data = intersecting[~intersecting[var].isna()]
                        if len(valid_data) > 0:
                            weighted_median = np.average(valid_data[var], weights=valid_data['area_weight'])
                            bank_data[var] = weighted_median
                        else:
                            bank_data[var] = np.nan
                    else:
                        bank_data[var] = np.nan
                        
            else:
                # No intersecting tracts
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        bank_data[f'{var}_pct'] = np.nan
                
                for var in var_defs['median_vars']:
                    bank_data[var] = np.nan
                    
            result_data.append(bank_data)
        
        # Convert to DataFrame and merge
        demo_df = pd.DataFrame(result_data)
        demo_df.set_index('bank_id', inplace=True)
        
        result = banks_subset.drop('geometry', axis=1).join(demo_df)
        
        self.logger.info(f"Calculated demographics for {len(result)} banks using {method}")
        
        return result
    
    def _two_step_fca(self, banks_subset: gpd.GeoDataFrame, 
                     census_clean: gpd.GeoDataFrame, 
                     var_defs: Dict) -> pd.DataFrame:
        """2SFCA method - distance weighted aggregation."""
        
        catchment_radius = 3000  # 3km
        result_data = []
        
        for idx, bank in tqdm(banks_subset.iterrows(), desc="2SFCA calculation"):
            bank_data = {'bank_id': idx}
            bank_point = bank.geometry
            
            # Get bank's financial data
            for var in var_defs['financial_vars']:
                if var in bank.index:
                    bank_data[var] = bank[var]
                else:
                    bank_data[var] = np.nan
            
            # Calculate distances to all tract centroids
            tract_centroids = census_clean.geometry.centroid
            distances = tract_centroids.distance(bank_point)
            
            # Find tracts within catchment
            within_catchment = distances <= catchment_radius
            
            if within_catchment.any():
                catchment_tracts = census_clean[within_catchment]
                catchment_distances = distances[within_catchment]
                
                # Distance decay weights
                weights = 1 / (1 + catchment_distances / 1000)  # Decay per km
                
                # Aggregate counts using distance weights
                aggregated_counts = {}
                aggregated_totals = {}
                
                # Aggregate totals first
                for total_name, total_var in var_defs['total_vars'].items():
                    if total_var in catchment_tracts.columns:
                        valid_data = catchment_tracts[~catchment_tracts[total_var].isna()]
                        if len(valid_data) > 0:
                            valid_weights = weights[valid_data.index]
                            weighted_total = np.average(valid_data[total_var], weights=valid_weights) * len(valid_data)
                            aggregated_totals[total_name] = weighted_total
                        else:
                            aggregated_totals[total_name] = np.nan
                    else:
                        aggregated_totals[total_name] = np.nan
                
                # Aggregate count variables
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        if var in catchment_tracts.columns:
                            valid_data = catchment_tracts[~catchment_tracts[var].isna()]
                            if len(valid_data) > 0:
                                valid_weights = weights[valid_data.index]
                                weighted_count = np.average(valid_data[var], weights=valid_weights) * len(valid_data)
                                aggregated_counts[var] = weighted_count
                            else:
                                aggregated_counts[var] = np.nan
                        else:
                            aggregated_counts[var] = np.nan
                
                # Calculate percentages from aggregated counts
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        if var in aggregated_counts and not pd.isna(aggregated_counts[var]):
                            count = aggregated_counts[var]
                            
                            # Determine appropriate denominator
                            if category in ['age_groups', 'race_ethnicity', 'ancestry']:
                                denominator = aggregated_totals['population_total']
                            elif category in ['income_brackets']:
                                denominator = aggregated_totals['households_total']
                            elif category in ['housing']:
                                denominator = aggregated_totals['housing_units_total']
                            elif category in ['employment', 'industries', 'commuting']:
                                denominator = aggregated_totals['employment_total']
                            elif category == 'education':
                                denominator = aggregated_totals['population_total']
                            else:
                                denominator = aggregated_totals['population_total']
                            
                            # Calculate percentage
                            if not pd.isna(denominator) and denominator > 0 and count <= denominator:
                                percentage = (count / denominator) * 100
                                bank_data[f'{var}_pct'] = percentage
                            else:
                                bank_data[f'{var}_pct'] = np.nan
                        else:
                            bank_data[f'{var}_pct'] = np.nan
                
                # Calculate distance-weighted medians
                for var in var_defs['median_vars']:
                    if var in catchment_tracts.columns:
                        valid_data = catchment_tracts[~catchment_tracts[var].isna()]
                        if len(valid_data) > 0:
                            valid_weights = weights[valid_data.index]
                            weighted_median = np.average(valid_data[var], weights=valid_weights)
                            bank_data[var] = weighted_median
                        else:
                            bank_data[var] = np.nan
                    else:
                        bank_data[var] = np.nan
                        
            else:
                # No catchment tracts
                for category, vars_list in var_defs['count_vars'].items():
                    for var in vars_list:
                        bank_data[f'{var}_pct'] = np.nan
                
                for var in var_defs['median_vars']:
                    bank_data[var] = np.nan
                    
            result_data.append(bank_data)
        
        # Convert to DataFrame and merge
        demo_df = pd.DataFrame(result_data)
        demo_df.set_index('bank_id', inplace=True)
        
        result = banks_subset.drop('geometry', axis=1).join(demo_df)
        
        self.logger.info(f"Calculated demographics for {len(result)} banks using 2SFCA")
        
        return result
    
    def add_spatial_variables(self, banks_df: pd.DataFrame, banks_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """Add spatial variables."""
        from scipy.spatial.distance import cdist
        
        self.logger.info("Adding spatial variables...")
        
        # Calculate distance to nearest other bank
        coords = np.array([[point.x, point.y] for point in banks_gdf.geometry])
        distances = cdist(coords, coords)
        np.fill_diagonal(distances, np.inf)
        min_distances = np.min(distances, axis=1)
        
        banks_df = banks_df.copy()
        banks_df['distance_to_nearest_bank'] = min_distances
        
        return banks_df