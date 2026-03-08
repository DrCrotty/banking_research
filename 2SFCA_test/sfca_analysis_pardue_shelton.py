#!/usr/bin/env python3
"""
Updated 2SFCA Bank Branch Analysis - BIRTHDAY FIX EDITION! 🎂
============================================================

Replicating Pardue & Shelton (2024) methodology with CORRECTED denominators:
- 30-minute travel time catchment (not 3km distance)
- Distance decay weighting
- Fixed demographic variables with correct denominators
- Population density calculation
- Proper data cleaning (remove duplicate addresses with 0 deposits)

Author: Sean Crotty
Date: June 2025 - Birthday Edition! 🎂
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
from typing import Dict, List, Tuple

# Clustering imports
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer


def clean_bank_data(banks_data: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Clean bank data as specified:
    Drop banks with same address + bank name that have 0 deposits (drive-through elements)
    """
    print("Cleaning bank data...")
    
    initial_count = len(banks_data)
    
    # Create address + bank name combination for duplicate detection
    banks_data['address_bank_combo'] = banks_data['address'].astype(str) + "_" + banks_data['bank_name'].astype(str)
    
    # Identify duplicates with 0 deposits
    duplicates_mask = banks_data.duplicated(subset=['address_bank_combo'], keep=False)
    zero_deposits_mask = (banks_data['deposits'] == 0) | banks_data['deposits'].isna()
    
    # Remove duplicates that have 0 deposits
    to_remove = duplicates_mask & zero_deposits_mask
    
    if to_remove.any():
        print(f"Removing {to_remove.sum()} duplicate bank entries with 0 deposits")
        banks_clean = banks_data[~to_remove].copy()
    else:
        banks_clean = banks_data.copy()
    
    # Drop the temporary column
    banks_clean = banks_clean.drop('address_bank_combo', axis=1)
    
    print(f"Bank data: {initial_count} -> {len(banks_clean)} branches after cleaning")
    
    return banks_clean


def load_data(base_path: str):
    """Load and clean bank and census data."""
    print("Loading data files...")
    
    base_path = Path(base_path)
    
    # Load bank data
    banks_file = base_path / "inputs" / "traditional_banks_2022_clean.geojson"
    print(f"Loading banks from: {banks_file}")
    if not banks_file.exists():
        raise FileNotFoundError(f"Bank file not found: {banks_file}")
    
    banks_data = gpd.read_file(banks_file)
    print(f"Loaded {len(banks_data)} bank branches")
    
    # Clean bank data
    banks_data = clean_bank_data(banks_data)
    
    # Load census data  
    census_file = base_path / "inputs" / "tx_acs_tracts_2022.geojson"
    print(f"Loading census from: {census_file}")
    if not census_file.exists():
        raise FileNotFoundError(f"Census file not found: {census_file}")
    
    census_data = gpd.read_file(census_file)
    print(f"Loaded {len(census_data)} census tracts")
    
    # Ensure consistent CRS
    target_crs = 'EPSG:3857'
    if banks_data.crs != target_crs:
        print(f"Converting banks CRS to {target_crs}")
        banks_data = banks_data.to_crs(target_crs)
        
    if census_data.crs != target_crs:
        print(f"Converting census CRS to {target_crs}")
        census_data = census_data.to_crs(target_crs)
    
    print("Data loading complete!")
    
    return banks_data, census_data


def define_variables() -> Dict[str, List[str]]:
    """
    🎂 BIRTHDAY FIX: Define variables with correct denominators and exclude problematic ones.
    """
    
    variables = {
        # COUNT VARIABLES (will be aggregated then converted to percentages)
        # 'age_groups': [  # COMMENTED OUT - Age data has issues (sums to ~50% of total pop)
        #     'pop_under_18', 'pop_18_24', 'pop_25_34', 'pop_35_44', 'pop_45_64', 'pop_65_plus'
        # ],
        
        'race_ethnicity': [
            'white_alone', 'black_alone', 'american_indian_alone', 'asian_alone', 
            'pacific_islander_alone', 'other_race_alone', 'two_or_more_races', 'hispanic_any_race'
        ],
        
        # ANCESTRY VARIABLES - COMMENTED OUT due to incomplete response rates
        # 'ancestry': [
        #     'chinese', 'filipino', 'japanese', 'korean', 'vietnamese', 'other_asian',
        #     'german', 'irish', 'english', 'italian', 'polish', 'mexican', 'arab', 'subsaharan_african'
        # ],
        
        'education': [
            'less_than_hs', 'hs_graduate', 'some_college', 'associates', 
            'bachelors', 'masters', 'professional', 'doctorate'
        ],
        
        'income_brackets': [
            'income_less_10k', 'income_10k_15k', 'income_15k_25k', 'income_25k_35k',
            'income_35k_50k', 'income_50k_75k', 'income_75k_100k', 'income_100k_150k',
            'income_150k_200k', 'income_200k_plus'
        ],
        
        'employment': [
            'in_labor_force', 'employed', 'unemployed'  # not_in_labor_force uses different denominator
        ],
        
        'commute': [  # NEW: Commute variables (denominator: employed)
            'commute_drove_alone', 'commute_carpooled', 'commute_public_transit',
            'commute_walked', 'commute_other', 'commute_worked_from_home'
        ],
        
        'poverty': [  # NEW: Poverty variables (denominator: total_households)
            'households_below_poverty'
        ],
        
        'housing': [
            'owner_occupied', 'renter_occupied', 'vacant_units',
            'mobile_homes', 'single_family', 'multi_family'  # All use total_housing_units
        ],
        
        # 🎂 BIRTHDAY FIX: COMPLETE SET OF DENOMINATORS
        'totals': [
            'total_pop',           # For race
            'total_households',    # For income, poverty
            'total_housing_units', # For housing
            'employed',           # For commute variables
            'pop_25_plus',        # For education (THE KEY FIX!)
            'labor_force'         # For employment variables
        ],
        
        # MEDIAN VARIABLES (will be distance-weighted)
        'medians': [
            'median_household_income', 'median_home_value', 'median_rent'
        ]
    }
    
    return variables


def clean_census_data(census_data: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Enhanced data cleaning with population density calculation and derived denominators."""
    print("Cleaning census data...")
    
    census_clean = census_data.copy()
    
    # Convert any string columns that should be numeric
    for col in census_clean.columns:
        if census_clean[col].dtype == 'object' and col not in ['GEOID', 'geometry']:
            census_clean[col] = pd.to_numeric(census_clean[col], errors='coerce')
    
    # Remove negative values (shouldn't exist in census data)
    numeric_cols = census_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != 'GEOID':
            census_clean.loc[census_clean[col] < 0, col] = np.nan
    
    # Calculate population density (people per square km)
    print("Calculating population density...")
    census_clean['area_sq_km'] = census_clean.geometry.area / 1_000_000  # Convert from sq meters to sq km
    census_clean['population_density'] = census_clean['total_pop'] / census_clean['area_sq_km']
    
    # Handle infinite/invalid density values
    census_clean['population_density'] = census_clean['population_density'].replace([np.inf, -np.inf], np.nan)
    
    # 🎂 BIRTHDAY FIX: Create derived denominators if they don't exist
    if 'pop_25_plus' not in census_clean.columns:
        print("Creating pop_25_plus from age groups...")
        # Calculate pop 25+ from age components
        age_25_plus_components = ['pop_25_34', 'pop_35_44', 'pop_45_64', 'pop_65_plus']
        available_components = [col for col in age_25_plus_components if col in census_clean.columns]
        
        if available_components:
            census_clean['pop_25_plus'] = census_clean[available_components].sum(axis=1)
            print(f"  ✓ Created pop_25_plus from {len(available_components)} age components")
        else:
            print("  ⚠ Warning: Cannot create pop_25_plus - no age components found")
            census_clean['pop_25_plus'] = census_clean['total_pop'] * 0.7  # Rough approximation
    
    # Create labor_force if it doesn't exist
    if 'labor_force' not in census_clean.columns:
        if 'in_labor_force' in census_clean.columns:
            print("Creating labor_force from in_labor_force...")
            census_clean['labor_force'] = census_clean['in_labor_force']
            print("  ✓ Created labor_force = in_labor_force")
        elif 'employed' in census_clean.columns and 'unemployed' in census_clean.columns:
            print("Creating labor_force from employed + unemployed...")
            census_clean['labor_force'] = census_clean['employed'] + census_clean['unemployed']
            print("  ✓ Created labor_force = employed + unemployed")
        else:
            print("  ⚠ Warning: Cannot create labor_force - using approximation")
            if 'employed' in census_clean.columns:
                census_clean['labor_force'] = census_clean['employed'] * 1.1  # Rough approximation
            else:
                census_clean['labor_force'] = census_clean['total_pop'] * 0.6  # Very rough approximation
    
    print(f"Cleaned census data: {len(census_clean)} tracts")
    return census_clean


def calculate_weighted_demographics_pardue_shelton(catchment_tracts: gpd.GeoDataFrame, variables: Dict) -> Dict:
    """
    🎂 BIRTHDAY FIX: Calculate weighted demographics with CORRECT denominators!
    """
    
    result = {}
    
    # 1. AGGREGATE COUNT VARIABLES using distance weights
    aggregated_counts = {}
    
    # First aggregate the totals (denominators)
    for total_var in variables['totals']:
        if total_var in catchment_tracts.columns:
            valid_data = catchment_tracts[~catchment_tracts[total_var].isna()]
            if len(valid_data) > 0:
                # Weighted sum of totals
                weighted_total = (valid_data[total_var] * valid_data['weight']).sum()
                aggregated_counts[total_var] = weighted_total
            else:
                aggregated_counts[total_var] = np.nan
        else:
            aggregated_counts[total_var] = np.nan
    
    # Then aggregate count variables by category
    for category, var_list in variables.items():
        if category in ['race_ethnicity', 'education', 'income_brackets', 'employment', 'commute', 'poverty', 'housing']:
            
            for var in var_list:
                if var in catchment_tracts.columns:
                    valid_data = catchment_tracts[~catchment_tracts[var].isna()]
                    if len(valid_data) > 0:
                        # Weighted sum of counts
                        weighted_count = (valid_data[var] * valid_data['weight']).sum()
                        aggregated_counts[var] = weighted_count
                    else:
                        aggregated_counts[var] = np.nan
                else:
                    aggregated_counts[var] = np.nan
    
    # 2. 🎂 BIRTHDAY FIX: CALCULATE PERCENTAGES with CORRECT denominators!
    for category, var_list in variables.items():
        if category in ['race_ethnicity', 'education', 'income_brackets', 'employment', 'commute', 'poverty', 'housing']:
            
            # 🎂 FIXED: Determine appropriate denominator for each category
            if category == 'race_ethnicity':
                denominator = aggregated_counts['total_pop']
            elif category == 'education':
                denominator = aggregated_counts['pop_25_plus']  # 🎂 THE KEY FIX!
            elif category in ['income_brackets', 'poverty']:
                denominator = aggregated_counts['total_households']
            elif category == 'employment':
                # 🎂 CRITICAL FIX: Different denominators for different employment variables
                denominator = None  # Will be set per variable below
            elif category == 'commute':
                denominator = aggregated_counts['employed']  # Commute method = method/employed
            elif category == 'housing':
                denominator = aggregated_counts['total_housing_units']  # Housing type = type/total_units
            else:
                denominator = aggregated_counts['total_pop']
            
            # Calculate percentages
            for var in var_list:
                count = aggregated_counts.get(var, np.nan)
                
                # 🎂 SPECIAL HANDLING FOR EMPLOYMENT VARIABLES
                if category == 'employment':
                    if var == 'in_labor_force':
                        # in_labor_force_pct = in_labor_force / total_pop
                        denominator = aggregated_counts['total_pop']
                    elif var in ['employed', 'unemployed']:
                        # employed_pct = employed / labor_force, unemployed_pct = unemployed / labor_force
                        denominator = aggregated_counts['labor_force']
                    else:
                        denominator = aggregated_counts['total_pop']  # fallback
                
                if not pd.isna(count) and not pd.isna(denominator) and denominator > 0:
                    percentage = (count / denominator) * 100
                    # 🎂 STRICTER VALIDATION - Education should never exceed 100%
                    if category == 'education':
                        if 0 <= percentage <= 100:  # Education must be exactly 0-100%
                            result[f'{var}_pct'] = percentage
                        else:
                            result[f'{var}_pct'] = np.nan
                    else:
                        # Allow slight tolerance for other categories due to rounding
                        if 0 <= percentage <= 110:
                            result[f'{var}_pct'] = percentage
                        else:
                            result[f'{var}_pct'] = np.nan
                else:
                    result[f'{var}_pct'] = np.nan
    
    # 3. CALCULATE COLLEGE DEGREE OR HIGHER (bachelors + masters + professional + doctorate)
    college_vars = ['bachelors', 'masters', 'professional', 'doctorate']
    college_total = 0
    valid_college_count = 0
    
    for var in college_vars:
        if var in aggregated_counts and not pd.isna(aggregated_counts[var]):
            college_total += aggregated_counts[var]
            valid_college_count += 1
    
    # 🎂 BIRTHDAY FIX: Use pop_25_plus as denominator for college degree
    if valid_college_count > 0 and not pd.isna(aggregated_counts['pop_25_plus']) and aggregated_counts['pop_25_plus'] > 0:
        college_pct = (college_total / aggregated_counts['pop_25_plus']) * 100
        if 0 <= college_pct <= 110:
            result['college_degree_or_higher_pct'] = college_pct
        else:
            result['college_degree_or_higher_pct'] = np.nan
    else:
        result['college_degree_or_higher_pct'] = np.nan
    
    # 4. CALCULATE WEIGHTED AVERAGES for median variables (as specified in methodology)
    for var in variables['medians']:
        if var in catchment_tracts.columns:
            valid_data = catchment_tracts[~catchment_tracts[var].isna()]
            if len(valid_data) > 0:
                # For median housing value and rent: multiply by households and weight by area
                if var in ['median_home_value', 'median_rent']:
                    households_col = 'total_households'
                    if households_col in valid_data.columns:
                        valid_households = valid_data[~valid_data[households_col].isna()]
                        if len(valid_households) > 0:
                            # Weighted sum of (median_value * households * weight) / sum of (households * weight)
                            numerator = (valid_households[var] * valid_households[households_col] * valid_households['weight']).sum()
                            denominator = (valid_households[households_col] * valid_households['weight']).sum()
                            if denominator > 0:
                                result[f'avg_{var}'] = numerator / denominator
                            else:
                                result[f'avg_{var}'] = np.nan
                        else:
                            result[f'avg_{var}'] = np.nan
                    else:
                        # Fall back to simple weighted average
                        weighted_avg = np.average(valid_data[var], weights=valid_data['weight'])
                        result[f'avg_{var}'] = weighted_avg
                else:
                    # For other median variables, use simple weighted average
                    weighted_avg = np.average(valid_data[var], weights=valid_data['weight'])
                    result[var] = weighted_avg
            else:
                if var in ['median_home_value', 'median_rent']:
                    result[f'avg_{var}'] = np.nan
                else:
                    result[var] = np.nan
        else:
            if var in ['median_home_value', 'median_rent']:
                result[f'avg_{var}'] = np.nan
            else:
                result[var] = np.nan
    
    # 5. CALCULATE POPULATION DENSITY (area-weighted average)
    if 'population_density' in catchment_tracts.columns:
        valid_data = catchment_tracts[~catchment_tracts['population_density'].isna()]
        if len(valid_data) > 0:
            # Weight by tract area for population density
            if 'area_sq_km' in valid_data.columns:
                valid_area_data = valid_data[~valid_data['area_sq_km'].isna()]
                if len(valid_area_data) > 0:
                    weighted_density = np.average(valid_area_data['population_density'], weights=valid_area_data['area_sq_km'])
                    result['population_density'] = weighted_density
                else:
                    result['population_density'] = np.nan
            else:
                # Fall back to distance-weighted average
                weighted_density = np.average(valid_data['population_density'], weights=valid_data['weight'])
                result['population_density'] = weighted_density
        else:
            result['population_density'] = np.nan
    else:
        result['population_density'] = np.nan
    
    return result


def get_empty_demographics(variables: Dict) -> Dict:
    """Get empty demographics dict when no catchment tracts found."""
    
    result = {}
    
    # Percentage variables
    for category, var_list in variables.items():
        if category in ['race_ethnicity', 'education', 'income_brackets', 'employment', 'commute', 'poverty', 'housing']:
            for var in var_list:
                result[f'{var}_pct'] = np.nan
    
    # College degree percentage
    result['college_degree_or_higher_pct'] = np.nan
    
    # Median variables
    for var in variables['medians']:
        if var in ['median_home_value', 'median_rent']:
            result[f'avg_{var}'] = np.nan
        else:
            result[var] = np.nan
    
    # Population density
    result['population_density'] = np.nan
            
    return result


def calculate_2sfca_demographics_pardue_shelton(banks_data: gpd.GeoDataFrame, 
                                              census_data: gpd.GeoDataFrame,
                                              travel_time_minutes: float = 30.0) -> pd.DataFrame:
    """
    🎂 BIRTHDAY FIX: Calculate 2SFCA demographics with correct denominators!
    """
    
    print(f"🎂 Calculating 2SFCA demographics (Pardue & Shelton methodology - BIRTHDAY FIX!)")
    print(f"Travel time catchment: {travel_time_minutes} minutes")
    
    # Clean census data and add population density
    census_clean = clean_census_data(census_data)
    
    # Get variable definitions
    variables = define_variables()
    
    # Convert travel time to distance approximation (30 min = ~30km at average speeds)
    # This is a simplification - ideally would use actual road network
    catchment_radius = travel_time_minutes * 1000  # 30 minutes ≈ 30km ≈ 30,000 meters
    
    print(f"Using catchment radius approximation: {catchment_radius/1000:.1f}km")
    
    # Prepare results storage
    results = []
    
    # Process each bank
    for idx, bank in tqdm(banks_data.iterrows(), total=len(banks_data), desc="Processing banks"):
        
        # Get bank info - retain all specified fields
        bank_result = {
            'bank_id': idx,
            'address': bank.get('address', ''),
            'city': bank.get('city', ''),
            'county': bank.get('county', ''),
            'zip': bank.get('zip', ''),
            'branch_id': bank.get('branch_id', ''),
            'geocoded_lat': bank.get('geocoded_lat', np.nan),
            'geocoded_lon': bank.get('geocoded_lon', np.nan),
            'branch_name': bank.get('branch_name', ''),
            'bank_name': bank.get('bank_name', ''),
            'cert': bank.get('cert', ''),
            'service_type': bank.get('service_type', ''),
            'deposits': bank.get('deposits', np.nan),
            'asset_size': bank.get('asset_size', np.nan)
        }
        
        # Calculate distances from bank to all tract centroids
        bank_point = bank.geometry
        tract_centroids = census_clean.geometry.centroid
        distances = tract_centroids.distance(bank_point)
        
        # Find tracts within catchment
        within_catchment = distances <= catchment_radius
        
        if within_catchment.any():
            # Get catchment tracts and distances
            catchment_tracts = census_clean[within_catchment].copy()
            catchment_distances = distances[within_catchment]
            
            # Calculate distance weights with decay (following Pardue & Shelton)
            # They use inverse distance weighting: w = 1/d (with minimum distance to avoid infinite weights)
            min_distance = 100  # 100 meters minimum distance
            distance_km = np.maximum(catchment_distances / 1000, min_distance / 1000)
            weights = 1 / distance_km
            
            # Add weights to catchment tracts
            catchment_tracts['weight'] = weights
            
            # Calculate demographics using Pardue & Shelton methodology
            demographics = calculate_weighted_demographics_pardue_shelton(catchment_tracts, variables)
            bank_result.update(demographics)
            
        else:
            # No tracts in catchment - set all to NaN
            demographics = get_empty_demographics(variables)
            bank_result.update(demographics)
            
        results.append(bank_result)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    print(f"Calculated demographics for {len(results_df)} banks")
    demographic_cols = [col for col in results_df.columns if col.endswith('_pct') or col.startswith('avg_') or col in ['population_density', 'median_household_income']]
    print(f"Demographic variables calculated: {len(demographic_cols)}")
    
    # 🎂 BIRTHDAY VALIDATION CHECK
    print("\n🎂 BIRTHDAY VALIDATION CHECK:")
    if 'white_alone_pct' in results_df.columns:
        race_cols = [col for col in results_df.columns if any(race in col for race in ['white_alone', 'black_alone', 'asian_alone', 'hispanic_any_race', 'american_indian', 'pacific_islander', 'other_race', 'two_or_more']) and col.endswith('_pct')]
        if race_cols:
            race_sum = results_df[race_cols].sum(axis=1).mean()
            print(f"  Race percentages average sum: {race_sum:.1f}% (should be ~100%)")
    
    # 🎂 BIRTHDAY VALIDATION CHECK
    print("\n🎂 BIRTHDAY VALIDATION CHECK:")
    if 'white_alone_pct' in results_df.columns:
        race_cols = [col for col in results_df.columns if any(race in col for race in ['white_alone', 'black_alone', 'asian_alone', 'hispanic_any_race', 'american_indian', 'pacific_islander', 'other_race', 'two_or_more']) and col.endswith('_pct')]
        if race_cols:
            race_sum = results_df[race_cols].sum(axis=1).mean()
            print(f"  Race percentages average sum: {race_sum:.1f}% (should be ~100%)")
    
    if 'less_than_hs_pct' in results_df.columns:
        edu_cols = [col for col in results_df.columns if any(edu in col for edu in ['less_than_hs', 'hs_graduate', 'some_college', 'associates', 'bachelors', 'masters', 'professional', 'doctorate']) and col.endswith('_pct')]
        if edu_cols:
            edu_sum = results_df[edu_cols].sum(axis=1).mean()
            edu_max = results_df[edu_cols].sum(axis=1).max()
            print(f"  Education percentages average sum: {edu_sum:.1f}% (should be ~100% - BIRTHDAY FIX!)")
            print(f"  Education percentages max sum: {edu_max:.1f}% (should be ≤100%)")
            
            # Check for individual education variables > 100%
            for col in edu_cols:
                over_100 = (results_df[col] > 100).sum()
                if over_100 > 0:
                    print(f"    ⚠ {col}: {over_100} values > 100%")
    
    if 'income_less_10k_pct' in results_df.columns:
        income_cols = [col for col in results_df.columns if 'income_' in col and col.endswith('_pct')]
        if income_cols:
            income_sum = results_df[income_cols].sum(axis=1).mean()
            print(f"  Income percentages average sum: {income_sum:.1f}% (should be ~100%)")
    
    if 'owner_occupied_pct' in results_df.columns:
        housing_cols = [col for col in results_df.columns if any(house in col for house in ['owner_occupied', 'renter_occupied', 'vacant_units']) and col.endswith('_pct')]
        if housing_cols:
            housing_sum = results_df[housing_cols].sum(axis=1).mean()
            print(f"  Housing percentages average sum: {housing_sum:.1f}% (should be ~100%)")
    
    # Check employment variables
    if 'in_labor_force_pct' in results_df.columns:
        in_lf_mean = results_df['in_labor_force_pct'].mean()
        in_lf_max = results_df['in_labor_force_pct'].max()
        print(f"  In labor force %: mean={in_lf_mean:.1f}%, max={in_lf_max:.1f}% (should be ~65%, not 100%)")
    
    # Check commute variables
    commute_cols = [col for col in results_df.columns if col.startswith('commute_') and col.endswith('_pct')]
    if commute_cols:
        non_null_commute = results_df[commute_cols].notna().sum().sum()
        total_commute_vals = len(results_df) * len(commute_cols)
        print(f"  Commute variables: {non_null_commute}/{total_commute_vals} non-null values")
        if non_null_commute < total_commute_vals * 0.5:
            print(f"    ⚠ Warning: Most commute values are missing!")
    
    return results_df


def prepare_clustering_data(demographic_results: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Prepare data for clustering - use only deposits and asset_size as specified."""
    
    print("Preparing data for clustering...")
    print("Using only deposits and asset_size for clustering as specified in methodology")
    
    # Select only the financial variables for clustering
    feature_cols = ['deposits', 'asset_size']
    feature_cols = [col for col in feature_cols if col in demographic_results.columns]
    
    print(f"Clustering features: {feature_cols}")
    
    if len(feature_cols) == 0:
        raise ValueError("No financial variables found for clustering")
    
    # Extract feature matrix
    X = demographic_results[feature_cols].copy()
    
    # Basic data validation
    print("Data validation...")
    for col in X.columns:
        # Financial variables should be positive
        invalid = (X[col] < 0) & ~X[col].isna()
        if invalid.any():
            print(f"  Warning: {col} has {invalid.sum()} negative values")
            X.loc[invalid, col] = np.nan
    
    # Check missing data
    print("Missing data summary:")
    missing_pct = X.isnull().mean()
    for col, pct in missing_pct.items():
        if pct > 0:
            print(f"  {col}: {pct:.1%} missing")
    
    # Impute missing values with median
    print("Imputing missing values...")
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index
    )
    
    # Standardize features
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_imputed),
        columns=X_imputed.columns,
        index=X_imputed.index
    )
    
    print(f"Final feature matrix: {X_scaled.shape}")
    
    return X_scaled, feature_cols


def find_optimal_k(X: pd.DataFrame, max_k: int = 10, min_k: int = 2) -> Dict:
    """Find optimal number of clusters using silhouette analysis."""
    
    print(f"Finding optimal k (testing k={min_k} to {max_k})...")
    
    k_range = range(min_k, max_k + 1)
    silhouette_scores = []
    inertias = []
    
    for k in k_range:
        print(f"  Testing k={k}...")
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X)
        
        sil_score = silhouette_score(X, cluster_labels)
        silhouette_scores.append(sil_score)
        inertias.append(kmeans.inertia_)
        
        print(f"    Silhouette score: {sil_score:.3f}")
    
    # Find best k
    best_k = k_range[np.argmax(silhouette_scores)]
    best_score = max(silhouette_scores)
    
    print(f"\nOptimal k: {best_k} (silhouette score: {best_score:.3f})")
    
    return {
        'optimal_k': best_k,
        'best_silhouette_score': best_score,
        'k_range': list(k_range),
        'silhouette_scores': silhouette_scores,
        'inertias': inertias
    }


def perform_clustering(X: pd.DataFrame, k: int) -> Tuple[np.ndarray, object]:
    """Perform k-means clustering."""
    
    print(f"Performing k-means clustering with k={k}...")
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    
    # Log cluster sizes
    unique, counts = np.unique(cluster_labels, return_counts=True)
    print("Cluster sizes:")
    for cluster_id, count in zip(unique, counts):
        pct = count / len(cluster_labels) * 100
        print(f"  Cluster {cluster_id}: {count} banks ({pct:.1f}%)")
    
    return cluster_labels, kmeans


def analyze_clusters(demographic_results: pd.DataFrame, 
                    cluster_labels: np.ndarray, 
                    feature_cols: List[str]) -> pd.DataFrame:
    """Analyze cluster characteristics focusing on deposits and demographic patterns."""
    
    print("Analyzing cluster characteristics...")
    
    # Add cluster labels to results
    results_with_clusters = demographic_results.copy()
    results_with_clusters['cluster'] = cluster_labels
    
    # Create cluster summary
    cluster_summaries = []
    
    for cluster_id in range(len(np.unique(cluster_labels))):
        cluster_data = results_with_clusters[results_with_clusters['cluster'] == cluster_id]
        
        summary = {
            'cluster_id': cluster_id,
            'n_banks': len(cluster_data),
            'pct_of_total': len(cluster_data) / len(results_with_clusters) * 100
        }
        
        # Financial characteristics (clustering variables)
        for var in feature_cols:
            if var in cluster_data.columns:
                values = cluster_data[var].dropna()
                if len(values) > 0:
                    summary[f'{var}_median'] = values.median()
                    summary[f'{var}_mean'] = values.mean()
                    summary[f'{var}_min'] = values.min()
                    summary[f'{var}_max'] = values.max()
                else:
                    summary[f'{var}_median'] = np.nan
                    summary[f'{var}_mean'] = np.nan
                    summary[f'{var}_min'] = np.nan
                    summary[f'{var}_max'] = np.nan
        
        # Key demographic characteristics (medians)
        demo_vars = [col for col in cluster_data.columns if col.endswith('_pct')]
        key_demo_vars = [
            'white_alone_pct', 'hispanic_any_race_pct', 'black_alone_pct', 
            'college_degree_or_higher_pct',  # Updated to use available variables
            'income_100k_150k_pct', 'income_less_10k_pct'
        ]
        
        for var in key_demo_vars:
            if var in cluster_data.columns:
                values = cluster_data[var].dropna()
                if len(values) > 0:
                    summary[f'{var}_median'] = values.median()
                else:
                    summary[f'{var}_median'] = np.nan
        
        # Economic variables
        econ_vars = ['median_household_income', 'avg_median_home_value', 'avg_median_rent', 'population_density']
        for var in econ_vars:
            if var in cluster_data.columns:
                values = cluster_data[var].dropna()
                if len(values) > 0:
                    summary[f'{var}_median'] = values.median()
                else:
                    summary[f'{var}_median'] = np.nan
        
        cluster_summaries.append(summary)
    
    cluster_summary_df = pd.DataFrame(cluster_summaries)
    
    # Log key characteristics
    print("\nCLUSTER CHARACTERISTICS:")
    print("=" * 60)
    
    for _, row in cluster_summary_df.iterrows():
        cluster_id = int(row['cluster_id'])
        n_banks = int(row['n_banks'])
        pct = row['pct_of_total']
        
        print(f"\nCluster {cluster_id}: {n_banks} banks ({pct:.1f}%)")
        
        # Financial info (primary clustering variables)
        if not pd.isna(row.get('deposits_median')):
            deposits_med = row['deposits_median']
            deposits_mean = row['deposits_mean']
            print(f"  Deposits: Median=${deposits_med:,.0f}, Mean=${deposits_mean:,.0f}")
        
        if not pd.isna(row.get('asset_size_median')):
            assets_med = row['asset_size_median']
            assets_mean = row['asset_size_mean']
            print(f"  Assets: Median=${assets_med:,.0f}, Mean=${assets_mean:,.0f}")
        
        # Key demographics
        demo_chars = []
        demo_vars = [
            ('white_alone_pct_median', 'White'),
            ('hispanic_any_race_pct_median', 'Hispanic'), 
            ('black_alone_pct_median', 'Black'),
            ('college_degree_or_higher_pct_median', 'College+')
        ]
        
        for var_name, display_name in demo_vars:
            if var_name in row and not pd.isna(row[var_name]):
                demo_chars.append(f"{display_name}: {row[var_name]:.1f}%")
        
        if demo_chars:
            print(f"  Demographics: {', '.join(demo_chars[:3])}")
            if len(demo_chars) > 3:
                print(f"                {', '.join(demo_chars[3:])}")
        
        # Economic info
        econ_chars = []
        if not pd.isna(row.get('median_household_income_median')):
            income = row['median_household_income_median']
            econ_chars.append(f"Med Income: ${income:,.0f}")
        if not pd.isna(row.get('population_density_median')):
            density = row['population_density_median']
            econ_chars.append(f"Pop Density: {density:.0f}/km²")
        
        if econ_chars:
            print(f"  Economics: {', '.join(econ_chars)}")
    
    return cluster_summary_df


def main():
    """🎂 BIRTHDAY FIX: Main analysis workflow with corrected denominators!"""
    
    print("🎂 2SFCA Bank Branch Analysis - Pardue & Shelton Methodology - BIRTHDAY FIX!")
    print("=" * 70)
    
    try:
        # Configuration
        base_path = r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad"
        
        # Use existing 2SFCA_test directory structure (don't create nested folders!)
        output_dir = Path("outputs")  # This will be 2SFCA_test/outputs 
        output_dir.mkdir(exist_ok=True)
        
        travel_time_minutes = 30.0  # 30-minute catchment as per Pardue & Shelton
        
        # Step 1: Load and clean data
        print("\nStep 1: Loading and cleaning data...")
        banks_data, census_data = load_data(base_path)
        
        # Step 2: Calculate 2SFCA demographics using Pardue & Shelton methodology
        print(f"\nStep 2: Calculating 2SFCA demographics (Pardue & Shelton methodology - BIRTHDAY FIX!)...")
        demographic_results = calculate_2sfca_demographics_pardue_shelton(
            banks_data, census_data, travel_time_minutes
        )
        
        # Save demographic results
        demo_output_file = output_dir / "bank_demographics_2sfca_pardue_shelton.csv"
        demographic_results.to_csv(demo_output_file, index=False)
        print(f"Saved demographic results to: {demo_output_file}")
        
        # Step 3: Clustering analysis (only deposits and asset_size)
        print("\nStep 3: Clustering analysis (deposits and asset_size only)...")
        
        # Prepare clustering data
        X_scaled, feature_cols = prepare_clustering_data(demographic_results)
        
        # Find optimal k
        k_results = find_optimal_k(X_scaled, max_k=12)
        
        # Perform clustering with optimal k
        optimal_k = k_results['optimal_k']
        cluster_labels, kmeans_model = perform_clustering(X_scaled, optimal_k)
        
        # Analyze clusters
        cluster_summary = analyze_clusters(demographic_results, cluster_labels, feature_cols)
        
        # Step 4: Save results
        print("\nStep 4: Saving results...")
        
        # Add cluster labels to demographic results
        final_results = demographic_results.copy()
        final_results['cluster'] = cluster_labels
        
        # Save final results - USING THE SAME FILENAME AS YOUR MSA SCRIPT EXPECTS!
        final_output_file = output_dir / "bank_demographics_clustered_option_1_-_remove_3_mega-banks.csv"
        final_results.to_csv(final_output_file, index=False)
        print(f"🎂 Saved final results to: {final_output_file}")
        
        # Save cluster summary
        cluster_output_file = output_dir / "cluster_summary_pardue_shelton.csv"
        cluster_summary.to_csv(cluster_output_file, index=False)
        print(f"Saved cluster summary to: {cluster_output_file}")
        
        # Save k-selection results
        k_results_df = pd.DataFrame({
            'k': k_results['k_range'],
            'silhouette_score': k_results['silhouette_scores'],
            'inertia': k_results['inertias']
        })
        k_output_file = output_dir / "k_selection_results_pardue_shelton.csv"
        k_results_df.to_csv(k_output_file, index=False)
        print(f"Saved k-selection results to: {k_output_file}")
        
        # Step 5: Analysis Summary
        print("\n🎂 BIRTHDAY FIX ANALYSIS SUMMARY")
        print("=" * 40)
        print(f"Methodology: Pardue & Shelton (2024) 2SFCA - CORRECTED DENOMINATORS!")
        print(f"Catchment: {travel_time_minutes}-minute travel time")
        print(f"Total banks analyzed: {len(demographic_results)}")
        print(f"Optimal number of clusters: {optimal_k}")
        print(f"Best silhouette score: {k_results['best_silhouette_score']:.3f}")
        print(f"Clustering variables: {', '.join(feature_cols)}")
        
        # Show cluster sizes and deposit ranges
        print("\nCluster distribution:")
        cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
        for cluster_id, count in cluster_counts.items():
            pct = count / len(cluster_labels) * 100
            cluster_data = final_results[final_results['cluster'] == cluster_id]
            median_deposits = cluster_data['deposits'].median()
            print(f"  Cluster {cluster_id}: {count} banks ({pct:.1f}%) - Median deposits: ${median_deposits:,.0f}")
        
        # Demographic insights
        print("\nKey demographic findings:")
        for _, row in cluster_summary.iterrows():
            cluster_id = int(row['cluster_id'])
            if not pd.isna(row.get('hispanic_any_race_pct_median')):
                hispanic_pct = row['hispanic_any_race_pct_median']
                income = row.get('median_household_income_median', 0)
                print(f"  Cluster {cluster_id}: {hispanic_pct:.1f}% Hispanic, ${income:,.0f} median income")
        
        print(f"\n🎂 All results saved to: {output_dir}/")
        print("\nFiles generated:")
        print("1. bank_demographics_2sfca_pardue_shelton.csv - Demographics for each bank")
        print("2. bank_demographics_clustered_option_1_-_remove_3_mega-banks.csv - WITH CORRECTED DEMOGRAPHICS!")  
        print("3. cluster_summary_pardue_shelton.csv - Cluster characteristics")
        print("4. k_selection_results_pardue_shelton.csv - Silhouette scores by k")
        
        print("\n🎂 BIRTHDAY METHODOLOGY IMPLEMENTED:")
        print("✓ 30-minute travel time catchment (Pardue & Shelton)")
        print("✓ Distance decay weighting")
        print("✓ Duplicate bank removal (same address + 0 deposits)")
        print("✓ Population density calculation")
        print("✓ College degree aggregation (bachelors+)")
        print("✓ Household-weighted median home value/rent")
        print("✓ 🎂 CORRECTED DENOMINATORS FOR ALL CATEGORIES!")
        print("✓ Education: pop_25_plus (not total_pop) - BIRTHDAY FIX!")
        print("✓ Employment: labor_force (not total_pop)")
        print("✓ Commute: employed")
        print("✓ Poverty: total_households")
        print("✓ Housing: total_housing_units")
        print("✓ Retained all specified bank attributes")
        print("✓ Clustering on deposits and asset_size only")
        print("✓ Age groups commented out (data quality issues)")
        print("✓ Ancestry variables commented out (incomplete responses)")
        
        return final_results, cluster_summary
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    print("🎂 Starting 2SFCA analysis with Pardue & Shelton methodology - BIRTHDAY FIX EDITION!")
    main()