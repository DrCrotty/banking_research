#!/usr/bin/env python3
"""
Complete 2SFCA Bank Branch Analysis
===================================

Single script with all functionality included.

Usage:
    python sfca_analysis.py

Author: [Your Name]
Date: June 2025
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


def load_data(base_path: str):
    """Load bank and census data."""
    print("Loading data files...")
    
    base_path = Path(base_path)
    
    # Load bank data
    banks_file = base_path / "inputs" / "traditional_banks_2022_clean.geojson"
    print(f"Loading banks from: {banks_file}")
    if not banks_file.exists():
        raise FileNotFoundError(f"Bank file not found: {banks_file}")
    
    banks_data = gpd.read_file(banks_file)
    print(f"Loaded {len(banks_data)} bank branches")
    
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
    
    # Show some column info
    print(f"\nBank columns: {list(banks_data.columns)}")
    print(f"Census columns: {list(census_data.columns[:10])}... (showing first 10)")
    
    return banks_data, census_data


def define_variables() -> Dict[str, List[str]]:
    """Define variables for demographic calculation."""
    
    variables = {
        # COUNT VARIABLES (will be aggregated then converted to percentages)
        'age_groups': [
            'pop_under_18', 'pop_18_24', 'pop_25_34', 'pop_35_44', 'pop_45_64', 'pop_65_plus'
        ],
        
        'race_ethnicity': [
            'white_alone', 'black_alone', 'american_indian_alone', 'asian_alone', 
            'pacific_islander_alone', 'other_race_alone', 'two_or_more_races', 'hispanic_any_race'
        ],
        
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
            'in_labor_force', 'employed', 'unemployed', 'not_in_labor_force'
        ],
        
        'housing': [
            'occupied_units', 'vacant_units', 'owner_occupied', 'renter_occupied'
        ],
        
        # TOTAL VARIABLES (denominators)
        'totals': [
            'total_pop', 'total_households', 'total_housing_units', 'total_emp'
        ],
        
        # MEDIAN VARIABLES (will be distance-weighted)
        'medians': [
            'median_age', 'median_household_income', 'median_home_value', 'median_rent'
        ]
    }
    
    return variables


def clean_census_data(census_data: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Basic data cleaning."""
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
    
    print(f"Cleaned census data: {len(census_clean)} tracts")
    return census_clean


def calculate_weighted_demographics(catchment_tracts: gpd.GeoDataFrame, variables: Dict) -> Dict:
    """Calculate weighted demographics for a single bank's catchment."""
    
    result = {}
    
    # 1. AGGREGATE COUNT VARIABLES using weights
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
        if category in ['age_groups', 'race_ethnicity', 'education', 'income_brackets', 'employment', 'housing']:
            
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
    
    # 2. CALCULATE PERCENTAGES from aggregated counts
    for category, var_list in variables.items():
        if category in ['age_groups', 'race_ethnicity', 'education', 'income_brackets', 'employment', 'housing']:
            
            # Determine appropriate denominator
            if category in ['age_groups', 'race_ethnicity']:
                denominator = aggregated_counts['total_pop']
            elif category == 'income_brackets':
                denominator = aggregated_counts['total_households']
            elif category == 'housing':
                denominator = aggregated_counts['total_housing_units']
            elif category in ['employment', 'education']:
                denominator = aggregated_counts['total_pop']  # Approximation
            else:
                denominator = aggregated_counts['total_pop']
            
            # Calculate percentages
            for var in var_list:
                count = aggregated_counts.get(var, np.nan)
                
                if not pd.isna(count) and not pd.isna(denominator) and denominator > 0:
                    percentage = (count / denominator) * 100
                    # Validate percentage range
                    if 0 <= percentage <= 100:
                        result[f'{var}_pct'] = percentage
                    else:
                        result[f'{var}_pct'] = np.nan
                else:
                    result[f'{var}_pct'] = np.nan
    
    # 3. CALCULATE WEIGHTED AVERAGES for median variables
    for var in variables['medians']:
        if var in catchment_tracts.columns:
            valid_data = catchment_tracts[~catchment_tracts[var].isna()]
            if len(valid_data) > 0:
                # Weighted average
                weighted_avg = np.average(valid_data[var], weights=valid_data['weight'])
                result[var] = weighted_avg
            else:
                result[var] = np.nan
        else:
            result[var] = np.nan
    
    return result


def get_empty_demographics(variables: Dict) -> Dict:
    """Get empty demographics dict when no catchment tracts found."""
    
    result = {}
    
    # Percentage variables
    for category, var_list in variables.items():
        if category in ['age_groups', 'race_ethnicity', 'education', 'income_brackets', 'employment', 'housing']:
            for var in var_list:
                result[f'{var}_pct'] = np.nan
    
    # Median variables
    for var in variables['medians']:
        result[var] = np.nan
        
    return result


def calculate_2sfca_demographics(banks_data: gpd.GeoDataFrame, 
                               census_data: gpd.GeoDataFrame,
                               catchment_radius_km: float = 3.0) -> pd.DataFrame:
    """Calculate 2SFCA demographics for each bank."""
    
    catchment_radius = catchment_radius_km * 1000  # Convert to meters
    
    print(f"Calculating 2SFCA demographics (radius: {catchment_radius_km}km)")
    
    # Clean census data
    census_clean = clean_census_data(census_data)
    
    # Get variable definitions
    variables = define_variables()
    
    # Prepare results storage
    results = []
    
    # Process each bank
    for idx, bank in tqdm(banks_data.iterrows(), total=len(banks_data), desc="Processing banks"):
        
        # Get bank info
        bank_result = {
            'bank_id': idx,
            'bank_name': bank.get('bank_name', 'Unknown'),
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
            
            # Calculate distance weights (inverse distance with minimum at 1km)
            # Weight = 1 / (1 + distance_in_km)
            distance_km = catchment_distances / 1000
            weights = 1 / (1 + distance_km)
            
            # Add weights to catchment tracts
            catchment_tracts['weight'] = weights
            
            # Calculate demographics
            demographics = calculate_weighted_demographics(catchment_tracts, variables)
            bank_result.update(demographics)
            
        else:
            # No tracts in catchment - set all to NaN
            demographics = get_empty_demographics(variables)
            bank_result.update(demographics)
            
        results.append(bank_result)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    print(f"Calculated demographics for {len(results_df)} banks")
    print(f"Variables calculated: {len([col for col in results_df.columns if col.endswith('_pct')])} percentages")
    
    return results_df


def prepare_clustering_data(demographic_results: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Prepare data for clustering."""
    
    print("Preparing data for clustering...")
    
    # Select features for clustering
    feature_cols = []
    
    # 1. Demographic percentages
    pct_cols = [col for col in demographic_results.columns if col.endswith('_pct')]
    feature_cols.extend(pct_cols)
    
    # 2. Median economic variables
    median_cols = [col for col in demographic_results.columns if col.startswith('median_')]
    feature_cols.extend(median_cols)
    
    # 3. Financial variables
    financial_cols = ['deposits', 'asset_size']
    financial_cols = [col for col in financial_cols if col in demographic_results.columns]
    feature_cols.extend(financial_cols)
    
    print(f"Selected features:")
    print(f"  Demographic percentages: {len(pct_cols)}")
    print(f"  Median economic variables: {len(median_cols)}")
    print(f"  Financial variables: {len(financial_cols)}")
    print(f"  Total features: {len(feature_cols)}")
    
    # Extract feature matrix
    X = demographic_results[feature_cols].copy()
    
    # Basic data validation
    print("Data validation...")
    for col in X.columns:
        if col.endswith('_pct'):
            # Percentages should be 0-100
            invalid = ((X[col] < 0) | (X[col] > 100)) & ~X[col].isna()
            if invalid.any():
                print(f"  Warning: {col} has {invalid.sum()} invalid percentage values")
                X.loc[invalid, col] = np.nan
                
        elif col in ['deposits', 'asset_size']:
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
    
    # Remove columns with too much missing data
    threshold = 0.8
    high_missing = missing_pct[missing_pct > threshold]
    if len(high_missing) > 0:
        print(f"Removing {len(high_missing)} columns with >{threshold:.0%} missing data:")
        for col in high_missing.index:
            print(f"  {col}: {missing_pct[col]:.1%} missing")
        X = X.drop(columns=high_missing.index)
        feature_cols = [col for col in feature_cols if col not in high_missing.index]
    
    # Impute remaining missing values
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
    """Analyze cluster characteristics."""
    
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
        
        # Financial characteristics
        for var in ['deposits', 'asset_size']:
            if var in cluster_data.columns:
                values = cluster_data[var].dropna()
                if len(values) > 0:
                    summary[f'{var}_median'] = values.median()
                    summary[f'{var}_mean'] = values.mean()
                else:
                    summary[f'{var}_median'] = np.nan
                    summary[f'{var}_mean'] = np.nan
        
        # Key demographic characteristics (medians only)
        demo_vars = [col for col in feature_cols if col.endswith('_pct')]
        for var in demo_vars:
            if var in cluster_data.columns:
                values = cluster_data[var].dropna()
                if len(values) > 0:
                    summary[f'{var}_median'] = values.median()
                else:
                    summary[f'{var}_median'] = np.nan
        
        # Economic variables
        econ_vars = [col for col in feature_cols if col.startswith('median_')]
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
    print("=" * 50)
    
    for _, row in cluster_summary_df.iterrows():
        cluster_id = int(row['cluster_id'])
        n_banks = int(row['n_banks'])
        pct = row['pct_of_total']
        
        print(f"\nCluster {cluster_id}: {n_banks} banks ({pct:.1f}%)")
        
        # Financial info
        if not pd.isna(row.get('deposits_median')):
            deposits_med = row['deposits_median']
            deposits_mean = row['deposits_mean']
            print(f"  Deposits: Median=${deposits_med:,.0f}, Mean=${deposits_mean:,.0f}")
        
        # Key demographics
        key_demo_vars = [
            'white_alone_pct_median',
            'hispanic_any_race_pct_median', 
            'black_alone_pct_median',
            'pop_25_34_pct_median',
            'bachelors_pct_median'
        ]
        
        demo_chars = []
        for var in key_demo_vars:
            if var in row and not pd.isna(row[var]):
                var_name = var.replace('_pct_median', '').replace('_', ' ').title()
                demo_chars.append(f"{var_name}: {row[var]:.1f}%")
        
        if demo_chars:
            print(f"  Demographics: {', '.join(demo_chars[:3])}")
            if len(demo_chars) > 3:
                print(f"                {', '.join(demo_chars[3:])}")
        
        # Economic info
        if not pd.isna(row.get('median_household_income_median')):
            income = row['median_household_income_median']
            print(f"  Median HH Income: ${income:,.0f}")
    
    return cluster_summary_df


def main():
    """Main analysis workflow."""
    
    print("2SFCA Bank Branch Analysis")
    print("=" * 40)
    
    try:
        # Configuration
        base_path = r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad"
        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)
        
        catchment_radius_km = 3.0  # 3km catchment radius
        
        # Step 1: Load data
        print("\nStep 1: Loading data...")
        banks_data, census_data = load_data(base_path)
        
        # Step 2: Calculate 2SFCA demographics
        print(f"\nStep 2: Calculating 2SFCA demographics...")
        demographic_results = calculate_2sfca_demographics(banks_data, census_data, catchment_radius_km)
        
        # Save demographic results
        demo_output_file = output_dir / "bank_demographics_2sfca.csv"
        demographic_results.to_csv(demo_output_file, index=False)
        print(f"Saved demographic results to: {demo_output_file}")
        
        # Step 3: Clustering analysis
        print("\nStep 3: Clustering analysis...")
        
        # Prepare clustering data
        X_scaled, feature_cols = prepare_clustering_data(demographic_results)
        
        # Find optimal k
        k_results = find_optimal_k(X_scaled, max_k=10)
        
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
        
        # Save final results
        final_output_file = output_dir / "bank_demographics_clustered.csv"
        final_results.to_csv(final_output_file, index=False)
        print(f"Saved final results to: {final_output_file}")
        
        # Save cluster summary
        cluster_output_file = output_dir / "cluster_summary.csv"
        cluster_summary.to_csv(cluster_output_file, index=False)
        print(f"Saved cluster summary to: {cluster_output_file}")
        
        # Save k-selection results
        k_results_df = pd.DataFrame({
            'k': k_results['k_range'],
            'silhouette_score': k_results['silhouette_scores'],
            'inertia': k_results['inertias']
        })
        k_output_file = output_dir / "k_selection_results.csv"
        k_results_df.to_csv(k_output_file, index=False)
        print(f"Saved k-selection results to: {k_output_file}")
        
        # Step 5: Summary
        print("\nStep 5: Analysis Summary")
        print("=" * 30)
        print(f"Total banks analyzed: {len(demographic_results)}")
        print(f"Optimal number of clusters: {optimal_k}")
        print(f"Best silhouette score: {k_results['best_silhouette_score']:.3f}")
        print(f"Features used for clustering: {len(feature_cols)}")
        
        print(f"\nAll results saved to: {output_dir}/")
        print("\nAnalysis completed successfully!")
        
        return final_results, cluster_summary
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    print("Starting 2SFCA analysis...")
    main()