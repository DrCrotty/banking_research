#!/usr/bin/env python3
"""
Deposit-Focused Clustering Analysis
==================================

Clustering analysis focused on understanding:
1. High-deposit vs low-deposit branch characteristics
2. Demographic patterns around different branch types
3. Bank location strategies for different market segments

Author: [Your Name]
Date: June 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from tqdm import tqdm

# Clustering and ML
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer


class ClusteringProcessor:
    """Clustering analysis focused on deposit levels and demographic patterns."""
    
    def __init__(self, core_analyzer):
        """Initialize with reference to core analyzer."""
        self.core = core_analyzer
        self.logger = core_analyzer.logger
        
    def prepare_clustering_data(self, banks_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare data for clustering with focus on meaningful demographic variables.
        """
        self.logger.info("Preparing clustering data - DEMOGRAPHIC PERCENTAGES + FINANCIAL DATA")
        
        # Get all columns
        all_cols = banks_df.columns.tolist()
        
        # 1. DEMOGRAPHIC PERCENTAGES (calculated correctly from counts)
        demographic_pcts = [col for col in all_cols if col.endswith('_pct')]
        
        # 2. MEDIAN ECONOMIC VARIABLES
        median_vars = [col for col in all_cols if col.startswith('median_')]
        
        # 3. FINANCIAL VARIABLES (key outcome variables)
        financial_vars = [col for col in all_cols if col in ['deposits', 'asset_size']]
        
        # 4. SPATIAL VARIABLES
        spatial_vars = [col for col in all_cols if 'distance_to_nearest_bank' in col]
        
        # Combine all features
        feature_cols = demographic_pcts + median_vars + financial_vars + spatial_vars
        
        # Remove any existing cluster variables
        feature_cols = [col for col in feature_cols if 'cluster' not in col.lower()]
        
        self.logger.info(f"Feature selection:")
        self.logger.info(f"  Demographic percentages: {len(demographic_pcts)}")
        self.logger.info(f"  Median economic variables: {len(median_vars)}")
        self.logger.info(f"  Financial variables: {len(financial_vars)}")
        self.logger.info(f"  Spatial variables: {len(spatial_vars)}")
        self.logger.info(f"  TOTAL: {len(feature_cols)} features")
        
        if len(feature_cols) == 0:
            raise ValueError("No features found for clustering")
        
        # Show key demographic variables
        key_demographics = [col for col in demographic_pcts if any(term in col.lower() for term in 
                           ['white_alone', 'hispanic', 'black_alone', 'asian_alone', 'pop_25_34', 
                            'bachelors', 'income_100k', 'income_less_10k'])]
        
        if key_demographics:
            self.logger.info(f"Key demographic variables found:")
            for var in sorted(key_demographics):
                self.logger.info(f"    {var}")
        
        # Extract features
        X = banks_df[feature_cols].copy()
        
        # Log deposit distribution to understand the data
        if 'deposits' in X.columns:
            deposits = X['deposits'].dropna()
            if len(deposits) > 0:
                self.logger.info(f"Deposit distribution:")
                self.logger.info(f"  Min: ${deposits.min():,.0f}")
                self.logger.info(f"  25th percentile: ${deposits.quantile(0.25):,.0f}")
                self.logger.info(f"  Median: ${deposits.median():,.0f}")
                self.logger.info(f"  75th percentile: ${deposits.quantile(0.75):,.0f}")
                self.logger.info(f"  Max: ${deposits.max():,.0f}")
        
        # Basic data cleaning
        for col in X.columns:
            if col.endswith('_pct'):
                # Percentage variables should be 0-100
                X.loc[(X[col] < 0) | (X[col] > 100), col] = np.nan
            elif 'median_age' in col:
                # Age should be reasonable
                X.loc[(X[col] < 0) | (X[col] > 100), col] = np.nan
            elif 'median_household_income' in col:
                # Income should be positive and reasonable
                X.loc[(X[col] < 0) | (X[col] > 300000), col] = np.nan
            elif col in ['deposits', 'asset_size']:
                # Financial variables should be positive
                X.loc[X[col] < 0, col] = np.nan
        
        # Handle missing values
        self.logger.info("Handling missing values...")
        missing_pct = X.isnull().mean()
        high_missing = missing_pct[missing_pct > 0.5]
        if len(high_missing) > 0:
            self.logger.warning(f"Variables with >50% missing data:")
            for col, pct in high_missing.items():
                self.logger.warning(f"  {col}: {pct:.1%} missing")
        
        # Remove columns with too much missing data
        X_filtered = X.loc[:, missing_pct <= 0.8]  # Keep columns with <=80% missing
        removed_cols = set(X.columns) - set(X_filtered.columns)
        if removed_cols:
            self.logger.info(f"Removed {len(removed_cols)} columns with >80% missing data")
        
        # Impute remaining missing values
        imputer = SimpleImputer(strategy='median')
        X_imputed = pd.DataFrame(imputer.fit_transform(X_filtered), 
                               columns=X_filtered.columns, index=X_filtered.index)
        
        # Standardize (important for clustering)
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), 
                              columns=X_imputed.columns, index=X_imputed.index)
        
        # Update feature list to reflect removed columns
        final_feature_cols = X_scaled.columns.tolist()
        
        self.logger.info(f"Final feature matrix: {X_scaled.shape}")
        self.logger.info(f"Final features ({len(final_feature_cols)}):")
        for i, col in enumerate(sorted(final_feature_cols)):
            self.logger.info(f"  {i+1:2d}. {col}")
        
        return X_scaled, final_feature_cols
        
    def find_optimal_k(self, X: pd.DataFrame, max_k: int = 12, min_k: int = 2) -> Dict:
        """Find optimal k using silhouette analysis - test more k values for banking analysis."""
        self.logger.info(f"Finding optimal k (testing k={min_k} to {max_k})")
        
        k_range = range(min_k, max_k + 1)
        silhouette_scores = []
        inertias = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X)
            
            sil_score = silhouette_score(X, cluster_labels)
            silhouette_scores.append(sil_score)
            inertias.append(kmeans.inertia_)
            
            self.logger.info(f"  k={k}: silhouette={sil_score:.3f}")
        
        # Find best k
        best_k = k_range[np.argmax(silhouette_scores)]
        best_score = max(silhouette_scores)
        
        self.logger.info(f"Best k: {best_k} (silhouette score: {best_score:.3f})")
        
        return {
            'optimal_k_silhouette': best_k,
            'best_silhouette_score': best_score,
            'k_range': list(k_range),
            'silhouette_scores': silhouette_scores,
            'inertias': inertias,
            'recommendation': best_k
        }
        
    def perform_clustering(self, X: pd.DataFrame, k: int) -> Tuple[np.ndarray, object]:
        """Perform k-means clustering."""
        self.logger.info(f"Performing k-means clustering with k={k}")
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X)
        
        # Log cluster sizes
        unique, counts = np.unique(cluster_labels, return_counts=True)
        for cluster_id, count in zip(unique, counts):
            pct = count / len(cluster_labels) * 100
            self.logger.info(f"  Cluster {cluster_id}: {count} branches ({pct:.1f}%)")
        
        return cluster_labels, kmeans
        
    def analyze_clusters(self, banks_df: pd.DataFrame, cluster_labels: np.ndarray, 
                        feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Analyze cluster characteristics with focus on deposit levels and demographics.
        """
        self.logger.info("Analyzing cluster characteristics - FOCUS ON DEPOSITS AND DEMOGRAPHICS")
        
        # Add cluster labels
        analysis_df = banks_df.copy()
        analysis_df['cluster'] = cluster_labels
        
        # Create cluster summary
        cluster_summaries = []
        
        for cluster_id in range(len(np.unique(cluster_labels))):
            cluster_data = analysis_df[analysis_df['cluster'] == cluster_id]
            
            summary = {
                'cluster_id': cluster_id,
                'n_branches': len(cluster_data),
                'pct_of_total': len(cluster_data) / len(analysis_df) * 100
            }
            
            # FINANCIAL CHARACTERISTICS (key outcome variables)
            if 'deposits' in cluster_data.columns:
                deposits = cluster_data['deposits'].dropna()
                if len(deposits) > 0:
                    summary['deposits_median'] = deposits.median()
                    summary['deposits_mean'] = deposits.mean()
                    summary['deposits_min'] = deposits.min()
                    summary['deposits_max'] = deposits.max()
                else:
                    summary['deposits_median'] = np.nan
                    summary['deposits_mean'] = np.nan
                    summary['deposits_min'] = np.nan
                    summary['deposits_max'] = np.nan
            
            if 'asset_size' in cluster_data.columns:
                assets = cluster_data['asset_size'].dropna()
                if len(assets) > 0:
                    summary['asset_size_median'] = assets.median()
                    summary['asset_size_mean'] = assets.mean()
                else:
                    summary['asset_size_median'] = np.nan
                    summary['asset_size_mean'] = np.nan
            
            # DEMOGRAPHIC CHARACTERISTICS (percentages)
            demographic_vars = [col for col in feature_cols if col.endswith('_pct')]
            for var in demographic_vars:
                if var in cluster_data.columns:
                    values = cluster_data[var].dropna()
                    if len(values) > 0:
                        summary[f'{var}_median'] = values.median()
                    else:
                        summary[f'{var}_median'] = np.nan
                else:
                    summary[f'{var}_median'] = np.nan
            
            # ECONOMIC CHARACTERISTICS (medians)
            economic_vars = [col for col in feature_cols if col.startswith('median_')]
            for var in economic_vars:
                if var in cluster_data.columns:
                    values = cluster_data[var].dropna()
                    if len(values) > 0:
                        summary[f'{var}_median'] = values.median()
                    else:
                        summary[f'{var}_median'] = np.nan
                else:
                    summary[f'{var}_median'] = np.nan
            
            # SPATIAL CHARACTERISTICS
            if 'distance_to_nearest_bank' in cluster_data.columns:
                distances = cluster_data['distance_to_nearest_bank'].dropna()
                if len(distances) > 0:
                    summary['distance_to_nearest_bank_median'] = distances.median()
                else:
                    summary['distance_to_nearest_bank_median'] = np.nan
            
            cluster_summaries.append(summary)
        
        cluster_summary_df = pd.DataFrame(cluster_summaries)
        
        # Log detailed cluster characteristics
        self.logger.info("DETAILED CLUSTER ANALYSIS:")
        self.logger.info("="*50)
        
        for _, row in cluster_summary_df.iterrows():
            cluster_id = int(row['cluster_id'])
            n_branches = int(row['n_branches'])
            pct = row['pct_of_total']
            
            self.logger.info(f"CLUSTER {cluster_id}: {n_branches} branches ({pct:.1f}%)")
            
            # Financial characteristics
            if not pd.isna(row.get('deposits_median')):
                dep_med = row['deposits_median']
                dep_mean = row['deposits_mean']
                self.logger.info(f"  Deposits: Median=${dep_med:,.0f}, Mean=${dep_mean:,.0f}")
            
            # Key demographic characteristics
            key_demographics = [
                ('white_alone_pct_median', 'White alone'),
                ('hispanic_any_race_pct_median', 'Hispanic'),
                ('black_alone_pct_median', 'Black alone'),
                ('asian_alone_pct_median', 'Asian alone'),
                ('pop_25_34_pct_median', 'Age 25-34'),
                ('bachelors_pct_median', 'Bachelors degree'),
                ('income_100k_150k_pct_median', 'Income $100-150K'),
                ('income_less_10k_pct_median', 'Income <$10K')
            ]
            
            demo_chars = []
            for var_name, display_name in key_demographics:
                if var_name in row and not pd.isna(row[var_name]):
                    demo_chars.append(f"{display_name}: {row[var_name]:.1f}%")
            
            if demo_chars:
                self.logger.info(f"  Demographics: {', '.join(demo_chars[:4])}")
                if len(demo_chars) > 4:
                    self.logger.info(f"                {', '.join(demo_chars[4:])}")
            
            # Economic characteristics
            econ_chars = []
            if 'median_household_income_median' in row and not pd.isna(row['median_household_income_median']):
                econ_chars.append(f"Med Income: ${row['median_household_income_median']:,.0f}")
            if 'median_home_value_median' in row and not pd.isna(row['median_home_value_median']):
                econ_chars.append(f"Med Home Value: ${row['median_home_value_median']:,.0f}")
            if 'median_age_median' in row and not pd.isna(row['median_age_median']):
                econ_chars.append(f"Med Age: {row['median_age_median']:.1f}")
            
            if econ_chars:
                self.logger.info(f"  Economics: {', '.join(econ_chars)}")
            
            self.logger.info("")
        
        # Identify high vs low deposit clusters
        if 'deposits_median' in cluster_summary_df.columns:
            deposit_medians = cluster_summary_df['deposits_median'].dropna()
            if len(deposit_medians) > 0:
                high_deposit_threshold = deposit_medians.quantile(0.75)
                low_deposit_threshold = deposit_medians.quantile(0.25)
                
                self.logger.info("DEPOSIT LEVEL ANALYSIS:")
                self.logger.info(f"High deposit threshold (75th percentile): ${high_deposit_threshold:,.0f}")
                self.logger.info(f"Low deposit threshold (25th percentile): ${low_deposit_threshold:,.0f}")
                
                high_deposit_clusters = cluster_summary_df[
                    cluster_summary_df['deposits_median'] >= high_deposit_threshold
                ]['cluster_id'].tolist()
                
                low_deposit_clusters = cluster_summary_df[
                    cluster_summary_df['deposits_median'] <= low_deposit_threshold
                ]['cluster_id'].tolist()
                
                if high_deposit_clusters:
                    self.logger.info(f"High deposit clusters: {high_deposit_clusters}")
                if low_deposit_clusters:
                    self.logger.info(f"Low deposit clusters: {low_deposit_clusters}")
        
        return analysis_df, cluster_summary_df
        
    def create_method_comparison(self, all_results: Dict, dataset_name: str) -> pd.DataFrame:
        """Create comparison across methods with deposit focus."""
        comparison_data = []
        for method, results in all_results.items():
            comparison_data.append({
                'catchment_method': method,
                'optimal_k': results['n_clusters'],
                'silhouette_score': results['silhouette_score'],
                'largest_cluster_pct': results['cluster_summary']['pct_of_total'].max(),
                'smallest_cluster_pct': results['cluster_summary']['pct_of_total'].min()
            })
            
        comparison_df = pd.DataFrame(comparison_data)
        
        # Save comparison
        output_dir = self.core.output_dir / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(output_dir / "method_comparison.csv", index=False)
        
        self.logger.info(f"METHOD COMPARISON for {dataset_name}:")
        for _, row in comparison_df.iterrows():
            method = row['catchment_method']
            k = int(row['optimal_k'])
            sil = row['silhouette_score']
            self.logger.info(f"  {method}: k={k}, silhouette={sil:.3f}")
        
        return comparison_df