#!/usr/bin/env python3
"""
2SFCA Test - Clustering Analysis
================================

Simple k-means clustering on 2SFCA demographic results.

Author: [Your Name]
Date: June 2025
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer
from typing import Tuple, Dict, List


class SFCAClusteringAnalysis:
    """Simple clustering analysis for 2SFCA demographic results."""
    
    def __init__(self):
        """Initialize clustering analysis."""
        pass
        
    def prepare_clustering_data(self, demographic_results: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare data for clustering.
        
        Use:
        - All demographic percentages
        - Median economic variables
        - Deposit and asset size data
        """
        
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
        print("Features included:")
        for i, col in enumerate(sorted(X_scaled.columns)):
            print(f"  {i+1:2d}. {col}")
        
        return X_scaled, feature_cols
        
    def find_optimal_k(self, X: pd.DataFrame, max_k: int = 10, min_k: int = 2) -> Dict:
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
        
    def perform_clustering(self, X: pd.DataFrame, k: int) -> Tuple[np.ndarray, object]:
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
        
    def analyze_clusters(self, demographic_results: pd.DataFrame, 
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
                        summary[f'{var}_std'] = values.std()
                    else:
                        summary[f'{var}_median'] = np.nan
                        summary[f'{var}_mean'] = np.nan
                        summary[f'{var}_std'] = np.nan
            
            # Key demographic characteristics (medians only to avoid redundancy)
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