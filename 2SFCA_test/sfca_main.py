#!/usr/bin/env python3
"""
2SFCA Test - Main Script
========================

Complete 2SFCA analysis workflow.

Usage:
    python sfca_main.py

Author: [Your Name]
Date: June 2025
"""

import pandas as pd
import geopandas as gpd
from pathlib import Path
import sys

# Import our modules
from sfca_data_loader import SFCADataLoader
from sfca_demographic_calculator import SFCADemographicCalculator
from sfca_clustering import SFCAClusteringAnalysis


def main():
    """Main analysis workflow."""
    
    print("2SFCA Bank Branch Analysis")
    print("=" * 40)
    
    # Configuration
    base_path = r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad"
    output_dir = Path("2SFCA_test")
    output_dir.mkdir(exist_ok=True)
    
    catchment_radius_km = 3.0  # 3km catchment radius
    
    # Step 1: Load data
    print("\nStep 1: Loading data...")
    loader = SFCADataLoader(base_path)
    banks_data, census_data = loader.load_data()
    
    # Optional: Use sample for testing (remove this for full analysis)
    # banks_data, census_data = loader.get_sample_data(n_banks=500)
    
    # Step 2: Calculate 2SFCA demographics
    print(f"\nStep 2: Calculating 2SFCA demographics (radius: {catchment_radius_km}km)...")
    calculator = SFCADemographicCalculator(catchment_radius_km=catchment_radius_km)
    demographic_results = calculator.calculate_2sfca_demographics(banks_data, census_data)
    
    # Save demographic results
    demo_output_file = output_dir / "bank_demographics_2sfca.csv"
    demographic_results.to_csv(demo_output_file, index=False)
    print(f"Saved demographic results to: {demo_output_file}")
    
    # Step 3: Clustering analysis
    print("\nStep 3: Clustering analysis...")
    clustering = SFCAClusteringAnalysis()
    
    # Prepare clustering data
    X_scaled, feature_cols = clustering.prepare_clustering_data(demographic_results)
    
    # Find optimal k
    k_results = clustering.find_optimal_k(X_scaled, max_k=10)
    
    # Perform clustering with optimal k
    optimal_k = k_results['optimal_k']
    cluster_labels, kmeans_model = clustering.perform_clustering(X_scaled, optimal_k)
    
    # Analyze clusters
    cluster_summary = clustering.analyze_clusters(demographic_results, cluster_labels, feature_cols)
    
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

if __name__ == "__main__":
    main()