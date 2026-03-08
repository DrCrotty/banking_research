#!/usr/bin/env python3
"""
Main Analysis Script
===================

Orchestrates the complete bank branch clustering analysis across all specified datasets
and catchment methods.

This script:
- Initializes all analysis components
- Runs clustering analysis for all specified datasets
- Coordinates between demographic processing, clustering, and visualization
- Executes the full research design with proper error handling

Usage:
    python main_analysis.py

Author: [Your Name]
Date: June 2025
"""

import sys
import traceback
from pathlib import Path
import geopandas as gpd
import pandas as pd

# Import our custom modules
from bank_analysis_core import BankClusteringAnalysis
from demographic_processing import DemographicProcessor
from clustering_methods import ClusteringProcessor
from visualization import VisualizationProcessor


class ComprehensiveAnalysis:
    """Orchestrates the complete clustering analysis workflow."""
    
    def __init__(self, base_path: str, output_dir: str = "clustering_outputs"):
        """
        Initialize the comprehensive analysis.
        
        Parameters:
        -----------
        base_path : str
            Base directory path for data files
        output_dir : str
            Directory for output files
        """
        # Initialize core analyzer
        self.core = BankClusteringAnalysis(base_path, output_dir)
        
        # Initialize processing modules
        self.demographic_processor = DemographicProcessor(self.core)
        self.clustering_processor = ClusteringProcessor(self.core)
        self.visualization_processor = VisualizationProcessor(self.core)
        
        self.logger = self.core.logger
        
    def run_analysis_for_dataset(self, dataset_name: str, banks_subset: gpd.GeoDataFrame,
                               description: str = ""):
        """
        Run complete clustering analysis for a specific dataset subset.
        
        Parameters:
        -----------
        dataset_name : str
            Name for this analysis (used for output directory)
        banks_subset : gpd.GeoDataFrame
            Subset of bank data to analyze
        description : str
            Optional description of the dataset
        """
        
        self.logger.info(f"Starting analysis for {dataset_name}")
        self.logger.info(f"Dataset size: {len(banks_subset)} branches")
        if description:
            self.logger.info(f"Description: {description}")
            
        all_results = {}
        
        # Run analysis for each catchment method
        for method in self.core.catchment_methods:
            self.logger.info(f"Processing catchment method: {method}")
            
            try:
                # Calculate demographic variables for this catchment method
                banks_with_demo = self.demographic_processor.calculate_catchment_demographics(banks_subset, method)
                
                if banks_with_demo.empty:
                    self.logger.warning(f"No data returned for {method}, skipping...")
                    continue
                
                # Add spatial variables
                banks_with_demo = self.demographic_processor.add_spatial_variables(banks_with_demo, banks_subset)
                
                # Prepare clustering data
                X_scaled, feature_cols = self.clustering_processor.prepare_clustering_data(banks_with_demo)
                
                if len(feature_cols) == 0:
                    self.logger.warning(f"No valid features for {method}, skipping...")
                    continue
                
                # Find optimal k
                k_results = self.clustering_processor.find_optimal_k(X_scaled)
                
                # Perform clustering with optimal k
                cluster_labels, kmeans_model = self.clustering_processor.perform_clustering(
                    X_scaled, k_results['recommendation']
                )
                
                # Analyze clusters
                banks_clustered, cluster_summary = self.clustering_processor.analyze_clusters(
                    banks_with_demo, cluster_labels, feature_cols
                )
                
                # Save results
                self.visualization_processor.save_results(
                    banks_clustered, cluster_labels, cluster_summary,
                    k_results, dataset_name, method
                )
                
                # Create map if geometry available
                if isinstance(banks_clustered, gpd.GeoDataFrame):
                    banks_clustered_gdf = banks_clustered
                else:
                    # Merge back with geometry
                    banks_clustered_gdf = banks_subset.merge(
                        banks_clustered[['cluster']], left_index=True, right_index=True
                    )
                    
                self.visualization_processor.create_cluster_map(banks_clustered_gdf, dataset_name, method)
                
                # Store results for comparison
                all_results[method] = {
                    'k_results': k_results,
                    'cluster_summary': cluster_summary,
                    'n_clusters': k_results['recommendation'],
                    'silhouette_score': k_results['best_silhouette_score']
                }
                
                self.logger.info(f"Completed {method} for {dataset_name}")
                
            except Exception as e:
                self.logger.error(f"Error processing {method} for {dataset_name}: {str(e)}")
                self.logger.error(f"Traceback: {traceback.format_exc()}")
                continue
                
        # Create comparison summary across methods
        if all_results:
            comparison_df = self.clustering_processor.create_method_comparison(all_results, dataset_name)
            
            # Create comparison plots
            output_dir = self.core.output_dir / dataset_name
            self.visualization_processor.create_method_comparison_plots(comparison_df, output_dir)
            
        self.logger.info(f"Analysis completed for {dataset_name}")
        return all_results
        
    def run_all_analyses(self):
        """
        Run the complete set of clustering analyses as specified in the research design.
        """
        self.logger.info("Starting comprehensive bank clustering analysis")
        
        # Ensure data is loaded
        if not self.core.banks_data:
            self.core.load_data()
            
        traditional_banks = self.core.banks_data['traditional']
        
        # 1. Full Texas dataset
        self.logger.info("="*60)
        self.logger.info("ANALYSIS 1: Full Texas Dataset")
        self.logger.info("="*60)
        
        texas_results = self.run_analysis_for_dataset(
            "texas_all_banks", 
            traditional_banks,
            "All traditional bank branches in Texas"
        )
        
        # 2. MSA-level analysis
        self.logger.info("="*60)
        self.logger.info("ANALYSIS 2: MSA-Level Analysis")
        self.logger.info("="*60)
        
        msa_results = {}
        for msa_name in self.core.msa_names:
            if msa_name in self.core.msa_boundaries:
                self.logger.info(f"Processing {msa_name.upper()} MSA")
                
                try:
                    banks_in_msa = self.core.filter_banks_by_msa(msa_name)
                    
                    if len(banks_in_msa) > 0:
                        msa_results[msa_name] = self.run_analysis_for_dataset(
                            f"msa_{msa_name}",
                            banks_in_msa,
                            f"Bank branches within {msa_name.upper()} MSA"
                        )
                    else:
                        self.logger.warning(f"No banks found in {msa_name} MSA")
                        
                except Exception as e:
                    self.logger.error(f"Error processing {msa_name} MSA: {str(e)}")
                    continue
        
        # 3. Large banks analysis
        self.logger.info("="*60)
        self.logger.info("ANALYSIS 3: Large Banks Analysis")
        self.logger.info("="*60)
        
        try:
            large_banks = self.core.identify_large_banks(min_branches=5)
            bank_name_field = self.core.get_bank_name_field()
            
            # Analyze top 10 large banks individually
            for bank_name, branch_count in list(large_banks.items())[:10]:
                try:
                    bank_branches = traditional_banks[traditional_banks[bank_name_field] == bank_name]
                    
                    if len(bank_branches) >= 5:  # Ensure minimum size for clustering
                        safe_bank_name = bank_name.replace(' ', '_').replace('/', '_').replace('.', '_')
                        self.run_analysis_for_dataset(
                            f"large_bank_{safe_bank_name}",
                            bank_branches,
                            f"{bank_name} branches ({branch_count} total)"
                        )
                except Exception as e:
                    self.logger.error(f"Error processing large bank {bank_name}: {str(e)}")
                    continue
                    
        except Exception as e:
            self.logger.error(f"Error in large banks analysis: {str(e)}")
        
        # 4. Big 4 banks analysis
        self.logger.info("="*60)
        self.logger.info("ANALYSIS 4: Big 4 Banks Analysis")
        self.logger.info("="*60)
        
        try:
            big4_combined = self.core.filter_banks_by_name(self.core.big_4_banks, fuzzy=True)
            
            if len(big4_combined) > 0:
                self.run_analysis_for_dataset(
                    "big_4_banks",
                    big4_combined,
                    "Combined Big 4 banks (JPMorgan Chase, Bank of America, Wells Fargo, Citibank)"
                )
            else:
                self.logger.warning("No Big 4 banks found")
                
        except Exception as e:
            self.logger.error(f"Error in Big 4 banks analysis: {str(e)}")
        
        # 5. Small/Independent banks analysis
        self.logger.info("="*60)
        self.logger.info("ANALYSIS 5: Small/Independent Banks Analysis")
        self.logger.info("="*60)
        
        try:
            large_banks = self.core.identify_large_banks(min_branches=5)
            small_banks = self.core.get_small_banks(large_banks)
            
            if len(small_banks) > 10:  # Ensure sufficient data for clustering
                self.run_analysis_for_dataset(
                    "small_independent_banks",
                    small_banks,
                    f"Small/independent banks with <5 branches ({len(small_banks)} total)"
                )
            else:
                self.logger.warning("Insufficient small banks for analysis")
                
        except Exception as e:
            self.logger.error(f"Error in small banks analysis: {str(e)}")
        
        self.logger.info("="*60)
        self.logger.info("ALL ANALYSES COMPLETED")
        self.logger.info("="*60)
        self.logger.info(f"Results saved to: {self.core.output_dir}")
        
        # Create final summary report
        self.visualization_processor.create_final_summary()


def main():
    """
    Main execution function for bank clustering analysis.
    """
    
    print("Bank Branch Spatial Clustering Analysis")
    print("=" * 50)
    print("Modular Version with Enhanced Data Quality Controls")
    print("=" * 50)
    
    # Configuration
    base_path = r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad"
    output_dir = "clustering_outputs"
    
    # Initialize analysis
    try:
        analyzer = ComprehensiveAnalysis(base_path, output_dir)
        
        # Load data
        print("Loading data...")
        analyzer.core.load_data()
        
        # Run all analyses
        print("Starting comprehensive analysis...")
        analyzer.run_all_analyses()
        
        print("\nAnalysis completed successfully!")
        print(f"Results saved to: {analyzer.core.output_dir}")
        print("\nCheck FINAL_ANALYSIS_SUMMARY.txt for next steps.")
        print("\nKey improvements in this version:")
        print("- Modular design for better maintainability")
        print("- Enhanced data quality controls")
        print("- Proper demographic normalization")
        print("- Comprehensive error handling")
        print("- Detailed logging and progress tracking")
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        traceback.print_exc()
        return 1
        
    return 0


if __name__ == "__main__":
    exit(main())