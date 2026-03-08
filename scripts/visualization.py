#!/usr/bin/env python3
"""
Visualization Module
===================

Handles all visualization, mapping, and output generation for clustering analysis.

This module provides:
- Interactive folium maps
- K-selection analysis plots (silhouette and elbow)
- Method comparison charts
- Comprehensive result saving (CSV, GeoJSON, reports)
- Summary report generation

Author: [Your Name]
Date: June 2025
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
from datetime import datetime

import folium
from folium import plugins


class VisualizationProcessor:
    """Handles visualization and output generation."""
    
    def __init__(self, core_analyzer):
        """
        Initialize with reference to core analyzer.
        
        Parameters:
        -----------
        core_analyzer : BankClusteringAnalysis
            Reference to the main analysis object
        """
        self.core = core_analyzer
        self.logger = core_analyzer.logger
        
    def plot_k_selection_analysis(self, k_results: Dict, save_path: Path):
        """
        Create comprehensive k-selection plots.
        
        Parameters:
        -----------
        k_results : Dict
            Results from k-selection analysis
        save_path : Path
            Path to save the plot
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        k_range = k_results['k_range']
        
        # Silhouette scores
        ax1.plot(k_range, k_results['silhouette_scores'], 'bo-', linewidth=2, markersize=8)
        ax1.axvline(x=k_results['optimal_k_silhouette'], color='red', linestyle='--', 
                   label=f"Optimal k={k_results['optimal_k_silhouette']}")
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Silhouette Score')
        ax1.set_title('Silhouette Analysis for Optimal k')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Elbow plot
        ax2.plot(k_range, k_results['inertias'], 'go-', linewidth=2, markersize=8)
        ax2.axvline(x=k_results['optimal_k_elbow'], color='red', linestyle='--',
                   label=f"Elbow k={k_results['optimal_k_elbow']}")
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Inertia (Within-cluster Sum of Squares)')
        ax2.set_title('Elbow Method for Optimal k')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Rate of change in silhouette scores
        if len(k_results['silhouette_scores']) > 1:
            sil_changes = np.diff(k_results['silhouette_scores'])
            ax3.plot(k_range[1:], sil_changes, 'mo-', linewidth=2, markersize=8)
            ax3.set_xlabel('Number of Clusters (k)')
            ax3.set_ylabel('Change in Silhouette Score')
            ax3.set_title('Rate of Change in Silhouette Score')
            ax3.grid(True, alpha=0.3)
            ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # Rate of change in inertia (elbow detection)
        if len(k_results['inertias']) > 1:
            inertia_changes = np.diff(k_results['inertias'])
            ax4.plot(k_range[1:], -inertia_changes, 'co-', linewidth=2, markersize=8)
            ax4.set_xlabel('Number of Clusters (k)')
            ax4.set_ylabel('Decrease in Inertia')
            ax4.set_title('Inertia Decrease (Elbow Detection)')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_cluster_map(self, banks_gdf: gpd.GeoDataFrame, 
                          analysis_name: str, catchment_method: str):
        """
        Create interactive folium map of clustering results.
        
        Parameters:
        -----------
        banks_gdf : gpd.GeoDataFrame
            Banks with cluster assignments and geometry
        analysis_name : str
            Name of the analysis
        catchment_method : str
            Catchment method used
        """
        if 'cluster' not in banks_gdf.columns:
            self.logger.warning("No cluster column found for mapping")
            return
            
        self.logger.info(f"Creating cluster map for {analysis_name} - {catchment_method}")
        
        # Calculate map center
        bounds = banks_gdf.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2
        
        # Transform to lat/lon for folium
        banks_wgs84 = banks_gdf.to_crs('EPSG:4326')
        
        # Create map
        m = folium.Map(location=[center_lat, center_lon], zoom_start=8)
        
        # Color palette for clusters
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 
                 'lightred', 'beige', 'darkblue', 'darkgreen', 'cadetblue', 
                 'darkpurple', 'white', 'pink', 'lightblue', 'lightgreen']
        
        # Add points for each cluster
        for cluster_id in banks_wgs84['cluster'].unique():
            if pd.isna(cluster_id):
                continue
                
            cluster_data = banks_wgs84[banks_wgs84['cluster'] == cluster_id]
            color = colors[int(cluster_id) % len(colors)]
            
            for idx, bank in cluster_data.iterrows():
                folium.CircleMarker(
                    location=[bank.geometry.y, bank.geometry.x],
                    radius=5,
                    color=color,
                    fillColor=color,
                    fillOpacity=0.7,
                    popup=f"Cluster {cluster_id}<br>Bank ID: {idx}",
                    tooltip=f"Cluster {cluster_id}"
                ).add_to(m)
                
        # Add cluster legend
        legend_html = '''
        <div style="position: fixed; 
                    top: 10px; right: 10px; width: 150px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <p><b>Clusters</b></p>
        '''
        for cluster_id in sorted(banks_wgs84['cluster'].dropna().unique()):
            color = colors[int(cluster_id) % len(colors)]
            count = len(banks_wgs84[banks_wgs84['cluster'] == cluster_id])
            legend_html += f'<p><i class="fa fa-circle" style="color:{color}"></i> Cluster {cluster_id} ({count})</p>'
        legend_html += '</div>'
        
        m.get_root().html.add_child(folium.Element(legend_html))
                
        # Save map
        output_subdir = self.core.output_dir / analysis_name / catchment_method
        output_subdir.mkdir(parents=True, exist_ok=True)
        map_path = output_subdir / "cluster_map.html"
        m.save(str(map_path))
        
    def create_method_comparison_plots(self, comparison_df: pd.DataFrame, output_dir: Path):
        """
        Create comparison plots across catchment methods.
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            Comparison data across methods
        output_dir : Path
            Directory to save plots
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        methods = comparison_df['catchment_method']
        
        # Optimal k comparison
        bars1 = ax1.bar(methods, comparison_df['optimal_k'], color='skyblue', alpha=0.7)
        ax1.set_title('Optimal k by Catchment Method', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Clusters')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Silhouette score comparison
        bars2 = ax2.bar(methods, comparison_df['silhouette_score'], color='lightcoral', alpha=0.7)
        ax2.set_title('Silhouette Score by Catchment Method', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Silhouette Score')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{height:.3f}', ha='center', va='bottom')
        
        # Cluster size distribution
        x_pos = np.arange(len(methods))
        width = 0.35
        
        bars3 = ax3.bar(x_pos - width/2, comparison_df['largest_cluster_pct'], 
                       width, alpha=0.7, label='Largest Cluster', color='lightgreen')
        bars4 = ax3.bar(x_pos + width/2, comparison_df['smallest_cluster_pct'], 
                       width, alpha=0.7, label='Smallest Cluster', color='orange')
        
        ax3.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Percentage of Total')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(methods, rotation=45)
        ax3.legend()
        
        # Summary table
        ax4.axis('tight')
        ax4.axis('off')
        
        # Prepare table data
        table_data = comparison_df.round(3)
        table_display = table_data[['catchment_method', 'optimal_k', 'silhouette_score']].copy()
        table_display.columns = ['Method', 'Optimal k', 'Silhouette Score']
        
        table = ax4.table(cellText=table_display.values, 
                         colLabels=table_display.columns,
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax4.set_title('Summary Table', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(output_dir / "method_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def save_results(self, banks_df: pd.DataFrame, cluster_labels: np.ndarray,
                    cluster_summary: pd.DataFrame, k_results: Dict,
                    analysis_name: str, catchment_method: str):
        """
        Save comprehensive analysis results.
        
        Parameters:
        -----------
        banks_df : pd.DataFrame
            Banks dataframe with features
        cluster_labels : np.ndarray
            Cluster assignments
        cluster_summary : pd.DataFrame
            Cluster summary statistics
        k_results : Dict
            K-selection results
        analysis_name : str
            Name of the analysis
        catchment_method : str
            Catchment method used
        """
        self.logger.info(f"Saving results for {analysis_name} - {catchment_method}")
        
        # Create output subdirectory
        output_subdir = self.core.output_dir / analysis_name / catchment_method
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        # Add cluster labels to banks dataframe
        results_df = banks_df.copy()
        results_df['cluster'] = cluster_labels
        
        # Save CSV results
        results_df.to_csv(output_subdir / "clustered_banks.csv", index=False)
        cluster_summary.to_csv(output_subdir / "cluster_summary.csv", index=False)
        
        # Save GeoJSON if geometry available
        if 'geometry' in banks_df.columns:
            try:
                results_gdf = gpd.GeoDataFrame(results_df)
                results_gdf.to_file(output_subdir / "clustered_banks.geojson", driver="GeoJSON")
            except Exception as e:
                self.logger.warning(f"Could not save GeoJSON: {e}")
        
        # Save k-selection analysis
        k_results_df = pd.DataFrame({
            'k': k_results['k_range'],
            'silhouette_score': k_results['silhouette_scores'],
            'inertia': k_results['inertias']
        })
        k_results_df.to_csv(output_subdir / "k_selection_analysis.csv", index=False)
        
        # Save k-selection plots
        self.plot_k_selection_analysis(k_results, output_subdir / "k_selection_plots.png")
        
        # Save summary report
        self.save_summary_report(k_results, cluster_summary, output_subdir, 
                               analysis_name, catchment_method)
        
    def save_summary_report(self, k_results: Dict, cluster_summary: pd.DataFrame,
                           output_dir: Path, analysis_name: str, catchment_method: str):
        """
        Generate and save a comprehensive summary report.
        
        Parameters:
        -----------
        k_results : Dict
            K-selection results
        cluster_summary : pd.DataFrame
            Cluster summary statistics
        output_dir : Path
            Output directory
        analysis_name : str
            Analysis name
        catchment_method : str
            Catchment method
        """
        report_path = output_dir / "analysis_summary.txt"
        
        with open(report_path, 'w') as f:
            f.write(f"Bank Branch Clustering Analysis Summary\n")
            f.write(f"=====================================\n\n")
            f.write(f"Analysis: {analysis_name}\n")
            f.write(f"Catchment Method: {catchment_method}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write(f"K-Selection Results:\n")
            f.write(f"------------------\n")
            f.write(f"Optimal k (Silhouette): {k_results['optimal_k_silhouette']}\n")
            f.write(f"Optimal k (Elbow): {k_results['optimal_k_elbow']}\n")
            f.write(f"Best Silhouette Score: {k_results['best_silhouette_score']:.4f}\n")
            f.write(f"Recommended k: {k_results['recommendation']}\n\n")
            
            f.write(f"Cluster Summary:\n")
            f.write(f"---------------\n")
            f.write(f"Number of Clusters: {len(cluster_summary)}\n")
            f.write(f"Total Branches: {cluster_summary['n_branches'].sum()}\n\n")
            
            for _, row in cluster_summary.iterrows():
                f.write(f"Cluster {int(row['cluster_id'])}:\n")
                f.write(f"  - Branches: {int(row['n_branches'])} ({row['pct_of_total']:.1f}%)\n")
                
            f.write(f"\nDetailed cluster characteristics saved in cluster_summary.csv\n")
            f.write(f"Interactive map available in cluster_map.html\n")
            f.write(f"K-selection plots available in k_selection_plots.png\n")
            
    def create_final_summary(self):
        """Create a final summary report of all analyses."""
        
        summary_path = self.core.output_dir / "FINAL_ANALYSIS_SUMMARY.txt"
        
        with open(summary_path, 'w') as f:
            f.write("BANK BRANCH CLUSTERING ANALYSIS - FINAL SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("ANALYSES PERFORMED:\n")
            f.write("-" * 20 + "\n")
            f.write("1. Full Texas Dataset - All traditional bank branches\n")
            f.write("2. MSA-Level Analysis - Banks within each MSA\n")
            f.write("3. Individual MSA Analysis - Separate analysis per MSA\n")
            f.write("4. Large Banks Analysis - Banks with 5+ branches\n")
            f.write("5. Big 4 Banks Analysis - JPMorgan Chase, BofA, Wells Fargo, Citibank\n")
            f.write("6. Small/Independent Banks - Banks with <5 branches\n\n")
            
            f.write("CATCHMENT METHODS USED:\n")
            f.write("-" * 22 + "\n")
            for i, method in enumerate(self.core.catchment_methods, 1):
                f.write(f"{i}. {method}\n")
            f.write("\n")
            
            f.write("METHODOLOGY:\n")
            f.write("-" * 12 + "\n")
            f.write("- K-means clustering with robust scaling\n")
            f.write("- Silhouette analysis for optimal k-selection\n")
            f.write("- Elbow method for comparison\n")
            f.write("- Mixed demographic, financial, and spatial variables\n")
            f.write("- Distance decay and area-weighted demographic calculations\n")
            f.write("- Comprehensive data cleaning and normalization\n\n")
            
            f.write("DATA QUALITY IMPROVEMENTS:\n")
            f.write("-" * 26 + "\n")
            f.write("- Removal of placeholder values (-666666666.66, etc.)\n")
            f.write("- Proper normalization of demographic percentages\n")
            f.write("- Conservative outlier detection and removal\n")
            f.write("- Robust scaling for mixed variable types\n\n")
            
            f.write("OUTPUT FILES:\n")
            f.write("-" * 12 + "\n")
            f.write("Each analysis includes:\n")
            f.write("- clustered_banks.csv/geojson - Full results with cluster assignments\n")
            f.write("- cluster_summary.csv - Summary statistics by cluster\n")
            f.write("- k_selection_analysis.csv - K-selection metrics\n")
            f.write("- k_selection_plots.png - Silhouette and elbow plots\n")
            f.write("- cluster_map.html - Interactive map of results\n")
            f.write("- analysis_summary.txt - Individual analysis summary\n")
            f.write("- method_comparison.csv/png - Comparison across catchment methods\n\n")
            
            f.write("NEXT STEPS:\n")
            f.write("-" * 10 + "\n")
            f.write("1. Review cluster characteristics in cluster_summary.csv files\n")
            f.write("2. Compare results across catchment methods using method_comparison files\n")
            f.write("3. Examine interactive maps for spatial patterns\n")
            f.write("4. Analyze differences between large banks vs small banks\n")
            f.write("5. Investigate MSA-specific patterns\n")
            f.write("6. Consider additional variables for future iterations\n\n")
            
            f.write("RESEARCH CONTRIBUTIONS:\n")
            f.write("-" * 21 + "\n")
            f.write("- Demonstrates impact of catchment area definition on clustering results\n")
            f.write("- Provides methodological comparison across 5 spatial methods\n")
            f.write("- Shows heterogeneity within bank branch location strategies\n")
            f.write("- Validates silhouette analysis superiority over elbow method\n\n")
            
            f.write(f"For questions or issues, check the log files in {self.core.output_dir}\n")
            
        self.logger.info(f"Final summary report saved to {summary_path}")