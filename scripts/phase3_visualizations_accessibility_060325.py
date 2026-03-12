"""
Phase 3: Visualizations Replicating Pardue-Shelton (2024) Methodology
Creating the exact same four visualization types for Texas MSAs

This script creates:
1. Individual choropleth maps for banks (Figure 3 style)
2. Individual choropleth maps for AFS (Figure 4 style)  
3. Bivariate choropleths showing banks vs AFS (Figure 5 style)
4. Odds ratio maps comparing relative concentrations (Figure 6 style)
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
import seaborn as sns
from pathlib import Path
import argparse
import warnings
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class TexasFinancialVisualizer:
    """
    Class to create Pardue-Shelton style visualizations for Texas MSAs
    """
    
    def __init__(self, base_path: str):
        """
        Initialize visualizer
        
        Parameters:
        -----------
        base_path : str
            Base path to project directory
        """
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "phase2_outputs"
        self.viz_path = self.base_path / "phase3_visualizations"
        self.viz_path.mkdir(exist_ok=True)
        
        # MSA names and display names
        self.msa_info = {
            'austin_msa': 'Austin',
            'dfw_msa': 'Dallas-Fort Worth', 
            'houston_msa': 'Houston',
            'san_antonio_msa': 'San Antonio'
        }
        
        # Method information for labeling
        self.method_info = {
            'method1': 'Method 1: Points in Polygons',
            'method2': 'Method 2: Polygon Buffers (0.25 mi)',
            'method3': 'Method 3: Centroid Buffers (5 mi)', 
            'method4': 'Method 4: Travel Time Buffers (30 min)',
            'method5': 'Method 5: 2SFCA'
        }
        
        # Colors for consistent styling
        self.colors = {
            'banks': '#2E8B57',  # Sea green
            'afs': '#DC143C',    # Crimson
            'both_high': '#4B0082',  # Indigo
            'neutral': '#F5F5F5',    # White smoke
            'background': '#E6E6FA'   # Lavender
        }
        
        # Load all MSA data
        self.data = {}
        self.load_all_msa_data()
    
    def load_all_msa_data(self) -> None:
        """
        Load accessibility results for all MSAs
        """
        logger.info("Loading Phase 2 results for all MSAs...")
        
        for msa_name in self.msa_info.keys():
            msa_path = self.output_path / msa_name
            
            # Load banks and AFS data
            banks_file = msa_path / f"{msa_name}_banks_accessibility.geojson"
            afs_file = msa_path / f"{msa_name}_afs_accessibility.geojson"
            
            if banks_file.exists() and afs_file.exists():
                self.data[msa_name] = {
                    'banks': gpd.read_file(banks_file),
                    'afs': gpd.read_file(afs_file)
                }
                logger.info(f"Loaded {msa_name}: {len(self.data[msa_name]['banks'])} tracts")
            else:
                logger.warning(f"Data files not found for {msa_name}")
    
    def get_method_columns(self, service_type: str) -> List[str]:
        """
        Get accessibility method columns for a service type
        
        Parameters:
        -----------
        service_type : str
            'banks' or 'afs'
            
        Returns:
        --------
        List[str]
            List of method column names
        """
        # Get columns from first available MSA
        first_msa = list(self.data.keys())[0]
        gdf = self.data[first_msa][service_type]
        
        method_cols = []
        for col in gdf.columns:
            if service_type in col and ('method' in col or '2sfca' in col):
                method_cols.append(col)
        
        return sorted(method_cols)
    
    def create_quintile_classification(self, values: np.ndarray) -> Tuple[np.ndarray, List[float]]:
        """
        Create quintile classification for values
        
        Parameters:
        -----------
        values : np.ndarray
            Values to classify
            
        Returns:
        --------
        Tuple[np.ndarray, List[float]]
            Classified values and break points
        """
        # Remove NaN values for quantile calculation
        clean_values = values[~np.isnan(values)]
        
        if len(clean_values) == 0:
            return np.zeros_like(values), [0, 0, 0, 0, 0, 0]
        
        # Calculate quintiles (20%, 40%, 60%, 80%, 100%)
        quantiles = np.percentile(clean_values, [0, 20, 40, 60, 80, 100])
        
        # Classify values
        classified = np.digitize(values, quantiles, right=True)
        classified = np.clip(classified, 1, 5)  # Ensure values are 1-5
        
        return classified, quantiles
    
    def create_individual_choropleth(self, service_type: str, method_col: str, 
                                   save_name: str) -> plt.Figure:
        """
        Create individual choropleth map for one service type and method
        
        Parameters:
        -----------
        service_type : str
            'banks' or 'afs'
        method_col : str
            Column name for accessibility measure
        save_name : str
            Name for saving file
            
        Returns:
        --------
        plt.Figure
            Matplotlib figure
        """
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        axes = axes.flatten()
        
        # Define color scheme (grey to green for banks, grey to red for AFS)
        if service_type == 'banks':
            colors = ['#F0F0F0', '#BDBDBD', '#74A9CF', '#2B8CBE', '#045A8D']
        else:  # afs
            colors = ['#F0F0F0', '#BDBDBD', '#FC8D59', '#E31A1C', '#B10026']
        
        cmap = ListedColormap(colors)
        
        # Get method info for title
        method_num = method_col.split('_')[-1]  # Extract method number
        if 'method5' in method_col or '2sfca' in method_col:
            method_title = self.method_info['method5']
        else:
            method_title = self.method_info.get(method_num, f'Method {method_num}')
        
        # Plot each MSA
        for i, (msa_name, msa_display) in enumerate(self.msa_info.items()):
            ax = axes[i]
            
            if msa_name in self.data:
                gdf = self.data[msa_name][service_type]
                
                # Get values and classify
                values = gdf[method_col].fillna(0).values
                classified, breaks = self.create_quintile_classification(values)
                
                # Plot
                gdf['classified'] = classified
                gdf.plot(column='classified', cmap=cmap, ax=ax, 
                        edgecolor='white', linewidth=0.1, vmin=1, vmax=5)
                
                # Title and formatting
                ax.set_title(f'{msa_display}', fontsize=14, fontweight='bold')
                ax.set_axis_off()
                
                # Add statistics text
                stats_text = f'Mean: {np.mean(values):.2f}\nMax: {np.max(values):.0f}'
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                       verticalalignment='top', bbox=dict(boxstyle='round', 
                       facecolor='white', alpha=0.8), fontsize=10)
            else:
                ax.text(0.5, 0.5, f'No data\navailable', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_axis_off()
        
        # Add overall title
        service_title = 'Traditional Banks' if service_type == 'banks' else 'Alternative Financial Services'
        fig.suptitle(f'{service_title} Accessibility - {method_title}', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # Add legend
        legend_labels = ['Lowest Quintile', 'Low', 'Medium', 'High', 'Highest Quintile']
        legend_patches = [mpatches.Patch(color=colors[i], label=legend_labels[i]) 
                         for i in range(5)]
        
        fig.legend(handles=legend_patches, loc='lower center', ncol=5, 
                  bbox_to_anchor=(0.5, 0.02), fontsize=12)
        
        plt.tight_layout()
        
        # Save
        save_path = self.viz_path / f"{save_name}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved {save_name}")
        
        return fig
    
    def create_all_individual_choropleths(self) -> None:
        """
        Create all individual choropleth maps (Figures 3 & 4 style)
        """
        logger.info("Creating individual choropleth maps...")
        
        # Create maps for each service type and method
        for service_type in ['banks', 'afs']:
            method_cols = self.get_method_columns(service_type)
            
            for method_col in method_cols:
                # Extract method identifier for filename
                if 'method1' in method_col:
                    method_id = 'method1'
                elif 'method2' in method_col:
                    method_id = 'method2'
                elif 'method3' in method_col:
                    method_id = 'method3'
                elif 'method4' in method_col:
                    method_id = 'method4'
                elif 'method5' in method_col or '2sfca' in method_col:
                    method_id = 'method5'
                else:
                    method_id = 'unknown'
                
                save_name = f"figure_{service_type}_{method_id}_choropleth"
                
                fig = self.create_individual_choropleth(service_type, method_col, save_name)
                plt.close(fig)  # Close to save memory
    
    def create_bivariate_choropleth(self, banks_method_col: str, afs_method_col: str, 
                                  save_name: str) -> plt.Figure:
        """
        Create bivariate choropleth showing banks vs AFS accessibility
        
        Parameters:
        -----------
        banks_method_col : str
            Banks accessibility column
        afs_method_col : str
            AFS accessibility column
        save_name : str
            Name for saving file
            
        Returns:
        --------
        plt.Figure
            Matplotlib figure
        """
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        axes = axes.flatten()
        
        # Define bivariate color scheme (3x3 grid)
        # Rows: AFS (low to high), Columns: Banks (low to high)
        bivariate_colors = [
            ['#E8E8E8', '#ACE4E4', '#5AC8C8'],  # Low AFS
            ['#DFBDBE', '#C5A5A6', '#AC8D8E'],  # Medium AFS  
            ['#C85A5A', '#B44642', '#A0322A']   # High AFS
        ]
        
        # Get method info for title
        method_num = banks_method_col.split('_')[-1]
        if 'method5' in banks_method_col or '2sfca' in banks_method_col:
            method_title = self.method_info['method5']
        else:
            method_title = self.method_info.get(method_num, f'Method {method_num}')
        
        # Plot each MSA
        for i, (msa_name, msa_display) in enumerate(self.msa_info.items()):
            ax = axes[i]
            
            if msa_name in self.data:
                banks_gdf = self.data[msa_name]['banks']
                afs_gdf = self.data[msa_name]['afs']
                
                # Get values
                banks_values = banks_gdf[banks_method_col].fillna(0).values
                afs_values = afs_gdf[afs_method_col].fillna(0).values
                
                # Classify into tertiles (3 classes each)
                banks_classified, _ = self.create_tertile_classification(banks_values)
                afs_classified, _ = self.create_tertile_classification(afs_values)
                
                # Create bivariate classification
                bivariate_class = (afs_classified - 1) * 3 + (banks_classified - 1)
                
                # Map to colors
                colors_mapped = []
                for bv_class in bivariate_class:
                    row = min(bv_class // 3, 2)
                    col = min(bv_class % 3, 2)
                    colors_mapped.append(bivariate_colors[row][col])
                
                # Plot
                banks_gdf['colors'] = colors_mapped
                banks_gdf.plot(color=colors_mapped, ax=ax, edgecolor='white', linewidth=0.1)
                
                # Title and formatting
                ax.set_title(f'{msa_display}', fontsize=14, fontweight='bold')
                ax.set_axis_off()
            else:
                ax.text(0.5, 0.5, f'No data\navailable', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_axis_off()
        
        # Add overall title
        fig.suptitle(f'Banks vs AFS Accessibility - {method_title}', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # Add bivariate legend
        self.add_bivariate_legend(fig, bivariate_colors)
        
        plt.tight_layout()
        
        # Save
        save_path = self.viz_path / f"{save_name}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved {save_name}")
        
        return fig
    
    def create_tertile_classification(self, values: np.ndarray) -> Tuple[np.ndarray, List[float]]:
        """
        Create tertile classification for bivariate mapping
        
        Parameters:
        -----------
        values : np.ndarray
            Values to classify
            
        Returns:
        --------
        Tuple[np.ndarray, List[float]]
            Classified values and break points
        """
        # Remove NaN values for quantile calculation
        clean_values = values[~np.isnan(values)]
        
        if len(clean_values) == 0:
            return np.ones_like(values), [0, 0, 0, 0]
        
        # Calculate tertiles (33.33%, 66.67%, 100%)
        quantiles = np.percentile(clean_values, [0, 33.33, 66.67, 100])
        
        # Classify values
        classified = np.digitize(values, quantiles, right=True)
        classified = np.clip(classified, 1, 3)  # Ensure values are 1-3
        
        return classified, quantiles
    
    def add_bivariate_legend(self, fig: plt.Figure, bivariate_colors: List[List[str]]) -> None:
        """
        Add bivariate legend to figure
        
        Parameters:
        -----------
        fig : plt.Figure
            Figure to add legend to
        bivariate_colors : List[List[str]]
            3x3 color matrix
        """
        # Create legend as separate axes
        legend_ax = fig.add_axes([0.15, 0.05, 0.15, 0.15])
        
        # Create 3x3 grid of colors
        for i in range(3):
            for j in range(3):
                rect = plt.Rectangle((j, 2-i), 1, 1, 
                                   facecolor=bivariate_colors[i][j], 
                                   edgecolor='black', linewidth=0.5)
                legend_ax.add_patch(rect)
        
        # Add labels
        legend_ax.set_xlim(0, 3)
        legend_ax.set_ylim(0, 3)
        legend_ax.set_xticks([0.5, 1.5, 2.5])
        legend_ax.set_yticks([0.5, 1.5, 2.5])
        legend_ax.set_xticklabels(['Low', 'Med', 'High'], fontsize=10)
        legend_ax.set_yticklabels(['High', 'Med', 'Low'], fontsize=10)
        legend_ax.set_xlabel('Banks Accessibility →', fontsize=10, fontweight='bold')
        legend_ax.set_ylabel('← AFS Accessibility', fontsize=10, fontweight='bold')
        legend_ax.set_title('Legend', fontsize=11, fontweight='bold')
    
    def create_odds_ratio_map(self, banks_method_col: str, afs_method_col: str, 
                             save_name: str) -> plt.Figure:
        """
        Create odds ratio map comparing banks vs AFS concentrations
        
        Parameters:
        -----------
        banks_method_col : str
            Banks accessibility column
        afs_method_col : str
            AFS accessibility column
        save_name : str
            Name for saving file
            
        Returns:
        --------
        plt.Figure
            Matplotlib figure
        """
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        axes = axes.flatten()
        
        # Define diverging color scheme (pink = banks, green = AFS, white = neutral)
        colors = ['#8E0152', '#C51B7D', '#DE77AE', '#F1B6DA', '#F7F7F7', 
                 '#B8E186', '#7FBC41', '#4D9221', '#276419']
        cmap = ListedColormap(colors)
        
        # Get method info for title
        method_num = banks_method_col.split('_')[-1]
        if 'method5' in banks_method_col or '2sfca' in banks_method_col:
            method_title = self.method_info['method5']
        else:
            method_title = self.method_info.get(method_num, f'Method {method_num}')
        
        # Calculate metro-wide ratios for comparison
        all_banks = []
        all_afs = []
        
        for msa_name in self.data.keys():
            banks_gdf = self.data[msa_name]['banks']
            afs_gdf = self.data[msa_name]['afs']
            all_banks.extend(banks_gdf[banks_method_col].fillna(0).tolist())
            all_afs.extend(afs_gdf[afs_method_col].fillna(0).tolist())
        
        metro_banks_mean = np.mean(all_banks)
        metro_afs_mean = np.mean(all_afs)
        metro_ratio = metro_banks_mean / metro_afs_mean if metro_afs_mean > 0 else 1
        
        # Plot each MSA
        for i, (msa_name, msa_display) in enumerate(self.msa_info.items()):
            ax = axes[i]
            
            if msa_name in self.data:
                banks_gdf = self.data[msa_name]['banks']
                afs_gdf = self.data[msa_name]['afs']
                
                # Calculate local ratios
                banks_values = banks_gdf[banks_method_col].fillna(0).values
                afs_values = afs_gdf[afs_method_col].fillna(0).values
                
                # Calculate odds ratios (log scale)
                local_ratios = np.where(afs_values > 0, banks_values / afs_values, 
                                      np.where(banks_values > 0, banks_values * 2, 1))
                
                odds_ratios = np.log(local_ratios / metro_ratio)
                
                # Classify odds ratios
                odds_classified = np.digitize(odds_ratios, 
                                            [-2, -1, -0.5, -0.1, 0.1, 0.5, 1, 2], 
                                            right=True)
                odds_classified = np.clip(odds_classified, 0, 8)
                
                # Plot
                banks_gdf['odds_ratio'] = odds_classified
                banks_gdf.plot(column='odds_ratio', cmap=cmap, ax=ax, 
                              edgecolor='white', linewidth=0.1, vmin=0, vmax=8)
                
                # Title and formatting
                ax.set_title(f'{msa_display}', fontsize=14, fontweight='bold')
                ax.set_axis_off()
            else:
                ax.text(0.5, 0.5, f'No data\navailable', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_axis_off()
        
        # Add overall title
        fig.suptitle(f'Banks vs AFS Concentration Odds Ratios - {method_title}', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # Add legend
        legend_labels = ['Banks >>>', 'Banks >>', 'Banks >', 'Banks', 'Neutral', 
                        'AFS', 'AFS >', 'AFS >>', 'AFS >>>']
        legend_patches = [mpatches.Patch(color=colors[i], label=legend_labels[i]) 
                         for i in range(9)]
        
        fig.legend(handles=legend_patches, loc='lower center', ncol=9, 
                  bbox_to_anchor=(0.5, 0.02), fontsize=10)
        
        plt.tight_layout()
        
        # Save
        save_path = self.viz_path / f"{save_name}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved {save_name}")
        
        return fig
    
    def create_all_bivariate_and_odds_maps(self) -> None:
        """
        Create all bivariate and odds ratio maps for each method
        """
        logger.info("Creating bivariate and odds ratio maps...")
        
        # Get method columns
        banks_methods = self.get_method_columns('banks')
        afs_methods = self.get_method_columns('afs')
        
        # Match up corresponding methods
        for banks_col in banks_methods:
            # Find corresponding AFS column
            afs_col = None
            for afs_method in afs_methods:
                if ('method1' in banks_col and 'method1' in afs_method) or \
                   ('method2' in banks_col and 'method2' in afs_method) or \
                   ('method3' in banks_col and 'method3' in afs_method) or \
                   ('method4' in banks_col and 'method4' in afs_method) or \
                   (('method5' in banks_col or '2sfca' in banks_col) and 
                    ('method5' in afs_method or '2sfca' in afs_method)):
                    afs_col = afs_method
                    break
            
            if afs_col:
                # Extract method identifier
                if 'method1' in banks_col:
                    method_id = 'method1'
                elif 'method2' in banks_col:
                    method_id = 'method2'
                elif 'method3' in banks_col:
                    method_id = 'method3'
                elif 'method4' in banks_col:
                    method_id = 'method4'
                elif 'method5' in banks_col or '2sfca' in banks_col:
                    method_id = 'method5'
                else:
                    method_id = 'unknown'
                
                # Create bivariate map
                bivariate_name = f"figure_bivariate_{method_id}"
                fig1 = self.create_bivariate_choropleth(banks_col, afs_col, bivariate_name)
                plt.close(fig1)
                
                # Create odds ratio map
                odds_name = f"figure_odds_ratio_{method_id}"
                fig2 = self.create_odds_ratio_map(banks_col, afs_col, odds_name)
                plt.close(fig2)
    
    def run_all_visualizations(self) -> None:
        """
        Create all visualization types
        """
        logger.info("Starting Phase 3 visualization creation...")
        
        # Create individual choropleths (Figures 3 & 4 style)
        self.create_all_individual_choropleths()
        
        # Create bivariate and odds ratio maps (Figures 5 & 6 style)
        self.create_all_bivariate_and_odds_maps()
        
        logger.info("Phase 3 visualizations completed!")
        logger.info(f"All visualizations saved to: {self.viz_path}")


def main():
    """
    Main function to execute Phase 3 visualizations
    """
    parser = argparse.ArgumentParser(description="Run Phase 3 visualization generation.")
    parser.add_argument(
        "--base-path",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root directory containing phase2_outputs.",
    )
    args = parser.parse_args()

    base_path = args.base_path
    
    # Initialize visualizer
    visualizer = TexasFinancialVisualizer(base_path)
    
    # Create all visualizations
    visualizer.run_all_visualizations()
    
    # Print summary
    viz_files = list(visualizer.viz_path.glob("*.png"))
    logger.info(f"Created {len(viz_files)} visualization files:")
    for file in sorted(viz_files):
        logger.info(f"  {file.name}")
    
    return visualizer


if __name__ == "__main__":
    visualizer = main()
