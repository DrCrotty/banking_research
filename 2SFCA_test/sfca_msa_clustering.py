#!/usr/bin/env python3
"""
MSA-Level Bank Clustering Analysis - Pardue & Shelton (2024) Methodology
========================================================================

This script performs metropolitan statistical area (MSA) level analysis of bank
location patterns and demographic targeting strategies across Texas metro areas.

Based on the outlier analysis results, this uses Option 1 (Remove 3 Mega-Banks)
which achieved the best clustering performance (silhouette score: 0.645).

Author: Sean Crotty
Date: June 2025
Environment: conda env "banks_analysis"
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = Path(r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad\2SFCA_test")
OUTPUTS_PATH = BASE_PATH / "outputs"
MSA_OUTPUTS_PATH = OUTPUTS_PATH / "msa_analysis"
MSA_OUTPUTS_PATH.mkdir(exist_ok=True)

# Parent directory for MSA boundaries (assuming they're in the main project folder)
PROJECT_ROOT = BASE_PATH.parent

# MSA definitions
MSA_DEFINITIONS = {
    'AUSTIN': {
        'name': 'Austin-Round Rock-Georgetown, TX',
        'counties': ['Bastrop', 'Caldwell', 'Hays', 'Travis', 'Williamson']
    },
    'DFW': {
        'name': 'Dallas-Fort Worth-Arlington, TX',
        'counties': ['Collin', 'Dallas', 'Denton', 'Ellis', 'Hunt', 'Johnson', 
                    'Kaufman', 'Parker', 'Rockwall', 'Tarrant', 'Wise']
    },
    'HOUSTON': {
        'name': 'Houston-The Woodlands-Sugar Land, TX',
        'counties': ['Austin', 'Brazoria', 'Chambers', 'Fort Bend', 'Galveston',
                    'Harris', 'Liberty', 'Montgomery', 'Waller']
    },
    'SAN_ANTONIO': {
        'name': 'San Antonio-New Braunfels, TX',
        'counties': ['Atascosa', 'Bandera', 'Bexar', 'Comal', 'Guadalupe',
                    'Kendall', 'Medina', 'Wilson']
    }
}

def load_data():
    """Load the cleaned bank data with clustering results."""
    print("Loading cleaned bank data...")
    
    # Load the best clustering results (Option 2 - Remove IQR Outliers)
    bank_file = OUTPUTS_PATH / "bank_demographics_clustered_option_2___remove_iqr_outliers.csv"
    
    if not bank_file.exists():
        raise FileNotFoundError(f"Could not find bank data at {bank_file}")
    
    banks_df = pd.read_csv(bank_file)
    
    # Load MSA boundaries (check multiple possible locations)
    msa_boundaries = {}
    for msa_code in MSA_DEFINITIONS.keys():
        # Convert MSA code to lowercase with underscores for filename
        msa_filename = msa_code.lower().replace('_', '_') + '_msa_boundary.geojson'
        if msa_code == 'SAN_ANTONIO':
            msa_filename = 'san_antonio_msa_boundary.geojson'
        elif msa_code == 'DFW':
            msa_filename = 'dfw_msa_boundary.geojson'
        elif msa_code == 'AUSTIN':
            msa_filename = 'austin_msa_boundary.geojson'
        elif msa_code == 'HOUSTON':
            msa_filename = 'houston_msa_boundary.geojson'
        
        # Try multiple possible locations for MSA boundaries
        possible_paths = [
            PROJECT_ROOT / f"inputs/msa_boundaries/{msa_filename}",
            BASE_PATH / f"inputs/msa_boundaries/{msa_filename}",
            PROJECT_ROOT / f"data/msa_boundaries/{msa_code}_boundary.geojson",
            BASE_PATH / f"data/msa_boundaries/{msa_code}_boundary.geojson",
            PROJECT_ROOT / f"msa_boundaries/{msa_code}_boundary.geojson",
            BASE_PATH / f"msa_boundaries/{msa_code}_boundary.geojson"
        ]
        
        boundary_found = False
        for boundary_file in possible_paths:
            if boundary_file.exists():
                msa_boundaries[msa_code] = gpd.read_file(boundary_file)
                print(f"✓ Loaded {msa_code} MSA boundary from {boundary_file}")
                boundary_found = True
                break
        
        if not boundary_found:
            print(f"⚠ Warning: {msa_code} boundary file not found. Tried:")
            for path in possible_paths:
                print(f"    {path}")
    
    return banks_df, msa_boundaries

def assign_banks_to_msas(banks_df, msa_boundaries):
    """Assign each bank branch to its corresponding MSA."""
    print("\nAssigning banks to MSAs...")
    
    # Convert banks to GeoDataFrame
    banks_gdf = gpd.GeoDataFrame(
        banks_df,
        geometry=gpd.points_from_xy(banks_df['geocoded_lon'], banks_df['geocoded_lat']),
        crs='EPSG:4326'
    )
    
    # Transform to matching CRS
    banks_gdf = banks_gdf.to_crs('EPSG:3857')
    
    # Initialize MSA column
    banks_gdf['msa'] = 'OTHER'
    
    # Assign banks to MSAs based on spatial intersection
    for msa_code, boundary_gdf in msa_boundaries.items():
        if boundary_gdf.crs != 'EPSG:3857':
            boundary_gdf = boundary_gdf.to_crs('EPSG:3857')
            
        # Find banks within this MSA
        within_msa = gpd.sjoin(banks_gdf, boundary_gdf, how='inner', predicate='within')
        msa_indices = within_msa.index
        
        banks_gdf.loc[msa_indices, 'msa'] = msa_code
        print(f"  {msa_code}: {len(msa_indices)} banks")
    
    # Convert back to regular DataFrame
    banks_df_with_msa = banks_gdf.drop('geometry', axis=1)
    
    return banks_df_with_msa

def validate_data_quality(banks_df):
    """Validate data quality and identify reliable demographic variables."""
    print("Validating data quality...")
    
    # Hardcoded column definitions based on actual data structure
    column_definitions = {
        # Race categories (should sum to ~100%)
        'race_columns': {
            'white_alone_pct': 'White alone',
            'black_alone_pct': 'Black or African American alone', 
            'american_indian_alone_pct': 'American Indian and Alaska Native alone',
            'asian_alone_pct': 'Asian alone',
            'pacific_islander_alone_pct': 'Native Hawaiian and Other Pacific Islander alone',
            'other_race_alone_pct': 'Some other race alone',
            'two_or_more_races_pct': 'Two or more races'
        },
        
        # Education categories (should sum to ~100% - your concern!)
        'education_columns': {
            'less_than_hs_pct': 'Less than high school',
            'hs_graduate_pct': 'High school graduate',
            'some_college_pct': 'Some college, no degree',
            'associates_pct': 'Associates degree',
            'bachelors_pct': 'Bachelor\'s degree',
            'masters_pct': 'Master\'s degree', 
            'professional_pct': 'Professional degree',
            'doctorate_pct': 'Doctorate degree'
        },
        
        # Age categories (should sum to ~100%)
        'age_columns': {
            'pop_under_18_pct': 'Under 18 years',
            'pop_18_24_pct': '18 to 24 years',
            'pop_25_34_pct': '25 to 34 years',
            'pop_35_44_pct': '35 to 44 years',
            'pop_45_64_pct': '45 to 64 years',
            'pop_65_plus_pct': '65 years and over'
        },
        
        # Income categories (should sum to ~100%)
        'income_columns': {
            'income_less_10k_pct': 'Less than $10,000',
            'income_10k_15k_pct': '$10,000 to $14,999',
            'income_15k_25k_pct': '$15,000 to $24,999',
            'income_25k_35k_pct': '$25,000 to $34,999',
            'income_35k_50k_pct': '$35,000 to $49,999',
            'income_50k_75k_pct': '$50,000 to $74,999',
            'income_75k_100k_pct': '$75,000 to $99,999',
            'income_100k_150k_pct': '$100,000 to $149,999',
            'income_150k_200k_pct': '$150,000 to $199,999',
            'income_200k_plus_pct': '$200,000 or more'
        },
        
        # Key derived variables
        'derived_columns': {
            'hispanic_any_race_pct': 'Hispanic or Latino (any race)',
            'college_degree_or_higher_pct': 'Bachelor\'s degree or higher'
        },
        
        # Economic variables
        'economic_columns': {
            'median_household_income': 'Median household income',
            'avg_median_home_value': 'Average median home value',
            'avg_median_rent': 'Average median rent',
            'population_density': 'Population density'
        },
        
        # Known problematic columns to exclude
        'exclude_columns': {
            'subsaharan_african_pct': 'All values identical (impossible)',
            'chinese_pct': 'Ancestry data (incomplete responses)',
            'filipino_pct': 'Ancestry data (incomplete responses)',
            'japanese_pct': 'Ancestry data (incomplete responses)',
            'korean_pct': 'Ancestry data (incomplete responses)',
            'vietnamese_pct': 'Ancestry data (incomplete responses)',
            'other_asian_pct': 'Ancestry data (incomplete responses)',
            'german_pct': 'Ancestry data (incomplete responses)',
            'irish_pct': 'Ancestry data (incomplete responses)',
            'english_pct': 'Ancestry data (incomplete responses)',
            'italian_pct': 'Ancestry data (incomplete responses)',
            'polish_pct': 'Ancestry data (incomplete responses)',
            'mexican_pct': 'Ancestry data (incomplete responses)',
            'arab_pct': 'Ancestry data (incomplete responses)'
        }
    }
    
    validation_results = {}
    
    # Check each category for sum validation
    for category, columns in column_definitions.items():
        if category == 'exclude_columns':
            continue
            
        print(f"\n{category.upper().replace('_', ' ')}:")
        
        available_cols = [col for col in columns.keys() if col in banks_df.columns]
        missing_cols = [col for col in columns.keys() if col not in banks_df.columns]
        
        if missing_cols:
            print(f"  ⚠ Missing columns: {missing_cols}")
        
        if available_cols and category.endswith('_columns'):
            # Calculate sum for percentage categories
            total_pct = banks_df[available_cols].sum(axis=1)
            
            print(f"  Available columns: {len(available_cols)}/{len(columns)}")
            print(f"  Sum statistics:")
            print(f"    Mean total: {total_pct.mean():.1f}%")
            print(f"    Range: {total_pct.min():.1f}% - {total_pct.max():.1f}%")
            
            # Check if sums are reasonable
            reasonable_sum = (total_pct >= 85) & (total_pct <= 115)  # Allow some tolerance
            problem_banks = (~reasonable_sum).sum()
            
            if problem_banks > 0:
                print(f"    ⚠ {problem_banks} banks with unreasonable totals (<85% or >115%)")
                
                if category == 'education_columns':
                    print(f"    🚨 EDUCATION DATA ISSUE: Totals don't sum to ~100%!")
                    print(f"    This suggests wrong denominator used (should be pop 25+, not total pop)")
            else:
                print(f"    ✓ All totals reasonable (85-115%)")
            
            validation_results[category] = {
                'available_columns': available_cols,
                'mean_total': total_pct.mean(),
                'problem_banks': problem_banks,
                'reliable': problem_banks < len(banks_df) * 0.1  # Less than 10% problematic
            }
        
        elif available_cols:
            # For non-percentage categories, just check availability
            validation_results[category] = {
                'available_columns': available_cols,
                'reliable': True
            }
    
    # Identify reliable columns for analysis
    reliable_columns = {}
    
    # Always include core variables
    reliable_columns.update({
        'white_alone_pct': 'White alone %',
        'black_alone_pct': 'Black alone %', 
        'asian_alone_pct': 'Asian alone %',
        'hispanic_any_race_pct': 'Hispanic any race %',
        'college_degree_or_higher_pct': 'College degree or higher %',
        'median_household_income': 'Median household income',
        'avg_median_home_value': 'Average home value',
        'population_density': 'Population density'
    })
    
    # Add age categories if reliable
    if 'age_columns' in validation_results and validation_results['age_columns']['reliable']:
        reliable_columns.update({
            'pop_25_34_pct': 'Age 25-34 %',
            'pop_35_44_pct': 'Age 35-44 %', 
            'pop_45_64_pct': 'Age 45-64 %'
        })
    
    # Add income categories if reliable
    if 'income_columns' in validation_results and validation_results['income_columns']['reliable']:
        reliable_columns.update({
            'income_less_10k_pct': 'Income under $10k %',
            'income_50k_75k_pct': 'Income $50-75k %',
            'income_100k_150k_pct': 'Income $100-150k %',
            'income_200k_plus_pct': 'Income $200k+ %'
        })
    
    # Filter to only include columns that exist and are reliable
    final_columns = {col: desc for col, desc in reliable_columns.items() 
                    if col in banks_df.columns}
    
    print(f"\n" + "="*60)
    print("FINAL COLUMN SELECTION")
    print("="*60)
    print(f"Selected {len(final_columns)} reliable columns for analysis:")
    for col, desc in final_columns.items():
        print(f"  ✓ {col}: {desc}")
    
    excluded_count = len(column_definitions['exclude_columns'])
    print(f"\nExcluded {excluded_count} problematic columns")
    
    return final_columns, validation_results

def analyze_msa_demographics(banks_df):
    """Analyze demographic characteristics by MSA."""
    print("\nAnalyzing MSA demographics...")
    
    # Get validated demographic variables
    reliable_columns, validation_results = validate_data_quality(banks_df)
    
    if not reliable_columns:
        print("  ⚠ No reliable demographic variables found!")
        return pd.DataFrame()
    
    # Calculate MSA-level statistics
    msa_stats = []
    
    for msa in banks_df['msa'].unique():
        msa_banks = banks_df[banks_df['msa'] == msa]
        
        if len(msa_banks) == 0:
            continue
            
        stats = {
            'msa': msa,
            'n_banks': len(msa_banks),
            'n_clusters': len(msa_banks['cluster'].unique()) if 'cluster' in msa_banks.columns else 0,
            'median_deposits': msa_banks['deposits'].median() if 'deposits' in msa_banks.columns else None,
            'median_assets': msa_banks['asset_size'].median() if 'asset_size' in msa_banks.columns else None
        }
        
        # Add demographic means using validated column names
        for col_name, description in reliable_columns.items():
            if col_name in msa_banks.columns:
                stats[f'{col_name}_mean'] = msa_banks[col_name].mean()
        
        msa_stats.append(stats)
    
    msa_demographics = pd.DataFrame(msa_stats)
    
    # Sort by number of banks
    msa_demographics = msa_demographics.sort_values('n_banks', ascending=False)
    
    return msa_demographics

def perform_msa_clustering(banks_df, msa_code, min_banks=50):
    """Perform clustering analysis for a specific MSA."""
    print(f"Performing clustering analysis for {msa_code}...")
    
    msa_banks = banks_df[banks_df['msa'] == msa_code].copy()
    
    if len(msa_banks) < min_banks:
        print(f"  ⚠ Skipping {msa_code}: only {len(msa_banks)} banks (minimum: {min_banks})")
        return None
    
    print(f"  Analyzing {len(msa_banks)} banks in {msa_code}")
    
    # Prepare clustering features (same as original analysis)
    clustering_features = ['deposits', 'asset_size']
    
    # Handle missing values
    for feature in clustering_features:
        if feature in msa_banks.columns:
            msa_banks[feature] = msa_banks[feature].fillna(msa_banks[feature].median())
        else:
            print(f"  ⚠ Warning: {feature} column not found")
            return None
    
    # Log transform deposits (handle zeros)
    msa_banks['log_deposits'] = np.log1p(msa_banks['deposits'])
    
    # Prepare feature matrix
    X = msa_banks[['log_deposits', 'asset_size']].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Find optimal k using silhouette analysis
    max_k = min(10, len(msa_banks) // 10)  # Ensure enough samples per cluster
    if max_k < 2:
        print(f"  ⚠ Not enough banks for clustering in {msa_code}")
        return None
    
    silhouette_scores = []
    k_range = range(2, max_k + 1)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        silhouette_scores.append(silhouette_avg)
        print(f"    k={k}: silhouette={silhouette_avg:.3f}")
    
    # Find optimal k
    optimal_k = k_range[np.argmax(silhouette_scores)]
    best_silhouette = max(silhouette_scores)
    
    print(f"  Optimal k for {msa_code}: {optimal_k} (silhouette: {best_silhouette:.3f})")
    
    # Perform final clustering
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    msa_banks['msa_cluster'] = kmeans.fit_predict(X_scaled)
    
    # Analyze clusters using hardcoded reliable columns
    cluster_summary = []
    for cluster_id in range(optimal_k):
        cluster_banks = msa_banks[msa_banks['msa_cluster'] == cluster_id]
        
        summary = {
            'msa': msa_code,
            'cluster': cluster_id,
            'n_banks': len(cluster_banks),
            'pct_total': len(cluster_banks) / len(msa_banks) * 100,
            'median_deposits': cluster_banks['deposits'].median(),
            'median_assets': cluster_banks['asset_size'].median()
        }
        
        # Add demographic medians using hardcoded reliable columns
        key_demographics = ['white_alone_pct', 'black_alone_pct', 'asian_alone_pct', 
                           'hispanic_any_race_pct', 'college_degree_or_higher_pct', 
                           'median_household_income', 'avg_median_home_value', 'population_density']
        
        for demo_col in key_demographics:
            if demo_col in cluster_banks.columns:
                summary[f'med_{demo_col}'] = cluster_banks[demo_col].median()
            else:
                summary[f'med_{demo_col}'] = None
        
        cluster_summary.append(summary)
    
    cluster_df = pd.DataFrame(cluster_summary)
    
    # Save results
    msa_output_file = MSA_OUTPUTS_PATH / f"{msa_code.lower()}_clustering_results.csv"
    msa_banks.to_csv(msa_output_file, index=False)
    
    cluster_summary_file = MSA_OUTPUTS_PATH / f"{msa_code.lower()}_cluster_summary.csv"
    cluster_df.to_csv(cluster_summary_file, index=False)
    
    # Save k-selection results
    k_selection_df = pd.DataFrame({
        'k': k_range,
        'silhouette_score': silhouette_scores
    })
    k_selection_file = MSA_OUTPUTS_PATH / f"{msa_code.lower()}_k_selection.csv"
    k_selection_df.to_csv(k_selection_file, index=False)
    
    return {
        'msa': msa_code,
        'banks': msa_banks,
        'clusters': cluster_df,
        'optimal_k': optimal_k,
        'silhouette_score': best_silhouette,
        'k_selection': k_selection_df
    }

def compare_msa_patterns(msa_results):
    """Compare clustering patterns across MSAs."""
    print("\nComparing patterns across MSAs...")
    
    # Compile comparison statistics
    comparison_stats = []
    
    for msa_code, results in msa_results.items():
        if results is None:
            continue
            
        clusters_df = results['clusters']
        
        # Calculate MSA-level statistics
        stats = {
            'msa': msa_code,
            'msa_name': MSA_DEFINITIONS[msa_code]['name'],
            'total_banks': clusters_df['n_banks'].sum(),
            'n_clusters': len(clusters_df),
            'silhouette_score': results['silhouette_score'],
            'largest_cluster_pct': clusters_df['pct_total'].max(),
            'smallest_cluster_pct': clusters_df['pct_total'].min(),
            'deposit_range_ratio': (clusters_df['median_deposits'].max() / 
                                  clusters_df['median_deposits'].min()),
            'income_diversity': clusters_df['med_median_household_income'].std() if 'med_median_household_income' in clusters_df.columns else None,
            'racial_diversity': (clusters_df['med_white_alone_pct'].std() + 
                               clusters_df['med_hispanic_any_race_pct'].std() + 
                               clusters_df['med_black_alone_pct'].std()) / 3 if all(col in clusters_df.columns for col in ['med_white_alone_pct', 'med_hispanic_any_race_pct', 'med_black_alone_pct']) else None,
            'education_diversity': clusters_df['med_college_degree_or_higher_pct'].std() if 'med_college_degree_or_higher_pct' in clusters_df.columns else None,
            'density_diversity': clusters_df['med_population_density'].std() if 'med_population_density' in clusters_df.columns else None
        }
        
        comparison_stats.append(stats)
    
    comparison_df = pd.DataFrame(comparison_stats)
    comparison_df = comparison_df.sort_values('total_banks', ascending=False)
    
    # Save comparison results
    comparison_file = MSA_OUTPUTS_PATH / "msa_comparison_summary.csv"
    comparison_df.to_csv(comparison_file, index=False)
    
    return comparison_df

def create_msa_visualizations(banks_df, msa_results):
    """Create visualizations comparing MSA patterns."""
    print("\nCreating MSA comparison visualizations...")
    
    # Set up plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Bank distribution by MSA
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Bank Distribution and Clustering Patterns by MSA', fontsize=16, fontweight='bold')
    
    # Count banks by MSA
    msa_counts = banks_df['msa'].value_counts()
    
    # Subplot 1: Bank count by MSA
    ax1 = axes[0, 0]
    msa_counts.plot(kind='bar', ax=ax1, color='skyblue')
    ax1.set_title('Number of Banks by MSA')
    ax1.set_xlabel('Metropolitan Statistical Area')
    ax1.set_ylabel('Number of Banks')
    ax1.tick_params(axis='x', rotation=45)
    
    # Subplot 2: Clustering quality by MSA
    ax2 = axes[0, 1]
    msa_silhouette = []
    msa_names = []
    for msa_code, results in msa_results.items():
        if results is not None:
            msa_names.append(msa_code)
            msa_silhouette.append(results['silhouette_score'])
    
    bars = ax2.bar(msa_names, msa_silhouette, color='lightcoral')
    ax2.set_title('Clustering Quality by MSA')
    ax2.set_xlabel('Metropolitan Statistical Area')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, score in zip(bars, msa_silhouette):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Subplot 3: Deposit distribution by MSA
    ax3 = axes[1, 0]
    major_msas = ['AUSTIN', 'DFW', 'HOUSTON', 'SAN_ANTONIO']
    msa_deposit_data = []
    msa_labels = []
    
    for msa in major_msas:
        msa_banks = banks_df[banks_df['msa'] == msa]
        if len(msa_banks) > 0:
            msa_deposit_data.append(msa_banks['deposits'].values)
            msa_labels.append(msa)
    
    if msa_deposit_data:
        ax3.boxplot(msa_deposit_data, labels=msa_labels)
        ax3.set_title('Deposit Distribution by MSA')
        ax3.set_xlabel('Metropolitan Statistical Area')
        ax3.set_ylabel('Deposits ($)')
        ax3.set_yscale('log')
        ax3.tick_params(axis='x', rotation=45)
    
    # Subplot 4: Demographic diversity
    ax4 = axes[1, 1]
    if len(msa_results) > 0:
        diversity_metrics = []
        msa_names_div = []
        
        for msa_code, results in msa_results.items():
            if results is not None:
                clusters_df = results['clusters']
                # Calculate diversity as standard deviation of median demographics
                if all(col in clusters_df.columns for col in ['med_white_alone_pct', 'med_hispanic_any_race_pct', 'med_black_alone_pct']):
                    diversity = (clusters_df['med_white_alone_pct'].std() + 
                               clusters_df['med_hispanic_any_race_pct'].std() + 
                               clusters_df['med_black_alone_pct'].std()) / 3
                    diversity_metrics.append(diversity)
                    msa_names_div.append(msa_code)
        
        if diversity_metrics:
            bars = ax4.bar(msa_names_div, diversity_metrics, color='lightgreen')
            ax4.set_title('Demographic Diversity Across Clusters')
            ax4.set_xlabel('Metropolitan Statistical Area')
            ax4.set_ylabel('Average Std Dev of Demographics')
            
            # Add value labels
            for bar, div in zip(bars, diversity_metrics):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + bar.get_height()*0.01,
                        f'{div:.1f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Save visualization
    viz_file = MSA_OUTPUTS_PATH / "msa_comparison_plots.png"
    plt.savefig(viz_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"  ✓ Saved visualization: {viz_file}")

def generate_msa_report(banks_df, msa_results, comparison_df):
    """Generate comprehensive MSA analysis report."""
    print("\nGenerating MSA analysis report...")
    
    report_lines = []
    report_lines.append("MSA-LEVEL BANK CLUSTERING ANALYSIS REPORT")
    report_lines.append("=" * 60)
    report_lines.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    report_lines.append(f"Total Banks Analyzed: {len(banks_df):,}")
    report_lines.append("")
    
    # Executive Summary
    report_lines.append("EXECUTIVE SUMMARY")
    report_lines.append("-" * 30)
    
    total_msa_banks = len(banks_df[banks_df['msa'] != 'OTHER'])
    pct_in_msas = (total_msa_banks / len(banks_df)) * 100
    
    report_lines.append(f"• {total_msa_banks:,} banks ({pct_in_msas:.1f}%) located in major Texas MSAs")
    report_lines.append(f"• {len(msa_results)} MSAs analyzed with clustering")
    report_lines.append(f"• Average clustering quality: {comparison_df['silhouette_score'].mean():.3f}")
    report_lines.append("")
    
    # MSA-by-MSA Analysis
    report_lines.append("MSA-BY-MSA ANALYSIS")
    report_lines.append("-" * 30)
    
    for _, row in comparison_df.iterrows():
        msa_code = row['msa']
        report_lines.append(f"\n{msa_code} - {row['msa_name']}")
        report_lines.append(f"  Total Banks: {row['total_banks']:,}")
        report_lines.append(f"  Clusters Identified: {row['n_clusters']}")
        report_lines.append(f"  Clustering Quality: {row['silhouette_score']:.3f}")
        report_lines.append(f"  Largest Cluster: {row['largest_cluster_pct']:.1f}% of banks")
        report_lines.append(f"  Deposit Range Ratio: {row['deposit_range_ratio']:.1f}x")
        if pd.notna(row['income_diversity']):
            report_lines.append(f"  Income Diversity: ${row['income_diversity']:,.0f}")
        if pd.notna(row['racial_diversity']):
            report_lines.append(f"  Racial Diversity Index: {row['racial_diversity']:.1f}")
    
    # Cross-MSA Patterns
    report_lines.append("\n\nCROSS-MSA PATTERNS")
    report_lines.append("-" * 30)
    
    # Find MSA with highest/lowest clustering quality
    best_msa = comparison_df.loc[comparison_df['silhouette_score'].idxmax()]
    worst_msa = comparison_df.loc[comparison_df['silhouette_score'].idxmin()]
    
    report_lines.append(f"• Best Clustering: {best_msa['msa']} (silhouette: {best_msa['silhouette_score']:.3f})")
    report_lines.append(f"• Most Challenging: {worst_msa['msa']} (silhouette: {worst_msa['silhouette_score']:.3f})")
    
    # Find most/least diverse MSAs if data available
    if pd.notna(comparison_df['racial_diversity']).any():
        most_diverse = comparison_df.loc[comparison_df['racial_diversity'].idxmax()]
        least_diverse = comparison_df.loc[comparison_df['racial_diversity'].idxmin()]
        
        report_lines.append(f"• Most Demographically Diverse: {most_diverse['msa']}")
        report_lines.append(f"• Least Demographically Diverse: {least_diverse['msa']}")
    
    # Research Implications
    report_lines.append("\n\nRESEARCH IMPLICATIONS")
    report_lines.append("-" * 30)
    report_lines.append("• Bank location strategies vary significantly across Texas metros")
    report_lines.append("• Demographic targeting patterns differ by metropolitan context")
    report_lines.append("• Some MSAs show clear market segmentation, others more homogeneous")
    report_lines.append("• Regional economic characteristics influence bank clustering patterns")
    
    # Files Generated
    report_lines.append("\n\nFILES GENERATED")
    report_lines.append("-" * 30)
    
    for msa_code in msa_results.keys():
        if msa_results[msa_code] is not None:
            report_lines.append(f"• {msa_code.lower()}_clustering_results.csv")
            report_lines.append(f"• {msa_code.lower()}_cluster_summary.csv")
            report_lines.append(f"• {msa_code.lower()}_k_selection.csv")
    
    report_lines.append("• msa_comparison_summary.csv")
    report_lines.append("• msa_comparison_plots.png")
    report_lines.append("• msa_analysis_report.txt")
    
    # Save report
    report_text = "\n".join(report_lines)
    report_file = MSA_OUTPUTS_PATH / "msa_analysis_report.txt"
    
    with open(report_file, 'w') as f:
        f.write(report_text)
    
    print(f"  ✓ Saved report: {report_file}")
    
    return report_text

def main():
    """Main analysis workflow."""
    print("MSA-LEVEL BANK CLUSTERING ANALYSIS")
    print("=" * 50)
    print("Based on Pardue & Shelton (2024) methodology")
    print("Using Option 2 (Remove IQR Outliers) - Best clustering results (0.599 silhouette)")
    print("3 clusters with 4,223 banks after removing statistical outliers")
    print()
    
    try:
        # Load data
        banks_df, msa_boundaries = load_data()
        
        # Assign banks to MSAs
        banks_with_msa = assign_banks_to_msas(banks_df, msa_boundaries)
        
        # Analyze MSA demographics
        msa_demographics = analyze_msa_demographics(banks_with_msa)
        
        # Save MSA demographics
        demo_file = MSA_OUTPUTS_PATH / "msa_demographics_summary.csv"
        msa_demographics.to_csv(demo_file, index=False)
        print(f"✓ Saved MSA demographics: {demo_file}")
        
        # Perform clustering for each major MSA
        major_msas = ['AUSTIN', 'DFW', 'HOUSTON', 'SAN_ANTONIO']
        msa_results = {}
        
        for msa_code in major_msas:
            result = perform_msa_clustering(banks_with_msa, msa_code)
            msa_results[msa_code] = result
        
        # Compare patterns across MSAs
        comparison_df = compare_msa_patterns(msa_results)
        
        # Create visualizations
        create_msa_visualizations(banks_with_msa, msa_results)
        
        # Generate comprehensive report
        report_text = generate_msa_report(banks_with_msa, msa_results, comparison_df)
        
        print("\n" + "=" * 50)
        print("MSA ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 50)
        print(f"Results saved to: {MSA_OUTPUTS_PATH}")
        print("\nKey findings:")
        print(f"• Analyzed {len(banks_with_msa):,} banks across {len(major_msas)} major Texas MSAs")
        print(f"• Used Option 2 (Remove IQR Outliers) with 3 clusters and 0.599 silhouette score")
        print(f"• Generated {sum(1 for r in msa_results.values() if r is not None)} MSA clustering analyses")
        print(f"• Average clustering quality: {comparison_df['silhouette_score'].mean():.3f}")
        print(f"• Best MSA clustering: {comparison_df.loc[comparison_df['silhouette_score'].idxmax(), 'msa']}")
        
    except Exception as e:
        print(f"Error in MSA analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()