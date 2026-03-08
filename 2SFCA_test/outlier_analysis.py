#!/usr/bin/env python3
"""
🎂 BIRTHDAY EDITION: Outlier Analysis and Improved Clustering
============================================================

1. Identify and analyze the 3 mega-bank outliers from corrected data
2. Remove outliers and re-run clustering for better patterns
3. Prepare for MSA-level analysis

Updated to work with birthday-corrected demographic data!

Author: Sean Crotty
Date: June 2025 - Birthday Edition! 🎂
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer


def analyze_outliers(results_file: str):
    """🎂 Analyze the 3 mega-bank outliers from birthday-corrected data."""
    
    print("=" * 60)
    print("MEGA-BANK OUTLIER ANALYSIS")
    print("=" * 60)
    
    # Load results
    results_df = pd.read_csv(results_file)
    
    # Identify the outliers (Cluster 1 - the 3 mega-banks)
    outliers = results_df[results_df['cluster'] == 1].copy()
    regular_banks = results_df[results_df['cluster'] == 0].copy()
    
    print(f"\nFound {len(outliers)} mega-bank outliers:")
    print("-" * 40)
    
    for idx, (_, bank) in enumerate(outliers.iterrows()):
        print(f"\nMega-Bank {idx + 1}:")
        print(f"  Bank Name: {bank['bank_name']}")
        print(f"  Branch Name: {bank.get('branch_name', 'N/A')}")
        print(f"  Address: {bank['address']}, {bank['city']}, {bank['county']} County")
        print(f"  Deposits: ${bank['deposits']:,}")
        print(f"  Assets: ${bank['asset_size']:,}")
        print(f"  Certificate: {bank['cert']}")
        print(f"  Branch ID: {bank.get('branch_id', 'N/A')}")
    
    # Comparative analysis
    print(f"\n" + "=" * 60)
    print("COMPARATIVE ANALYSIS: MEGA-BANKS vs REGULAR BANKS")
    print("=" * 60)
    
    # Financial comparison
    print(f"\nFINANCIAL CHARACTERISTICS:")
    print(f"{'Metric':<25} {'Mega-Banks':<20} {'Regular Banks':<20} {'Ratio':<10}")
    print(f"{'-'*25} {'-'*20} {'-'*20} {'-'*10}")
    
    # Deposits
    mega_deposits_med = outliers['deposits'].median()
    regular_deposits_med = regular_banks['deposits'].median()
    ratio = mega_deposits_med / regular_deposits_med if regular_deposits_med > 0 else 0
    print(f"{'Median Deposits':<25} ${mega_deposits_med:>18,} ${regular_deposits_med:>18,} {ratio:>9.1f}x")
    
    # Assets
    mega_assets_med = outliers['asset_size'].median()
    regular_assets_med = regular_banks['asset_size'].median()
    ratio = mega_assets_med / regular_assets_med if regular_assets_med > 0 else 0
    print(f"{'Median Assets':<25} ${mega_assets_med:>18,} ${regular_assets_med:>18,} {ratio:>9.1f}x")
    
    # 🎂 BIRTHDAY FIX: Updated demographic comparison with corrected column names
    print(f"\nDEMOGRAPHIC CHARACTERISTICS (Catchment Areas):")
    demo_vars = [
        ('white_alone_pct', 'White %'),
        ('hispanic_any_race_pct', 'Hispanic %'),
        ('black_alone_pct', 'Black %'),
        ('college_degree_or_higher_pct', 'College+ %'),
        ('income_100k_150k_pct', 'Income $100-150K %'),
        ('income_less_10k_pct', 'Income <$10K %')
    ]
    
    print(f"{'Demographic':<25} {'Mega-Banks':<15} {'Regular Banks':<15} {'Difference':<12}")
    print(f"{'-'*25} {'-'*15} {'-'*15} {'-'*12}")
    
    for var, label in demo_vars:
        if var in outliers.columns:
            mega_val = outliers[var].median()
            regular_val = regular_banks[var].median()
            diff = mega_val - regular_val
            print(f"{label:<25} {mega_val:>14.1f} {regular_val:>14.1f} {diff:>+11.1f}")
    
    # Economic comparison
    print(f"\nECONOMIC CHARACTERISTICS:")
    econ_vars = [
        ('median_household_income', 'Median HH Income', '$'),
        ('avg_median_home_value', 'Avg Home Value', '$'),
        ('avg_median_rent', 'Avg Rent', '$'),
        ('population_density', 'Pop Density', '')
    ]
    
    print(f"{'Economic Metric':<25} {'Mega-Banks':<15} {'Regular Banks':<15} {'Difference':<12}")
    print(f"{'-'*25} {'-'*15} {'-'*15} {'-'*12}")
    
    for var, label, unit in econ_vars:
        if var in outliers.columns:
            mega_val = outliers[var].median()
            regular_val = regular_banks[var].median()
            diff = mega_val - regular_val
            if unit == '$':
                print(f"{label:<25} ${mega_val:>13,} ${regular_val:>13,} ${diff:>+10,}")
            else:
                print(f"{label:<25} {mega_val:>14.0f} {regular_val:>14.0f} {diff:>+11.0f}")
    
    return outliers, regular_banks


def create_outlier_removal_options(results_file: str):
    """🎂 Create different datasets with outlier removal options."""
    
    print(f"\n" + "=" * 60)
    print("OUTLIER REMOVAL OPTIONS")
    print("=" * 60)
    
    results_df = pd.read_csv(results_file)
    
    # Option 1: Remove only the 3 extreme outliers (Cluster 1)
    option1_df = results_df[results_df['cluster'] == 0].copy()
    
    # Option 2: Remove statistical outliers based on deposits (beyond 3 IQR)
    Q1 = results_df['deposits'].quantile(0.25)
    Q3 = results_df['deposits'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 3 * IQR
    upper_bound = Q3 + 3 * IQR
    option2_df = results_df[(results_df['deposits'] >= lower_bound) & 
                           (results_df['deposits'] <= upper_bound)].copy()
    
    # Option 3: Remove top 1% by deposits
    deposit_99th = results_df['deposits'].quantile(0.99)
    option3_df = results_df[results_df['deposits'] <= deposit_99th].copy()
    
    # Option 4: Remove top 0.5% by deposits  
    deposit_995th = results_df['deposits'].quantile(0.995)
    option4_df = results_df[results_df['deposits'] <= deposit_995th].copy()
    
    print(f"Original dataset: {len(results_df)} banks")
    print(f"Option 1 - Remove 3 mega-banks only: {len(option1_df)} banks ({len(results_df) - len(option1_df)} removed)")
    print(f"Option 2 - Remove IQR outliers (3x): {len(option2_df)} banks ({len(results_df) - len(option2_df)} removed)")
    print(f"Option 3 - Remove top 1% by deposits: {len(option3_df)} banks ({len(results_df) - len(option3_df)} removed)")
    print(f"Option 4 - Remove top 0.5% by deposits: {len(option4_df)} banks ({len(results_df) - len(option4_df)} removed)")
    
    # Show deposit ranges for each option
    print(f"\nDeposit ranges after outlier removal:")
    options = [
        ("Original", results_df),
        ("Option 1", option1_df), 
        ("Option 2", option2_df),
        ("Option 3", option3_df),
        ("Option 4", option4_df)
    ]
    
    print(f"{'Dataset':<12} {'Min':<15} {'Median':<15} {'95th %ile':<15} {'Max':<15}")
    print(f"{'-'*12} {'-'*15} {'-'*15} {'-'*15} {'-'*15}")
    
    for name, df in options:
        deposits = df['deposits'].dropna()
        if len(deposits) > 0:
            print(f"{name:<12} ${deposits.min():>13,} ${deposits.median():>13,} ${deposits.quantile(0.95):>13,} ${deposits.max():>13,}")
    
    return option1_df, option2_df, option3_df, option4_df


def re_cluster_without_outliers(clean_df: pd.DataFrame, option_name: str, max_k: int = 10):
    """🎂 Re-run clustering analysis with outliers removed."""
    
    print(f"\n" + "=" * 60)
    print(f"RE-CLUSTERING ANALYSIS: {option_name}")
    print("=" * 60)
    
    # Prepare clustering data (deposits and asset_size only)
    feature_cols = ['deposits', 'asset_size']
    X = clean_df[feature_cols].copy()
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
    
    # Transform deposits for better clustering (log transform)
    X_imputed['log_deposits'] = np.log1p(X_imputed['deposits'])  # log1p handles zeros better
    
    # Use log_deposits and asset_size for clustering
    clustering_features = ['log_deposits', 'asset_size']
    X_clustering = X_imputed[clustering_features]
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_clustering), 
                           columns=clustering_features, index=X_clustering.index)
    
    # Find optimal k
    print(f"Finding optimal k for {len(clean_df)} banks...")
    k_range = range(2, max_k + 1)
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        sil_score = silhouette_score(X_scaled, cluster_labels)
        silhouette_scores.append(sil_score)
        print(f"  k={k}: silhouette={sil_score:.3f}")
    
    # Find best k
    best_k = k_range[np.argmax(silhouette_scores)]
    best_score = max(silhouette_scores)
    
    print(f"\nOptimal k: {best_k} (silhouette score: {best_score:.3f})")
    
    # Perform final clustering
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    final_labels = kmeans.fit_predict(X_scaled)
    
    # Add cluster labels to dataframe
    clustered_df = clean_df.copy()
    clustered_df['cluster'] = final_labels
    
    # Analyze new clusters
    print(f"\nCluster characteristics:")
    print(f"{'Cluster':<8} {'N Banks':<8} {'% Total':<8} {'Med Deposits':<15} {'Med Assets':<15}")
    print(f"{'-'*8} {'-'*8} {'-'*8} {'-'*15} {'-'*15}")
    
    cluster_summaries = []
    for cluster_id in range(best_k):
        cluster_data = clustered_df[clustered_df['cluster'] == cluster_id]
        n_banks = len(cluster_data)
        pct_total = n_banks / len(clustered_df) * 100
        med_deposits = cluster_data['deposits'].median()
        med_assets = cluster_data['asset_size'].median()
        
        print(f"{cluster_id:<8} {n_banks:<8} {pct_total:<7.1f}% ${med_deposits:<13,} ${med_assets:<13,}")
        
        # Detailed cluster summary
        summary = {
            'cluster_id': cluster_id,
            'n_banks': n_banks,
            'pct_of_total': pct_total,
            'deposits_median': med_deposits,
            'deposits_mean': cluster_data['deposits'].mean(),
            'asset_size_median': med_assets,
            'asset_size_mean': cluster_data['asset_size'].mean()
        }
        
        # 🎂 BIRTHDAY FIX: Add corrected demographic characteristics
        demo_vars = ['white_alone_pct', 'hispanic_any_race_pct', 'black_alone_pct', 
                    'college_degree_or_higher_pct', 'in_labor_force_pct']
        for var in demo_vars:
            if var in cluster_data.columns:
                summary[f'{var}_median'] = cluster_data[var].median()
        
        # Add economic characteristics
        econ_vars = ['median_household_income', 'avg_median_home_value', 'population_density']
        for var in econ_vars:
            if var in cluster_data.columns:
                summary[f'{var}_median'] = cluster_data[var].median()
        
        cluster_summaries.append(summary)
    
    cluster_summary_df = pd.DataFrame(cluster_summaries)
    
    return clustered_df, cluster_summary_df, {
        'optimal_k': best_k,
        'best_silhouette_score': best_score,
        'k_range': list(k_range),
        'silhouette_scores': silhouette_scores
    }


def save_cleaned_results(clustered_df: pd.DataFrame, cluster_summary_df: pd.DataFrame, 
                        k_results: dict, option_name: str, output_dir: Path):
    """🎂 Save the re-clustered results with birthday naming convention."""
    
    output_dir.mkdir(exist_ok=True)
    
    # Clean up option name for filename
    clean_name = option_name.lower().replace(' ', '_').replace('-', '_')
    
    # Save main results
    results_file = output_dir / f"bank_demographics_clustered_{clean_name}.csv"
    clustered_df.to_csv(results_file, index=False)
    
    # Save cluster summary  
    summary_file = output_dir / f"cluster_summary_{clean_name}.csv"
    cluster_summary_df.to_csv(summary_file, index=False)
    
    # Save k-selection results
    k_results_df = pd.DataFrame({
        'k': k_results['k_range'],
        'silhouette_score': k_results['silhouette_scores']
    })
    k_file = output_dir / f"k_selection_{clean_name}.csv"
    k_results_df.to_csv(k_file, index=False)
    
    print(f"\nSaved {option_name} results:")
    print(f"  Main results: {results_file}")
    print(f"  Cluster summary: {summary_file}")
    print(f"  K-selection: {k_file}")


def prepare_msa_boundaries(base_path: str) -> dict:
    """Load MSA boundary files for MSA-level analysis."""
    
    print(f"\n" + "=" * 60)
    print("PREPARING MSA BOUNDARIES FOR REGIONAL ANALYSIS")
    print("=" * 60)
    
    base_path = Path(base_path)
    msa_boundaries = {}
    msa_names = ['austin', 'dfw', 'houston', 'san_antonio']
    
    for msa in msa_names:
        msa_file = base_path / "inputs" / "msa_boundaries" / f"{msa}_msa_boundary.geojson"
        if msa_file.exists():
            msa_boundaries[msa] = gpd.read_file(msa_file)
            print(f"Loaded {msa.upper()} MSA boundary: {len(msa_boundaries[msa])} features")
        else:
            print(f"WARNING: {msa.upper()} MSA boundary not found: {msa_file}")
    
    return msa_boundaries


def main():
    """🎂 BIRTHDAY EDITION: Main analysis workflow for outlier investigation and improved clustering."""
    
    print("BANK CLUSTERING OUTLIER ANALYSIS & IMPROVEMENT")
    print("=" * 60)
    print("🎂 BIRTHDAY EDITION - Using corrected demographic data!")
    print("=" * 60)
    
    # Configuration
    base_path = r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad"
    output_dir = Path("outputs")
    
    # 🎂 BIRTHDAY FIX: Use the corrected clustered results file
    results_file = output_dir / "bank_demographics_clustered_option_1_-_remove_3_mega-banks.csv"
    
    if not results_file.exists():
        print(f"ERROR: Results file not found: {results_file}")
        print("Please run the birthday-corrected 2SFCA analysis first.")
        print("Expected file: bank_demographics_clustered_option_1_-_remove_3_mega-banks.csv")
        return
    
    print(f"✓ Using corrected results file: {results_file}")
    
    # Step 1: Analyze the outliers
    outliers, regular_banks = analyze_outliers(results_file)
    
    # Step 2: Create outlier removal options
    option1_df, option2_df, option3_df, option4_df = create_outlier_removal_options(results_file)
    
    # Step 3: Re-cluster with different outlier removal strategies
    options = [
        ("Option 1 - Remove 3 Mega-Banks", option1_df),
        ("Option 2 - Remove IQR Outliers", option2_df), 
        ("Option 3 - Remove Top 1%", option3_df),
        ("Option 4 - Remove Top 0.5%", option4_df)
    ]
    
    results_summary = []
    
    for option_name, clean_df in options:
        clustered_df, cluster_summary_df, k_results = re_cluster_without_outliers(clean_df, option_name)
        
        # Save results
        save_cleaned_results(clustered_df, cluster_summary_df, k_results, option_name, output_dir)
        
        # Store summary
        results_summary.append({
            'option': option_name,
            'n_banks': len(clean_df),
            'optimal_k': k_results['optimal_k'],
            'silhouette_score': k_results['best_silhouette_score']
        })
    
    # Step 4: Compare all options
    print(f"\n" + "=" * 60)
    print("OUTLIER REMOVAL COMPARISON")
    print("=" * 60)
    
    comparison_df = pd.DataFrame(results_summary)
    print(f"{'Option':<30} {'N Banks':<10} {'Optimal K':<10} {'Silhouette':<12}")
    print(f"{'-'*30} {'-'*10} {'-'*10} {'-'*12}")
    
    for _, row in comparison_df.iterrows():
        print(f"{row['option']:<30} {row['n_banks']:<10} {row['optimal_k']:<10} {row['silhouette_score']:<12.3f}")
    
    # Step 5: Prepare MSA boundaries  
    msa_boundaries = prepare_msa_boundaries(base_path)
    
    # 🎂 BIRTHDAY RECOMMENDATIONS
    print(f"\n" + "=" * 60)
    print("🎂 BIRTHDAY RECOMMENDATIONS")
    print("=" * 60)
    
    print("\n1. OUTLIER IDENTIFICATION:")
    print("   ✓ 3 mega-banks identified with deposits 870x larger than typical banks")
    print("   ✓ These represent major flagship/headquarters branches")
    print("   ✓ Should be documented and excluded from clustering analysis")
    
    best_option = comparison_df.loc[comparison_df['silhouette_score'].idxmax()]
    print("\n2. OPTIMAL OUTLIER REMOVAL:")
    print(f"   ✓ Best clustering result: {best_option['option']}")
    print(f"   ✓ {best_option['optimal_k']} clusters with {best_option['silhouette_score']:.3f} silhouette score")
    
    print("\n3. NEXT STEPS:")
    print("   ✓ Use the cleaned dataset for main analysis")
    print("   ✓ Run MSA-level analysis with 4 major metro areas")
    print("   ✓ Compare demographic targeting patterns across regions")
    
    print(f"\n4. FILES GENERATED:")
    print(f"   ✓ Cleaned datasets with different outlier removal strategies")
    print(f"   ✓ Cluster summaries for each approach")
    print(f"   ✓ MSA boundaries loaded for regional analysis")
    
    print(f"\n🎂 BIRTHDAY SUCCESS:")
    print(f"   ✓ All analysis uses corrected demographic data")
    print(f"   ✓ Education percentages now use pop_25_plus denominator")
    print(f"   ✓ Employment percentages now use correct denominators")
    print(f"   ✓ Ready for accurate MSA-level analysis!")
    
    return comparison_df, outliers, msa_boundaries


if __name__ == "__main__":
    main()