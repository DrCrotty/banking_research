"""
Direct Remittances-Deposits Hypothesis Test
Simple, focused analysis to test if money transfer services correlate with lower bank deposits
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import logging
from scipy import stats
import statsmodels.api as sm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

def test_remittances_deposits_hypothesis():
    """
    Direct test of remittances → deposits relationship
    """
    print("REMITTANCES → DEPOSITS HYPOTHESIS TEST")
    print("=" * 60)
    print("HYPOTHESIS: High money transfer access → Lower bank deposits")
    print("THEORY: Residents send money abroad rather than depositing locally")
    print("")
    
    base_path = Path(r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad")
    money_transfer_path = base_path / "phase7_money_transfer_analysis"
    deposits_path = base_path / "phase5_deposits_analysis"
    
    msa_names = ['austin_msa', 'dfw_msa', 'houston_msa', 'san_antonio_msa']
    msa_display = {
        'austin_msa': 'Austin',
        'dfw_msa': 'Dallas-Fort Worth',
        'houston_msa': 'Houston', 
        'san_antonio_msa': 'San Antonio'
    }
    
    all_results = []
    
    for msa_name in msa_names:
        print(f"\n{msa_display[msa_name].upper()}")
        print("-" * 30)
        
        # Load money transfer data
        mt_file = money_transfer_path / f"{msa_name}_money_transfer_analysis.csv"
        deposits_file = deposits_path / f"{msa_name}_deposits_analysis.csv"
        
        if not mt_file.exists():
            print(f"  ✗ Money transfer file not found: {mt_file}")
            continue
            
        if not deposits_file.exists():
            print(f"  ✗ Deposits file not found: {deposits_file}")
            continue
        
        try:
            # Load data
            mt_data = pd.read_csv(mt_file)
            deposits_data = pd.read_csv(deposits_file)
            
            print(f"  ✓ Loaded {len(mt_data)} money transfer records")
            print(f"  ✓ Loaded {len(deposits_data)} deposits records")
            
            # Check if row counts match (should be same tracts)
            if len(mt_data) != len(deposits_data):
                print(f"  ⚠ Row count mismatch: MT={len(mt_data)}, Deposits={len(deposits_data)}")
                # Use smaller dataset length
                min_rows = min(len(mt_data), len(deposits_data))
                mt_data = mt_data.head(min_rows)
                deposits_data = deposits_data.head(min_rows)
                print(f"  → Using first {min_rows} rows for analysis")
            
            # Find money transfer columns
            mt_cols = [col for col in mt_data.columns if 'money_transfer' in col]
            print(f"  Money transfer columns: {mt_cols}")
            
            # Find deposits columns  
            deposits_cols = [col for col in deposits_data.columns if 'deposits' in col]
            print(f"  Deposits columns: {deposits_cols}")
            
            if not mt_cols or not deposits_cols:
                print(f"  ✗ Missing required columns")
                continue
            
            # Use Method 3 (5-mile buffer) as primary measure for both
            mt_method3 = [col for col in mt_cols if 'method3' in col]
            deposits_method3 = [col for col in deposits_cols if 'method3' in col]
            
            if not mt_method3 or not deposits_method3:
                print(f"  ✗ Method 3 columns not found")
                # Fallback to any available method
                mt_col = mt_cols[0] if mt_cols else None
                deposits_col = deposits_cols[0] if deposits_cols else None
            else:
                mt_col = mt_method3[0]
                deposits_col = deposits_method3[0]
            
            if not mt_col or not deposits_col:
                print(f"  ✗ No suitable columns found")
                continue
                
            print(f"  Using: {mt_col} vs {deposits_col}")
            
            # Get the data
            mt_values = mt_data[mt_col].fillna(0)
            deposits_values = deposits_data[deposits_col].fillna(0)
            
            # Basic statistics
            print(f"  Money Transfer - Mean: {mt_values.mean():.2f}, Max: {mt_values.max():.0f}")
            print(f"  Deposits - Mean: ${deposits_values.mean():,.0f}, Max: ${deposits_values.max():,.0f}")
            
            # Test correlation
            correlation, p_value = stats.pearsonr(mt_values, deposits_values)
            
            print(f"  CORRELATION: r = {correlation:.3f}, p = {p_value:.3f}")
            
            significance = "SIGNIFICANT" if p_value < 0.05 else "NOT SIGNIFICANT"
            direction = "NEGATIVE" if correlation < 0 else "POSITIVE"
            
            print(f"  RESULT: {direction} correlation ({significance})")
            
            if correlation < 0 and p_value < 0.05:
                print(f"  ✓ SUPPORTS remittances hypothesis!")
            elif correlation < 0:
                print(f"  ~ WEAK SUPPORT for remittances hypothesis")
            else:
                print(f"  ✗ CONTRADICTS remittances hypothesis")
            
            # Store results
            all_results.append({
                'msa': msa_display[msa_name],
                'correlation': correlation,
                'p_value': p_value,
                'significant': p_value < 0.05,
                'negative': correlation < 0,
                'supports_hypothesis': correlation < 0 and p_value < 0.05
            })
            
            # Additional analysis - control for demographics if available
            if 'pct_hispanic_any_race' in mt_data.columns and 'median_household_income' in mt_data.columns:
                print(f"  \n  REGRESSION ANALYSIS (controlling for demographics):")
                
                # Prepare regression data
                y = deposits_values
                X_data = pd.DataFrame({
                    'money_transfer': mt_values,
                    'pct_hispanic': mt_data['pct_hispanic_any_race'].fillna(0),
                    'median_income': mt_data['median_household_income'].fillna(0)
                })
                
                # Remove rows with missing data
                complete_data = pd.concat([y, X_data], axis=1).dropna()
                if len(complete_data) > 10:  # Need sufficient data
                    y_clean = complete_data.iloc[:, 0]
                    X_clean = complete_data.iloc[:, 1:]
                    
                    # Add constant for intercept
                    X_with_const = sm.add_constant(X_clean)
                    
                    try:
                        # Fit regression
                        model = sm.OLS(y_clean, X_with_const).fit()
                        
                        # Extract money transfer coefficient
                        mt_coef = model.params['money_transfer']
                        mt_pval = model.pvalues['money_transfer']
                        
                        print(f"    Money Transfer Effect: {mt_coef:.2f}, p = {mt_pval:.3f}")
                        print(f"    R-squared: {model.rsquared:.3f}")
                        
                        if mt_pval < 0.05:
                            direction = "reduces" if mt_coef < 0 else "increases"
                            print(f"    → Money transfer access significantly {direction} deposits")
                        else:
                            print(f"    → No significant effect after controlling for demographics")
                            
                    except Exception as e:
                        print(f"    Regression failed: {str(e)}")
                else:
                    print(f"    Insufficient data for regression ({len(complete_data)} complete cases)")
            
        except Exception as e:
            print(f"  ✗ Error processing {msa_name}: {str(e)}")
            continue
    
    # Overall summary
    print(f"\n\nOVERALL SUMMARY")
    print("=" * 50)
    
    if all_results:
        total_msas = len(all_results)
        negative_corr = sum(1 for r in all_results if r['negative'])
        significant_negative = sum(1 for r in all_results if r['supports_hypothesis'])
        
        print(f"MSAs analyzed: {total_msas}")
        print(f"Negative correlations: {negative_corr}/{total_msas}")
        print(f"Significant negative correlations: {significant_negative}/{total_msas}")
        
        print(f"\nDetailed Results:")
        for result in all_results:
            direction = "↓" if result['negative'] else "↑"
            significance = "*" if result['significant'] else ""
            support = "✓" if result['supports_hypothesis'] else "✗"
            
            print(f"  {result['msa']}: r={result['correlation']:.3f} {direction}{significance} {support}")
        
        # Overall conclusion
        if significant_negative >= total_msas * 0.5:
            conclusion = "STRONGLY SUPPORTS"
        elif negative_corr >= total_msas * 0.75:
            conclusion = "MODERATELY SUPPORTS"
        elif negative_corr > total_msas * 0.5:
            conclusion = "WEAKLY SUPPORTS"
        else:
            conclusion = "DOES NOT SUPPORT"
        
        print(f"\nCONCLUSION: The data {conclusion} the remittances hypothesis")
        
        if conclusion in ["STRONGLY SUPPORTS", "MODERATELY SUPPORTS"]:
            print("💡 INSIGHT: Money transfer services may explain why cash economy")
            print("   areas have lower bank deposits - money flows out as remittances!")
    else:
        print("No results to analyze")

if __name__ == "__main__":
    test_remittances_deposits_hypothesis()