"""
Employment Data Diagnostic
Debug the Cash Economy Index calculation to understand why we're getting >3000% values
"""

import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

def diagnose_employment_calculation():
    """
    Diagnostic function to understand employment data relationships
    """
    print("EMPLOYMENT DATA DIAGNOSTIC")
    print("=" * 60)
    
    base_path = Path(r"C:\Users\seancrotty\Dropbox\Current_Projects\banks_pred_trad")
    output_path = base_path / "phase2_outputs"
    
    # Load Houston data (largest MSA) for detailed analysis
    houston_file = output_path / "houston_msa" / "houston_msa_banks_accessibility.geojson"
    
    if not houston_file.exists():
        print(f"ERROR: Houston file not found")
        return
    
    houston_gdf = gpd.read_file(houston_file)
    print(f"Houston MSA: {len(houston_gdf)} census tracts loaded")
    
    # Find all employment-related columns
    employment_cols = [col for col in houston_gdf.columns 
                      if any(term in col.lower() for term in 
                            ['employ', 'construction', 'retail', 'transport', 'agriculture', 'total_emp'])]
    
    print(f"\nEMPLOYMENT COLUMNS FOUND: {len(employment_cols)}")
    print("-" * 40)
    
    # Look at sample tract data
    sample_tract_idx = 10  # Pick a tract with data
    sample_tract = houston_gdf.iloc[sample_tract_idx]
    
    print(f"\nSAMPLE TRACT ANALYSIS (Index {sample_tract_idx}):")
    print("=" * 50)
    
    # Key employment variables
    key_vars = [
        'total_emp', 'employed', 'total_employed',  # Potential denominators
        'construction', 'retail', 'transportation',  # Cash economy sectors
        'employed_private1', 'employed_private2', 'employed_private3',  # Private employment
        'employed_fed_gov', 'employed_local_gov', 'employed_state_gov',  # Government
        'employed_self', 'employed_nonprofit'  # Other categories
    ]
    
    print("EMPLOYMENT VALUES:")
    for var in key_vars:
        if var in houston_gdf.columns:
            value = sample_tract[var]
            print(f"  {var}: {value}")
    
    # Calculate totals different ways
    print(f"\nCOMPARING DIFFERENT TOTAL CALCULATIONS:")
    print("-" * 40)
    
    # Method 1: Direct total_emp
    if 'total_emp' in houston_gdf.columns:
        total_emp_direct = sample_tract['total_emp']
        print(f"1. total_emp (direct): {total_emp_direct}")
    
    # Method 2: Sum of employment types
    employment_type_cols = ['employed_private1', 'employed_private2', 'employed_private3',
                           'employed_fed_gov', 'employed_local_gov', 'employed_state_gov',
                           'employed_self', 'employed_nonprofit']
    
    employment_type_sum = 0
    for col in employment_type_cols:
        if col in houston_gdf.columns:
            employment_type_sum += sample_tract[col] if not pd.isna(sample_tract[col]) else 0
    
    print(f"2. Sum of employment types: {employment_type_sum}")
    
    # Method 3: Sum of industry sectors
    industry_cols = ['construction', 'retail', 'transportation', 'agriculture_mining']
    industry_sum = 0
    for col in industry_cols:
        if col in houston_gdf.columns:
            industry_sum += sample_tract[col] if not pd.isna(sample_tract[col]) else 0
    
    print(f"3. Sum of key industry sectors: {industry_sum}")
    
    # Method 4: Check if there's an 'employed' column
    if 'employed' in houston_gdf.columns:
        employed_direct = sample_tract['employed']
        print(f"4. employed (direct): {employed_direct}")
    
    # Calculate what our cash economy index would be with different denominators
    print(f"\nCASH ECONOMY INDEX CALCULATIONS:")
    print("-" * 40)
    
    # Simulate cash economy calculation
    construction_jobs = sample_tract.get('construction', 0)
    retail_jobs = sample_tract.get('retail', 0)
    transport_jobs = sample_tract.get('transportation', 0)
    
    # Weighted cash employment (simplified)
    weighted_cash = (construction_jobs * 0.8 + retail_jobs * 0.5 + transport_jobs * 0.45)
    
    print(f"Weighted cash employment: {weighted_cash:.2f}")
    print(f"  (Construction: {construction_jobs} × 0.8 = {construction_jobs * 0.8}")
    print(f"   Retail: {retail_jobs} × 0.5 = {retail_jobs * 0.5}")
    print(f"   Transport: {transport_jobs} × 0.45 = {transport_jobs * 0.45})")
    
    # Test different denominators
    denominators = {
        'total_emp': sample_tract.get('total_emp', 0),
        'employed': sample_tract.get('employed', 0),
        'employment_types_sum': employment_type_sum,
        'industry_sum': industry_sum
    }
    
    for denom_name, denom_value in denominators.items():
        if denom_value > 0:
            cash_index = (weighted_cash / denom_value) * 100
            print(f"Using {denom_name} ({denom_value}): {cash_index:.2f}%")
        else:
            print(f"Using {denom_name}: No data or zero")
    
    # Look at multiple tracts to see patterns
    print(f"\nMULTIPLE TRACT COMPARISON (First 10 tracts):")
    print("=" * 60)
    
    comparison_data = []
    for i in range(min(10, len(houston_gdf))):
        tract = houston_gdf.iloc[i]
        
        total_emp = tract.get('total_emp', 0)
        employed = tract.get('employed', 0)
        construction = tract.get('construction', 0)
        retail = tract.get('retail', 0)
        transport = tract.get('transportation', 0)
        
        industry_total = construction + retail + transport
        
        comparison_data.append({
            'tract': i,
            'total_emp': total_emp,
            'employed': employed,
            'construction': construction,
            'retail': retail,
            'transport': transport,
            'industry_sum': industry_total
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    # Check for data relationship issues
    print(f"\nDATA RELATIONSHIP ANALYSIS:")
    print("-" * 40)
    
    # Compare total_emp vs employed across all tracts
    if 'total_emp' in houston_gdf.columns and 'employed' in houston_gdf.columns:
        total_emp_values = houston_gdf['total_emp'].dropna()
        employed_values = houston_gdf['employed'].dropna()
        
        print(f"total_emp stats: Mean={total_emp_values.mean():.0f}, Max={total_emp_values.max():.0f}")
        print(f"employed stats: Mean={employed_values.mean():.0f}, Max={employed_values.max():.0f}")
        
        # Check if they're the same
        if len(total_emp_values) == len(employed_values):
            correlation = total_emp_values.corr(employed_values)
            print(f"Correlation between total_emp and employed: {correlation:.3f}")
    
    # Sum industry columns vs totals
    industry_cols = ['construction', 'retail', 'transportation']
    available_industry_cols = [col for col in industry_cols if col in houston_gdf.columns]
    
    if available_industry_cols:
        industry_sums = houston_gdf[available_industry_cols].fillna(0).sum(axis=1)
        total_emp_vals = houston_gdf['total_emp'].fillna(0)
        
        print(f"\nIndustry sum vs total_emp comparison:")
        print(f"Industry sum mean: {industry_sums.mean():.0f}")
        print(f"Total_emp mean: {total_emp_vals.mean():.0f}")
        print(f"Ratio (industry/total): {(industry_sums.mean() / total_emp_vals.mean()):.2f}")
        
        # Check cases where industry sum > total_emp
        problematic_cases = (industry_sums > total_emp_vals) & (total_emp_vals > 0)
        if problematic_cases.any():
            print(f"Tracts where industry sum > total_emp: {problematic_cases.sum()}")
            print("This suggests a data inconsistency!")

if __name__ == "__main__":
    diagnose_employment_calculation()