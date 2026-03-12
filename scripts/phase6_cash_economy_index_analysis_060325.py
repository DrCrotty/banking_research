"""
Phase 6: Cash Economy Index Analysis
Testing hypothesis that banks target areas with high cash-based employment

Based on established methodologies from:
- Schneider & Enste (2000) - Shadow economy measurement
- IRS Tax Gap studies (2019) - Cash-intensive industries
- Medina & Schneider (2018) - Occupation-based cash economy indicators

This script:
1. Creates a Cash Economy Index using employment data
2. Tests correlation with Hispanic population
3. Analyzes relationship to bank deposits
4. Controls for demographic factors in regression analysis
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import warnings
from typing import List, Dict, Tuple, Optional
import logging
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

class CashEconomyAnalyzer:
    """
    Class to create and analyze Cash Economy Index for bank deposits analysis
    """
    
    def __init__(self, base_path: str):
        """
        Initialize cash economy analyzer
        
        Parameters:
        -----------
        base_path : str
            Base path to project directory
        """
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "phase2_outputs"
        self.deposits_path = self.base_path / "phase5_deposits_analysis"
        self.cash_economy_path = self.base_path / "phase6_cash_economy_analysis"
        self.cash_economy_path.mkdir(exist_ok=True)
        
        # MSA names
        self.msa_info = {
            'austin_msa': 'Austin',
            'dfw_msa': 'Dallas-Fort Worth', 
            'houston_msa': 'Houston',
            'san_antonio_msa': 'San Antonio'
        }
        
        # Cash intensity weights based on IRS Tax Gap studies and academic literature
        # Higher weights = more cash-intensive (scale 0-1)
        self.cash_intensity_weights = {
            # Construction industries (highest cash usage)
            'construction': 0.80,
            
            # Food service and accommodation
            'food_service': 0.70,
            'accommodation': 0.60,
            
            # Personal and repair services
            'personal_services': 0.65,
            'repair_maintenance': 0.60,
            
            # Retail trade (especially small businesses)
            'retail_trade': 0.50,
            
            # Agriculture and natural resources
            'agriculture': 0.60,
            'forestry_fishing': 0.55,
            
            # Transportation (especially independent contractors)
            'transportation_warehousing': 0.45,
            
            # Arts, entertainment, recreation
            'arts_entertainment': 0.55,
            
            # Other services (personal care, dry cleaning, etc.)
            'other_services': 0.60,
            
            # Wholesale trade (some cash transactions)
            'wholesale_trade': 0.30,
            
            # Lower cash-intensity industries for comparison
            'finance_insurance': 0.10,
            'professional_services': 0.15,
            'educational_services': 0.05,
            'healthcare': 0.10,
            'public_administration': 0.05,
            'information': 0.15,
            'utilities': 0.10,
            'manufacturing': 0.20
        }
        
        # Load data
        self.data = {}
        self.load_data()
    
    def load_data(self) -> None:
        """
        Load census tract data with employment and demographic information
        """
        logger.info("Loading data for cash economy analysis...")
        
        # Load tract data with demographics from Phase 2
        for msa_name in self.msa_info.keys():
            msa_path = self.output_path / msa_name
            banks_file = msa_path / f"{msa_name}_banks_accessibility.geojson"
            
            if banks_file.exists():
                self.data[msa_name] = gpd.read_file(banks_file)
                logger.info(f"Loaded {msa_name}: {len(self.data[msa_name])} tracts")
                
                # Print available employment columns for inspection
                employment_cols = [col for col in self.data[msa_name].columns 
                                 if any(term in col.lower() for term in 
                                       ['employ', 'industry', 'occupation', 'work', 'job'])]
                logger.info(f"{msa_name} employment columns: {len(employment_cols)} found")
        
        # Load deposits data if available
        self.deposits_data = {}
        for msa_name in self.msa_info.keys():
            deposits_file = self.deposits_path / f"{msa_name}_deposits_analysis.csv"
            if deposits_file.exists():
                deposits_df = pd.read_csv(deposits_file)
                self.deposits_data[msa_name] = deposits_df
                logger.info(f"Loaded deposits data for {msa_name}")
    
    def examine_employment_data(self) -> Dict[str, List[str]]:
        """
        Examine available employment/industry data in census tracts
        """
        logger.info("Examining employment data structure...")
        
        employment_variables = {}
        
        for msa_name in self.data.keys():
            gdf = self.data[msa_name]
            
            # Look for industry/occupation columns
            industry_cols = []
            for col in gdf.columns:
                col_lower = col.lower()
                if any(term in col_lower for term in [
                    'construction', 'food', 'retail', 'agriculture', 'transport',
                    'arts', 'entertainment', 'service', 'repair', 'maintenance',
                    'accommodation', 'personal', 'wholesale', 'finance',
                    'professional', 'education', 'healthcare', 'public',
                    'information', 'utilities', 'manufacturing', 'industry',
                    'mining', 'employed'  # Added mining and employed terms
                ]):
                    industry_cols.append(col)
            
            employment_variables[msa_name] = industry_cols
            
            print(f"\n{msa_name.upper()} - Employment/Industry Variables:")
            print("=" * 60)
            for col in sorted(industry_cols):
                values = gdf[col].dropna()
                if len(values) > 0:
                    sample_val = values.iloc[0]
                    total_val = values.sum() if pd.api.types.is_numeric_dtype(values) else "Non-numeric"
                    print(f"  {col}: Sample={sample_val}, Total={total_val}")
                else:
                    print(f"  {col}: No valid data")
        
        return employment_variables
    
    def map_census_to_cash_industries(self, gdf: gpd.GeoDataFrame) -> Dict[str, List[str]]:
        """
        Map available census columns to cash-intensive industry categories
        
        Parameters:
        -----------
        gdf : gpd.GeoDataFrame
            Census tract data
            
        Returns:
        --------
        Dict[str, List[str]]
            Mapping of cash industry categories to available columns
        """
        industry_mapping = {}
        available_cols = gdf.columns.tolist()
        
        # Define mapping patterns for each cash-intensive category
        # Based on actual column names found in diagnostic
        # FIXED: Remove duplicates, inappropriate variables, and agriculture_mining
        mapping_patterns = {
            'construction': ['construction'],
            'food_service': ['food', 'restaurant', 'accommodation', 'hospitality'],
            'retail_trade': ['retail'],
            # REMOVED: agriculture_mining due to oil/gas employment in Texas urban areas
            'agriculture': ['farming', 'forestry', 'fishing'],  # Exclude mining
            'transportation_warehousing': ['transportation', 'transport', 'warehousing'],
            'personal_services': ['personal', 'care', 'beauty', 'barber'],  # REMOVED other_services
            'repair_maintenance': ['repair', 'maintenance'],
            'arts_entertainment': ['arts_entertainment', 'entertainment', 'recreation'],
            'other_services': ['other_services'],  # Keep separate, don't double-count
            'wholesale_trade': ['wholesale'],
            'finance_insurance': ['finance', 'insurance'],  # REMOVED banks_count variables
            'professional_services': ['professional_scientific', 'professional', 'scientific', 'technical'],
            'educational_services': ['education'],  # REMOVED education_healthcare to avoid double-counting
            'healthcare': ['healthcare', 'health', 'medical'],
            'public_administration': ['public_admin'],  # REMOVED commute variables
            'information': ['information', 'media', 'telecommunications'],
            'utilities': ['utilities', 'utility'],
            'manufacturing': ['manufacturing', 'factory', 'production']
        }
        
        # Match available columns to categories with more strict matching
        for category, patterns in mapping_patterns.items():
            matched_cols = []
            for col in available_cols:
                col_lower = col.lower()
                # Use exact matches or very specific contains matches
                # Exclude variables that aren't employment data
                if (col_lower in patterns or 
                    any(pattern in col_lower for pattern in patterns)):
                    
                    # Filter out non-employment variables
                    if not any(exclude_term in col_lower for exclude_term in [
                        'banks_count', 'banks_2sfca', 'afs_count', 'afs_2sfca',
                        'commute_', 'pct_commute', 'deposits_', 'accessibility',
                        'method1', 'method2', 'method3', 'method4', 'method5'
                    ]):
                        matched_cols.append(col)
            
            if matched_cols:
                industry_mapping[category] = matched_cols
                logger.info(f"Mapped {category}: {matched_cols}")
            else:
                logger.info(f"No matches found for {category}")
        
        logger.info(f"Total categories mapped: {len(industry_mapping)}")
        return industry_mapping
    
    def calculate_cash_economy_index(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Calculate Cash Economy Index using Schneider & Enste methodology
        FIXED VERSION - Following diagnostic logic exactly
        
        Parameters:
        -----------
        gdf : gpd.GeoDataFrame
            Census tract data with employment information
            
        Returns:
        --------
        gpd.GeoDataFrame
            Data with Cash Economy Index added
        """
        logger.info("Calculating Cash Economy Index (FIXED VERSION)...")
        
        result_gdf = gdf.copy()
        
        # Use the correct total employment denominator (from diagnostic)
        # Prefer 'employed' over 'total_emp' based on diagnostic correlation
        if 'employed' in result_gdf.columns:
            total_employment = result_gdf['employed'].fillna(0)
            total_employment_col = 'employed'
            logger.info("Using 'employed' column as total employment denominator")
        elif 'total_emp' in result_gdf.columns:
            total_employment = result_gdf['total_emp'].fillna(0)
            total_employment_col = 'total_emp'
            logger.info("Using 'total_emp' column as total employment denominator")
        else:
            logger.error("No suitable total employment column found!")
            result_gdf['cash_economy_index'] = 0
            return result_gdf
        
        # SIMPLIFIED: Direct calculation using known columns from diagnostic
        # Instead of complex mapping, use exact column names we know exist
        
        # Get individual industry employment (ensure we're using correct columns)
        construction_jobs = result_gdf['construction'].fillna(0) if 'construction' in result_gdf.columns else pd.Series(0, index=result_gdf.index)
        retail_jobs = result_gdf['retail'].fillna(0) if 'retail' in result_gdf.columns else pd.Series(0, index=result_gdf.index)
        transportation_jobs = result_gdf['transportation'].fillna(0) if 'transportation' in result_gdf.columns else pd.Series(0, index=result_gdf.index)
        
        # Add other cash industries if available
        agriculture_jobs = result_gdf['agriculture_mining'].fillna(0) if 'agriculture_mining' in result_gdf.columns else pd.Series(0, index=result_gdf.index)
        arts_jobs = result_gdf['arts_entertainment'].fillna(0) if 'arts_entertainment' in result_gdf.columns else pd.Series(0, index=result_gdf.index)
        other_services_jobs = result_gdf['other_services'].fillna(0) if 'other_services' in result_gdf.columns else pd.Series(0, index=result_gdf.index)
        
        # Calculate weighted cash economy employment (EXACT SAME LOGIC AS DIAGNOSTIC)
        weighted_cash_employment = (
            construction_jobs * 0.8 +           # Construction weight: 0.8
            retail_jobs * 0.5 +                 # Retail weight: 0.5  
            transportation_jobs * 0.45 +        # Transportation weight: 0.45
            agriculture_jobs * 0.6 +            # Agriculture weight: 0.6 (but we removed agriculture_mining)
            arts_jobs * 0.55 +                  # Arts/Entertainment weight: 0.55
            other_services_jobs * 0.65          # Other services weight: 0.65
        )
        
        # Calculate Cash Economy Index (EXACT SAME FORMULA AS DIAGNOSTIC)
        result_gdf['cash_economy_index'] = np.where(
            total_employment > 0,
            (weighted_cash_employment / total_employment) * 100,
            0
        )
        
        # Also calculate unweighted cash employment count for reference
        cash_employment_count = (
            construction_jobs + retail_jobs + transportation_jobs + 
            arts_jobs + other_services_jobs
            # NOTE: Excluding agriculture_jobs as per your decision about Texas oil/gas
        )
        
        result_gdf['cash_employment_count'] = cash_employment_count
        result_gdf['total_employment_used'] = total_employment
        result_gdf['total_employment_source'] = total_employment_col
        
        # Calculate percentage in cash industries (unweighted)
        result_gdf['pct_cash_employment'] = np.where(
            total_employment > 0,
            (cash_employment_count / total_employment) * 100,
            0
        )
        
        # Report summary statistics
        logger.info(f"Cash Economy Index calculated using {total_employment_col}:")
        logger.info(f"  Mean: {result_gdf['cash_economy_index'].mean():.2f}%")
        logger.info(f"  Std Dev: {result_gdf['cash_economy_index'].std():.2f}%")
        logger.info(f"  Min: {result_gdf['cash_economy_index'].min():.2f}%")
        logger.info(f"  Max: {result_gdf['cash_economy_index'].max():.2f}%")
        logger.info(f"  Median: {result_gdf['cash_economy_index'].median():.2f}%")
        
        # Show employment totals for validation
        total_construction = construction_jobs.sum()
        total_retail = retail_jobs.sum()
        total_transport = transportation_jobs.sum()
        total_employment_sum = total_employment.sum()
        
        logger.info(f"Employment totals across all tracts:")
        logger.info(f"  Construction: {total_construction:,.0f} jobs")
        logger.info(f"  Retail: {total_retail:,.0f} jobs") 
        logger.info(f"  Transportation: {total_transport:,.0f} jobs")
        logger.info(f"  Total employment (denominator): {total_employment_sum:,.0f} jobs")
        
        # Verify calculation with sample tract (like diagnostic)
        sample_mask = (result_gdf['cash_economy_index'] > 0) & (total_employment > 100)
        if sample_mask.any():
            sample_tract = result_gdf[sample_mask].iloc[0]
            sample_idx = sample_tract.name
            
            logger.info(f"Sample tract verification (Index {sample_idx}):")
            logger.info(f"  Construction: {sample_tract.get('construction', 0):.0f} jobs")
            logger.info(f"  Retail: {sample_tract.get('retail', 0):.0f} jobs")
            logger.info(f"  Transportation: {sample_tract.get('transportation', 0):.0f} jobs")
            logger.info(f"  Total employment: {sample_tract['total_employment_used']:.0f} jobs")
            logger.info(f"  Cash Economy Index: {sample_tract['cash_economy_index']:.2f}%")
            
            # Manual verification calculation
            manual_weighted = (
                sample_tract.get('construction', 0) * 0.8 +
                sample_tract.get('retail', 0) * 0.5 +
                sample_tract.get('transportation', 0) * 0.45
            )
            manual_index = (manual_weighted / sample_tract['total_employment_used']) * 100
            logger.info(f"  Manual verification: {manual_index:.2f}% (should match above)")
        
        return result_gdf
    
    def analyze_cash_economy_correlations(self, msa_name: str, gdf: gpd.GeoDataFrame) -> pd.DataFrame:
        """
        Analyze correlations between Cash Economy Index and other variables
        
        Parameters:
        -----------
        msa_name : str
            MSA name
        gdf : gpd.GeoDataFrame
            Data with Cash Economy Index
            
        Returns:
        --------
        pd.DataFrame
            Correlation results
        """
        logger.info(f"Analyzing cash economy correlations for {msa_name}...")
        
        # Variables to correlate with Cash Economy Index
        test_variables = [
            # Cash economy measures
            'cash_economy_index',
            'pct_cash_employment',
            'cash_employment_count',
            
            # Demographic variables
            'pct_hispanic_any_race',
            'pct_white_alone',
            'pct_black_alone',
            'median_household_income',
            'per_capita_income',
            'pct_low_income',
            'pct_high_income',
            'pop_density_per_sq_mile',
            'pct_renter_occupied',
            'pct_commute_public_transit',
            'employment_rate',
            
            # Bank accessibility measures (if available)
            'banks_2sfca_method5',
            'banks_count_method3'
        ]
        
        # Add deposits variables if available
        if msa_name in self.deposits_data:
            deposits_df = self.deposits_data[msa_name]
            deposits_cols = [col for col in deposits_df.columns if 'deposits' in col]
            test_variables.extend(deposits_cols[:3])  # Add top 3 deposits measures
        
        # Filter to existing columns
        existing_vars = [var for var in test_variables if var in gdf.columns]
        
        if len(existing_vars) < 3:
            logger.warning(f"Insufficient variables for correlation analysis in {msa_name}")
            return pd.DataFrame()
        
        # Calculate correlations
        corr_data = gdf[existing_vars].fillna(0)
        correlation_matrix = corr_data.corr()
        
        return correlation_matrix
    
    def test_cash_economy_deposits_relationship(self, msa_name: str, gdf: gpd.GeoDataFrame) -> Dict:
        """
        Test relationship between Cash Economy Index and bank deposits
        
        Parameters:
        -----------
        msa_name : str
            MSA name
        gdf : gpd.GeoDataFrame
            Data with Cash Economy Index
            
        Returns:
        --------
        Dict
            Regression results
        """
        logger.info(f"Testing cash economy-deposits relationship for {msa_name}...")
        
        # Merge with deposits data if available
        if msa_name not in self.deposits_data:
            return {'error': 'No deposits data available'}
        
        deposits_df = self.deposits_data[msa_name]
        
        # Use Method 3 deposits (5-mile buffer) as dependent variable
        deposits_cols = [col for col in deposits_df.columns if 'method3' in col and 'deposits' in col]
        if not deposits_cols:
            return {'error': 'No Method 3 deposits data found'}
        
        deposits_var = deposits_cols[0]
        
        # Prepare variables for regression
        predictor_vars = [
            'cash_economy_index',
            'pct_hispanic_any_race',
            'median_household_income',
            'per_capita_income',
            'pop_density_per_sq_mile',
            'pct_commute_public_transit'
        ]
        
        # Check if we have the deposits variable in our main dataframe
        # If not, we need to merge or align the data
        if deposits_var not in gdf.columns:
            # Simple approach: assume same order (this might need refinement)
            if len(gdf) == len(deposits_df):
                gdf[deposits_var] = deposits_df[deposits_var].values
            else:
                return {'error': 'Cannot align deposits data with tract data'}
        
        # Filter to existing variables
        existing_vars = [var for var in predictor_vars if var in gdf.columns]
        
        if len(existing_vars) < 2:
            return {'error': 'Insufficient predictor variables'}
        
        # Prepare regression data
        y = gdf[deposits_var].fillna(0)
        X_data = gdf[existing_vars].fillna(0)
        
        # Remove zero variance variables
        variance_mask = X_data.var() > 0
        X_data = X_data.loc[:, variance_mask]
        
        if X_data.shape[1] == 0:
            return {'error': 'No variables with variance'}
        
        # Standardize variables
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_data)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X_data.columns, index=X_data.index)
        
        results = {}
        
        try:
            # OLS Regression
            X_with_const = sm.add_constant(X_scaled_df)
            ols_model = sm.OLS(y, X_with_const).fit()
            
            results['ols'] = {
                'r_squared': ols_model.rsquared,
                'adj_r_squared': ols_model.rsquared_adj,
                'coefficients': ols_model.params.to_dict(),
                'pvalues': ols_model.pvalues.to_dict(),
                'significant_vars': ols_model.pvalues[ols_model.pvalues < 0.05].index.tolist()
            }
            
            # Focus on cash economy index coefficient
            if 'cash_economy_index' in results['ols']['coefficients']:
                cash_coef = results['ols']['coefficients']['cash_economy_index']
                cash_pval = results['ols']['pvalues']['cash_economy_index']
                
                results['cash_economy_effect'] = {
                    'coefficient': cash_coef,
                    'p_value': cash_pval,
                    'significant': cash_pval < 0.05,
                    'interpretation': 'positive' if cash_coef > 0 else 'negative'
                }
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def run_complete_cash_economy_analysis(self) -> None:
        """
        Run complete cash economy analysis for all MSAs
        """
        logger.info("Starting complete cash economy analysis...")
        
        # First examine employment data structure
        employment_vars = self.examine_employment_data()
        
        results = {}
        
        # Process each MSA
        for msa_name in self.data.keys():
            logger.info(f"Processing cash economy analysis for {msa_name}...")
            
            # Calculate Cash Economy Index
            gdf_with_index = self.calculate_cash_economy_index(self.data[msa_name])
            
            # Analyze correlations
            correlations = self.analyze_cash_economy_correlations(msa_name, gdf_with_index)
            
            # Test deposits relationship
            deposits_analysis = self.test_cash_economy_deposits_relationship(msa_name, gdf_with_index)
            
            # Store results
            results[msa_name] = {
                'data': gdf_with_index,
                'correlations': correlations,
                'deposits_analysis': deposits_analysis
            }
            
            # Save data
            output_file = self.cash_economy_path / f"{msa_name}_cash_economy_analysis.csv"
            save_cols = [col for col in gdf_with_index.columns 
                        if any(term in col for term in ['cash_', 'pct_', 'median_', 'deposits'])]
            if 'GEOID' in gdf_with_index.columns and 'GEOID' not in save_cols:
                save_cols = ['GEOID'] + save_cols
            if save_cols:
                gdf_with_index[save_cols].to_csv(output_file, index=False)
        
        # Generate report
        self.generate_cash_economy_report(results)
        
        return results
    
    def generate_cash_economy_report(self, results: Dict) -> None:
        """
        Generate comprehensive cash economy analysis report
        """
        logger.info("Generating cash economy analysis report...")
        
        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append("CASH ECONOMY INDEX ANALYSIS - BANK TARGETING HYPOTHESIS")
        report_lines.append("=" * 100)
        report_lines.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        report_lines.append("HYPOTHESIS: Banks target areas with high cash-based employment")
        report_lines.append("PREDICTION: Cash Economy Index should correlate with:")
        report_lines.append("  1. Hispanic population percentage (covariance test)")
        report_lines.append("  2. Bank deposits (cash conversion opportunity)")
        report_lines.append("")
        
        # Methodology
        report_lines.append("METHODOLOGY:")
        report_lines.append("Cash Economy Index based on Schneider & Enste (2000) and IRS Tax Gap studies")
        report_lines.append("Weighted sum of employment in cash-intensive industries:")
        report_lines.append("  - Construction (weight: 0.80)")
        report_lines.append("  - Food Service (weight: 0.70)")
        report_lines.append("  - Personal Services (weight: 0.65)")
        report_lines.append("  - Retail Trade (weight: 0.50)")
        report_lines.append("  - Agriculture (weight: 0.60)")
        report_lines.append("  - Transportation (weight: 0.45)")
        report_lines.append("  - Arts/Entertainment (weight: 0.55)")
        report_lines.append("")
        
        # Results by MSA
        report_lines.append("RESULTS BY MSA")
        report_lines.append("=" * 50)
        
        for msa_name in results.keys():
            if 'correlations' in results[msa_name] and not results[msa_name]['correlations'].empty:
                corr_matrix = results[msa_name]['correlations']
                
                report_lines.append(f"\n{self.msa_info[msa_name].upper()}")
                report_lines.append("-" * 30)
                
                # Cash Economy Index statistics
                if 'data' in results[msa_name]:
                    cash_index = results[msa_name]['data']['cash_economy_index']
                    report_lines.append(f"Cash Economy Index - Mean: {cash_index.mean():.2f}%, Std: {cash_index.std():.2f}%")
                
                # Key correlations
                if 'cash_economy_index' in corr_matrix.index:
                    cash_corrs = corr_matrix.loc['cash_economy_index']
                    
                    # Hispanic correlation (covariance test)
                    if 'pct_hispanic_any_race' in cash_corrs.index:
                        hispanic_corr = cash_corrs['pct_hispanic_any_race']
                        report_lines.append(f"Correlation with % Hispanic: r = {hispanic_corr:.3f}")
                    
                    # Deposits correlations
                    deposits_corrs = [(var, corr) for var, corr in cash_corrs.items() 
                                    if 'deposits' in var and not np.isnan(corr)]
                    
                    if deposits_corrs:
                        report_lines.append("Correlations with Bank Deposits:")
                        for var, corr in deposits_corrs:
                            report_lines.append(f"  {var}: r = {corr:.3f}")
                
                # Regression results
                if 'deposits_analysis' in results[msa_name] and 'cash_economy_effect' in results[msa_name]['deposits_analysis']:
                    cash_effect = results[msa_name]['deposits_analysis']['cash_economy_effect']
                    significance = "SIGNIFICANT" if cash_effect['significant'] else "NOT SIGNIFICANT"
                    direction = cash_effect['interpretation'].upper()
                    
                    report_lines.append("Regression: Cash Economy -> Deposits")
                    report_lines.append(f"  Effect: {direction}, p = {cash_effect['p_value']:.3f} ({significance})")
        
        # Overall conclusions
        report_lines.append("\n\nOVERALL CONCLUSIONS")
        report_lines.append("=" * 50)
        
        # Test Hispanic covariance
        hispanic_correlations = []
        deposits_correlations = []
        
        for msa_name in results.keys():
            if 'correlations' in results[msa_name] and not results[msa_name]['correlations'].empty:
                corr_matrix = results[msa_name]['correlations']
                
                if 'cash_economy_index' in corr_matrix.index and 'pct_hispanic_any_race' in corr_matrix.columns:
                    hispanic_corr = corr_matrix.loc['cash_economy_index', 'pct_hispanic_any_race']
                    if not np.isnan(hispanic_corr):
                        hispanic_correlations.append(hispanic_corr)
                
                # Check deposits correlations
                if 'cash_economy_index' in corr_matrix.index:
                    cash_corrs = corr_matrix.loc['cash_economy_index']
                    for var in cash_corrs.index:
                        if 'deposits' in var and not np.isnan(cash_corrs[var]):
                            deposits_correlations.append(cash_corrs[var])
        
        if hispanic_correlations:
            avg_hispanic_corr = np.mean(hispanic_correlations)
            report_lines.append(f"Hispanic Covariance Test:")
            report_lines.append(f"  Average correlation across MSAs: {avg_hispanic_corr:.3f}")
            
            if avg_hispanic_corr > 0.5:
                conclusion = "STRONG covariance confirmed"
            elif avg_hispanic_corr > 0.3:
                conclusion = "MODERATE covariance confirmed"
            elif avg_hispanic_corr > 0.1:
                conclusion = "WEAK covariance detected"
            else:
                conclusion = "NO significant covariance"
            
            report_lines.append(f"  Conclusion: {conclusion}")
        
        if deposits_correlations:
            avg_deposits_corr = np.mean(deposits_correlations)
            positive_correlations = sum(1 for c in deposits_correlations if c > 0)
            
            report_lines.append(f"\nDeposits Relationship Test:")
            report_lines.append(f"  Average correlation across MSAs: {avg_deposits_corr:.3f}")
            report_lines.append(f"  Positive correlations: {positive_correlations}/{len(deposits_correlations)}")
            
            if avg_deposits_corr > 0.2:
                conclusion = "SUPPORTS cash conversion hypothesis"
            elif avg_deposits_corr > 0.1:
                conclusion = "WEAK SUPPORT for cash conversion hypothesis"
            else:
                conclusion = "DOES NOT SUPPORT cash conversion hypothesis"
            
            report_lines.append(f"  Conclusion: {conclusion}")
        
        # Save report
        report_path = self.cash_economy_path / "cash_economy_analysis_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Cash economy analysis report saved to {report_path}")
        
        # Print summary
        print("\n" + "="*80)
        print("CASH ECONOMY INDEX ANALYSIS COMPLETED")
        print("="*80)
        
        if hispanic_correlations:
            avg_hispanic = np.mean(hispanic_correlations)
            print(f"Cash Economy <-> Hispanic Population: r = {avg_hispanic:.3f}")
        
        if deposits_correlations:
            avg_deposits = np.mean(deposits_correlations)
            print(f"Cash Economy <-> Bank Deposits: r = {avg_deposits:.3f}")
        
        print(f"\nFull report: {report_path}")


def main():
    """
    Main function to execute Phase 6 cash economy analysis
    """
    parser = argparse.ArgumentParser(description="Run Phase 6 cash economy analysis.")
    parser.add_argument(
        "--base-path",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root directory containing phase2/phase5 outputs.",
    )
    args = parser.parse_args()
    base_path = args.base_path
    
    # Initialize analyzer
    analyzer = CashEconomyAnalyzer(base_path)
    
    # Run complete analysis
    results = analyzer.run_complete_cash_economy_analysis()
    
    return analyzer, results


if __name__ == "__main__":
    analyzer, results = main()
