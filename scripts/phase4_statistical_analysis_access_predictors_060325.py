"""
Phase 4: Statistical Analysis of Demographic Predictors for Financial Accessibility
Testing which demographic variables best predict accessibility scores for banks and AFS

This script:
1. Creates normalized demographic variables (percentages, densities, etc.)
2. Tests correlations between demographics and accessibility measures
3. Runs regression models to identify key predictors
4. Compares patterns across MSAs and methods
5. Generates comprehensive statistical reports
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

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LassoCV
    from sklearn.ensemble import RandomForestRegressor
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import statsmodels.api as sm
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class TexasFinancialStatistics:
    """
    Class to perform statistical analysis of demographic predictors for financial accessibility
    """
    
    def __init__(self, base_path: str):
        """
        Initialize statistical analyzer
        
        Parameters:
        -----------
        base_path : str
            Base path to project directory
        """
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "phase2_outputs"
        self.stats_path = self.base_path / "phase4_statistics"
        self.stats_path.mkdir(exist_ok=True)
        
        # MSA names and display names
        self.msa_info = {
            'austin_msa': 'Austin',
            'dfw_msa': 'Dallas-Fort Worth', 
            'houston_msa': 'Houston',
            'san_antonio_msa': 'San Antonio'
        }
        
        # Load all MSA data
        self.data = {}
        self.analysis_data = {}
        self.load_all_msa_data()
        
        # Results storage
        self.correlation_results = {}
        self.regression_results = {}
        
    def load_all_msa_data(self) -> None:
        """
        Load accessibility results for all MSAs
        """
        logger.info("Loading Phase 2 results for statistical analysis...")
        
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
    
    def create_normalized_variables(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create normalized demographic variables (percentages, densities, etc.)
        
        Parameters:
        -----------
        gdf : gpd.GeoDataFrame
            GeoDataFrame with raw demographic data
            
        Returns:
        --------
        gpd.GeoDataFrame
            GeoDataFrame with additional normalized variables
        """
        result_gdf = gdf.copy()
        
        # Calculate area in square miles for density calculations
        if 'area_sq_miles' not in result_gdf.columns:
            # Calculate area in square meters, then convert to square miles
            result_gdf['area_sq_meters'] = result_gdf.geometry.area
            result_gdf['area_sq_miles'] = result_gdf['area_sq_meters'] / 2589988.11  # sq meters to sq miles
        
        # Population density
        total_pop = result_gdf['total_pop'].fillna(0)
        result_gdf['pop_density_per_sq_mile'] = np.where(
            result_gdf['area_sq_miles'] > 0,
            total_pop / result_gdf['area_sq_miles'],
            0
        )
        
        # Housing density
        total_housing = result_gdf['total_housing_units'].fillna(0)
        result_gdf['housing_density_per_sq_mile'] = np.where(
            result_gdf['area_sq_miles'] > 0,
            total_housing / result_gdf['area_sq_miles'],
            0
        )
        
        # Race/ethnicity percentages
        for race_var in ['white_alone', 'black_alone', 'other_race_alone', 
                        'two_or_more_races', 'hispanic_any_race']:
            if race_var in result_gdf.columns:
                pct_var = f'pct_{race_var}'
                result_gdf[pct_var] = np.where(
                    total_pop > 0,
                    (result_gdf[race_var].fillna(0) / total_pop) * 100,
                    0
                )
        
        # Age group percentages
        for age_var in ['pop_under_18', 'pop_18_24', 'pop_25_34', 'pop_35_44', 
                       'pop_45_64', 'pop_65_plus']:
            if age_var in result_gdf.columns:
                pct_var = f'pct_{age_var}'
                result_gdf[pct_var] = np.where(
                    total_pop > 0,
                    (result_gdf[age_var].fillna(0) / total_pop) * 100,
                    0
                )
        
        # Income bracket percentages
        total_households = result_gdf['total_households'].fillna(0)
        for income_var in ['income_less_10k', 'income_10k_15k', 'income_15k_25k',
                          'income_25k_35k', 'income_35k_50k', 'income_50k_75k',
                          'income_75k_100k', 'income_100k_150k', 'income_150k_200k',
                          'income_200k_plus']:
            if income_var in result_gdf.columns:
                pct_var = f'pct_{income_var}'
                result_gdf[pct_var] = np.where(
                    total_households > 0,
                    (result_gdf[income_var].fillna(0) / total_households) * 100,
                    0
                )
        
        # Transportation percentages
        total_commuters = (
            result_gdf['commute_drive_alone'].fillna(0) +
            result_gdf['commute_carpool'].fillna(0) +
            result_gdf['commute_public_transit'].fillna(0) +
            result_gdf['commute_walk'].fillna(0) +
            result_gdf['commute_other'].fillna(0)
        )
        
        for transport_var in ['commute_drive_alone', 'commute_carpool', 'commute_public_transit',
                             'commute_walk', 'commute_other']:
            if transport_var in result_gdf.columns:
                pct_var = f'pct_{transport_var}'
                result_gdf[pct_var] = np.where(
                    total_commuters > 0,
                    (result_gdf[transport_var].fillna(0) / total_commuters) * 100,
                    0
                )
        
        # Housing tenure percentages
        occupied_units = result_gdf['occupied_units'].fillna(0)
        
        # Estimate renter-occupied units (occupied - owner without mortgage approximation)
        if 'units_no_mortgage' in result_gdf.columns:
            # This is a rough approximation - ideally we'd have renter vs owner data
            owner_units = result_gdf['units_no_mortgage'].fillna(0)
            renter_estimate = np.maximum(0, occupied_units - owner_units)
            result_gdf['pct_renter_occupied'] = np.where(
                occupied_units > 0,
                (renter_estimate / occupied_units) * 100,
                0
            )
        
        # Vacancy rate
        if 'vacant_units' in result_gdf.columns:
            vacant_units = result_gdf['vacant_units'].fillna(0)
            result_gdf['pct_vacant'] = np.where(
                total_housing > 0,
                (vacant_units / total_housing) * 100,
                0
            )
        
        # Economic indicators
        # Poverty proxy: percentage with income < $25k
        if all(col in result_gdf.columns for col in ['pct_income_less_10k', 'pct_income_10k_15k', 'pct_income_15k_25k']):
            result_gdf['pct_low_income'] = (
                result_gdf['pct_income_less_10k'] + 
                result_gdf['pct_income_10k_15k'] + 
                result_gdf['pct_income_15k_25k']
            )
        
        # High income proxy: percentage with income > $100k
        if all(col in result_gdf.columns for col in ['pct_income_100k_150k', 'pct_income_150k_200k', 'pct_income_200k_plus']):
            result_gdf['pct_high_income'] = (
                result_gdf['pct_income_100k_150k'] + 
                result_gdf['pct_income_150k_200k'] + 
                result_gdf['pct_income_200k_plus']
            )
        
        # Employment rate (approximation)
        if 'total_emp' in result_gdf.columns:
            working_age_pop = (
                result_gdf['pop_18_24'].fillna(0) +
                result_gdf['pop_25_34'].fillna(0) +
                result_gdf['pop_35_44'].fillna(0) +
                result_gdf['pop_45_64'].fillna(0)
            )
            result_gdf['employment_rate'] = np.where(
                working_age_pop > 0,
                (result_gdf['total_emp'].fillna(0) / working_age_pop) * 100,
                0
            )
        
        return result_gdf
    
    def get_analysis_variables(self) -> Dict[str, List[str]]:
        """
        Define variable groups for analysis
        
        Returns:
        --------
        Dict[str, List[str]]
            Dictionary of variable groups
        """
        return {
            'demographic_density': [
                'pop_density_per_sq_mile',
                'housing_density_per_sq_mile'
            ],
            'race_ethnicity': [
                'pct_white_alone',
                'pct_black_alone', 
                'pct_hispanic_any_race',
                'pct_other_race_alone',
                'pct_two_or_more_races'
            ],
            'age_structure': [
                'pct_pop_under_18',
                'pct_pop_18_24',
                'pct_pop_25_34',
                'pct_pop_35_44',
                'pct_pop_45_64',
                'pct_pop_65_plus'
            ],
            'income_measures': [
                'median_household_income',
                'per_capita_income',
                'median_home_value',
                'pct_low_income',
                'pct_high_income'
            ],
            'transportation': [
                'pct_commute_drive_alone',
                'pct_commute_carpool',
                'pct_commute_public_transit',
                'pct_commute_walk',
                'pct_commute_other'
            ],
            'housing_characteristics': [
                'median_rent',
                'pct_renter_occupied',
                'pct_vacant'
            ],
            'economic_indicators': [
                'employment_rate'
            ]
        }
    
    def get_accessibility_variables(self, service_type: str) -> List[str]:
        """
        Get accessibility measure column names for a service type
        
        Parameters:
        -----------
        service_type : str
            'banks' or 'afs'
            
        Returns:
        --------
        List[str]
            List of accessibility measure column names
        """
        # Get columns from first available MSA
        first_msa = list(self.data.keys())[0]
        gdf = self.data[first_msa][service_type]
        
        accessibility_cols = []
        for col in gdf.columns:
            if service_type in col and ('method' in col or '2sfca' in col):
                accessibility_cols.append(col)
        
        return sorted(accessibility_cols)
    
    def prepare_analysis_data(self) -> None:
        """
        Prepare data for statistical analysis by creating normalized variables
        """
        logger.info("Preparing data for statistical analysis...")
        
        for msa_name in self.data.keys():
            # Process both banks and AFS data
            for service_type in ['banks', 'afs']:
                gdf = self.data[msa_name][service_type]
                
                # Create normalized variables
                gdf_normalized = self.create_normalized_variables(gdf)
                
                # Store in analysis_data
                if msa_name not in self.analysis_data:
                    self.analysis_data[msa_name] = {}
                
                self.analysis_data[msa_name][service_type] = gdf_normalized
        
        logger.info("Data preparation completed")
    
    def calculate_correlations(self, msa_name: str, service_type: str) -> pd.DataFrame:
        """
        Calculate correlations between demographic variables and accessibility measures
        
        Parameters:
        -----------
        msa_name : str
            MSA name
        service_type : str
            'banks' or 'afs'
            
        Returns:
        --------
        pd.DataFrame
            Correlation matrix
        """
        gdf = self.analysis_data[msa_name][service_type]
        
        # Get variables
        analysis_vars = self.get_analysis_variables()
        accessibility_vars = self.get_accessibility_variables(service_type)
        
        # Flatten analysis variables
        all_demo_vars = []
        for var_group in analysis_vars.values():
            all_demo_vars.extend(var_group)
        
        # Filter to existing columns
        existing_demo_vars = [var for var in all_demo_vars if var in gdf.columns]
        existing_access_vars = [var for var in accessibility_vars if var in gdf.columns]
        
        # Create correlation matrix
        all_vars = existing_demo_vars + existing_access_vars
        corr_data = gdf[all_vars].fillna(0)
        
        correlation_matrix = corr_data.corr()
        
        # Extract correlations between demographics and accessibility
        demo_access_corr = correlation_matrix.loc[existing_demo_vars, existing_access_vars]
        
        return demo_access_corr
    
    def run_regression_analysis(self, msa_name: str, service_type: str, 
                               accessibility_var: str) -> Dict:
        """
        Run regression analysis for a specific accessibility measure
        
        Parameters:
        -----------
        msa_name : str
            MSA name
        service_type : str
            'banks' or 'afs'
        accessibility_var : str
            Accessibility measure column name
            
        Returns:
        --------
        Dict
            Regression results
        """
        gdf = self.analysis_data[msa_name][service_type]
        
        # Get demographic variables
        analysis_vars = self.get_analysis_variables()
        all_demo_vars = []
        for var_group in analysis_vars.values():
            all_demo_vars.extend(var_group)
        
        # Filter to existing columns and remove highly correlated variables
        existing_vars = [var for var in all_demo_vars if var in gdf.columns]
        
        # Prepare data
        y = gdf[accessibility_var].fillna(0)
        X_data = gdf[existing_vars].fillna(0)
        
        # Remove variables with zero variance
        variance_mask = X_data.var() > 0
        X_data = X_data.loc[:, variance_mask]
        existing_vars = X_data.columns.tolist()
        
        if len(existing_vars) == 0:
            return {'error': 'No valid predictor variables'}
        
        # Check for multicollinearity and remove highly correlated variables
        correlation_matrix = X_data.corr().abs()
        upper_triangle = correlation_matrix.where(
            np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        )
        
        # Find highly correlated variables (>0.9)
        high_corr_vars = [column for column in upper_triangle.columns 
                         if any(upper_triangle[column] > 0.9)]
        
        # Remove highly correlated variables
        X_data_filtered = X_data.drop(columns=high_corr_vars)
        filtered_vars = X_data_filtered.columns.tolist()
        
        if len(filtered_vars) == 0:
            return {'error': 'No variables remaining after correlation filtering'}

        if not STATSMODELS_AVAILABLE:
            return {
                'error': (
                    'statsmodels not installed in active environment; '
                    'regression outputs skipped. Correlation outputs remain available.'
                )
            }
        
        X = X_data_filtered
        
        # Standardize variables
        if SKLEARN_AVAILABLE:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_scaled_df = pd.DataFrame(X_scaled, columns=filtered_vars, index=X.index)
        else:
            # Fallback z-score standardization when sklearn is unavailable
            X_scaled_df = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
            X_scaled_df = X_scaled_df.fillna(0)
            X_scaled = X_scaled_df.to_numpy()
        
        results = {}
        
        try:
            # 1. OLS Regression
            X_with_const = sm.add_constant(X_scaled_df)
            ols_model = sm.OLS(y, X_with_const).fit()
            
            results['ols'] = {
                'r_squared': ols_model.rsquared,
                'adj_r_squared': ols_model.rsquared_adj,
                'f_statistic': ols_model.fvalue,
                'f_pvalue': ols_model.f_pvalue,
                'coefficients': ols_model.params.to_dict(),
                'pvalues': ols_model.pvalues.to_dict(),
                'significant_vars': ols_model.pvalues[ols_model.pvalues < 0.05].index.tolist()
            }
            
            if SKLEARN_AVAILABLE:
                # 2. Lasso Regression (for variable selection)
                lasso = LassoCV(cv=5, random_state=42, max_iter=2000)
                lasso.fit(X_scaled, y)
                
                results['lasso'] = {
                    'alpha': lasso.alpha_,
                    'r_squared': lasso.score(X_scaled, y),
                    'selected_vars': [var for var, coef in zip(filtered_vars, lasso.coef_) if abs(coef) > 1e-6],
                    'coefficients': dict(zip(filtered_vars, lasso.coef_))
                }
                
                # 3. Random Forest (for feature importance)
                rf = RandomForestRegressor(n_estimators=100, random_state=42)
                rf.fit(X_scaled, y)
                
                results['random_forest'] = {
                    'r_squared': rf.score(X_scaled, y),
                    'feature_importance': dict(zip(filtered_vars, rf.feature_importances_)),
                    'top_features': sorted(zip(filtered_vars, rf.feature_importances_), 
                                         key=lambda x: x[1], reverse=True)[:10]
                }
            else:
                results['sklearn_unavailable'] = (
                    "sklearn not installed in active environment; "
                    "returned OLS-only regression output."
                )
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def analyze_all_msas(self) -> None:
        """
        Run complete statistical analysis for all MSAs and service types
        """
        logger.info("Running statistical analysis for all MSAs...")
        
        # Prepare data
        self.prepare_analysis_data()
        
        # Run correlations
        logger.info("Calculating correlations...")
        for msa_name in self.analysis_data.keys():
            for service_type in ['banks', 'afs']:
                logger.info(f"Processing correlations: {msa_name} - {service_type}")
                
                corr_matrix = self.calculate_correlations(msa_name, service_type)
                
                if msa_name not in self.correlation_results:
                    self.correlation_results[msa_name] = {}
                
                self.correlation_results[msa_name][service_type] = corr_matrix
        
        # Run regressions
        logger.info("Running regression analyses...")
        for msa_name in self.analysis_data.keys():
            for service_type in ['banks', 'afs']:
                accessibility_vars = self.get_accessibility_variables(service_type)
                
                for access_var in accessibility_vars:
                    logger.info(f"Regression: {msa_name} - {service_type} - {access_var}")
                    
                    regression_result = self.run_regression_analysis(msa_name, service_type, access_var)
                    
                    if msa_name not in self.regression_results:
                        self.regression_results[msa_name] = {}
                    if service_type not in self.regression_results[msa_name]:
                        self.regression_results[msa_name][service_type] = {}
                    
                    self.regression_results[msa_name][service_type][access_var] = regression_result
    
    def create_correlation_heatmaps(self) -> None:
        """
        Create correlation heatmaps for each MSA and service type
        """
        logger.info("Creating correlation heatmaps...")
        
        for msa_name in self.correlation_results.keys():
            for service_type in ['banks', 'afs']:
                corr_matrix = self.correlation_results[msa_name][service_type]
                
                # Create figure
                fig, ax = plt.subplots(figsize=(16, 12))
                
                # Create heatmap
                sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
                           fmt='.2f', ax=ax, cbar_kws={'label': 'Correlation Coefficient'})
                
                # Formatting
                ax.set_title(f'{self.msa_info[msa_name]} - {service_type.title()} Accessibility\n'
                           f'Correlation with Demographic Variables', 
                           fontsize=14, fontweight='bold')
                ax.set_xlabel('Accessibility Measures', fontweight='bold')
                ax.set_ylabel('Demographic Variables', fontweight='bold')
                
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                plt.tight_layout()
                
                # Save
                save_path = self.stats_path / f"correlation_heatmap_{msa_name}_{service_type}.png"
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
        
        logger.info("Correlation heatmaps saved")
    
    def generate_summary_report(self) -> None:
        """
        Generate comprehensive summary report of statistical findings
        """
        logger.info("Generating summary report...")
        
        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append("TEXAS FINANCIAL ACCESSIBILITY - PHASE 4 STATISTICAL ANALYSIS REPORT")
        report_lines.append("=" * 100)
        report_lines.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Summary of key findings
        report_lines.append("KEY FINDINGS SUMMARY")
        report_lines.append("-" * 50)
        
        # Analyze strongest correlations across all MSAs
        strongest_correlations = {}
        
        for msa_name in self.correlation_results.keys():
            for service_type in ['banks', 'afs']:
                corr_matrix = self.correlation_results[msa_name][service_type]
                
                # Find strongest correlations for each accessibility measure
                for access_col in corr_matrix.columns:
                    abs_corr = corr_matrix[access_col].abs()
                    strongest_var = abs_corr.idxmax()
                    strongest_corr = corr_matrix.loc[strongest_var, access_col]
                    
                    key = f"{service_type}_{access_col}"
                    if key not in strongest_correlations:
                        strongest_correlations[key] = []
                    
                    strongest_correlations[key].append({
                        'msa': msa_name,
                        'variable': strongest_var,
                        'correlation': strongest_corr
                    })
        
        # Report strongest correlations
        for key, correlations in strongest_correlations.items():
            report_lines.append(f"\n{key}:")
            for corr_info in correlations:
                report_lines.append(f"  {corr_info['msa']}: {corr_info['variable']} (r={corr_info['correlation']:.3f})")
        
        # Detailed MSA results
        report_lines.append("\n\nDETAILED RESULTS BY MSA")
        report_lines.append("=" * 50)
        
        for msa_name in self.correlation_results.keys():
            report_lines.append(f"\n{self.msa_info[msa_name].upper()}")
            report_lines.append("-" * 30)
            
            for service_type in ['banks', 'afs']:
                report_lines.append(f"\n{service_type.upper()} ACCESSIBILITY:")
                
                # Correlation summary
                corr_matrix = self.correlation_results[msa_name][service_type]
                
                # Top 5 strongest correlations across all methods
                all_correlations = []
                for access_col in corr_matrix.columns:
                    for demo_var in corr_matrix.index:
                        corr_val = corr_matrix.loc[demo_var, access_col]
                        if not np.isnan(corr_val):
                            all_correlations.append({
                                'method': access_col,
                                'variable': demo_var,
                                'correlation': corr_val
                            })
                
                # Sort by absolute correlation
                all_correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
                
                report_lines.append("  Top 5 Correlations:")
                for i, corr_info in enumerate(all_correlations[:5]):
                    report_lines.append(f"    {i+1}. {corr_info['variable']} with {corr_info['method']}: r={corr_info['correlation']:.3f}")
                
                # Regression summary (focus on 2SFCA method)
                sfca_methods = [col for col in corr_matrix.columns if '2sfca' in col or 'method5' in col]
                if sfca_methods and msa_name in self.regression_results:
                    if service_type in self.regression_results[msa_name]:
                        sfca_method = sfca_methods[0]
                        if sfca_method in self.regression_results[msa_name][service_type]:
                            reg_results = self.regression_results[msa_name][service_type][sfca_method]
                            
                            if 'ols' in reg_results:
                                ols_results = reg_results['ols']
                                report_lines.append(f"\n  2SFCA Regression Results:")
                                report_lines.append(f"    R-squared: {ols_results['r_squared']:.3f}")
                                report_lines.append(f"    Adjusted R-squared: {ols_results['adj_r_squared']:.3f}")
                                
                                if 'significant_vars' in ols_results and len(ols_results['significant_vars']) > 0:
                                    report_lines.append(f"    Significant predictors (p<0.05):")
                                    for var in ols_results['significant_vars'][:5]:  # Top 5
                                        if var != 'const':
                                            report_lines.append(f"      {var}")
        
        # Save report
        report_path = self.stats_path / "phase4_statistical_summary.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Summary report saved to {report_path}")
    
    def export_detailed_results(self) -> None:
        """
        Export detailed statistical results to CSV files
        """
        logger.info("Exporting detailed results...")
        
        # Export correlation matrices
        for msa_name in self.correlation_results.keys():
            for service_type in ['banks', 'afs']:
                corr_matrix = self.correlation_results[msa_name][service_type]
                
                csv_path = self.stats_path / f"correlations_{msa_name}_{service_type}.csv"
                corr_matrix.to_csv(csv_path)
        
        # Export regression summaries
        regression_summary = []
        
        for msa_name in self.regression_results.keys():
            for service_type in self.regression_results[msa_name].keys():
                for access_var in self.regression_results[msa_name][service_type].keys():
                    reg_results = self.regression_results[msa_name][service_type][access_var]
                    
                    if 'ols' in reg_results:
                        ols_results = reg_results['ols']
                        
                        regression_summary.append({
                            'MSA': msa_name,
                            'Service_Type': service_type,
                            'Accessibility_Measure': access_var,
                            'R_Squared': ols_results['r_squared'],
                            'Adj_R_Squared': ols_results['adj_r_squared'],
                            'F_Statistic': ols_results['f_statistic'],
                            'F_P_Value': ols_results['f_pvalue'],
                            'Num_Significant_Vars': len(ols_results['significant_vars'])
                        })
        
        if regression_summary:
            regression_df = pd.DataFrame(regression_summary)
            regression_path = self.stats_path / "regression_summary_all_msas.csv"
            regression_df.to_csv(regression_path, index=False)
        
        logger.info("Detailed results exported")
    
    def create_comparative_analysis(self) -> None:
        """
        Create comparative analysis across MSAs highlighting key differences
        """
        logger.info("Creating comparative analysis...")
        
        # Focus on 2SFCA results (most sophisticated method)
        comparison_data = []
        
        for msa_name in self.correlation_results.keys():
            for service_type in ['banks', 'afs']:
                corr_matrix = self.correlation_results[msa_name][service_type]
                
                # Find 2SFCA column
                sfca_cols = [col for col in corr_matrix.columns if '2sfca' in col or 'method5' in col]
                if sfca_cols:
                    sfca_col = sfca_cols[0]
                    
                    # Get correlations for key variables of interest
                    key_vars = [
                        'pct_hispanic_any_race',
                        'pct_black_alone', 
                        'pct_white_alone',
                        'pct_commute_public_transit',
                        'pct_renter_occupied',
                        'median_household_income',
                        'pct_low_income',
                        'pop_density_per_sq_mile'
                    ]
                    
                    for var in key_vars:
                        if var in corr_matrix.index:
                            corr_val = corr_matrix.loc[var, sfca_col]
                            if not np.isnan(corr_val):
                                comparison_data.append({
                                    'MSA': self.msa_info[msa_name],
                                    'Service_Type': service_type.title(),
                                    'Variable': var,
                                    'Correlation': corr_val
                                })
        
        # Create comparative visualization
        if comparison_data:
            comp_df = pd.DataFrame(comparison_data)
            
            # Create pivot table for heatmap
            pivot_df = comp_df.pivot_table(
                index=['Variable'], 
                columns=['MSA', 'Service_Type'], 
                values='Correlation'
            )
            
            # Create heatmap
            fig, ax = plt.subplots(figsize=(20, 10))
            
            sns.heatmap(pivot_df, annot=True, cmap='RdBu_r', center=0,
                       fmt='.2f', ax=ax, cbar_kws={'label': 'Correlation Coefficient'})
            
            ax.set_title('Comparative Analysis: Key Demographic Correlations with 2SFCA Accessibility\n'
                        'Across Texas MSAs', fontsize=16, fontweight='bold')
            ax.set_xlabel('MSA and Service Type', fontweight='bold')
            ax.set_ylabel('Demographic Variables', fontweight='bold')
            
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            # Save
            save_path = self.stats_path / "comparative_analysis_2sfca.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save data
            csv_path = self.stats_path / "comparative_analysis_2sfca.csv"
            comp_df.to_csv(csv_path, index=False)
        
        logger.info("Comparative analysis completed")
    
    def run_complete_analysis(self) -> None:
        """
        Run complete statistical analysis workflow
        """
        logger.info("Starting Phase 4 complete statistical analysis...")
        
        # Run all analyses
        self.analyze_all_msas()
        
        # Create visualizations
        self.create_correlation_heatmaps()
        
        # Generate reports
        self.generate_summary_report()
        
        # Export detailed results
        self.export_detailed_results()
        
        # Create comparative analysis
        self.create_comparative_analysis()
        
        logger.info("Phase 4 statistical analysis completed!")
        logger.info(f"All results saved to: {self.stats_path}")
        
        # Print quick summary
        print("\n" + "="*80)
        print("PHASE 4 STATISTICAL ANALYSIS COMPLETED")
        print("="*80)
        print(f"Analyzed {len(self.data)} MSAs with demographic predictors")
        print(f"Results saved to: {self.stats_path}")
        print("\nKey outputs:")
        print("- Correlation heatmaps for each MSA and service type")
        print("- Comprehensive statistical summary report")
        print("- Detailed correlation and regression results (CSV)")
        print("- Comparative analysis across all Texas MSAs")
        print("- Focus on Hispanic ethnicity, public transit, and rental housing")


def main():
    """
    Main function to execute Phase 4 statistical analysis
    """
    parser = argparse.ArgumentParser(description="Run Phase 4 statistical analysis.")
    parser.add_argument(
        "--base-path",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root directory containing phase2_outputs.",
    )
    args = parser.parse_args()

    base_path = args.base_path
    
    # Initialize statistical analyzer
    analyzer = TexasFinancialStatistics(base_path)
    
    # Run complete analysis
    analyzer.run_complete_analysis()
    
    return analyzer


if __name__ == "__main__":
    analyzer = main()
