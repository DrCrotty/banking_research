"""
Phase 2: Spatial Accessibility Measures for Texas Financial Accessibility Analysis
Replicating Pardue-Shelton (2024) methodology for Texas MSAs

This script implements all five spatial accessibility measures:
1. Points within polygons
2. Points within polygon buffers (0.25 mile)
3. Buffers around centroids (5 mile)
4. Travel time buffers (30 minutes)
5. Two-step floating catchment area (2SFCA)
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from shapely.geometry import Point
from scipy.spatial.distance import cdist
import warnings
from typing import List, Dict, Tuple, Optional
import logging
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class TexasSpatialAccessibility:
    """
    Class to implement all five spatial accessibility measures for financial services
    """
    
    def __init__(self, data_dict: Dict[str, gpd.GeoDataFrame], base_path: str):
        """
        Initialize with loaded data
        
        Parameters:
        -----------
        data_dict : Dict[str, gpd.GeoDataFrame]
            Dictionary of loaded datasets from Phase 1
        base_path : str
            Base path for saving outputs
        """
        self.data = data_dict
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "phase2_outputs"
        self.output_path.mkdir(exist_ok=True)
        
        # Define key demographic variables for analysis
        self.demographic_vars = {
            'race_ethnicity': [
                'white_alone', 'black_alone', 'other_race_alone', 
                'two_or_more_races', 'hispanic_any_race'
            ],
            'income_brackets': [
                'income_less_10k', 'income_10k_15k', 'income_15k_25k',
                'income_25k_35k', 'income_35k_50k', 'income_50k_75k',
                'income_75k_100k', 'income_100k_150k', 'income_150k_200k',
                'income_200k_plus'
            ],
            'income_measures': [
                'median_household_income', 'mean_household_income', 
                'per_capita_income', 'median_home_value'
            ],
            'transportation': [
                'commute_drive_alone', 'commute_carpool', 'commute_public_transit',
                'commute_walk', 'commute_other'
            ],
            'housing': [
                'total_households', 'occupied_units', 'vacant_units',
                'units_no_mortgage', 'median_rent'
            ],
            'population': [
                'total_pop', 'pop_under_18', 'pop_18_24', 'pop_25_34',
                'pop_35_44', 'pop_45_64', 'pop_65_plus'
            ]
        }
        
        # MSA names for processing
        self.msa_names = ['austin_msa', 'dfw_msa', 'houston_msa', 'san_antonio_msa']
        
        # Results storage
        self.results = {}
    
    def calculate_population_weighted_centroids(self, tracts_gdf: gpd.GeoDataFrame, 
                                               blockgroups_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Calculate population-weighted centroids for census tracts using block group data
        
        Parameters:
        -----------
        tracts_gdf : gpd.GeoDataFrame
            Census tracts data
        blockgroups_gdf : gpd.GeoDataFrame
            Census block groups data
            
        Returns:
        --------
        gpd.GeoDataFrame
            Tracts with population-weighted centroids
        """
        logger.info("Calculating population-weighted centroids...")
        
        tracts_with_centroids = tracts_gdf.copy()
        
        # Calculate geometric centroids first as fallback
        tracts_with_centroids['geometric_centroid'] = tracts_with_centroids.geometry.centroid
        
        weighted_centroids = []
        
        for idx, tract in tqdm(tracts_with_centroids.iterrows(), 
                              total=len(tracts_with_centroids),
                              desc="Computing weighted centroids"):
            
            # Get GEOID for tract (assuming it exists)
            tract_geoid = tract.get('GEOID', tract.get('geoid', tract.get('TRACTCE', '')))
            
            if tract_geoid:
                # Extract tract portion from GEOID (last 6 digits for tract)
                tract_code = tract_geoid[-6:] if len(str(tract_geoid)) >= 6 else str(tract_geoid)
                
                # Find block groups within this tract
                bg_mask = blockgroups_gdf['GEOID'].str.contains(tract_code, na=False)
                tract_blockgroups = blockgroups_gdf[bg_mask]
                
                if len(tract_blockgroups) > 0 and 'total_pop' in tract_blockgroups.columns:
                    # Calculate weighted centroid
                    total_pop = tract_blockgroups['total_pop'].sum()
                    
                    if total_pop > 0:
                        # Get centroids of block groups
                        bg_centroids = tract_blockgroups.geometry.centroid
                        
                        # Calculate weighted coordinates
                        weighted_x = (bg_centroids.x * tract_blockgroups['total_pop']).sum() / total_pop
                        weighted_y = (bg_centroids.y * tract_blockgroups['total_pop']).sum() / total_pop
                        
                        weighted_centroids.append(Point(weighted_x, weighted_y))
                    else:
                        # Fallback to geometric centroid
                        weighted_centroids.append(tract['geometric_centroid'])
                else:
                    # Fallback to geometric centroid
                    weighted_centroids.append(tract['geometric_centroid'])
            else:
                # Fallback to geometric centroid
                weighted_centroids.append(tract['geometric_centroid'])
        
        tracts_with_centroids['pop_weighted_centroid'] = weighted_centroids
        
        logger.info(f"Calculated population-weighted centroids for {len(tracts_with_centroids)} tracts")
        
        return tracts_with_centroids
    
    def method1_points_in_polygons(self, tracts_gdf: gpd.GeoDataFrame, 
                                  points_gdf: gpd.GeoDataFrame, 
                                  service_type: str) -> gpd.GeoDataFrame:
        """
        Method 1: Count points within tract polygons
        
        Parameters:
        -----------
        tracts_gdf : gpd.GeoDataFrame
            Census tracts
        points_gdf : gpd.GeoDataFrame
            Service locations (banks or AFS)
        service_type : str
            'banks' or 'afs'
            
        Returns:
        --------
        gpd.GeoDataFrame
            Tracts with service counts
        """
        logger.info(f"Method 1: Counting {service_type} within tract polygons...")
        
        result_gdf = tracts_gdf.copy()
        
        # Spatial join to count points in polygons
        joined = gpd.sjoin(points_gdf, tracts_gdf, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        
        # Add counts to result (fill missing with 0)
        result_gdf[f'{service_type}_count_method1'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 1 complete: {result_gdf[f'{service_type}_count_method1'].sum()} total {service_type}")
        
        return result_gdf
    
    def method2_polygon_buffers(self, tracts_gdf: gpd.GeoDataFrame, 
                               points_gdf: gpd.GeoDataFrame, 
                               service_type: str, buffer_distance: float = 402.34) -> gpd.GeoDataFrame:
        """
        Method 2: Count points within buffered tract polygons (0.25 mile = 402.34m)
        
        Parameters:
        -----------
        tracts_gdf : gpd.GeoDataFrame
            Census tracts
        points_gdf : gpd.GeoDataFrame
            Service locations
        service_type : str
            'banks' or 'afs'
        buffer_distance : float
            Buffer distance in meters (default: 0.25 mile)
            
        Returns:
        --------
        gpd.GeoDataFrame
            Tracts with service counts
        """
        logger.info(f"Method 2: Counting {service_type} within {buffer_distance}m buffered tracts...")
        
        result_gdf = tracts_gdf.copy()
        
        # Create buffered tracts
        buffered_tracts = tracts_gdf.copy()
        buffered_tracts.geometry = buffered_tracts.geometry.buffer(buffer_distance)
        
        # Spatial join to count points in buffered polygons
        joined = gpd.sjoin(points_gdf, buffered_tracts, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        
        # Add counts to result
        result_gdf[f'{service_type}_count_method2'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 2 complete: {result_gdf[f'{service_type}_count_method2'].sum()} total {service_type}")
        
        return result_gdf
    
    def method3_centroid_buffers(self, tracts_gdf: gpd.GeoDataFrame, 
                                points_gdf: gpd.GeoDataFrame, 
                                service_type: str, buffer_distance: float = 8046.72) -> gpd.GeoDataFrame:
        """
        Method 3: Count points within distance buffer of population-weighted centroids (5 miles = 8046.72m)
        
        Parameters:
        -----------
        tracts_gdf : gpd.GeoDataFrame
            Census tracts with population-weighted centroids
        points_gdf : gpd.GeoDataFrame
            Service locations
        service_type : str
            'banks' or 'afs'
        buffer_distance : float
            Buffer distance in meters (default: 5 miles)
            
        Returns:
        --------
        gpd.GeoDataFrame
            Tracts with service counts
        """
        logger.info(f"Method 3: Counting {service_type} within {buffer_distance}m of tract centroids...")
        
        result_gdf = tracts_gdf.copy()
        
        # Create GeoDataFrame of centroids
        centroids_gdf = gpd.GeoDataFrame(
            tracts_gdf.drop(columns=['geometry']),
            geometry=tracts_gdf['pop_weighted_centroid'],
            crs=tracts_gdf.crs
        )
        
        # Buffer centroids
        buffered_centroids = centroids_gdf.copy()
        buffered_centroids.geometry = buffered_centroids.geometry.buffer(buffer_distance)
        
        # Spatial join
        joined = gpd.sjoin(points_gdf, buffered_centroids, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        
        # Add counts to result
        result_gdf[f'{service_type}_count_method3'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 3 complete: {result_gdf[f'{service_type}_count_method3'].sum()} total {service_type}")
        
        return result_gdf
    
    def method4_travel_time_buffers(self, tracts_gdf: gpd.GeoDataFrame, 
                                   points_gdf: gpd.GeoDataFrame, 
                                   service_type: str, travel_time_minutes: int = 30) -> gpd.GeoDataFrame:
        """
        Method 4: Count points within travel time buffer (simplified as expanded distance buffer)
        Note: True travel time requires road network data. Using distance proxy based on average speed.
        
        Parameters:
        -----------
        tracts_gdf : gpd.GeoDataFrame
            Census tracts with centroids
        points_gdf : gpd.GeoDataFrame
            Service locations
        service_type : str
            'banks' or 'afs'
        travel_time_minutes : int
            Travel time in minutes (default: 30)
            
        Returns:
        --------
        gpd.GeoDataFrame
            Tracts with service counts
        """
        logger.info(f"Method 4: Counting {service_type} within {travel_time_minutes}-minute travel time...")
        
        # Convert travel time to approximate distance
        # Assuming average speed of 35 mph in urban areas
        avg_speed_mph = 35
        distance_miles = (travel_time_minutes / 60) * avg_speed_mph
        distance_meters = distance_miles * 1609.34  # Convert to meters
        
        logger.info(f"Using {distance_meters:.0f}m buffer as proxy for {travel_time_minutes}-minute travel time")
        
        result_gdf = tracts_gdf.copy()
        
        # Create GeoDataFrame of centroids
        centroids_gdf = gpd.GeoDataFrame(
            tracts_gdf.drop(columns=['geometry']),
            geometry=tracts_gdf['pop_weighted_centroid'],
            crs=tracts_gdf.crs
        )
        
        # Buffer centroids with travel time distance
        buffered_centroids = centroids_gdf.copy()
        buffered_centroids.geometry = buffered_centroids.geometry.buffer(distance_meters)
        
        # Spatial join
        joined = gpd.sjoin(points_gdf, buffered_centroids, how='inner', predicate='within')
        
        # Count services per tract
        service_counts = joined.groupby(joined.index_right).size()
        
        # Add counts to result
        result_gdf[f'{service_type}_count_method4'] = service_counts.reindex(result_gdf.index, fill_value=0)
        
        logger.info(f"Method 4 complete: {result_gdf[f'{service_type}_count_method4'].sum()} total {service_type}")
        
        return result_gdf
    
    def distance_decay_function(self, distance: np.ndarray, max_distance: float) -> np.ndarray:
        """
        Calculate distance decay weights using negative exponential function
        
        Parameters:
        -----------
        distance : np.ndarray
            Distances in meters
        max_distance : float
            Maximum distance for catchment
            
        Returns:
        --------
        np.ndarray
            Distance decay weights
        """
        # Negative exponential decay: w = exp(-β * d)
        # β chosen so weight = 0.1 at max_distance
        beta = -np.log(0.1) / max_distance
        weights = np.exp(-beta * distance)
        return weights
    
    def method5_2sfca(self, tracts_gdf: gpd.GeoDataFrame, 
                     points_gdf: gpd.GeoDataFrame, 
                     service_type: str, travel_time_minutes: int = 30) -> gpd.GeoDataFrame:
        """
        Method 5: Two-Step Floating Catchment Area (2SFCA)
        
        Parameters:
        -----------
        tracts_gdf : gpd.GeoDataFrame
            Census tracts with centroids and population
        points_gdf : gpd.GeoDataFrame
            Service locations
        service_type : str
            'banks' or 'afs'
        travel_time_minutes : int
            Travel time threshold in minutes
            
        Returns:
        --------
        gpd.GeoDataFrame
            Tracts with 2SFCA accessibility scores
        """
        logger.info(f"Method 5: Computing 2SFCA accessibility for {service_type}...")
        
        # Convert travel time to distance (same as Method 4)
        avg_speed_mph = 35
        distance_miles = (travel_time_minutes / 60) * avg_speed_mph
        max_distance = distance_miles * 1609.34  # Convert to meters
        
        result_gdf = tracts_gdf.copy()
        
        # Get centroids and population
        tract_coords = np.array([[pt.x, pt.y] for pt in tracts_gdf['pop_weighted_centroid']])
        service_coords = np.array([[pt.x, pt.y] for pt in points_gdf.geometry])
        tract_pop = tracts_gdf['total_pop'].fillna(0).values
        
        # Step 1: Calculate service-to-population ratios for each service location
        logger.info("Step 1: Computing service-to-population ratios...")
        service_ratios = np.zeros(len(points_gdf))
        
        for j, service_coord in enumerate(tqdm(service_coords, desc="Computing service ratios")):
            # Calculate distances from service j to all tract centroids
            distances = cdist([service_coord], tract_coords)[0]
            
            # Find tracts within catchment
            within_catchment = distances <= max_distance
            
            if within_catchment.any():
                # Calculate distance decay weights
                catchment_distances = distances[within_catchment]
                weights = self.distance_decay_function(catchment_distances, max_distance)
                
                # Calculate weighted population served
                weighted_pop = np.sum(weights * tract_pop[within_catchment])
                
                # Service ratio (services per 10,000 people)
                if weighted_pop > 0:
                    service_ratios[j] = 10000 / weighted_pop
        
        # Step 2: Calculate accessibility for each tract
        logger.info("Step 2: Computing tract accessibility scores...")
        accessibility_scores = np.zeros(len(tracts_gdf))
        
        for i, tract_coord in enumerate(tqdm(tract_coords, desc="Computing accessibility")):
            # Calculate distances from tract i to all services
            distances = cdist([tract_coord], service_coords)[0]
            
            # Find services within catchment
            within_catchment = distances <= max_distance
            
            if within_catchment.any():
                # Calculate distance decay weights
                catchment_distances = distances[within_catchment]
                weights = self.distance_decay_function(catchment_distances, max_distance)
                
                # Sum weighted service ratios
                weighted_ratios = weights * service_ratios[within_catchment]
                accessibility_scores[i] = np.sum(weighted_ratios)
        
        # Add accessibility scores to result
        result_gdf[f'{service_type}_2sfca_method5'] = accessibility_scores
        
        logger.info(f"Method 5 complete: Mean accessibility = {np.mean(accessibility_scores):.2f}")
        
        return result_gdf
    
    def process_msa(self, msa_name: str) -> Dict[str, gpd.GeoDataFrame]:
        """
        Process all five methods for a single MSA
        
        Parameters:
        -----------
        msa_name : str
            Name of MSA to process
            
        Returns:
        --------
        Dict[str, gpd.GeoDataFrame]
            Results for banks and AFS
        """
        logger.info(f"Processing {msa_name.upper()}...")
        
        # Get MSA boundary
        msa_boundary = self.data[msa_name]
        
        # Clip census tracts to MSA
        tracts_clipped = gpd.clip(self.data['census_tracts'], msa_boundary)
        blockgroups_clipped = gpd.clip(self.data['census_blockgroups'], msa_boundary)
        
        # Clip service locations to MSA (with buffer for edge effects)
        msa_buffered = msa_boundary.copy()
        msa_buffered.geometry = msa_buffered.geometry.buffer(20000)  # 20km buffer
        
        banks_clipped = gpd.clip(self.data['traditional_banks'], msa_buffered)
        afs_clipped = gpd.clip(self.data['afs_locations'], msa_buffered)
        
        logger.info(f"{msa_name}: {len(tracts_clipped)} tracts, {len(banks_clipped)} banks, {len(afs_clipped)} AFS")
        
        # Calculate population-weighted centroids
        tracts_with_centroids = self.calculate_population_weighted_centroids(
            tracts_clipped, blockgroups_clipped
        )
        
        # Add rental percentage calculation
        tracts_with_centroids['total_housing_units'] = tracts_with_centroids['total_housing_units'].fillna(0)
        tracts_with_centroids['occupied_units'] = tracts_with_centroids['occupied_units'].fillna(0)
        
        # Calculate percent renters (occupied units - units with no mortgage approximates renters)
        owner_units = tracts_with_centroids['units_no_mortgage'].fillna(0)
        occupied = tracts_with_centroids['occupied_units']
        tracts_with_centroids['pct_renters'] = np.where(
            occupied > 0, 
            np.maximum(0, (occupied - owner_units) / occupied * 100),
            0
        )
        
        # Process each service type
        results = {}
        
        for service_type, service_data in [('banks', banks_clipped), ('afs', afs_clipped)]:
            logger.info(f"Processing {service_type} for {msa_name}...")
            
            # Apply all five methods
            result_gdf = tracts_with_centroids.copy()
            
            # Method 1: Points in polygons
            result_gdf = self.method1_points_in_polygons(result_gdf, service_data, service_type)
            
            # Method 2: Polygon buffers
            result_gdf = self.method2_polygon_buffers(result_gdf, service_data, service_type)
            
            # Method 3: Centroid buffers
            result_gdf = self.method3_centroid_buffers(result_gdf, service_data, service_type)
            
            # Method 4: Travel time buffers
            result_gdf = self.method4_travel_time_buffers(result_gdf, service_data, service_type)
            
            # Method 5: 2SFCA
            result_gdf = self.method5_2sfca(result_gdf, service_data, service_type)
            
            results[service_type] = result_gdf
        
        return results
    
    def add_percentage_variables(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Calculate percentage variables for demographic analysis
        
        Parameters:
        -----------
        gdf : gpd.GeoDataFrame
            GeoDataFrame with raw counts
            
        Returns:
        --------
        gpd.GeoDataFrame
            GeoDataFrame with percentage variables added
        """
        result_gdf = gdf.copy()
        
        # Calculate race/ethnicity percentages
        total_pop = result_gdf['total_pop'].fillna(0)
        for var in self.demographic_vars['race_ethnicity']:
            if var in result_gdf.columns:
                pct_var = f'pct_{var}'
                result_gdf[pct_var] = np.where(
                    total_pop > 0,
                    (result_gdf[var].fillna(0) / total_pop) * 100,
                    0
                )
        
        # Calculate income bracket percentages
        total_households = result_gdf['total_households'].fillna(0)
        for var in self.demographic_vars['income_brackets']:
            if var in result_gdf.columns:
                pct_var = f'pct_{var}'
                result_gdf[pct_var] = np.where(
                    total_households > 0,
                    (result_gdf[var].fillna(0) / total_households) * 100,
                    0
                )
        
        # Calculate transportation percentages
        total_commuters = (
            result_gdf['commute_drive_alone'].fillna(0) +
            result_gdf['commute_carpool'].fillna(0) +
            result_gdf['commute_public_transit'].fillna(0) +
            result_gdf['commute_walk'].fillna(0) +
            result_gdf['commute_other'].fillna(0)
        )
        
        for var in self.demographic_vars['transportation']:
            if var in result_gdf.columns:
                pct_var = f'pct_{var}'
                result_gdf[pct_var] = np.where(
                    total_commuters > 0,
                    (result_gdf[var].fillna(0) / total_commuters) * 100,
                    0
                )
        
        return result_gdf
    
    def save_results(self, msa_results: Dict[str, Dict[str, gpd.GeoDataFrame]], msa_name: str) -> None:
        """
        Save results for an MSA
        
        Parameters:
        -----------
        msa_results : Dict[str, Dict[str, gpd.GeoDataFrame]]
            Results dictionary
        msa_name : str
            MSA name
        """
        msa_output_path = self.output_path / msa_name
        msa_output_path.mkdir(exist_ok=True)
        
        for service_type, gdf in msa_results.items():
            # Add percentage variables
            gdf_with_pcts = self.add_percentage_variables(gdf)
            
            # Handle multiple geometry columns for saving
            gdf_for_save = gdf_with_pcts.copy()
            
            # Convert additional geometry columns to WKT format
            geometry_cols = []
            for col in gdf_for_save.columns:
                if col != 'geometry' and hasattr(gdf_for_save[col], 'geom_type'):
                    try:
                        # Convert geometry column to WKT string
                        gdf_for_save[f'{col}_wkt'] = gdf_for_save[col].to_wkt()
                        geometry_cols.append(col)
                    except:
                        # If conversion fails, just drop the column
                        geometry_cols.append(col)
            
            # Drop the original geometry columns (keep only main 'geometry')
            gdf_for_save = gdf_for_save.drop(columns=geometry_cols)
            
            # Save as GeoJSON
            geojson_path = msa_output_path / f"{msa_name}_{service_type}_accessibility.geojson"
            gdf_for_save.to_file(geojson_path, driver='GeoJSON')
            
            # Save key variables as CSV
            csv_vars = []
            
            # Add accessibility measures
            method_cols = [col for col in gdf_with_pcts.columns if service_type in col and ('method' in col or '2sfca' in col)]
            csv_vars.extend(method_cols)
            
            # Add demographic variables
            csv_vars.extend(['GEOID', 'total_pop', 'total_households'])
            csv_vars.extend([col for col in gdf_with_pcts.columns if col.startswith('pct_')])
            csv_vars.extend(self.demographic_vars['income_measures'])
            csv_vars.extend(['median_rent', 'pct_renters'])
            
            # Add WKT geometry columns to CSV
            wkt_cols = [col for col in gdf_for_save.columns if col.endswith('_wkt')]
            csv_vars.extend(wkt_cols)
            
            # Filter to existing columns
            csv_vars = [var for var in csv_vars if var in gdf_for_save.columns]
            
            csv_path = msa_output_path / f"{msa_name}_{service_type}_accessibility.csv"
            gdf_for_save[csv_vars].to_csv(csv_path, index=False)
        
        logger.info(f"Results saved for {msa_name}")
    
    def run_all_msas(self) -> Dict[str, Dict[str, gpd.GeoDataFrame]]:
        """
        Run all five accessibility methods for all MSAs
        
        Returns:
        --------
        Dict[str, Dict[str, gpd.GeoDataFrame]]
            Complete results for all MSAs
        """
        all_results = {}
        
        for msa_name in self.msa_names:
            logger.info(f"Starting analysis for {msa_name}")
            
            try:
                msa_results = self.process_msa(msa_name)
                all_results[msa_name] = msa_results
                
                # Save results
                self.save_results(msa_results, msa_name)
                
            except Exception as e:
                logger.error(f"Error processing {msa_name}: {str(e)}")
                continue
        
        # Save summary report
        self.generate_summary_report(all_results)
        
        return all_results

    def generate_summary_report(self, all_results: Dict[str, Dict[str, gpd.GeoDataFrame]]) -> None:
        """
        Generate comprehensive summary report comparing all MSAs
        
        Parameters:
        -----------
        all_results : Dict[str, Dict[str, gpd.GeoDataFrame]]
            Complete results for all MSAs
        """
        logger.info("Generating summary report...")
        
        summary_lines = []
        summary_lines.append("=" * 100)
        summary_lines.append("TEXAS FINANCIAL ACCESSIBILITY - PHASE 2 SUMMARY REPORT")
        summary_lines.append("=" * 100)
        summary_lines.append(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append("")
        
        # Overall statistics
        summary_lines.append("OVERALL STATISTICS BY MSA")
        summary_lines.append("-" * 50)
        
        for msa_name, msa_data in all_results.items():
            summary_lines.append(f"\n{msa_name.upper().replace('_', ' ')}")
            summary_lines.append("-" * 30)
            
            for service_type in ['banks', 'afs']:
                if service_type in msa_data:
                    gdf = msa_data[service_type]
                    
                    # Get method columns
                    method_cols = [col for col in gdf.columns if service_type in col and ('method' in col or '2sfca' in col)]
                    
                    summary_lines.append(f"\n{service_type.upper()} - {len(gdf)} census tracts:")
                    
                    for col in sorted(method_cols):
                        values = gdf[col].fillna(0)
                        summary_lines.append(f"  {col}: Mean={values.mean():.2f}, Max={values.max():.0f}")
        
        # Save summary
        summary_path = self.output_path / "phase2_summary_report.txt"
        with open(summary_path, 'w') as f:
            f.write('\n'.join(summary_lines))
        
        logger.info(f"Summary report saved to {summary_path}")


def main():
    """
    Main function to execute Phase 2 spatial accessibility analysis
    """
    parser = argparse.ArgumentParser(description="Run Phase 2 spatial accessibility analysis.")
    parser.add_argument(
        "--base-path",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root directory containing inputs/ and outputs.",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "config" / "project_config.yml"),
        help="Path to project config file.",
    )
    parser.add_argument(
        "--prefer-cleaned-banks",
        action="store_true",
        help="Prefer banks_cleaned_file from config when available.",
    )
    args = parser.parse_args()

    # Base path
    base_path = args.base_path
    
    # Load data from Phase 1 (you'll need to run Phase 1 first or load saved data)
    logger.info("Loading data from Phase 1...")
    
    try:
        # Load data using the Phase 1 loader
        from phase1_dataloading_cleaning_060325 import TexasFinancialDataLoader
        
        loader = TexasFinancialDataLoader(
            base_path=base_path,
            config_path=args.config,
            prefer_cleaned_banks=args.prefer_cleaned_banks,
        )
        data = loader.load_all_data()
        
        if not data:
            logger.error("No data loaded. Please run Phase 1 first.")
            return
        
        # Standardize CRS
        loader.standardize_crs()
        
        # Initialize spatial accessibility analyzer
        analyzer = TexasSpatialAccessibility(data, base_path)
        
        # Run analysis for all MSAs
        logger.info("Starting spatial accessibility analysis for all MSAs...")
        results = analyzer.run_all_msas()
        
        logger.info("Phase 2 completed successfully!")
        logger.info(f"Results saved to: {analyzer.output_path}")
        
        # Generate quick summary statistics
        total_tracts = sum(len(msa_results['banks']) for msa_results in results.values())
        logger.info(f"Processed {total_tracts} census tracts across {len(results)} MSAs")
        
        return analyzer, results
        
    except ImportError:
        logger.error("Could not import Phase 1 module. Please ensure phase1_dataloading_cleaning_060325.py is available.")
        return None, None
    except Exception as e:
        logger.error(f"Error in Phase 2 analysis: {str(e)}")
        return None, None


if __name__ == "__main__":
    analyzer, results = main()
