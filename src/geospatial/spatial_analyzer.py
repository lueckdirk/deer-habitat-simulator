"""
Spatial Analysis Module

Provides spatial analysis capabilities for deer habitat assessment including
connectivity analysis, edge effects, fragmentation metrics, and carrying capacity calculations.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
import networkx as nx
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path

from ..utils.logger import get_logger

logger = get_logger(__name__)


class SpatialAnalyzer:
    """
    Performs spatial analysis on habitat data for deer population modeling.
    
    Includes connectivity analysis, fragmentation assessment, and carrying capacity calculations.
    """
    
    def __init__(self):
        self.deer_home_range_acres = 640  # Typical white-tailed deer home range
        self.max_dispersal_distance_m = 5000  # Maximum dispersal distance in meters
        self.edge_effect_distance_m = 100  # Distance for edge effects
        
    def calculate_carrying_capacity(self, 
                                  gdf: gpd.GeoDataFrame,
                                  forage_yields: Dict[str, float],
                                  daily_consumption: float = 8.0) -> Dict[str, Union[float, Dict]]:
        """
        Calculate carrying capacity based on habitat areas and forage production.
        
        Args:
            gdf: Classified habitat GeoDataFrame
            forage_yields: Forage yield per habitat type (lbs/acre/year)
            daily_consumption: Daily forage consumption per deer (lbs)
            
        Returns:
            Dictionary with carrying capacity metrics
        """
        if 'habitat_type' not in gdf.columns or 'area_acres' not in gdf.columns:
            raise ValueError("GeoDataFrame must have habitat_type and area_acres columns")
        
        annual_consumption = daily_consumption * 365
        
        # Calculate forage production by habitat type
        habitat_summary = gdf.groupby('habitat_type').agg({
            'area_acres': 'sum',
            'effective_area': 'sum' if 'effective_area' in gdf.columns else 'sum'
        }).round(2)
        
        total_forage_production = 0
        habitat_contributions = {}
        
        for habitat_type, row in habitat_summary.iterrows():
            if habitat_type in forage_yields:
                area = row['area_acres']
                yield_per_acre = forage_yields[habitat_type]
                forage_production = area * yield_per_acre
                total_forage_production += forage_production
                
                habitat_contributions[habitat_type] = {
                    'area_acres': area,
                    'yield_lbs_per_acre': yield_per_acre,
                    'total_production_lbs': forage_production,
                    'deer_supported': forage_production / annual_consumption
                }
        
        base_carrying_capacity = total_forage_production / annual_consumption
        
        # Apply spatial adjustments
        fragmentation_factor = self._calculate_fragmentation_factor(gdf)
        connectivity_factor = self._calculate_connectivity_factor(gdf)
        
        # Adjusted carrying capacity accounts for spatial factors
        adjusted_k = base_carrying_capacity * fragmentation_factor * connectivity_factor
        
        return {
            'base_carrying_capacity': round(base_carrying_capacity, 1),
            'adjusted_carrying_capacity': round(adjusted_k, 1),
            'fragmentation_factor': round(fragmentation_factor, 3),
            'connectivity_factor': round(connectivity_factor, 3),
            'total_forage_production_lbs': round(total_forage_production, 0),
            'habitat_contributions': habitat_contributions,
            'spatial_summary': self._get_spatial_summary(gdf)
        }
    
    def analyze_connectivity(self, gdf: gpd.GeoDataFrame) -> Dict[str, Union[float, List]]:
        """
        Analyze habitat connectivity for deer movement.
        
        Args:
            gdf: Habitat GeoDataFrame
            
        Returns:
            Dictionary with connectivity metrics
        """
        # Calculate centroid distances
        centroids = gdf.geometry.centroid
        coords = np.array([[point.x, point.y] for point in centroids])
        
        # Convert to projected CRS for distance calculations
        if gdf.crs.is_geographic:
            gdf_proj = gdf.to_crs('EPSG:3857')  # Web Mercator
            centroids_proj = gdf_proj.geometry.centroid
            coords_proj = np.array([[point.x, point.y] for point in centroids_proj])
        else:
            coords_proj = coords
        
        # Calculate distance matrix
        distance_matrix = cdist(coords_proj, coords_proj)
        
        # Create connectivity graph
        G = nx.Graph()
        
        for i in range(len(gdf)):
            G.add_node(i, habitat_type=gdf.iloc[i]['habitat_type'], 
                      area=gdf.iloc[i]['area_acres'])
        
        # Add edges for connected habitats (within dispersal distance)
        for i in range(len(gdf)):
            for j in range(i + 1, len(gdf)):
                distance = distance_matrix[i, j]
                if distance <= self.max_dispersal_distance_m:
                    G.add_edge(i, j, distance=distance)
        
        # Calculate connectivity metrics
        num_components = nx.number_connected_components(G)
        largest_component_size = len(max(nx.connected_components(G), key=len)) if G.nodes else 0
        
        # Average clustering coefficient
        clustering = nx.average_clustering(G) if G.nodes else 0
        
        # Identify isolated patches
        isolated_patches = [node for node in G.nodes() if G.degree(node) == 0]
        
        return {
            'total_patches': len(gdf),
            'connected_components': num_components,
            'largest_component_size': largest_component_size,
            'connectivity_ratio': largest_component_size / len(gdf) if len(gdf) > 0 else 0,
            'average_clustering': round(clustering, 3),
            'isolated_patches': len(isolated_patches),
            'average_patch_distance': round(np.mean(distance_matrix[distance_matrix > 0]), 1) if distance_matrix.size > 1 else 0
        }
    
    def calculate_fragmentation_metrics(self, gdf: gpd.GeoDataFrame) -> Dict[str, float]:
        """
        Calculate landscape fragmentation metrics.
        
        Args:
            gdf: Habitat GeoDataFrame
            
        Returns:
            Dictionary with fragmentation metrics
        """
        # Basic area statistics
        areas = gdf['area_acres']
        total_area = areas.sum()
        
        # Patch density
        patch_density = len(gdf) / total_area if total_area > 0 else 0
        
        # Mean patch size
        mean_patch_size = areas.mean()
        
        # Patch size standard deviation
        patch_size_cv = areas.std() / areas.mean() if areas.mean() > 0 else 0
        
        # Largest patch index
        largest_patch_index = areas.max() / total_area if total_area > 0 else 0
        
        # Edge density (simplified - assumes rectangular patches)
        edge_density = 0
        if len(gdf) > 0:
            perimeters = gdf.geometry.to_crs('EPSG:3857').length  # Perimeter in meters
            edge_density = perimeters.sum() / (total_area * 4047)  # m per acre
        
        # Simpson's diversity index for habitat types
        habitat_counts = gdf['habitat_type'].value_counts()
        habitat_props = habitat_counts / len(gdf)
        simpson_diversity = 1 - (habitat_props ** 2).sum()
        
        return {
            'patch_density': round(patch_density, 4),
            'mean_patch_size': round(mean_patch_size, 2),
            'patch_size_cv': round(patch_size_cv, 3),
            'largest_patch_index': round(largest_patch_index, 3),
            'edge_density_m_per_acre': round(edge_density, 2),
            'habitat_diversity': round(simpson_diversity, 3),
            'total_patches': len(gdf),
            'total_area_acres': round(total_area, 2)
        }
    
    def identify_core_habitat(self, gdf: gpd.GeoDataFrame, 
                            buffer_distance_m: float = None) -> gpd.GeoDataFrame:
        """
        Identify core habitat areas (interior areas away from edges).
        
        Args:
            gdf: Habitat GeoDataFrame
            buffer_distance_m: Buffer distance for edge effects (default uses class setting)
            
        Returns:
            GeoDataFrame with core habitat areas
        """
        if buffer_distance_m is None:
            buffer_distance_m = self.edge_effect_distance_m
        
        gdf_buffered = gdf.copy()
        
        # Convert to projected CRS for accurate buffering
        if gdf.crs.is_geographic:
            gdf_buffered = gdf_buffered.to_crs('EPSG:3857')
        
        # Calculate core areas (negative buffer)
        gdf_buffered['core_geometry'] = gdf_buffered.geometry.buffer(-buffer_distance_m)
        
        # Remove empty geometries
        gdf_buffered = gdf_buffered[~gdf_buffered['core_geometry'].is_empty].copy()
        
        # Calculate core areas
        gdf_buffered['core_area_acres'] = gdf_buffered['core_geometry'].area / 4047
        
        # Convert back to original CRS
        if gdf.crs.is_geographic:
            gdf_buffered = gdf_buffered.to_crs(gdf.crs)
        
        return gdf_buffered
    
    def analyze_habitat_clusters(self, gdf: gpd.GeoDataFrame, 
                               eps_meters: float = 500) -> Dict[str, Union[int, List]]:
        """
        Identify habitat clusters using spatial clustering.
        
        Args:
            gdf: Habitat GeoDataFrame
            eps_meters: Maximum distance between patches in same cluster
            
        Returns:
            Dictionary with clustering results
        """
        if len(gdf) < 2:
            return {
                'num_clusters': 1 if len(gdf) == 1 else 0,
                'cluster_sizes': [len(gdf)] if len(gdf) > 0 else [],
                'largest_cluster_size': len(gdf),
                'singleton_patches': len(gdf) if len(gdf) <= 1 else 0
            }
        
        # Get centroids
        centroids = gdf.geometry.centroid
        
        # Convert to projected coordinates
        if gdf.crs.is_geographic:
            gdf_proj = gdf.to_crs('EPSG:3857')
            centroids_proj = gdf_proj.geometry.centroid
        else:
            centroids_proj = centroids
        
        coords = np.array([[point.x, point.y] for point in centroids_proj])
        
        # Perform DBSCAN clustering
        clustering = DBSCAN(eps=eps_meters, min_samples=1).fit(coords)
        labels = clustering.labels_
        
        # Analyze clusters
        unique_labels = set(labels)
        num_clusters = len(unique_labels)
        
        cluster_sizes = []
        for label in unique_labels:
            cluster_size = sum(labels == label)
            cluster_sizes.append(cluster_size)
        
        singleton_patches = sum(1 for size in cluster_sizes if size == 1)
        largest_cluster_size = max(cluster_sizes) if cluster_sizes else 0
        
        return {
            'num_clusters': num_clusters,
            'cluster_sizes': sorted(cluster_sizes, reverse=True),
            'largest_cluster_size': largest_cluster_size,
            'singleton_patches': singleton_patches,
            'cluster_labels': labels.tolist()
        }
    
    def _calculate_fragmentation_factor(self, gdf: gpd.GeoDataFrame) -> float:
        """Calculate factor to adjust carrying capacity based on fragmentation."""
        fragmentation_metrics = self.calculate_fragmentation_metrics(gdf)
        
        # Penalty for high patch density (many small patches)
        patch_density_factor = max(0.5, 1 - (fragmentation_metrics['patch_density'] * 100))
        
        # Penalty for high coefficient of variation in patch sizes
        cv_factor = max(0.7, 1 - (fragmentation_metrics['patch_size_cv'] * 0.3))
        
        # Bonus for large patches
        largest_patch_bonus = min(1.2, 1 + (fragmentation_metrics['largest_patch_index'] * 0.3))
        
        fragmentation_factor = patch_density_factor * cv_factor * largest_patch_bonus
        return max(0.3, min(1.2, fragmentation_factor))  # Keep within reasonable bounds
    
    def _calculate_connectivity_factor(self, gdf: gpd.GeoDataFrame) -> float:
        """Calculate factor to adjust carrying capacity based on connectivity."""
        connectivity_metrics = self.analyze_connectivity(gdf)
        
        # Bonus for high connectivity ratio
        connectivity_bonus = 0.8 + (connectivity_metrics['connectivity_ratio'] * 0.4)
        
        # Penalty for isolated patches
        isolation_penalty = max(0.8, 1 - (connectivity_metrics['isolated_patches'] / len(gdf) * 0.3)) if len(gdf) > 0 else 1.0
        
        connectivity_factor = connectivity_bonus * isolation_penalty
        return max(0.5, min(1.3, connectivity_factor))  # Keep within reasonable bounds
    
    def _get_spatial_summary(self, gdf: gpd.GeoDataFrame) -> Dict[str, Union[float, int]]:
        """Generate summary of spatial characteristics."""
        fragmentation = self.calculate_fragmentation_metrics(gdf)
        connectivity = self.analyze_connectivity(gdf)
        
        return {
            'total_area_acres': fragmentation['total_area_acres'],
            'num_patches': fragmentation['total_patches'],
            'mean_patch_size_acres': fragmentation['mean_patch_size'],
            'largest_patch_acres': gdf['area_acres'].max() if len(gdf) > 0 else 0,
            'connectivity_ratio': connectivity['connectivity_ratio'],
            'habitat_diversity': fragmentation['habitat_diversity']
        }
    
    def generate_spatial_report(self, gdf: gpd.GeoDataFrame, 
                               forage_yields: Dict[str, float] = None) -> Dict:
        """
        Generate comprehensive spatial analysis report.
        
        Args:
            gdf: Habitat GeoDataFrame
            forage_yields: Optional forage yields for carrying capacity calculation
            
        Returns:
            Dictionary with complete spatial analysis
        """
        report = {
            'fragmentation': self.calculate_fragmentation_metrics(gdf),
            'connectivity': self.analyze_connectivity(gdf),
            'clustering': self.analyze_habitat_clusters(gdf)
        }
        
        if forage_yields:
            try:
                report['carrying_capacity'] = self.calculate_carrying_capacity(gdf, forage_yields)
            except Exception as e:
                logger.warning(f"Could not calculate carrying capacity: {e}")
                report['carrying_capacity'] = None
        
        # Add recommendations
        report['recommendations'] = self._generate_recommendations(report)
        
        return report
    
    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """Generate management recommendations based on spatial analysis."""
        recommendations = []
        
        if 'fragmentation' in analysis:
            frag = analysis['fragmentation']
            
            if frag['patch_density'] > 0.01:  # High patch density
                recommendations.append("Consider consolidating small patches to reduce fragmentation")
            
            if frag['largest_patch_index'] < 0.3:  # No dominant patch
                recommendations.append("Creating larger core habitat areas could improve population stability")
        
        if 'connectivity' in analysis:
            conn = analysis['connectivity']
            
            if conn['connectivity_ratio'] < 0.5:
                recommendations.append("Improving habitat connectivity through corridors could benefit population movement")
            
            if conn['isolated_patches'] > 2:
                recommendations.append(f"Consider connecting {conn['isolated_patches']} isolated habitat patches")
        
        if 'clustering' in analysis:
            clust = analysis['clustering']
            
            if clust['singleton_patches'] > clust['num_clusters'] * 0.5:
                recommendations.append("Many isolated patches detected - consider habitat clustering strategies")
        
        if not recommendations:
            recommendations.append("Habitat spatial structure appears well-suited for deer populations")
        
        return recommendations
