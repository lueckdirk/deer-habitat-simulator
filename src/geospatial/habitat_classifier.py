"""
Habitat Classification Module

Converts land cover data to habitat types suitable for deer population modeling.
Handles various classification schemes and provides habitat quality metrics.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path

from ..utils.logger import get_logger

logger = get_logger(__name__)


class HabitatClassifier:
    """
    Classifies land cover data into habitat types for deer population modeling.
    
    Supports multiple classification schemes and provides habitat quality assessments.
    """
    
    def __init__(self):
        self.classification_schemes = {
            'nlcd': self._get_nlcd_mapping(),
            'anderson': self._get_anderson_mapping(),
            'custom': {}
        }
        
        self.habitat_types = ['forest', 'agriculture', 'wetlands', 'urban', 'water', 'other']
        
        # Habitat quality factors (0-1 scale)
        self.quality_factors = {
            'forest': 1.0,
            'agriculture': 0.8,
            'wetlands': 0.9,
            'urban': 0.1,
            'water': 0.0,
            'other': 0.3
        }
    
    def _get_nlcd_mapping(self) -> Dict[int, str]:
        """NLCD (National Land Cover Database) to habitat mapping."""
        return {
            # Water
            11: 'water',
            12: 'water',
            
            # Developed
            21: 'urban',
            22: 'urban', 
            23: 'urban',
            24: 'urban',
            
            # Barren
            31: 'other',
            
            # Forest
            41: 'forest',  # Deciduous Forest
            42: 'forest',  # Evergreen Forest  
            43: 'forest',  # Mixed Forest
            
            # Shrubland
            51: 'other',
            52: 'other',
            
            # Herbaceous
            71: 'other',
            72: 'other',
            73: 'other',
            74: 'other',
            
            # Agriculture
            81: 'agriculture',
            82: 'agriculture',
            
            # Wetlands
            90: 'wetlands',
            95: 'wetlands'
        }
    
    def _get_anderson_mapping(self) -> Dict[str, str]:
        """Anderson Land Use Classification to habitat mapping."""
        return {
            'urban': 'urban',
            'agricultural': 'agriculture',
            'rangeland': 'other',
            'forest': 'forest',
            'water': 'water',
            'wetland': 'wetlands',
            'barren': 'other',
            'tundra': 'other'
        }
    
    def classify_from_gdf(self, 
                         gdf: gpd.GeoDataFrame, 
                         landcover_column: str,
                         scheme: str = 'auto') -> gpd.GeoDataFrame:
        """
        Classify habitat from a GeoDataFrame with land cover information.
        
        Args:
            gdf: GeoDataFrame with land cover data
            landcover_column: Column containing land cover codes/names
            scheme: Classification scheme to use ('nlcd', 'anderson', 'auto', 'custom')
            
        Returns:
            GeoDataFrame with habitat classification added
        """
        gdf = gdf.copy()
        
        # Auto-detect scheme if needed
        if scheme == 'auto':
            scheme = self._detect_scheme(gdf[landcover_column])
        
        # Apply classification
        if scheme in self.classification_schemes:
            mapping = self.classification_schemes[scheme]
            gdf['habitat_type'] = gdf[landcover_column].map(mapping)
            
            # Handle unmapped values
            unmapped_mask = gdf['habitat_type'].isna()
            if unmapped_mask.any():
                logger.warning(f"Found {unmapped_mask.sum()} unmapped land cover values")
                gdf.loc[unmapped_mask, 'habitat_type'] = 'other'
        else:
            raise ValueError(f"Unknown classification scheme: {scheme}")
        
        # Calculate areas
        gdf['area_acres'] = gdf.geometry.to_crs('EPSG:3857').area / 4047  # Convert to acres
        
        # Add habitat quality
        gdf['habitat_quality'] = gdf['habitat_type'].map(self.quality_factors)
        
        # Add effective habitat area (area * quality)
        gdf['effective_area'] = gdf['area_acres'] * gdf['habitat_quality']
        
        logger.info(f"Classified {len(gdf)} features into habitat types")
        
        return gdf
    
    def classify_from_simple_polygons(self, 
                                    gdf: gpd.GeoDataFrame,
                                    default_distribution: Optional[Dict[str, float]] = None) -> gpd.GeoDataFrame:
        """
        Classify habitat from simple polygons without land cover data.
        Uses area-weighted random assignment based on typical distributions.
        
        Args:
            gdf: GeoDataFrame with simple polygons
            default_distribution: Custom habitat distribution weights
            
        Returns:
            GeoDataFrame with habitat classification added
        """
        gdf = gdf.copy()
        
        if default_distribution is None:
            # Default distribution based on typical rural properties
            default_distribution = {
                'forest': 0.4,
                'agriculture': 0.35,
                'wetlands': 0.15,
                'other': 0.1
            }
        
        # Calculate areas
        gdf['area_acres'] = gdf.geometry.to_crs('EPSG:3857').area / 4047
        
        # Assign habitat types based on distribution
        np.random.seed(42)  # For reproducible results
        habitat_assignments = []
        
        for _, row in gdf.iterrows():
            total_area = row['area_acres']
            
            # Create sub-polygons for different habitat types
            remaining_area = total_area
            assignments = {}
            
            for habitat, proportion in default_distribution.items():
                if habitat == list(default_distribution.keys())[-1]:  # Last habitat gets remaining
                    area = remaining_area
                else:
                    # Add some randomness
                    actual_proportion = np.random.normal(proportion, proportion * 0.2)
                    actual_proportion = max(0.01, min(0.8, actual_proportion))  # Keep reasonable bounds
                    area = total_area * actual_proportion
                    remaining_area -= area
                
                if area > 0:
                    assignments[habitat] = area
            
            habitat_assignments.append(assignments)
        
        # Expand to one row per habitat type
        expanded_rows = []
        for idx, (_, row) in enumerate(gdf.iterrows()):
            assignments = habitat_assignments[idx]
            
            for habitat_type, area in assignments.items():
                new_row = row.copy()
                new_row['habitat_type'] = habitat_type
                new_row['area_acres'] = area
                new_row['habitat_quality'] = self.quality_factors[habitat_type]
                new_row['effective_area'] = area * self.quality_factors[habitat_type]
                expanded_rows.append(new_row)
        
        result_gdf = gpd.GeoDataFrame(expanded_rows, crs=gdf.crs)
        
        logger.info(f"Generated habitat classification for {len(result_gdf)} habitat patches")
        
        return result_gdf
    
    def _detect_scheme(self, landcover_series: pd.Series) -> str:
        """Auto-detect the classification scheme based on data characteristics."""
        sample_values = landcover_series.dropna().unique()[:20]
        
        # Check if values are numeric (likely NLCD)
        try:
            numeric_values = pd.to_numeric(sample_values, errors='raise')
            if all(10 <= val <= 95 for val in numeric_values):
                logger.info("Auto-detected NLCD classification scheme")
                return 'nlcd'
        except (ValueError, TypeError):
            pass
        
        # Check for Anderson-style text values
        anderson_keywords = ['urban', 'agricultural', 'forest', 'water', 'wetland']
        if any(keyword in str(val).lower() for val in sample_values for keyword in anderson_keywords):
            logger.info("Auto-detected Anderson classification scheme")
            return 'anderson'
        
        logger.warning("Could not auto-detect scheme, using NLCD as default")
        return 'nlcd'
    
    def get_habitat_summary(self, gdf: gpd.GeoDataFrame) -> Dict[str, Dict[str, float]]:
        """
        Generate summary statistics for habitat classification.
        
        Args:
            gdf: Classified GeoDataFrame
            
        Returns:
            Dictionary with habitat summary statistics
        """
        if 'habitat_type' not in gdf.columns:
            raise ValueError("GeoDataFrame must be classified first")
        
        summary = {}
        total_area = gdf['area_acres'].sum()
        total_effective_area = gdf['effective_area'].sum()
        
        for habitat in self.habitat_types:
            habitat_data = gdf[gdf['habitat_type'] == habitat]
            
            if len(habitat_data) > 0:
                area = habitat_data['area_acres'].sum()
                effective_area = habitat_data['effective_area'].sum()
                
                summary[habitat] = {
                    'total_acres': round(area, 2),
                    'proportion': round(area / total_area, 3) if total_area > 0 else 0,
                    'effective_acres': round(effective_area, 2),
                    'effective_proportion': round(effective_area / total_effective_area, 3) if total_effective_area > 0 else 0,
                    'average_quality': round(self.quality_factors[habitat], 2),
                    'patch_count': len(habitat_data)
                }
            else:
                summary[habitat] = {
                    'total_acres': 0,
                    'proportion': 0,
                    'effective_acres': 0,
                    'effective_proportion': 0,
                    'average_quality': self.quality_factors[habitat],
                    'patch_count': 0
                }
        
        return summary
    
    def add_custom_mapping(self, name: str, mapping: Dict[Union[int, str], str]):
        """
        Add a custom classification scheme.
        
        Args:
            name: Name for the custom scheme
            mapping: Dictionary mapping land cover codes to habitat types
        """
        self.classification_schemes[name] = mapping
        logger.info(f"Added custom classification scheme: {name}")
    
    def validate_habitat_distribution(self, gdf: gpd.GeoDataFrame) -> Dict[str, str]:
        """
        Validate habitat distribution and provide recommendations.
        
        Args:
            gdf: Classified GeoDataFrame
            
        Returns:
            Dictionary of validation messages and recommendations
        """
        messages = {}
        
        if 'habitat_type' not in gdf.columns:
            messages['error'] = "GeoDataFrame must be classified first"
            return messages
        
        summary = self.get_habitat_summary(gdf)
        
        # Check for balanced habitat
        forest_prop = summary['forest']['proportion']
        ag_prop = summary['agriculture']['proportion']
        
        if forest_prop < 0.2:
            messages['forest_warning'] = "Low forest coverage may limit deer carrying capacity"
        
        if ag_prop > 0.7:
            messages['agriculture_warning'] = "Very high agricultural land may create boom-bust population cycles"
        
        if summary['wetlands']['proportion'] < 0.05:
            messages['wetlands_info'] = "Adding wetlands could improve habitat diversity"
        
        # Check total area
        total_area = sum(h['total_acres'] for h in summary.values())
        if total_area < 50:
            messages['size_warning'] = "Small properties (<50 acres) may not support stable deer populations"
        elif total_area > 1000:
            messages['size_info'] = "Large properties may require sub-area management strategies"
        
        messages['summary'] = f"Total area: {total_area:.1f} acres across {len(gdf)} habitat patches"
        
        return messages
