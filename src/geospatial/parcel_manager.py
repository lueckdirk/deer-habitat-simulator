"""
Parcel Management Module

Handles real parcel data including loading, validation, preprocessing,
and integration with habitat classification for deer population modeling.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
import warnings
from datetime import datetime

from ..utils.logger import get_logger
from ..utils.data_validation import validate_geodataframe, ValidationResult

logger = get_logger(__name__)


class ParcelManager:
    """
    Manages parcel data for deer habitat simulation including loading, validation,
    preprocessing, and integration with habitat classification systems.
    """
    
    def __init__(self):
        self.supported_formats = ['.shp', '.geojson', '.gpkg', '.kml']
        self.required_columns = []  # Flexible - no required columns by default
        self.crs_preferences = ['EPSG:4326', 'EPSG:3857', 'EPSG:4269']  # Preference order
        self.min_area_acres = 1.0  # Minimum parcel size
        self.max_area_acres = 50000.0  # Maximum reasonable parcel size
        
    def load_parcel_data(self, file_path: Union[str, Path]) -> Tuple[gpd.GeoDataFrame, ValidationResult]:
        """
        Load parcel data from various geospatial formats.
        
        Args:
            file_path: Path to the geospatial file
            
        Returns:
            Tuple of (GeoDataFrame, ValidationResult)
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            return None, ValidationResult(
                is_valid=False,
                errors=[f"File not found: {file_path}"],
                warnings=[]
            )
        
        # Check file format
        if file_path.suffix.lower() not in self.supported_formats:
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Unsupported file format: {file_path.suffix}. Supported: {self.supported_formats}"],
                warnings=[]
            )
        
        try:
            # Load the data
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                gdf = gpd.read_file(file_path)
                
            logger.info(f"Loaded {len(gdf)} features from {file_path}")
            
            # Validate the loaded data
            validation_result = self._validate_parcel_data(gdf)
            
            if validation_result.is_valid:
                # Preprocess the data
                gdf = self._preprocess_parcel_data(gdf)
                logger.info(f"Successfully processed parcel data: {len(gdf)} valid parcels")
            
            return gdf, validation_result
            
        except Exception as e:
            logger.error(f"Error loading parcel data from {file_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Failed to load file: {str(e)}"],
                warnings=[]
            )
    
    def _validate_parcel_data(self, gdf: gpd.GeoDataFrame) -> ValidationResult:
        """
        Validate parcel data for completeness and quality.
        
        Args:
            gdf: Raw GeoDataFrame from file
            
        Returns:
            ValidationResult with validation status and messages
        """
        errors = []
        warnings = []
        
        # Basic GeoDataFrame validation
        basic_validation = validate_geodataframe(gdf)
        if not basic_validation.is_valid:
            return basic_validation
        
        # Check for empty dataset
        if len(gdf) == 0:
            errors.append("No features found in the dataset")
            return ValidationResult(False, errors, warnings)
        
        # Check coordinate reference system
        if gdf.crs is None:
            warnings.append("No CRS defined - assuming EPSG:4326 (WGS84)")
        elif gdf.crs.to_string() not in ['EPSG:4326', 'EPSG:3857', 'EPSG:4269']:
            warnings.append(f"Unusual CRS detected: {gdf.crs}. May need reprojection.")
        
        # Check geometry validity
        invalid_geoms = ~gdf.geometry.is_valid
        if invalid_geoms.any():
            warnings.append(f"{invalid_geoms.sum()} invalid geometries detected - will attempt to fix")
        
        # Check for empty geometries
        empty_geoms = gdf.geometry.is_empty
        if empty_geoms.any():
            warnings.append(f"{empty_geoms.sum()} empty geometries detected - will be removed")
        
        # Check geometry types
        geom_types = gdf.geometry.geom_type.unique()
        if not all(gtype in ['Polygon', 'MultiPolygon'] for gtype in geom_types):
            mixed_types = [gt for gt in geom_types if gt not in ['Polygon', 'MultiPolygon']]
            warnings.append(f"Non-polygon geometries detected: {mixed_types} - will be filtered out")
        
        # Check for duplicate geometries
        duplicate_geoms = gdf.geometry.duplicated()
        if duplicate_geoms.any():
            warnings.append(f"{duplicate_geoms.sum()} duplicate geometries detected")
        
        # Check area distribution (if we can calculate it)
        try:
            # Convert to projected CRS for area calculation
            gdf_proj = gdf.to_crs('EPSG:3857') if gdf.crs.is_geographic else gdf
            areas_acres = gdf_proj.geometry.area / 4047
            
            too_small = (areas_acres < self.min_area_acres).sum()
            too_large = (areas_acres > self.max_area_acres).sum()
            
            if too_small > 0:
                warnings.append(f"{too_small} parcels smaller than {self.min_area_acres} acres")
            if too_large > 0:
                warnings.append(f"{too_large} parcels larger than {self.max_area_acres} acres")
                
        except Exception as e:
            warnings.append(f"Could not validate parcel areas: {str(e)}")
        
        is_valid = len(errors) == 0
        return ValidationResult(is_valid, errors, warnings)
    
    def _preprocess_parcel_data(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Preprocess parcel data for analysis.
        
        Args:
            gdf: Raw GeoDataFrame
            
        Returns:
            Preprocessed GeoDataFrame
        """
        gdf = gdf.copy()
        original_count = len(gdf)
        
        # Set CRS if missing
        if gdf.crs is None:
            gdf = gdf.set_crs('EPSG:4326')
            logger.info("Set CRS to EPSG:4326 (WGS84)")
        
        # Fix invalid geometries
        invalid_mask = ~gdf.geometry.is_valid
        if invalid_mask.any():
            logger.info(f"Fixing {invalid_mask.sum()} invalid geometries")
            gdf.loc[invalid_mask, 'geometry'] = gdf.loc[invalid_mask, 'geometry'].buffer(0)
        
        # Remove empty geometries
        empty_mask = gdf.geometry.is_empty
        if empty_mask.any():
            logger.info(f"Removing {empty_mask.sum()} empty geometries")
            gdf = gdf[~empty_mask].copy()
        
        # Filter to polygon types only
        polygon_mask = gdf.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])
        if not polygon_mask.all():
            removed = (~polygon_mask).sum()
            logger.info(f"Removing {removed} non-polygon features")
            gdf = gdf[polygon_mask].copy()
        
        # Remove duplicate geometries
        duplicate_mask = gdf.geometry.duplicated()
        if duplicate_mask.any():
            logger.info(f"Removing {duplicate_mask.sum()} duplicate geometries")
            gdf = gdf[~duplicate_mask].copy()
        
        # Calculate areas and add metadata
        gdf = self._add_parcel_metadata(gdf)
        
        # Filter by area if needed
        area_mask = (gdf['area_acres'] >= self.min_area_acres) & (gdf['area_acres'] <= self.max_area_acres)
        if not area_mask.all():
            removed = (~area_mask).sum()
            logger.info(f"Removing {removed} parcels outside area range ({self.min_area_acres}-{self.max_area_acres} acres)")
            gdf = gdf[area_mask].copy()
        
        # Reset index
        gdf = gdf.reset_index(drop=True)
        
        logger.info(f"Preprocessing complete: {original_count} -> {len(gdf)} parcels retained")
        
        return gdf
    
    def _add_parcel_metadata(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Add calculated metadata to parcel data.
        
        Args:
            gdf: GeoDataFrame with parcel geometries
            
        Returns:
            GeoDataFrame with added metadata columns
        """
        gdf = gdf.copy()
        
        # Convert to projected CRS for accurate calculations
        if gdf.crs.is_geographic:
            gdf_proj = gdf.to_crs('EPSG:3857')
        else:
            gdf_proj = gdf.copy()
        
        # Calculate areas in acres
        gdf['area_acres'] = gdf_proj.geometry.area / 4047
        
        # Calculate perimeter in meters
        gdf['perimeter_m'] = gdf_proj.geometry.length
        
        # Calculate shape metrics
        gdf['perimeter_area_ratio'] = gdf['perimeter_m'] / (gdf['area_acres'] * 4047)
        
        # Compactness (ratio of area to area of circle with same perimeter)
        gdf['compactness'] = (4 * np.pi * gdf_proj.geometry.area) / (gdf_proj.geometry.length ** 2)
        
        # Centroid coordinates
        centroids = gdf.geometry.centroid
        gdf['centroid_x'] = centroids.x
        gdf['centroid_y'] = centroids.y
        
        # Bounding box dimensions
        bounds = gdf.geometry.bounds
        gdf['bbox_width'] = bounds['maxx'] - bounds['minx']
        gdf['bbox_height'] = bounds['maxy'] - bounds['miny']
        
        # Add unique parcel ID if not present
        if 'parcel_id' not in gdf.columns:
            gdf['parcel_id'] = gdf.index.astype(str)
        
        # Add processing timestamp
        gdf['processed_date'] = datetime.now().isoformat()
        
        return gdf
    
    def merge_adjacent_parcels(self, gdf: gpd.GeoDataFrame, 
                              buffer_distance: float = 1.0) -> gpd.GeoDataFrame:
        """
        Merge adjacent or nearly adjacent parcels.
        
        Args:
            gdf: Parcel GeoDataFrame
            buffer_distance: Buffer distance in meters for detecting adjacency
            
        Returns:
            GeoDataFrame with merged parcels
        """
        if len(gdf) <= 1:
            return gdf.copy()
        
        gdf_work = gdf.copy()
        
        # Convert to projected CRS for accurate buffering
        if gdf_work.crs.is_geographic:
            gdf_work = gdf_work.to_crs('EPSG:3857')
            original_crs = gdf.crs
        else:
            original_crs = None
        
        # Create slightly buffered geometries to find adjacencies
        buffered = gdf_work.geometry.buffer(buffer_distance)
        
        # Find intersecting parcels
        merged_groups = []
        processed = set()
        
        for idx in range(len(gdf_work)):
            if idx in processed:
                continue
                
            current_group = [idx]
            current_union = buffered.iloc[idx]
            processed.add(idx)
            
            # Find all parcels that intersect with current union
            changed = True
            while changed:
                changed = False
                for other_idx in range(len(gdf_work)):
                    if other_idx not in processed and current_union.intersects(buffered.iloc[other_idx]):
                        current_group.append(other_idx)
                        current_union = current_union.union(buffered.iloc[other_idx])
                        processed.add(other_idx)
                        changed = True
            
            merged_groups.append(current_group)
        
        # Create merged parcels
        merged_parcels = []
        
        for group in merged_groups:
            if len(group) == 1:
                # Single parcel, keep as is
                merged_parcels.append(gdf_work.iloc[group[0]].copy())
            else:
                # Merge multiple parcels
                group_gdf = gdf_work.iloc[group]
                merged_geom = unary_union(group_gdf.geometry.values)
                
                # Create merged parcel record
                merged_record = group_gdf.iloc[0].copy()  # Start with first parcel's attributes
                merged_record.geometry = merged_geom
                
                # Update aggregated attributes
                merged_record['area_acres'] = merged_geom.area / 4047
                merged_record['perimeter_m'] = merged_geom.length
                merged_record['parcel_id'] = '_'.join([str(gdf_work.iloc[i]['parcel_id']) for i in group])
                
                # Update centroid
                centroid = merged_geom.centroid
                merged_record['centroid_x'] = centroid.x
                merged_record['centroid_y'] = centroid.y
                
                merged_parcels.append(merged_record)
        
        result_gdf = gpd.GeoDataFrame(merged_parcels, crs=gdf_work.crs)
        
        # Convert back to original CRS if needed
        if original_crs is not None:
            result_gdf = result_gdf.to_crs(original_crs)
        
        logger.info(f"Merged {len(gdf)} parcels into {len(result_gdf)} parcels")
        
        return result_gdf
    
    def split_large_parcels(self, gdf: gpd.GeoDataFrame, 
                           max_area_acres: float = 1000) -> gpd.GeoDataFrame:
        """
        Split large parcels into smaller management units.
        
        Args:
            gdf: Parcel GeoDataFrame
            max_area_acres: Maximum area for individual parcels
            
        Returns:
            GeoDataFrame with split parcels
        """
        result_parcels = []
        
        for idx, parcel in gdf.iterrows():
            if parcel['area_acres'] <= max_area_acres:
                # Keep as is
                result_parcels.append(parcel)
            else:
                # Split large parcel
                split_parcels = self._split_parcel(parcel, max_area_acres)
                result_parcels.extend(split_parcels)
        
        result_gdf = gpd.GeoDataFrame(result_parcels, crs=gdf.crs)
        result_gdf = result_gdf.reset_index(drop=True)
        
        # Update parcel IDs
        result_gdf['parcel_id'] = [f"parcel_{i}" for i in range(len(result_gdf))]
        
        logger.info(f"Split processing: {len(gdf)} -> {len(result_gdf)} parcels")
        
        return result_gdf
    
    def _split_parcel(self, parcel: pd.Series, max_area_acres: float) -> List[pd.Series]:
        """
        Split a single large parcel into smaller pieces.
        
        Args:
            parcel: Single parcel record
            max_area_acres: Target maximum area
            
        Returns:
            List of smaller parcel records
        """
        geom = parcel.geometry
        current_area_acres = parcel['area_acres']
        
        # Simple grid-based splitting
        n_splits = int(np.ceil(current_area_acres / max_area_acres))
        grid_size = int(np.ceil(np.sqrt(n_splits)))
        
        # Get bounding box
        minx, miny, maxx, maxy = geom.bounds
        width = (maxx - minx) / grid_size
        height = (maxy - miny) / grid_size
        
        split_parcels = []
        
        for i in range(grid_size):
            for j in range(grid_size):
                # Create grid cell
                cell_minx = minx + i * width
                cell_miny = miny + j * height
                cell_maxx = cell_minx + width
                cell_maxy = cell_miny + height
                
                cell = Polygon([
                    (cell_minx, cell_miny),
                    (cell_maxx, cell_miny),
                    (cell_maxx, cell_maxy),
                    (cell_minx, cell_maxy)
                ])
                
                # Intersect with original parcel
                intersection = geom.intersection(cell)
                
                if not intersection.is_empty and intersection.area > 0:
                    # Create new parcel record
                    new_parcel = parcel.copy()
                    new_parcel.geometry = intersection
                    
                    # Update area calculation (approximation)
                    area_factor = intersection.area / geom.area
                    new_parcel['area_acres'] = current_area_acres * area_factor
                    
                    # Update centroid
                    centroid = intersection.centroid
                    new_parcel['centroid_x'] = centroid.x
                    new_parcel['centroid_y'] = centroid.y
                    
                    # Update ID
                    new_parcel['parcel_id'] = f"{parcel['parcel_id']}_split_{len(split_parcels)}"
                    
                    split_parcels.append(new_parcel)
        
        return split_parcels if split_parcels else [parcel]  # Fallback to original if splitting fails
    
    def get_parcel_summary(self, gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for parcel data.
        
        Args:
            gdf: Parcel GeoDataFrame
            
        Returns:
            Dictionary with parcel summary statistics
        """
        if len(gdf) == 0:
            return {'error': 'No parcels to summarize'}
        
        areas = gdf['area_acres']
        
        summary = {
            'count': len(gdf),
            'total_area_acres': round(areas.sum(), 2),
            'area_statistics': {
                'min_acres': round(areas.min(), 2),
                'max_acres': round(areas.max(), 2),
                'mean_acres': round(areas.mean(), 2),
                'median_acres': round(areas.median(), 2),
                'std_acres': round(areas.std(), 2)
            },
            'spatial_extent': {
                'bounds': gdf.total_bounds.tolist(),
                'crs': str(gdf.crs) if gdf.crs else 'Unknown'
            },
            'compactness': {
                'mean': round(gdf['compactness'].mean(), 3) if 'compactness' in gdf.columns else None,
                'min': round(gdf['compactness'].min(), 3) if 'compactness' in gdf.columns else None,
                'max': round(gdf['compactness'].max(), 3) if 'compactness' in gdf.columns else None
            }
        }
        
        # Area distribution
        area_bins = [0, 50, 100, 250, 500, 1000, float('inf')]
        area_labels = ['<50', '50-100', '100-250', '250-500', '500-1000', '>1000']
        area_distribution = pd.cut(areas, bins=area_bins, labels=area_labels, right=False)
        summary['area_distribution'] = area_distribution.value_counts().to_dict()
        
        return summary
    
    def export_processed_parcels(self, gdf: gpd.GeoDataFrame, 
                                output_path: Union[str, Path],
                                format: str = 'geojson') -> bool:
        """
        Export processed parcel data.
        
        Args:
            gdf: Processed parcel GeoDataFrame
            output_path: Output file path
            format: Export format ('geojson', 'shapefile', 'gpkg')
            
        Returns:
            Success status
        """
        try:
            output_path = Path(output_path)
            
            if format.lower() == 'geojson':
                gdf.to_file(output_path, driver='GeoJSON')
            elif format.lower() == 'shapefile':
                gdf.to_file(output_path, driver='ESRI Shapefile')
            elif format.lower() == 'gpkg':
                gdf.to_file(output_path, driver='GPKG')
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            logger.info(f"Exported {len(gdf)} parcels to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to export parcels: {str(e)}")
            return False
