"""
Geospatial Data Loader for Deer Habitat Simulation System

This module provides functionality to load and process geospatial data including:
- Shapefiles (parcels, habitat boundaries)
- Raster data (land cover, elevation)
- Coordinate system transformations
- Data validation and preprocessing

Author: Deer Habitat Simulation Team
"""

import os
import warnings
from typing import Dict, List, Optional, Tuple, Union
import logging

import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
import numpy as np
from pyproj import CRS, Transformer

# Suppress some common warnings
warnings.filterwarnings('ignore', category=UserWarning, module='geopandas')
warnings.filterwarnings('ignore', category=FutureWarning, module='geopandas')

logger = logging.getLogger(__name__)


class GeospatialDataLoader:
    """
    Handles loading and processing of geospatial data for habitat simulation.
    
    This class provides methods to:
    - Load shapefiles and validate their structure
    - Process raster data (land cover, elevation)
    - Transform coordinate systems
    - Extract habitat information from geospatial data
    """
    
    def __init__(self, target_crs: str = "EPSG:4326"):
        """
        Initialize the data loader.
        
        Args:
            target_crs: Target coordinate reference system (default: WGS84)
        """
        self.target_crs = target_crs
        self.habitat_mappings = self._get_default_habitat_mappings()
        
    def _get_default_habitat_mappings(self) -> Dict[str, str]:
        """
        Get default land cover to habitat type mappings.
        
        Returns:
            Dictionary mapping land cover codes to habitat types
        """
        return {
            # Common land cover classifications
            '11': 'water',           # Open Water
            '21': 'developed',       # Developed, Open Space
            '22': 'developed',       # Developed, Low Intensity
            '23': 'developed',       # Developed, Medium Intensity
            '24': 'developed',       # Developed High Intensity
            '31': 'grassland',       # Barren Land
            '41': 'forest',          # Deciduous Forest
            '42': 'forest',          # Evergreen Forest
            '43': 'forest',          # Mixed Forest
            '51': 'shrubland',       # Dwarf Scrub
            '52': 'shrubland',       # Shrub/Scrub
            '71': 'grassland',       # Grassland/Herbaceous
            '72': 'grassland',       # Sedge/Herbaceous
            '73': 'grassland',       # Lichens
            '74': 'grassland',       # Moss
            '81': 'agricultural',    # Pasture/Hay
            '82': 'agricultural',    # Cultivated Crops
            '90': 'wetland',         # Woody Wetlands
            '95': 'wetland'          # Emergent Herbaceous Wetlands
        }
    
    def load_shapefile(self, filepath: str, validate: bool = True) -> gpd.GeoDataFrame:
        """
        Load and process a shapefile.
        
        Args:
            filepath: Path to the shapefile
            validate: Whether to validate the loaded data
            
        Returns:
            GeoDataFrame with the shapefile data
            
        Raises:
            FileNotFoundError: If shapefile doesn't exist
            ValueError: If shapefile is invalid or corrupt
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Shapefile not found: {filepath}")
            
        try:
            logger.info(f"Loading shapefile: {filepath}")
            gdf = gpd.read_file(filepath)
            
            # Convert to target CRS if needed
            if gdf.crs != self.target_crs:
                logger.info(f"Converting CRS from {gdf.crs} to {self.target_crs}")
                gdf = gdf.to_crs(self.target_crs)
            
            if validate:
                self._validate_shapefile(gdf, filepath)
                
            logger.info(f"Successfully loaded {len(gdf)} features from shapefile")
            return gdf
            
        except Exception as e:
            raise ValueError(f"Error loading shapefile {filepath}: {str(e)}")
    
    def _validate_shapefile(self, gdf: gpd.GeoDataFrame, filepath: str) -> None:
        """
        Validate a loaded shapefile.
        
        Args:
            gdf: GeoDataFrame to validate
            filepath: Original filepath for error messages
            
        Raises:
            ValueError: If validation fails
        """
        # Check if empty
        if len(gdf) == 0:
            raise ValueError(f"Shapefile is empty: {filepath}")
        
        # Check for valid geometries
        invalid_geoms = ~gdf.geometry.is_valid
        if invalid_geoms.any():
            logger.warning(f"Found {invalid_geoms.sum()} invalid geometries")
            # Attempt to fix invalid geometries
            gdf.loc[invalid_geoms, 'geometry'] = gdf.loc[invalid_geoms, 'geometry'].buffer(0)
        
        # Check for null geometries
        null_geoms = gdf.geometry.isnull()
        if null_geoms.any():
            logger.warning(f"Found {null_geoms.sum()} null geometries, removing them")
            gdf = gdf[~null_geoms]
        
        # Log basic statistics
        logger.info(f"Validation complete:")
        logger.info(f"  - Features: {len(gdf)}")
        logger.info(f"  - Columns: {list(gdf.columns)}")
        logger.info(f"  - CRS: {gdf.crs}")
        logger.info(f"  - Bounds: {gdf.total_bounds}")
    
    def load_raster(self, filepath: str, band: int = 1) -> Tuple[np.ndarray, Dict]:
        """
        Load and process raster data.
        
        Args:
            filepath: Path to the raster file
            band: Band number to read (default: 1)
            
        Returns:
            Tuple of (raster_array, metadata)
            
        Raises:
            FileNotFoundError: If raster file doesn't exist
            ValueError: If raster is invalid
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Raster file not found: {filepath}")
            
        try:
            logger.info(f"Loading raster: {filepath}")
            
            with rasterio.open(filepath) as src:
                # Read the specified band
                raster_data = src.read(band)
                
                # Get metadata
                metadata = {
                    'crs': src.crs,
                    'transform': src.transform,
                    'width': src.width,
                    'height': src.height,
                    'bounds': src.bounds,
                    'nodata': src.nodata,
                    'dtype': src.dtypes[band-1]
                }
                
                logger.info(f"Loaded raster: {metadata['width']}x{metadata['height']}")
                return raster_data, metadata
                
        except Exception as e:
            raise ValueError(f"Error loading raster {filepath}: {str(e)}")
    
    def raster_to_habitat(self, raster_data: np.ndarray, metadata: Dict,
                         mappings: Optional[Dict] = None) -> Dict[str, float]:
        """
        Convert raster land cover data to habitat type percentages.
        
        Args:
            raster_data: Raster array with land cover codes
            metadata: Raster metadata
            mappings: Custom land cover to habitat mappings
            
        Returns:
            Dictionary with habitat type percentages
        """
        if mappings is None:
            mappings = self.habitat_mappings
            
        # Get unique values and their counts
        unique, counts = np.unique(raster_data[raster_data != metadata.get('nodata', -9999)], 
                                  return_counts=True)
        
        # Convert to habitat types
        habitat_counts = {}
        total_pixels = counts.sum()
        
        for value, count in zip(unique, counts):
            value_str = str(int(value))
            habitat_type = mappings.get(value_str, 'unknown')
            
            if habitat_type not in habitat_counts:
                habitat_counts[habitat_type] = 0
            habitat_counts[habitat_type] += count
        
        # Convert to percentages
        habitat_percentages = {
            habitat: (count / total_pixels) * 100
            for habitat, count in habitat_counts.items()
        }
        
        logger.info(f"Habitat composition: {habitat_percentages}")
        return habitat_percentages
    
    def extract_parcel_habitat(self, parcels_gdf: gpd.GeoDataFrame, 
                              landcover_raster: str) -> gpd.GeoDataFrame:
        """
        Extract habitat information for each parcel from land cover raster.
        
        Args:
            parcels_gdf: GeoDataFrame with parcel boundaries
            landcover_raster: Path to land cover raster file
            
        Returns:
            GeoDataFrame with habitat information added
        """
        # Load the raster
        raster_data, metadata = self.load_raster(landcover_raster)
        
        # Create a copy to avoid modifying original
        result_gdf = parcels_gdf.copy()
        
        # Initialize habitat columns
        habitat_types = list(set(self.habitat_mappings.values()))
        for habitat in habitat_types:
            result_gdf[f'{habitat}_pct'] = 0.0
        
        # Extract habitat for each parcel
        for idx, parcel in result_gdf.iterrows():
            try:
                # Rasterize the parcel geometry
                parcel_mask = rasterize(
                    [parcel.geometry],
                    out_shape=raster_data.shape,
                    transform=metadata['transform'],
                    fill=0,
                    default_value=1,
                    dtype='uint8'
                )
                
                # Extract land cover values within parcel
                parcel_landcover = raster_data[parcel_mask == 1]
                
                if len(parcel_landcover) > 0:
                    # Calculate habitat percentages
                    habitat_pcts = self.raster_to_habitat(
                        parcel_landcover, metadata
                    )
                    
                    # Update the dataframe
                    for habitat, pct in habitat_pcts.items():
                        if f'{habitat}_pct' in result_gdf.columns:
                            result_gdf.at[idx, f'{habitat}_pct'] = pct
                
            except Exception as e:
                logger.warning(f"Error processing parcel {idx}: {str(e)}")
                continue
        
        return result_gdf
    
    def calculate_parcel_areas(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Calculate areas for parcels in appropriate units.
        
        Args:
            gdf: GeoDataFrame with parcel geometries
            
        Returns:
            GeoDataFrame with area calculations added
        """
        result_gdf = gdf.copy()
        
        # Convert to equal area projection for accurate area calculation
        # Use Albers Equal Area for North America
        equal_area_crs = "EPSG:5070"  # NAD83 / Conus Albers
        
        try:
            gdf_projected = result_gdf.to_crs(equal_area_crs)
            
            # Calculate areas in square meters
            areas_m2 = gdf_projected.geometry.area
            
            # Convert to acres (common in US wildlife management)
            areas_acres = areas_m2 * 0.000247105
            
            result_gdf['area_m2'] = areas_m2
            result_gdf['area_acres'] = areas_acres
            
            logger.info(f"Calculated areas: {areas_acres.sum():.1f} total acres")
            
        except Exception as e:
            logger.warning(f"Error calculating areas: {str(e)}")
            # Fallback to simple calculation
            result_gdf['area_m2'] = result_gdf.geometry.area
            result_gdf['area_acres'] = result_gdf['area_m2'] * 0.000247105
        
        return result_gdf
    
    def create_connectivity_matrix(self, parcels_gdf: gpd.GeoDataFrame, 
                                 max_distance: float = 1000) -> np.ndarray:
        """
        Create a connectivity matrix between parcels based on distance.
        
        Args:
            parcels_gdf: GeoDataFrame with parcel geometries
            max_distance: Maximum distance for connectivity (meters)
            
        Returns:
            Connectivity matrix (0-1 values)
        """
        n_parcels = len(parcels_gdf)
        connectivity_matrix = np.zeros((n_parcels, n_parcels))
        
        # Get centroids for distance calculations
        centroids = parcels_gdf.geometry.centroid
        
        for i in range(n_parcels):
            for j in range(i + 1, n_parcels):
                # Calculate distance between centroids
                distance = centroids.iloc[i].distance(centroids.iloc[j])
                
                # Convert to connectivity value (inverse distance decay)
                if distance <= max_distance:
                    connectivity = 1 - (distance / max_distance)
                    connectivity_matrix[i, j] = connectivity
                    connectivity_matrix[j, i] = connectivity
        
        # Set diagonal to 1 (self-connectivity)
        np.fill_diagonal(connectivity_matrix, 1.0)
        
        logger.info(f"Created {n_parcels}x{n_parcels} connectivity matrix")
        return connectivity_matrix
    
    def get_sample_data_info(self) -> Dict[str, str]:
        """
        Get information about available sample data.
        
        Returns:
            Dictionary with sample data descriptions
        """
        return {
            'sample_parcels': 'Example property boundaries in shapefile format',
            'sample_landcover': 'NLCD land cover raster for habitat classification',
            'sample_elevation': 'Digital elevation model for topographic analysis'
        }
    
    def create_sample_parcels(self, output_path: str, n_parcels: int = 5) -> str:
        """
        Create sample parcel data for testing and demonstration.
        
        Args:
            output_path: Directory to save sample data
            n_parcels: Number of sample parcels to create
            
        Returns:
            Path to created shapefile
        """
        # Create sample rectangular parcels
        parcels = []
        
        # Center coordinates (somewhere in Wisconsin)
        center_lon, center_lat = -88.4479, 44.0252
        
        for i in range(n_parcels):
            # Create random rectangular parcels
            offset_x = (i % 3 - 1) * 0.01
            offset_y = (i // 3) * 0.01
            
            min_lon = center_lon + offset_x
            max_lon = min_lon + 0.008
            min_lat = center_lat + offset_y
            max_lat = min_lat + 0.006
            
            parcel_poly = Polygon([
                (min_lon, min_lat),
                (max_lon, min_lat),
                (max_lon, max_lat),
                (min_lon, max_lat),
                (min_lon, min_lat)
            ])
            
            parcels.append({
                'id': f'parcel_{i+1}',
                'name': f'Sample Parcel {i+1}',
                'owner': f'Owner {i+1}',
                'geometry': parcel_poly
            })
        
        # Create GeoDataFrame
        sample_gdf = gpd.GeoDataFrame(parcels, crs="EPSG:4326")
        
        # Ensure output directory exists
        os.makedirs(output_path, exist_ok=True)
        
        # Save to shapefile
        output_file = os.path.join(output_path, 'sample_parcels.shp')
        sample_gdf.to_file(output_file)
        
        logger.info(f"Created sample parcels: {output_file}")
        return output_file


def main():
    """
    Example usage and testing of the GeospatialDataLoader.
    """
    # Initialize the loader
    loader = GeospatialDataLoader()
    
    # Example: Create sample data
    sample_path = "data/sample_parcels"
    sample_file = loader.create_sample_parcels(sample_path)
    
    # Example: Load the sample data
    parcels = loader.load_shapefile(sample_file)
    print(f"Loaded {len(parcels)} sample parcels")
    
    # Example: Calculate areas
    parcels_with_areas = loader.calculate_parcel_areas(parcels)
    print(f"Total area: {parcels_with_areas['area_acres'].sum():.1f} acres")
    
    # Example: Create connectivity matrix
    connectivity = loader.create_connectivity_matrix(parcels)
    print(f"Connectivity matrix shape: {connectivity.shape}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
