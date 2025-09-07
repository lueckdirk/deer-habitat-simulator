"""
File Handling Utilities

Provides utilities for handling various file formats commonly used in
geospatial and ecological data processing.
"""

import os
import zipfile
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any
import logging
import json
import yaml
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes
import fiona
import warnings

from ..utils.logger import get_logger
from ..utils.data_validation import ValidationResult

logger = get_logger(__name__)


class FileHandler:
    """
    Handles various file formats for geospatial and tabular data.
    """
    
    def __init__(self):
        self.supported_vector_formats = {
            '.shp': 'ESRI Shapefile',
            '.geojson': 'GeoJSON',
            '.gpkg': 'GeoPackage',
            '.kml': 'KML',
            '.kmz': 'Compressed KML',
            '.json': 'JSON/GeoJSON'
        }
        
        self.supported_raster_formats = {
            '.tif': 'GeoTIFF',
            '.tiff': 'GeoTIFF',
            '.img': 'ERDAS IMAGINE',
            '.asc': 'ASCII Grid'
        }
        
        self.supported_table_formats = {
            '.csv': 'Comma Separated Values',
            '.xlsx': 'Excel Workbook',
            '.xls': 'Excel Legacy',
            '.txt': 'Text File'
        }
        
        self.temp_directories = []  # Track temp dirs for cleanup
    
    def __del__(self):
        """Cleanup temporary directories."""
        self.cleanup_temp_directories()
    
    def identify_file_type(self, file_path: Union[str, Path]) -> Dict[str, str]:
        """
        Identify the type and format of a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with file type information
        """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()
        
        result = {
            'path': str(file_path),
            'name': file_path.name,
            'suffix': suffix,
            'category': 'unknown',
            'format': 'unknown',
            'supported': False
        }
        
        if suffix in self.supported_vector_formats:
            result['category'] = 'vector'
            result['format'] = self.supported_vector_formats[suffix]
            result['supported'] = True
        elif suffix in self.supported_raster_formats:
            result['category'] = 'raster' 
            result['format'] = self.supported_raster_formats[suffix]
            result['supported'] = True
        elif suffix in self.supported_table_formats:
            result['category'] = 'table'
            result['format'] = self.supported_table_formats[suffix]
            result['supported'] = True
        elif suffix == '.zip':
            # Check if it's a zipped shapefile or other archive
            result.update(self._analyze_zip_file(file_path))
        
        return result
    
    def _analyze_zip_file(self, zip_path: Path) -> Dict[str, str]:
        """Analyze contents of a ZIP file."""
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                file_list = zip_ref.namelist()
                
                # Check for shapefile components
                shp_files = [f for f in file_list if f.lower().endswith('.shp')]
                if shp_files:
                    return {
                        'category': 'vector',
                        'format': 'Zipped Shapefile',
                        'supported': True,
                        'contents': file_list
                    }
                
                # Check for KMZ (zipped KML)
                kml_files = [f for f in file_list if f.lower().endswith('.kml')]
                if kml_files:
                    return {
                        'category': 'vector',
                        'format': 'KMZ (Zipped KML)',
                        'supported': True,
                        'contents': file_list
                    }
                
                return {
                    'category': 'archive',
                    'format': 'ZIP Archive',
                    'supported': False,
                    'contents': file_list[:10]  # First 10 files
                }
                
        except Exception as e:
            logger.warning(f"Could not analyze ZIP file {zip_path}: {str(e)}")
            return {
                'category': 'archive',
                'format': 'ZIP Archive (unreadable)',
                'supported': False
            }
    
    def load_vector_data(self, file_path: Union[str, Path]) -> Tuple[Optional[gpd.GeoDataFrame], ValidationResult]:
        """
        Load vector geospatial data from various formats.
        
        Args:
            file_path: Path to the vector file
            
        Returns:
            Tuple of (GeoDataFrame, ValidationResult)
        """
        file_path = Path(file_path)
        file_info = self.identify_file_type(file_path)
        
        if file_info['category'] != 'vector' or not file_info['supported']:
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Unsupported vector format: {file_info['format']}"],
                warnings=[]
            )
        
        try:
            # Handle different vector formats
            if file_path.suffix.lower() == '.zip':
                return self._load_zipped_vector(file_path)
            elif file_path.suffix.lower() == '.kmz':
                return self._load_kmz(file_path)
            else:
                # Standard formats (shp, geojson, gpkg, kml)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    gdf = gpd.read_file(file_path)
                
                logger.info(f"Loaded {len(gdf)} features from {file_path}")
                
                validation = ValidationResult(
                    is_valid=True,
                    errors=[],
                    warnings=self._check_vector_data(gdf)
                )
                
                return gdf, validation
                
        except Exception as e:
            logger.error(f"Failed to load vector data from {file_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Failed to load file: {str(e)}"],
                warnings=[]
            )
    
    def _load_zipped_vector(self, zip_path: Path) -> Tuple[Optional[gpd.GeoDataFrame], ValidationResult]:
        """Load vector data from a ZIP file (typically zipped shapefile)."""
        temp_dir = tempfile.mkdtemp()
        self.temp_directories.append(temp_dir)
        
        try:
            # Extract ZIP contents
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Find the main file to read
            extracted_files = list(Path(temp_dir).glob('**/*'))
            
            # Look for shapefile
            shp_files = [f for f in extracted_files if f.suffix.lower() == '.shp']
            if shp_files:
                main_file = shp_files[0]
            else:
                # Look for other supported formats
                supported_files = [f for f in extracted_files 
                                 if f.suffix.lower() in self.supported_vector_formats]
                if supported_files:
                    main_file = supported_files[0]
                else:
                    return None, ValidationResult(
                        is_valid=False,
                        errors=["No supported vector files found in ZIP archive"],
                        warnings=[]
                    )
            
            # Load the file
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                gdf = gpd.read_file(main_file)
            
            logger.info(f"Loaded {len(gdf)} features from zipped file {zip_path}")
            
            validation = ValidationResult(
                is_valid=True,
                errors=[],
                warnings=self._check_vector_data(gdf)
            )
            
            return gdf, validation
            
        except Exception as e:
            logger.error(f"Failed to load zipped vector data from {zip_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Failed to load zipped file: {str(e)}"],
                warnings=[]
            )
    
    def _load_kmz(self, kmz_path: Path) -> Tuple[Optional[gpd.GeoDataFrame], ValidationResult]:
        """Load KMZ (zipped KML) file."""
        temp_dir = tempfile.mkdtemp()
        self.temp_directories.append(temp_dir)
        
        try:
            # Extract KMZ contents
            with zipfile.ZipFile(kmz_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Find KML file
            kml_files = list(Path(temp_dir).glob('**/*.kml'))
            if not kml_files:
                return None, ValidationResult(
                    is_valid=False,
                    errors=["No KML files found in KMZ archive"],
                    warnings=[]
                )
            
            # Load the first KML file
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                gdf = gpd.read_file(kml_files[0])
            
            logger.info(f"Loaded {len(gdf)} features from KMZ file {kmz_path}")
            
            validation = ValidationResult(
                is_valid=True,
                errors=[],
                warnings=self._check_vector_data(gdf)
            )
            
            return gdf, validation
            
        except Exception as e:
            logger.error(f"Failed to load KMZ file {kmz_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Failed to load KMZ file: {str(e)}"],
                warnings=[]
            )
    
    def _check_vector_data(self, gdf: gpd.GeoDataFrame) -> List[str]:
        """Check vector data for common issues and return warnings."""
        warnings = []
        
        if len(gdf) == 0:
            warnings.append("Dataset contains no features")
        
        if gdf.crs is None:
            warnings.append("No coordinate reference system (CRS) defined")
        
        # Check for invalid geometries
        invalid_geoms = ~gdf.geometry.is_valid
        if invalid_geoms.any():
            warnings.append(f"{invalid_geoms.sum()} invalid geometries detected")
        
        # Check for empty geometries
        empty_geoms = gdf.geometry.is_empty
        if empty_geoms.any():
            warnings.append(f"{empty_geoms.sum()} empty geometries detected")
        
        # Check geometry types
        geom_types = gdf.geometry.geom_type.unique()
        mixed_types = [gt for gt in geom_types if gt not in ['Polygon', 'MultiPolygon']]
        if mixed_types:
            warnings.append(f"Non-polygon geometries detected: {mixed_types}")
        
        return warnings
    
    def load_raster_data(self, file_path: Union[str, Path]) -> Tuple[Optional[Any], ValidationResult]:
        """
        Load raster data and convert to vector if needed.
        
        Args:
            file_path: Path to the raster file
            
        Returns:
            Tuple of (raster data or GeoDataFrame, ValidationResult)
        """
        file_path = Path(file_path)
        file_info = self.identify_file_type(file_path)
        
        if file_info['category'] != 'raster' or not file_info['supported']:
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Unsupported raster format: {file_info['format']}"],
                warnings=[]
            )
        
        try:
            with rasterio.open(file_path) as src:
                # Read raster metadata
                metadata = {
                    'crs': src.crs,
                    'transform': src.transform,
                    'width': src.width,
                    'height': src.height,
                    'count': src.count,
                    'dtype': src.dtypes[0],
                    'bounds': src.bounds
                }
                
                logger.info(f"Loaded raster from {file_path}: {src.width}x{src.height}, {src.count} bands")
                
                validation = ValidationResult(
                    is_valid=True,
                    errors=[],
                    warnings=self._check_raster_data(src)
                )
                
                return {'source': src, 'metadata': metadata}, validation
                
        except Exception as e:
            logger.error(f"Failed to load raster data from {file_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Failed to load raster: {str(e)}"],
                warnings=[]
            )
    
    def _check_raster_data(self, raster_source) -> List[str]:
        """Check raster data for common issues."""
        warnings = []
        
        if raster_source.crs is None:
            warnings.append("Raster has no coordinate reference system")
        
        if raster_source.count > 1:
            warnings.append(f"Multi-band raster ({raster_source.count} bands) - only first band will be used")
        
        # Check for very large rasters
        total_pixels = raster_source.width * raster_source.height
        if total_pixels > 100_000_000:  # 100M pixels
            warnings.append("Very large raster - processing may be slow")
        
        return warnings
    
    def raster_to_vector(self, raster_path: Union[str, Path], 
                        band: int = 1,
                        mask_value: Optional[float] = None) -> Tuple[Optional[gpd.GeoDataFrame], ValidationResult]:
        """
        Convert raster data to vector polygons.
        
        Args:
            raster_path: Path to raster file
            band: Band number to convert (1-based)
            mask_value: Value to mask out (e.g., NoData)
            
        Returns:
            Tuple of (GeoDataFrame with polygons, ValidationResult)
        """
        try:
            with rasterio.open(raster_path) as src:
                # Read the specified band
                raster_data = src.read(band)
                
                # Apply mask if specified
                if mask_value is not None:
                    mask = raster_data != mask_value
                else:
                    mask = src.read_masks(band).astype(bool)
                
                # Extract shapes
                results = []
                for geom, value in shapes(raster_data, mask=mask, transform=src.transform):
                    results.append({
                        'geometry': geom,
                        'landcover_code': value
                    })
                
                if not results:
                    return None, ValidationResult(
                        is_valid=False,
                        errors=["No valid polygons extracted from raster"],
                        warnings=[]
                    )
                
                # Create GeoDataFrame
                gdf = gpd.GeoDataFrame(results, crs=src.crs)
                
                logger.info(f"Converted raster to {len(gdf)} vector polygons")
                
                validation = ValidationResult(
                    is_valid=True,
                    errors=[],
                    warnings=[f"Extracted {len(gdf)} polygons from raster band {band}"]
                )
                
                return gdf, validation
                
        except Exception as e:
            logger.error(f"Failed to convert raster to vector: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Raster conversion failed: {str(e)}"],
                warnings=[]
            )
    
    def load_table_data(self, file_path: Union[str, Path]) -> Tuple[Optional[pd.DataFrame], ValidationResult]:
        """
        Load tabular data from various formats.
        
        Args:
            file_path: Path to the table file
            
        Returns:
            Tuple of (DataFrame, ValidationResult)
        """
        file_path = Path(file_path)
        file_info = self.identify_file_type(file_path)
        
        if file_info['category'] != 'table' or not file_info['supported']:
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Unsupported table format: {file_info['format']}"],
                warnings=[]
            )
        
        try:
            suffix = file_path.suffix.lower()
            
            if suffix == '.csv':
                df = pd.read_csv(file_path)
            elif suffix in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            elif suffix == '.txt':
                # Try to detect delimiter
                with open(file_path, 'r') as f:
                    first_line = f.readline()
                    if '\t' in first_line:
                        df = pd.read_csv(file_path, sep='\t')
                    else:
                        df = pd.read_csv(file_path)
            else:
                raise ValueError(f"Unsupported table format: {suffix}")
            
            logger.info(f"Loaded table from {file_path}: {len(df)} rows, {len(df.columns)} columns")
            
            validation = ValidationResult(
                is_valid=True,
                errors=[],
                warnings=self._check_table_data(df)
            )
            
            return df, validation
            
        except Exception as e:
            logger.error(f"Failed to load table data from {file_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Failed to load table: {str(e)}"],
                warnings=[]
            )
    
    def _check_table_data(self, df: pd.DataFrame) -> List[str]:
        """Check table data for common issues."""
        warnings = []
        
        if len(df) == 0:
            warnings.append("Table contains no rows")
        
        if len(df.columns) == 0:
            warnings.append("Table contains no columns")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        columns_with_missing = missing_counts[missing_counts > 0]
        if len(columns_with_missing) > 0:
            warnings.append(f"Missing values detected in {len(columns_with_missing)} columns")
        
        # Check for duplicate rows
        duplicate_rows = df.duplicated().sum()
        if duplicate_rows > 0:
            warnings.append(f"{duplicate_rows} duplicate rows detected")
        
        return warnings
    
    def save_vector_data(self, gdf: gpd.GeoDataFrame, 
                        output_path: Union[str, Path],
                        format: str = 'auto') -> ValidationResult:
        """
        Save GeoDataFrame to various vector formats.
        
        Args:
            gdf: GeoDataFrame to save
            output_path: Output file path
            format: Output format ('auto', 'shapefile', 'geojson', 'gpkg')
            
        Returns:
            ValidationResult indicating success/failure
        """
        output_path = Path(output_path)
        
        # Auto-detect format from extension
        if format == 'auto':
            suffix = output_path.suffix.lower()
            format_map = {
                '.shp': 'shapefile',
                '.geojson': 'geojson',
                '.gpkg': 'gpkg',
                '.json': 'geojson'
            }
            format = format_map.get(suffix, 'geojson')
        
        try:
            if format == 'shapefile':
                # Ensure directory exists for shapefile components
                output_path.parent.mkdir(parents=True, exist_ok=True)
                gdf.to_file(output_path, driver='ESRI Shapefile')
            elif format == 'geojson':
                gdf.to_file(output_path, driver='GeoJSON')
            elif format == 'gpkg':
                gdf.to_file(output_path, driver='GPKG')
            else:
                raise ValueError(f"Unsupported output format: {format}")
            
            logger.info(f"Saved {len(gdf)} features to {output_path}")
            
            return ValidationResult(
                is_valid=True,
                errors=[],
                warnings=[]
            )
            
        except Exception as e:
            logger.error(f"Failed to save vector data to {output_path}: {str(e)}")
            return ValidationResult(
                is_valid=False,
                errors=[f"Save failed: {str(e)}"],
                warnings=[]
            )
    
    def save_table_data(self, df: pd.DataFrame,
                       output_path: Union[str, Path],
                       format: str = 'auto') -> ValidationResult:
        """
        Save DataFrame to various table formats.
        
        Args:
            df: DataFrame to save
            output_path: Output file path  
            format: Output format ('auto', 'csv', 'excel')
            
        Returns:
            ValidationResult indicating success/failure
        """
        output_path = Path(output_path)
        
        # Auto-detect format from extension
        if format == 'auto':
            suffix = output_path.suffix.lower()
            if suffix in ['.xlsx', '.xls']:
                format = 'excel'
            else:
                format = 'csv'
        
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if format == 'csv':
                df.to_csv(output_path, index=False)
            elif format == 'excel':
                df.to_excel(output_path, index=False)
            else:
                raise ValueError(f"Unsupported output format: {format}")
            
            logger.info(f"Saved table with {len(df)} rows to {output_path}")
            
            return ValidationResult(
                is_valid=True,
                errors=[],
                warnings=[]
            )
            
        except Exception as e:
            logger.error(f"Failed to save table data to {output_path}: {str(e)}")
            return ValidationResult(
                is_valid=False,
                errors=[f"Save failed: {str(e)}"],
                warnings=[]
            )
    
    def load_config_file(self, config_path: Union[str, Path]) -> Tuple[Optional[Dict], ValidationResult]:
        """
        Load configuration from YAML or JSON file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Tuple of (config dictionary, ValidationResult)
        """
        config_path = Path(config_path)
        
        if not config_path.exists():
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Configuration file not found: {config_path}"],
                warnings=[]
            )
        
        try:
            with open(config_path, 'r') as f:
                if config_path.suffix.lower() in ['.yaml', '.yml']:
                    config = yaml.safe_load(f)
                elif config_path.suffix.lower() == '.json':
                    config = json.load(f)
                else:
                    raise ValueError(f"Unsupported config format: {config_path.suffix}")
            
            logger.info(f"Loaded configuration from {config_path}")
            
            return config, ValidationResult(
                is_valid=True,
                errors=[],
                warnings=[]
            )
            
        except Exception as e:
            logger.error(f"Failed to load configuration from {config_path}: {str(e)}")
            return None, ValidationResult(
                is_valid=False,
                errors=[f"Config load failed: {str(e)}"],
                warnings=[]
            )
    
    def save_config_file(self, config: Dict, 
                        output_path: Union[str, Path],
                        format: str = 'yaml') -> ValidationResult:
        """
        Save configuration to YAML or JSON file.
        
        Args:
            config: Configuration dictionary
            output_path: Output file path
            format: Output format ('yaml' or 'json')
            
        Returns:
            ValidationResult indicating success/failure
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(output_path, 'w') as f:
                if format.lower() == 'yaml':
                    yaml.dump(config, f, default_flow_style=False, indent=2)
                elif format.lower() == 'json':
                    json.dump(config, f, indent=2)
                else:
                    raise ValueError(f"Unsupported config format: {format}")
            
            logger.info(f"Saved configuration to {output_path}")
            
            return ValidationResult(
                is_valid=True,
                errors=[],
                warnings=[]
            )
            
        except Exception as e:
            logger.error(f"Failed to save configuration to {output_path}: {str(e)}")
            return ValidationResult(
                is_valid=False,
                errors=[f"Config save failed: {str(e)}"],
                warnings=[]
            )
    
    def create_temp_directory(self) -> Path:
        """
        Create a temporary directory that will be cleaned up.
        
        Returns:
            Path to temporary directory
        """
        temp_dir = Path(tempfile.mkdtemp())
        self.temp_directories.append(str(temp_dir))
        return temp_dir
    
    def cleanup_temp_directories(self):
        """Clean up all temporary directories created by this handler."""
        for temp_dir in self.temp_directories:
            try:
                if Path(temp_dir).exists():
                    shutil.rmtree(temp_dir)
                    logger.debug(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary directory {temp_dir}: {str(e)}")
        
        self.temp_directories.clear()
    
    def get_file_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get comprehensive information about a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with file information
        """
        file_path = Path(file_path)
        
        info = {
            'exists': file_path.exists(),
            'size_bytes': 0,
            'size_mb': 0,
            'modified': None,
            'readable': False,
            'type_info': {}
        }
        
        if file_path.exists():
            try:
                stat = file_path.stat()
                info.update({
                    'size_bytes': stat.st_size,
                    'size_mb': round(stat.st_size / (1024 * 1024), 2),
                    'modified': stat.st_mtime,
                    'readable': os.access(file_path, os.R_OK)
                })
            except Exception as e:
                logger.warning(f"Could not get file stats for {file_path}: {str(e)}")
            
            info['type_info'] = self.identify_file_type(file_path)
        
        return info
    
    def batch_process_files(self, file_paths: List[Union[str, Path]], 
                           processing_func,
                           **kwargs) -> List[Tuple[Path, Any, ValidationResult]]:
        """
        Process multiple files with the same function.
        
        Args:
            file_paths: List of file paths to process
            processing_func: Function to apply to each file
            **kwargs: Additional arguments for processing function
            
        Returns:
            List of tuples (file_path, result, validation)
        """
        results = []
        
        for file_path in file_paths:
            file_path = Path(file_path)
            logger.info(f"Processing file {file_path.name}")
            
            try:
                result, validation = processing_func(file_path, **kwargs)
                results.append((file_path, result, validation))
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {str(e)}")
                results.append((file_path, None, ValidationResult(
                    is_valid=False,
                    errors=[f"Processing failed: {str(e)}"],
                    warnings=[]
                )))
        
        logger.info(f"Batch processing complete: {len(results)} files processed")
        return results
