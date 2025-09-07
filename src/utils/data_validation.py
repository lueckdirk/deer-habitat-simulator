"""
Data validation utilities for deer habitat simulator.
Ensures data integrity and parameter validity throughout the simulation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union
from pathlib import Path
import geopandas as gpd

class ValidationError(Exception):
    """Custom exception for validation errors"""
    pass

class DataValidator:
    """Comprehensive data validation for simulation components"""
    
    @staticmethod
    def validate_population_data(population_df: pd.DataFrame) -> Dict[str, Any]:
        """Validate population dataframe structure and content"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        required_columns = ['id', 'sex', 'age', 'alive', 'current_weight', 
                           'genetic_max_weight', 'year_born']
        
        # Check required columns
        missing_cols = set(required_columns) - set(population_df.columns)
        if missing_cols:
            validation_results['errors'].append(f"Missing required columns: {missing_cols}")
            validation_results['valid'] = False
        
        if not validation_results['valid']:
            return validation_results
        
        # Validate data types and ranges
        try:
            # ID should be unique
            if population_df['id'].duplicated().any():
                validation_results['errors'].append("Duplicate deer IDs found")
                validation_results['valid'] = False
            
            # Age validation
            invalid_ages = population_df[(population_df['age'] < 0) | (population_df['age'] > 15)]
            if len(invalid_ages) > 0:
                validation_results['warnings'].append(f"{len(invalid_ages)} deer with unusual ages (< 0 or > 15)")
            
            # Weight validation
            invalid_weights = population_df[(population_df['current_weight'] <= 0) | 
                                          (population_df['current_weight'] > 500)]
            if len(invalid_weights) > 0:
                validation_results['warnings'].append(f"{len(invalid_weights)} deer with invalid weights")
            
            # Sex validation
            valid_sexes = {'Male', 'Female'}
            invalid_sex = population_df[~population_df['sex'].isin(valid_sexes)]
            if len(invalid_sex) > 0:
                validation_results['errors'].append(f"{len(invalid_sex)} deer with invalid sex values")
                validation_results['valid'] = False
            
            # Genetic vs current weight consistency
            weight_ratio = population_df['current_weight'] / population_df['genetic_max_weight']
            extreme_ratios = weight_ratio[(weight_ratio > 1.2) | (weight_ratio < 0.1)]
            if len(extreme_ratios) > 0:
                validation_results['warnings'].append(
                    f"{len(extreme_ratios)} deer with extreme weight ratios (current/genetic)"
                )
            
        except Exception as e:
            validation_results['errors'].append(f"Data validation error: {str(e)}")
            validation_results['valid'] = False
        
        # Summary statistics
        if len(population_df) > 0:
            alive_deer = population_df[population_df['alive'] == True]
            validation_results['summary'] = {
                'total_deer': len(population_df),
                'alive_deer': len(alive_deer),
                'males': len(alive_deer[alive_deer['sex'] == 'Male']),
                'females': len(alive_deer[alive_deer['sex'] == 'Female']),
                'avg_age': alive_deer['age'].mean() if len(alive_deer) > 0 else 0,
                'avg_weight': alive_deer['current_weight'].mean() if len(alive_deer) > 0 else 0
            }
        
        return validation_results
    
    @staticmethod
    def validate_habitat_data(habitat_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate habitat configuration data"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        required_keys = ['total_acreage', 'land_cover_proportions']
        
        # Check required keys
        missing_keys = set(required_keys) - set(habitat_data.keys())
        if missing_keys:
            validation_results['errors'].append(f"Missing required habitat data: {missing_keys}")
            validation_results['valid'] = False
            return validation_results
        
        # Validate total acreage
        total_acreage = habitat_data['total_acreage']
        if not isinstance(total_acreage, (int, float)) or total_acreage <= 0:
            validation_results['errors'].append("Total acreage must be a positive number")
            validation_results['valid'] = False
        
        if total_acreage > 50000:
            validation_results['warnings'].append("Very large property (>50k acres) - verify accuracy")
        
        # Validate land cover proportions
        proportions = habitat_data['land_cover_proportions']
        if not isinstance(proportions, dict):
            validation_results['errors'].append("Land cover proportions must be a dictionary")
            validation_results['valid'] = False
            return validation_results
        
        # Check proportion values
        total_proportion = sum(proportions.values())
        if abs(total_proportion - 1.0) > 0.01:
            validation_results['warnings'].append(
                f"Land cover proportions sum to {total_proportion:.3f}, not 1.0"
            )
        
        for land_type, proportion in proportions.items():
            if not isinstance(proportion, (int, float)) or proportion < 0 or proportion > 1:
                validation_results['errors'].append(
                    f"Invalid proportion for {land_type}: {proportion}"
                )
                validation_results['valid'] = False
        
        # Check for recognized land types
        recognized_types = {'forest', 'agriculture', 'wetlands', 'grassland', 'urban'}
        unknown_types = set(proportions.keys()) - recognized_types
        if unknown_types:
            validation_results['warnings'].append(f"Unknown land types: {unknown_types}")
        
        validation_results['summary'] = {
            'total_acres': total_acreage,
            'land_types': list(proportions.keys()),
            'largest_type': max(proportions.items(), key=lambda x: x[1])[0],
            'type_count': len(proportions)
        }
        
        return validation_results
    
    @staticmethod
    def validate_simulation_parameters(params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate simulation parameter values"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        # Mortality parameters
        if 'mortality' in params:
            mortality = params['mortality']
            
            if 'base_mortality_rate' in mortality:
                rate = mortality['base_mortality_rate']
                if not 0 <= rate <= 1:
                    validation_results['errors'].append(
                        f"Base mortality rate {rate} must be between 0 and 1"
                    )
                    validation_results['valid'] = False
                elif rate > 0.3:
                    validation_results['warnings'].append(
                        f"Very high base mortality rate: {rate}"
                    )
            
            if 'fawn_mortality_factor' in mortality:
                factor = mortality['fawn_mortality_factor']
                if factor < 1.0:
                    validation_results['warnings'].append(
                        "Fawn mortality factor < 1.0 means fawns survive better than adults"
                    )
        
        # Reproduction parameters
        if 'reproduction' in params:
            reproduction = params['reproduction']
            
            if 'birth_rate' in reproduction:
                birth_rate = reproduction['birth_rate']
                if isinstance(birth_rate, dict) and 'mean' in birth_rate:
                    mean_rate = birth_rate['mean']
                    if mean_rate < 0:
                        validation_results['errors'].append("Negative birth rate not allowed")
                        validation_results['valid'] = False
                    elif mean_rate > 3.0:
                        validation_results['warnings'].append(
                            f"Very high birth rate: {mean_rate} fawns per doe"
                        )
        
        # Genetic parameters
        if 'genetics' in params:
            genetics = params['genetics']
            
            if 'max_body_weight_mean_buck' in genetics:
                weight = genetics['max_body_weight_mean_buck']
                if weight < 100 or weight > 400:
                    validation_results['warnings'].append(
                        f"Unusual buck weight: {weight} lbs"
                    )
        
        return validation_results
    
    @staticmethod
    def validate_shapefile_data(shapefile_path: Union[str, Path]) -> Dict[str, Any]:
        """Validate shapefile for habitat analysis"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        try:
            # Check if file exists
            if not Path(shapefile_path).exists():
                validation_results['errors'].append(f"Shapefile not found: {shapefile_path}")
                validation_results['valid'] = False
                return validation_results
            
            # Load shapefile
            gdf = gpd.read_file(shapefile_path)
            
            # Check for empty geometries
            empty_geoms = gdf.geometry.isna() | gdf.geometry.is_empty
            if empty_geoms.any():
                validation_results['warnings'].append(
                    f"{empty_geoms.sum()} features have empty geometries"
                )
            
            # Check coordinate system
            if gdf.crs is None:
                validation_results['warnings'].append("No coordinate reference system defined")
            elif gdf.crs.to_epsg() != 4326:  # WGS84
                validation_results['warnings'].append(
                    f"CRS is {gdf.crs}, consider reprojecting to WGS84"
                )
            
            # Calculate areas
            if not gdf.geometry.is_empty.all():
                if gdf.crs and gdf.crs.is_geographic:
                    # Project to calculate area in meters
                    gdf_proj = gdf.to_crs('EPSG:3857')  # Web Mercator
                    areas_m2 = gdf_proj.geometry.area
                    areas_acres = areas_m2 * 0.000247105  # Convert to acres
                else:
                    areas_m2 = gdf.geometry.area
                    areas_acres = areas_m2 * 0.000247105
                
                total_acres = areas_acres.sum()
                
                validation_results['summary'] = {
                    'feature_count': len(gdf),
                    'total_area_acres': total_acres,
                    'avg_area_acres': areas_acres.mean(),
                    'has_crs': gdf.crs is not None,
                    'columns': list(gdf.columns)
                }
                
                # Check for very small or large polygons
                small_polygons = areas_acres < 0.1
                large_polygons = areas_acres > 10000
                
                if small_polygons.any():
                    validation_results['warnings'].append(
                        f"{small_polygons.sum()} very small polygons (< 0.1 acre)"
                    )
                
                if large_polygons.any():
                    validation_results['warnings'].append(
                        f"{large_polygons.sum()} very large polygons (> 10,000 acres)"
                    )
        
        except Exception as e:
            validation_results['errors'].append(f"Error reading shapefile: {str(e)}")
            validation_results['valid'] = False
        
        return validation_results
    
    @staticmethod
    def validate_csv_data(csv_path: Union[str, Path], expected_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Validate CSV file for data import"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        try:
            # Check if file exists
            if not Path(csv_path).exists():
                validation_results['errors'].append(f"CSV file not found: {csv_path}")
                validation_results['valid'] = False
                return validation_results
            
            # Read CSV
            df = pd.read_csv(csv_path)
            
            # Basic structure validation
            if len(df) == 0:
                validation_results['warnings'].append("CSV file is empty")
            
            # Check expected columns
            if expected_columns:
                missing_cols = set(expected_columns) - set(df.columns)
                if missing_cols:
                    validation_results['errors'].append(
                        f"Missing expected columns: {missing_cols}"
                    )
                    validation_results['valid'] = False
            
            # Check for completely empty columns
            empty_cols = df.columns[df.isnull().all()].tolist()
            if empty_cols:
                validation_results['warnings'].append(
                    f"Completely empty columns: {empty_cols}"
                )
            
            # Check data types
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            text_cols = df.select_dtypes(include=['object']).columns.tolist()
            
            validation_results['summary'] = {
                'row_count': len(df),
                'column_count': len(df.columns),
                'numeric_columns': numeric_cols,
                'text_columns': text_cols,
                'missing_data_percent': (df.isnull().sum().sum() / df.size) * 100
            }
        
        except Exception as e:
            validation_results['errors'].append(f"Error reading CSV: {str(e)}")
            validation_results['valid'] = False
        
        return validation_results
    
    @staticmethod
    def validate_model_outputs(results: Dict[str, Any]) -> Dict[str, Any]:
        """Validate simulation output results"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {}
        }
        
        required_keys = ['population_stats', 'carrying_capacity', 'year']
        missing_keys = set(required_keys) - set(results.keys())
        if missing_keys:
            validation_results['errors'].append(f"Missing required output keys: {missing_keys}")
            validation_results['valid'] = False
            return validation_results
        
        # Validate population stats
        pop_stats = results['population_stats']
        if not isinstance(pop_stats, dict):
            validation_results['errors'].append("Population stats must be a dictionary")
            validation_results['valid'] = False
        else:
            required_stats = ['total_alive', 'males', 'females']
            missing_stats = set(required_stats) - set(pop_stats.keys())
            if missing_stats:
                validation_results['errors'].append(
                    f"Missing population stats: {missing_stats}"
                )
                validation_results['valid'] = False
            
            # Check for negative populations
            for stat, value in pop_stats.items():
                if isinstance(value, (int, float)) and value < 0:
                    validation_results['errors'].append(f"Negative {stat}: {value}")
                    validation_results['valid'] = False
        
        # Validate carrying capacity
        k = results['carrying_capacity']
        if not isinstance(k, (int, float)) or k < 0:
            validation_results['errors'].append(f"Invalid carrying capacity: {k}")
            validation_results['valid'] = False
        
        validation_results['summary'] = {
            'year': results.get('year', 'unknown'),
            'population': pop_stats.get('total_alive', 0) if isinstance(pop_stats, dict) else 0,
            'carrying_capacity': k,
            'output_keys': list(results.keys())
        }
        
        return validation_results


class ParameterValidator:
    """Specialized validator for simulation parameters"""
    
    @staticmethod
    def validate_age_range(age: Union[int, float], min_age: int = 0, max_age: int = 15) -> bool:
        """Validate age is within reasonable range for deer"""
        return min_age <= age <= max_age
    
    @staticmethod
    def validate_weight_range(weight: Union[int, float], min_weight: int = 20, max_weight: int = 400) -> bool:
        """Validate weight is within reasonable range for deer"""
        return min_weight <= weight <= max_weight
    
    @staticmethod
    def validate_probability(value: Union[int, float]) -> bool:
        """Validate value is a valid probability (0-1)"""
        return 0 <= value <= 1
    
    @staticmethod
    def validate_rate(value: Union[int, float], min_rate: float = 0, max_rate: float = 10) -> bool:
        """Validate rate parameter"""
        return min_rate <= value <= max_rate
    
    @staticmethod
    def check_parameter_consistency(params: Dict[str, Any]) -> List[str]:
        """Check for inconsistencies between parameters"""
        warnings = []
        
        # Example consistency checks
        if 'mortality' in params and 'reproduction' in params:
            mortality_rate = params['mortality'].get('base_mortality_rate', 0.15)
            birth_rate = params['reproduction'].get('birth_rate', {}).get('mean', 1.7)
            
            # Simple check: very high mortality with low birth rate = decline
            if mortality_rate > 0.25 and birth_rate < 1.0:
                warnings.append("High mortality + low birth rate may cause population decline")
        
        return warnings


def run_comprehensive_validation(data: Dict[str, Any]) -> Dict[str, Any]:
    """Run all applicable validations on simulation data"""
    all_results = {}
    
    validator = DataValidator()
    
    # Validate different data types
    if 'population_df' in data:
        all_results['population'] = validator.validate_population_data(data['population_df'])
    
    if 'habitat_data' in data:
        all_results['habitat'] = validator.validate_habitat_data(data['habitat_data'])
    
    if 'parameters' in data:
        all_results['parameters'] = validator.validate_simulation_parameters(data['parameters'])
    
    if 'simulation_results' in data:
        all_results['outputs'] = validator.validate_model_outputs(data['simulation_results'])
    
    # Overall summary
    overall_valid = all(result.get('valid', True) for result in all_results.values())
    total_errors = sum(len(result.get('errors', [])) for result in all_results.values())
    total_warnings = sum(len(result.get('warnings', [])) for result in all_results.values())
    
    all_results['overall'] = {
        'valid': overall_valid,
        'total_errors': total_errors,
        'total_warnings': total_warnings,
        'components_validated': list(all_results.keys())
    }
    
    return all_results


if __name__ == "__main__":
    # Example usage
    test_data = {
        'habitat_data': {
            'total_acreage': 1000,
            'land_cover_proportions': {
                'forest': 0.6,
                'agriculture': 0.3,
                'wetlands': 0.1
            }
        },
        'parameters': {
            'mortality': {
                'base_mortality_rate': 0.15,
                'fawn_mortality_factor': 2.0
            },
            'reproduction': {
                'birth_rate': {'mean': 1.7, 'sd': 0.3}
            }
        }
    }
    
    results = run_comprehensive_validation(test_data)
    print("Validation Results:", results)
