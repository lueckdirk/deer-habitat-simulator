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
        total_acre
