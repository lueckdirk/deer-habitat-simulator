"""
Dynamic parameter adjustment components for deer habitat simulator.
Provides UI controls for modifying simulation parameters in real-time.
"""

import streamlit as st
import yaml
from typing import Dict, Any, Optional, Union
from pathlib import Path

class ParameterController:
    """Manages dynamic parameter controls and validation"""
    
    def __init__(self):
        self.config_path = Path("config")
        self.load_default_parameters()
    
    def load_default_parameters(self):
        """Load default parameters from config files"""
        try:
            # Load simulation parameters
            with open(self.config_path / "simulation_params.yaml", 'r') as f:
                self.sim_params = yaml.safe_load(f)
            
            # Load species parameters
            with open(self.config_path / "species_params.yaml", 'r') as f:
                self.species_params = yaml.safe_load(f)
                
        except FileNotFoundError as e:
            st.error(f"Configuration file not found: {e}")
            self.sim_params = self._get_fallback_sim_params()
            self.species_params = self._get_fallback_species_params()
    
    def _get_fallback_sim_params(self) -> Dict[str, Any]:
        """Fallback simulation parameters if config files unavailable"""
        return {
            'mortality': {
                'base_mortality_rate': {'mean': 0.15, 'sd': 0.04},
                'fawn_mortality_factor': 2.0,
                'yearling_mortality_factor': 1.5,
                'old_age_mortality_start': 8,
                'old_age_mortality_addition': 0.25,
                'density_dependent_strength': 1.50
            },
            'reproduction': {
                'birth_rate': {'mean': 1.7, 'sd': 0.3},
                'min_breeding_age_doe': 2,
                'max_litter_size': 3
            },
            'habitat': {
                'overgrazing_impact_factor': 0.10,
                'min_forage_after_overgrazing': 0.20
            }
        }
    
    def _get_fallback_species_params(self) -> Dict[str, Any]:
        """Fallback species parameters if config files unavailable"""
        return {
            'genetics': {
                'max_body_weight_mean_buck': 250,
                'max_body_weight_sd_buck': 30,
                'max_antler_score_mean_buck': 155,
                'max_antler_score_sd_buck': 20,
                'doe_body_weight_factor_mean': 0.8,
                'doe_body_weight_factor_sd': 0.08
            },
            'development': {
                'weight_maturity_age_buck': 5,
                'weight_maturity_age_doe': 4,
                'antler_maturity_age_buck': 6
            }
        }
    
    def create_mortality_controls(self) -> Dict[str, float]:
        """Create mortality parameter controls"""
        st.subheader("Mortality Parameters")
        
        params = {}
        
        col1, col2 = st.columns(2)
        
        with col1:
            params['base_mortality_rate'] = st.slider(
                "Base Annual Mortality Rate",
                min_value=0.05,
                max_value=0.30,
                value=float(self.sim_params['mortality']['base_mortality_rate']['mean']),
                step=0.01,
                format="%.2f",
                help="Base probability of death per year for adult deer"
            )
            
            params['fawn_mortality_factor'] = st.slider(
                "Fawn Mortality Multiplier",
                min_value=1.0,
                max_value=4.0,
                value=float(self.sim_params['mortality']['fawn_mortality_factor']),
                step=0.1,
                help="Multiplier for fawn mortality (higher = more dangerous for fawns)"
            )
            
            params['density_dependent_strength'] = st.slider(
                "Density-Dependent Mortality Strength",
                min_value=0.0,
                max_value=3.0,
                value=float(self.sim_params['mortality']['density_dependent_strength']),
                step=0.1,
                help="How strongly overpopulation increases mortality"
            )
        
        with col2:
            params['yearling_mortality_factor'] = st.slider(
                "Yearling Mortality Multiplier",
                min_value=1.0,
                max_value=3.0,
                value=float(self.sim_params['mortality']['yearling_mortality_factor']),
                step=0.1,
                help="Multiplier for yearling mortality"
            )
            
            params['old_age_mortality_start'] = st.slider(
                "Old Age Mortality Start (years)",
                min_value=5,
                max_value=12,
                value=int(self.sim_params['mortality']['old_age_mortality_start']),
                step=1,
                help="Age when old-age mortality begins to increase"
            )
            
            params['old_age_mortality_addition'] = st.slider(
                "Old Age Mortality Addition",
                min_value=0.0,
                max_value=0.5,
                value=float(self.sim_params['mortality']['old_age_mortality_addition']),
                step=0.01,
                help="Additional mortality per year beyond old age start"
            )
        
        return params
    
    def create_reproduction_controls(self) -> Dict[str, Union[float, int]]:
        """Create reproduction parameter controls"""
        st.subheader("Reproduction Parameters")
        
        params = {}
        
        col1, col2 = st.columns(2)
        
        with col1:
            params['birth_rate_mean'] = st.slider(
                "Average Birth Rate",
                min_value=0.5,
                max_value=3.0,
                value=float(self.sim_params['reproduction']['birth_rate']['mean']),
                step=0.1,
                help="Average number of fawns per doe per year"
            )
            
            params['min_breeding_age_doe'] = st.slider(
                "Minimum Breeding Age (Does)",
                min_value=1,
                max_value=4,
                value=int(self.sim_params['reproduction']['min_breeding_age_doe']),
                step=1,
                help="Minimum age for does to start breeding"
            )
        
        with col2:
            params['birth_rate_sd'] = st.slider(
                "Birth Rate Variation",
                min_value=0.1,
                max_value=1.0,
                value=float(self.sim_params['reproduction']['birth_rate']['sd']),
                step=0.1,
                help="Standard deviation of birth rate (higher = more variation)"
            )
            
            params['max_litter_size'] = st.slider(
                "Maximum Litter Size",
                min_value=1,
                max_value=4,
                value=int(self.sim_params['reproduction']['max_litter_size']),
                step=1,
                help="Maximum number of fawns per birth"
            )
        
        return params
    
    def create_genetics_controls(self) -> Dict[str, float]:
        """Create genetic parameter controls"""
        st.subheader("Genetic Parameters")
        
        params = {}
        
        col1, col2 = st.columns(2)
        
        with col1:
            params['max_body_weight_mean_buck'] = st.slider(
                "Average Buck Max Weight (lbs)",
                min_value=180,
                max_value=350,
                value=int(self.species_params['genetics']['max_body_weight_mean_buck']),
                step=5,
                help="Average maximum body weight for mature bucks"
            )
            
            params['max_body_weight_sd_buck'] = st.slider(
                "Buck Weight Variation",
                min_value=15,
                max_value=60,
                value=int(self.species_params['genetics']['max_body_weight_sd_buck']),
                step=5,
                help="Standard deviation of buck weights"
            )
            
            params['doe_body_weight_factor_mean'] = st.slider(
                "Doe Weight Factor",
                min_value=0.6,
                max_value=0.9,
                value=float(self.species_params['genetics']['doe_body_weight_factor_mean']),
                step=0.05,
                help="Doe weight as fraction of buck weight"
            )
        
        with col2:
            params['max_antler_score_mean_buck'] = st.slider(
                "Average Buck Max Antler Score",
                min_value=100,
                max_value=220,
                value=int(self.species_params['genetics']['max_antler_score_mean_buck']),
                step=5,
                help="Average maximum antler score for mature bucks"
            )
            
            params['max_antler_score_sd_buck'] = st.slider(
                "Antler Score Variation",
                min_value=10,
                max_value=40,
                value=int(self.species_params['genetics']['max_antler_score_sd_buck']),
                step=2,
                help="Standard deviation of antler scores"
            )
            
            params['doe_body_weight_factor_sd'] = st.slider(
                "Doe Weight Factor Variation",
                min_value=0.02,
                max_value=0.15,
                value=float(self.species_params['genetics']['doe_body_weight_factor_sd']),
                step=0.01,
                help="Variation in doe weight factor"
            )
        
        return params
    
    def create_habitat_controls(self) -> Dict[str, float]:
        """Create habitat parameter controls"""
        st.subheader("Habitat Parameters")
        
        params = {}
        
        col1, col2 = st.columns(2)
        
        with col1:
            params['overgrazing_impact_factor'] = st.slider(
                "Overgrazing Impact Factor",
                min_value=0.0,
                max_value=0.25,
                value=float(self.sim_params['habitat']['overgrazing_impact_factor']),
                step=0.01,
                help="How much overpopulation reduces next year's forage"
            )
        
        with col2:
            params['min_forage_after_overgrazing'] = st.slider(
                "Minimum Forage After Overgrazing",
                min_value=0.1,
                max_value=0.5,
                value=float(self.sim_params['habitat']['min_forage_after_overgrazing']),
                step=0.05,
                help="Minimum forage as fraction of normal (prevents total collapse)"
            )
        
        return params
    
    def create_environmental_controls(self) -> Dict[str, Any]:
        """Create environmental variation controls"""
        st.subheader("Environmental Variation")
        
        params = {}
        
        col1, col2 = st.columns(2)
        
        with col1:
            params['weather_variation'] = st.slider(
                "Weather Impact on Forage",
                min_value=0.0,
                max_value=0.3,
                value=0.1,
                step=0.05,
                help="Random year-to-year variation in forage production"
            )
            
            params['seasonal_variation'] = st.checkbox(
                "Enable Seasonal Carrying Capacity",
                value=False,
                help="Allow carrying capacity to vary by season"
            )
        
        with col2:
            if params['seasonal_variation']:
                params['winter_k_reduction'] = st.slider(
                    "Winter K Reduction Factor",
                    min_value=0.5,
                    max_value=0.9,
                    value=0.7,
                    step=0.05,
                    help="Fraction of full carrying capacity available in winter"
                )
            
            params['disease_events'] = st.checkbox(
                "Enable Disease Events",
                value=False,
                help="Allow random disease outbreaks"
            )
            
            if params['disease_events']:
                params['disease_probability'] = st.slider(
                    "Annual Disease Probability",
                    min_value=0.01,
                    max_value=0.1,
                    value=0.02,
                    step=0.01,
                    help="Probability of disease outbreak per year"
                )
        
        return params
    
    def create_management_controls(self) -> Dict[str, Any]:
        """Create management scenario controls"""
        st.subheader("Management Scenarios")
        
        params = {}
        
        management_type = st.selectbox(
            "Management Strategy",
            ["None", "Harvest", "Supplemental Feeding", "Habitat Improvement"],
            index=0,
            help="Select management intervention"
        )
        
        params['management_type'] = management_type
        
        if management_type == "Harvest":
            col1, col2 = st.columns(2)
            with col1:
                params['harvest_rate_bucks'] = st.slider(
                    "Buck Harvest Rate",
                    min_value=0.0,
                    max_value=0.5,
                    value=0.1,
                    step=0.05,
                    help="Annual harvest rate for bucks"
                )
            with col2:
                params['harvest_rate_does'] = st.slider(
                    "Doe Harvest Rate",
                    min_value=0.0,
                    max_value=0.3,
                    value=0.05,
                    step=0.05,
                    help="Annual harvest rate for does"
                )
        
        elif management_type == "Supplemental Feeding":
            params['feeding_k_boost'] = st.slider(
                "Carrying Capacity Boost from Feeding",
                min_value=1.0,
                max_value=2.0,
                value=1.2,
                step=0.1,
                help="Multiplier for carrying capacity with supplemental feeding"
            )
        
        elif management_type == "Habitat Improvement":
            params['habitat_improvement_factor'] = st.slider(
                "Habitat Quality Improvement",
                min_value=1.0,
                max_value=1.8,
                value=1.3,
                step=0.1,
                help="Multiplier for forage production with habitat improvement"
            )
        
        return params
    
    def save_parameters(self, parameters: Dict[str, Any], filename: Optional[str] = None):
        """Save current parameters to file"""
        if filename is None:
            filename = f"custom_parameters_{int(st.time.time())}.yaml"
        
        try:
            output_path = Path("data/outputs") / filename
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                yaml.dump(parameters, f, default_flow_style=False, indent=2)
            
            st.success(f"Parameters saved to {output_path}")
            
        except Exception as e:
            st.error(f"Error saving parameters: {e}")
    
    def load_parameters(self, filepath: str) -> Dict[str, Any]:
        """Load parameters from file"""
        try:
            with open(filepath, 'r') as f:
                parameters = yaml.safe_load(f)
            return parameters
        except Exception as e:
            st.error(f"Error loading parameters: {e}")
            return {}
    
    def validate_parameters(self, parameters: Dict[str, Any]) -> Dict[str, str]:
        """Validate parameter values and return any warnings"""
        warnings = {}
        
        # Check mortality rates
        if 'base_mortality_rate' in parameters:
            if parameters['base_mortality_rate'] > 0.25:
                warnings['mortality'] = "Very high mortality rate may lead to population collapse"
        
        # Check reproduction rates
        if 'birth_rate_mean' in parameters:
            if parameters['birth_rate_mean'] < 0.8:
                warnings['reproduction'] = "Low birth rate may not sustain population"
            elif parameters['birth_rate_mean'] > 2.5:
                warnings['reproduction'] = "Very high birth rate may cause rapid overpopulation"
        
        # Check genetic parameters
        if 'max_body_weight_mean_buck' in parameters:
            if parameters['max_body_weight_mean_buck'] < 200:
                warnings['genetics'] = "Low buck weights may indicate poor habitat quality"
        
        return warnings


def create_parameter_sidebar():
    """Create parameter control sidebar"""
    with st.sidebar:
        st.header("Simulation Parameters")
        
        controller = ParameterController()
        
        # Parameter categories
        param_category = st.selectbox(
            "Parameter Category",
            ["Mortality", "Reproduction", "Genetics", "Habitat", "Environment", "Management"],
            key="param_category"
        )
        
        parameters = {}
        
        if param_category == "Mortality":
            parameters.update(controller.create_mortality_controls())
        elif param_category == "Reproduction":
            parameters.update(controller.create_reproduction_controls())
        elif param_category == "Genetics":
            parameters.update(controller.create_genetics_controls())
        elif param_category == "Habitat":
            parameters.update(controller.create_habitat_controls())
        elif param_category == "Environment":
            parameters.update(controller.create_environmental_controls())
        elif param_category == "Management":
            parameters.update(controller.create_management_controls())
        
        # Save/Load controls
        st.subheader("Parameter Management")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Save Current"):
                controller.save_parameters(parameters)
        
        with col2:
            if st.button("Reset to Default"):
                st.rerun()
        
        # Store parameters in session state
        if parameters:
            if 'custom_parameters' not in st.session_state:
                st.session_state.custom_parameters = {}
            st.session_state.custom_parameters.update(parameters)
            
            # Validate parameters
            warnings = controller.validate_parameters(parameters)
            for category, warning in warnings.items():
                st.warning(f"{category.title()}: {warning}")
        
        return parameters


if __name__ == "__main__":
    create_parameter_sidebar()
