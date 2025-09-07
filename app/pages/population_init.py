"""
Population initialization interface for deer habitat simulator.
Converts R Shiny population initialization logic to Streamlit.
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import yaml

# Import core modules
from src.core.population import DeerPopulation
from src.core.genetics import GeneticTraits
from src.core.habitat import HabitatManager

def load_population_init_page():
    """Main population initialization page"""
    st.header("🦌 Initialize Deer Population")
    
    # Check if habitat is configured
    if 'habitat_manager' not in st.session_state:
        st.warning("⚠️ Please configure habitat first in the Habitat Setup page.")
        return
    
    habitat_manager = st.session_state.habitat_manager
    
    # Display habitat summary
    display_habitat_summary(habitat_manager)
    
    # Population initialization controls
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Population Parameters")
        
        # Initial population size options
        use_k_based = st.checkbox(
            "Set initial population to K/2 (recommended)", 
            value=True,
            help="Sets initial population to half the carrying capacity for stable start"
        )
        
        if use_k_based and hasattr(habitat_manager, 'current_K'):
            suggested_pop = max(1, int(habitat_manager.current_K / 2))
            initial_pop_size = st.number_input(
                "Initial Population Size",
                min_value=0,
                max_value=int(habitat_manager.current_K * 2),
                value=suggested_pop,
                help=f"Carrying capacity (K) = {habitat_manager.current_K}"
            )
        else:
            initial_pop_size = st.number_input(
                "Initial Population Size",
                min_value=0,
                value=20,
                help="Number of deer to start the simulation with"
            )
        
        # Age distribution options
        age_distribution = st.selectbox(
            "Initial Age Distribution",
            ["young_skew", "uniform"],
            index=0,
            help="Young skew = more young deer (realistic), Uniform = even distribution"
        )
        
        # Sex ratio
        sex_ratio = st.slider(
            "Male:Female Ratio",
            min_value=0.3,
            max_value=0.7,
            value=0.5,
            step=0.05,
            help="Proportion of males in initial population"
        )
        
        # Genetic diversity options
        st.subheader("Genetic Parameters")
        
        genetic_diversity = st.selectbox(
            "Genetic Diversity Level",
            ["High", "Medium", "Low"],
            index=0,
            help="Higher diversity = more variation in traits"
        )
        
    with col2:
        st.subheader("Quick Stats")
        
        if hasattr(habitat_manager, 'current_K'):
            st.metric("Carrying Capacity (K)", f"{habitat_manager.current_K:.0f}")
            st.metric("Suggested Initial Pop", f"{max(1, int(habitat_manager.current_K / 2))}")
        
        if initial_pop_size > 0:
            expected_males = int(initial_pop_size * sex_ratio)
            expected_females = initial_pop_size - expected_males
            st.metric("Expected Males", expected_males)
            st.metric("Expected Females", expected_females)
    
    # Initialize population button
    if st.button("🚀 Initialize Population", type="primary", use_container_width=True):
        initialize_population(
            initial_pop_size=initial_pop_size,
            age_distribution=age_distribution,
            sex_ratio=sex_ratio,
            genetic_diversity=genetic_diversity,
            habitat_manager=habitat_manager
        )
    
    # Display current population if exists
    if 'population' in st.session_state:
        display_population_summary()


def display_habitat_summary(habitat_manager: HabitatManager):
    """Display summary of configured habitat"""
    st.subheader("Current Habitat Configuration")
    
    if hasattr(habitat_manager, 'total_acreage') and hasattr(habitat_manager, 'land_cover_proportions'):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Acres", f"{habitat_manager.total_acreage:.0f}")
        
        with col2:
            if hasattr(habitat_manager, 'current_K'):
                st.metric("Carrying Capacity", f"{habitat_manager.current_K:.0f}")
        
        # Display land cover breakdown
        if hasattr(habitat_manager, 'land_cover_proportions'):
            proportions = habitat_manager.land_cover_proportions
            
            with col3:
                if 'forest' in proportions:
                    forest_acres = habitat_manager.total_acreage * proportions['forest']
                    st.metric("Forest Acres", f"{forest_acres:.0f}")
            
            with col4:
                if 'agriculture' in proportions:
                    ag_acres = habitat_manager.total_acreage * proportions['agriculture']
                    st.metric("Agriculture Acres", f"{ag_acres:.0f}")


def initialize_population(
    initial_pop_size: int,
    age_distribution: str,
    sex_ratio: float,
    genetic_diversity: str,
    habitat_manager: HabitatManager
):
    """Initialize the deer population with specified parameters"""
    
    try:
        with st.spinner("Initializing deer population..."):
            
            # Set genetic parameters based on diversity level
            genetic_params = get_genetic_parameters(genetic_diversity)
            
            # Initialize genetics system
            genetics = GeneticTraits(genetic_params)
            
            # Initialize population
            population = DeerPopulation(
                genetics=genetics,
                habitat_manager=habitat_manager
            )
            
            # Generate initial population
            population.initialize_population(
                num_deer=initial_pop_size,
                age_distribution=age_distribution,
                sex_ratio=sex_ratio,
                current_year=0
            )
            
            # Store in session state
            st.session_state.population = population
            st.session_state.current_year = 0
            st.session_state.simulation_history = []
            
            # Initialize population tracking
            initial_stats = population.get_population_stats()
            st.session_state.simulation_history.append({
                'year': 0,
                'total_population': initial_stats['total_alive'],
                'males': initial_stats['males'],
                'females': initial_stats['females'],
                'fawns': initial_stats['fawns'],
                'carrying_capacity': habitat_manager.current_K if hasattr(habitat_manager, 'current_K') else 0
            })
            
            st.success(f"✅ Successfully initialized population with {initial_pop_size} deer!")
            st.rerun()
            
    except Exception as e:
        st.error(f"❌ Error initializing population: {str(e)}")
        st.exception(e)


def get_genetic_parameters(diversity_level: str) -> Dict[str, Any]:
    """Get genetic parameters based on diversity level"""
    
    base_params = {
        'max_body_weight_mean_buck': 250,
        'max_body_weight_sd_buck': 30,
        'max_antler_score_mean_buck': 155,
        'max_antler_score_sd_buck': 20,
        'doe_body_weight_factor_mean': 0.8,
        'doe_body_weight_factor_sd': 0.08
    }
    
    if diversity_level == "High":
        # Increase standard deviations for more variation
        base_params['max_body_weight_sd_buck'] = 40
        base_params['max_antler_score_sd_buck'] = 25
        base_params['doe_body_weight_factor_sd'] = 0.12
    elif diversity_level == "Low":
        # Decrease standard deviations for less variation
        base_params['max_body_weight_sd_buck'] = 20
        base_params['max_antler_score_sd_buck'] = 15
        base_params['doe_body_weight_factor_sd'] = 0.05
    
    return base_params


def display_population_summary():
    """Display summary of current population"""
    
    if 'population' not in st.session_state:
        return
    
    population = st.session_state.population
    stats = population.get_population_stats()
    
    st.subheader("Current Population Summary")
    
    # Main metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Population", stats['total_alive'])
    
    with col2:
        st.metric("Males", stats['males'])
    
    with col3:
        st.metric("Females", stats['females'])
    
    with col4:
        st.metric("Fawns (Age 0)", stats['fawns'])
    
    with col5:
        st.metric("Average Age", f"{stats['average_age']:.1f}")
    
    # Age distribution chart
    if stats['total_alive'] > 0:
        st.subheader("Age Distribution")
        
        # Get population dataframe
        pop_df = population.get_population_dataframe()
        alive_df = pop_df[pop_df['alive'] == True]
        
        if len(alive_df) > 0:
            # Create age distribution chart
            import plotly.express as px
            
            fig = px.histogram(
                alive_df, 
                x='age', 
                color='sex',
                title='Population Age Distribution',
                labels={'age': 'Age (years)', 'count': 'Number of Deer'},
                color_discrete_map={'Male': '#87CEEB', 'Female': '#F08080'}
            )
            
            fig.update_layout(
                xaxis_title="Age (years)",
                yaxis_title="Number of Deer",
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Population data table
    with st.expander("View Detailed Population Data"):
        pop_df = population.get_population_dataframe()
        alive_df = pop_df[pop_df['alive'] == True].copy()
        
        if len(alive_df) > 0:
            # Round numeric columns for display
            numeric_cols = alive_df.select_dtypes(include=[np.number]).columns
            alive_df[numeric_cols] = alive_df[numeric_cols].round(1)
            
            st.dataframe(
                alive_df[['id', 'sex', 'age', 'current_weight', 'current_antler_score', 
                         'genetic_max_weight', 'genetic_max_antler_score']],
                use_container_width=True
            )
        else:
            st.info("No living deer in population")


def reset_population():
    """Reset the population to empty state"""
    if st.button("🔄 Reset Population", type="secondary"):
        if st.session_state.get('population') is not None:
            # Confirmation
            if st.checkbox("Confirm reset - this will delete current population"):
                for key in ['population', 'simulation_history', 'current_year']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.success("Population reset successfully")
                st.rerun()


# Add this to the end of the file
if __name__ == "__main__":
    load_population_init_page()
