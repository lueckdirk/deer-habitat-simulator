# app/main.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import io
import zipfile
from pathlib import Path
import yaml
import json
import logging
from typing import Dict, List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import simulation components
try:
    from src.core.simulation import DeerSimulation, SimulationParameters, create_default_simulation
    from src.core.population import DeerPopulation, AgeClass, Sex
    from src.core.habitat import (HabitatManager, HabitatPatch, HabitatType, 
                                 ManagementAction, StandardQualityCalculator)
    from src.core.genetics import GeneticSystem
except ImportError as e:
    st.error(f"Failed to import simulation components: {e}")
    st.info("Please ensure the src/ directory is in your Python path")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Deer Habitat Simulation",
    page_icon="🦌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 1.5rem;
        color: #228B22;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #90EE90;
        padding-bottom: 0.5rem;
    }
    .metric-container {
        background-color: #f0f8f0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #228B22;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    """Initialize session state variables"""
    if 'simulation_results' not in st.session_state:
        st.session_state.simulation_results = None
    if 'habitat_manager' not in st.session_state:
        st.session_state.habitat_manager = HabitatManager()
    if 'simulation_parameters' not in st.session_state:
        st.session_state.simulation_parameters = SimulationParameters()
    if 'current_simulation' not in st.session_state:
        st.session_state.current_simulation = None

def create_sample_habitat() -> HabitatManager:
    """Create sample habitat for demonstration"""
    manager = HabitatManager()
    
    # Sample habitat patches with realistic data
    patches = [
        HabitatPatch("oak_forest", HabitatType.FOREST_DECIDUOUS, 45.2, 
                    -88.4497, 43.7716, 2800),  # Fond du Lac area coordinates
        HabitatPatch("corn_field_1", HabitatType.AGRICULTURE_CROPLAND, 28.7, 
                    -88.4400, 43.7800, 2200),
        HabitatPatch("wetland_marsh", HabitatType.WETLAND_MARSH, 12.3, 
                    -88.4550, 43.7650, 1400),
        HabitatPatch("grassland_prairie", HabitatType.GRASSLAND_PRAIRIE, 35.8, 
                    -88.4350, 43.7750, 2400),
        HabitatPatch("mixed_forest", HabitatType.FOREST_MIXED, 52.1, 
                    -88.4450, 43.7850, 2900),
        HabitatPatch("hay_field", HabitatType.AGRICULTURE_HAY, 22.4, 
                    -88.4380, 43.7680, 1900)
    ]
    
    for patch in patches:
        manager.add_patch(patch)
    
    manager.calculate_connectivity_matrix()
    return manager

def display_habitat_setup():
    """Display habitat configuration interface"""
    st.markdown('<div class="section-header">🌲 Habitat Configuration</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Data Upload")
        
        # File upload options
        upload_option = st.radio(
            "Choose data source:",
            ["Use Sample Data", "Upload Shapefile", "Manual Entry"]
        )
        
        if upload_option == "Use Sample Data":
            if st.button("Load Sample Habitat"):
                st.session_state.habitat_manager = create_sample_habitat()
                st.success("Sample habitat loaded successfully!")
                st.experimental_rerun()
        
        elif upload_option == "Upload Shapefile":
            uploaded_file = st.file_uploader(
                "Upload property boundaries",
                type=['shp', 'zip'],
                help="Upload a shapefile or zipped shapefile containing property boundaries"
            )
            
            if uploaded_file is not None:
                st.warning("Shapefile processing not implemented in this demo. Please use sample data.")
        
        elif upload_option == "Manual Entry":
            st.subheader("Add Habitat Patch")
            
            patch_id = st.text_input("Patch ID", value=f"patch_{len(st.session_state.habitat_manager.patches) + 1}")
            
            habitat_type = st.selectbox(
                "Habitat Type",
                options=[ht.value for ht in HabitatType],
                format_func=lambda x: x.replace('_', ' ').title()
            )
            
            col_area, col_x, col_y = st.columns(3)
            with col_area:
                area = st.number_input("Area (hectares)", value=25.0, min_value=0.1)
            with col_x:
                center_x = st.number_input("Center X", value=-88.45)
            with col_y:
                center_y = st.number_input("Center Y", value=43.77)
            
            perimeter = st.number_input("Perimeter (meters)", value=2000.0, min_value=100.0)
            
            if st.button("Add Patch"):
                new_patch = HabitatPatch(
                    patch_id, HabitatType(habitat_type), area, 
                    center_x, center_y, perimeter
                )
                st.session_state.habitat_manager.add_patch(new_patch)
                st.session_state.habitat_manager.calculate_connectivity_matrix()
                st.success(f"Added patch {patch_id}")
                st.experimental_rerun()
    
    with col2:
        st.subheader("Current Habitat Summary")
        
        if st.session_state.habitat_manager.patches:
            summary = st.session_state.habitat_manager.get_habitat_summary()
            
            # Display key metrics
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("Total Patches", summary.get('total_patches', 0))
            with col_m2:
                st.metric("Total Area", f"{summary.get('total_area_hectares', 0):.1f} ha")
            with col_m3:
                st.metric("Carrying Capacity", f"{summary.get('total_carrying_capacity', 0):.0f} deer")
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Habitat composition chart
            if 'area_by_habitat_type' in summary:
                habitat_df = pd.DataFrame([
                    {'Habitat Type': k.replace('_', ' ').title(), 'Area (ha)': v}
                    for k, v in summary['area_by_habitat_type'].items()
                ])
                
                fig = px.pie(habitat_df, values='Area (ha)', names='Habitat Type',
                           title="Habitat Composition by Area")
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.info("No habitat patches loaded. Please add habitat data above.")

def display_population_setup():
    """Display population configuration interface"""
    st.markdown('<div class="section-header">🦌 Population Setup</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Initial Population Parameters")
        
        # Basic population settings
        initial_size = st.slider(
            "Initial Population Size", 
            min_value=10, max_value=500, value=100, step=10
        )
        
        # Age structure visualization
        st.subheader("Age Structure Settings")
        age_distribution = st.selectbox(
            "Age Distribution Pattern",
            ["Stable Population", "Young Population", "Aging Population", "Custom"]
        )
        
        if age_distribution == "Custom":
            col_fawn, col_adult, col_senior = st.columns(3)
            with col_fawn:
                fawn_prop = st.slider("Fawns (%)", 0, 50, 25)
            with col_adult:
                adult_prop = st.slider("Adults (%)", 0, 80, 60)
            with col_senior:
                senior_prop = st.slider("Seniors (%)", 0, 30, 15)
            
            total_prop = fawn_prop + adult_prop + senior_prop
            if total_prop != 100:
                st.warning(f"Age proportions sum to {total_prop}%. They should sum to 100%.")
        
        # Sex ratio
        sex_ratio = st.slider(
            "Sex Ratio (% Males)", 
            min_value=30, max_value=70, value=50, step=5
        )
        
        # Update session state parameters
        st.session_state.simulation_parameters.initial_population_size = initial_size
    
    with col2:
        st.subheader("Population Dynamics Parameters")
        
        # Mortality parameters
        st.write("**Mortality Settings**")
        base_mortality = st.slider(
            "Base Annual Mortality Rate", 
            min_value=0.05, max_value=0.30, value=0.15, step=0.01,
            help="Base mortality rate for adult deer"
        )
        
        fawn_mortality_mult = st.slider(
            "Fawn Mortality Multiplier", 
            min_value=1.5, max_value=3.0, value=2.0, step=0.1,
            help="Factor by which fawn mortality exceeds adult mortality"
        )
        
        density_strength = st.slider(
            "Density Dependence Strength", 
            min_value=0.5, max_value=3.0, value=1.5, step=0.1,
            help="How strongly population growth responds to density"
        )
        
        # Reproduction parameters
        st.write("**Reproduction Settings**")
        base_birth_rate = st.slider(
            "Base Birth Rate (fawns per doe)", 
            min_value=1.0, max_value=2.5, value=1.7, step=0.1
        )
        
        breeding_age_f = st.slider(
            "Female Breeding Age", 
            min_value=1, max_value=3, value=2,
            help="Minimum age for females to breed"
        )
        
        # Update parameters
        st.session_state.simulation_parameters.base_mortality_rate = base_mortality
        st.session_state.simulation_parameters.fawn_mortality_multiplier = fawn_mortality_mult
        st.session_state.simulation_parameters.density_dependent_strength = density_strength
        st.session_state.simulation_parameters.base_birth_rate = base_birth_rate
        st.session_state.simulation_parameters.breeding_age_female = breeding_age_f
        
        # Population preview
        if st.session_state.habitat_manager.patches:
            carrying_capacity = st.session_state.habitat_manager.get_total_carrying_capacity()
            
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            st.write("**Population Preview**")
            st.write(f"Initial Population: {initial_size}")
            st.write(f"Habitat Carrying Capacity: {carrying_capacity:.0f}")
            
            if initial_size > carrying_capacity:
                st.warning("⚠️ Initial population exceeds carrying capacity!")
            else:
                st.success("✅ Initial population within carrying capacity")
            st.markdown('</div>', unsafe_allow_html=True)

def display_simulation_control():
    """Display simulation control interface"""
    st.markdown('<div class="section-header">🎮 Simulation Control</div>', 
                unsafe_allow_html=True)
    
    # Check if habitat is configured
    if not st.session_state.habitat_manager.patches:
        st.error("Please configure habitat in the Habitat Setup page first.")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Simulation Parameters")
        
        # Time settings
        simulation_years = st.slider(
            "Simulation Duration (years)", 
            min_value=5, max_value=100, value=30, step=5
        )
        
        random_seed = st.number_input(
            "Random Seed (for reproducibility)", 
            min_value=1, max_value=9999, value=42
        )
        
        # Environmental settings
        st.write("**Environmental Variability**")
        env_stochasticity = st.slider(
            "Environmental Stochasticity", 
            min_value=0.0, max_value=0.3, value=0.1, step=0.01,
            help="Amount of random yearly variation in environmental conditions"
        )
        
        climate_trend = st.slider(
            "Climate Trend", 
            min_value=-0.02, max_value=0.02, value=0.0, step=0.001,
            help="Annual change in temperature/precipitation (positive = warming/drying)"
        )
        
        # Output settings
        st.write("**Output Options**")
        track_genetics = st.checkbox("Track Genetic Diversity", value=True)
        track_individuals = st.checkbox("Track Individual Records", value=False)
        
        # Update parameters
        st.session_state.simulation_parameters.max_years = simulation_years
        st.session_state.simulation_parameters.random_seed = random_seed
        st.session_state.simulation_parameters.environmental_stochasticity = env_stochasticity
        st.session_state.simulation_parameters.climate_trend = climate_trend
        st.session_state.simulation_parameters.track_genetics = track_genetics
        st.session_state.simulation_parameters.track_individuals = track_individuals
    
    with col2:
        st.subheader("Management Scenarios")
        
        # Management action builder
        st.write("**Add Management Action**")
        
        action_name = st.text_input("Action Name", value="Food Plot Enhancement")
        
        # Select target patches
        patch_options = list(st.session_state.habitat_manager.patches.keys())
        if patch_options:
            target_patches = st.multiselect(
                "Target Patches", 
                options=patch_options,
                default=patch_options[:1] if patch_options else []
            )
            
            col_start, col_duration = st.columns(2)
            with col_start:
                start_year = st.number_input("Start Year", min_value=1, value=5)
            with col_duration:
                duration = st.number_input("Duration (years)", min_value=1, value=5)
            
            # Effect settings
            st.write("**Management Effects**")
            forage_effect = st.slider("Forage Quality Change", -0.3, 0.5, 0.2, step=0.05)
            cover_effect = st.slider("Cover Quality Change", -0.3, 0.5, 0.0, step=0.05)
            disturbance_effect = st.slider("Disturbance Level Change", -0.2, 0.3, 0.1, step=0.05)
            
            if st.button("Add Management Action"):
                action = ManagementAction(
                    name=action_name,
                    target_patches=target_patches,
                    start_year=start_year,
                    duration_years=duration,
                    effects={
                        'forage_quality': forage_effect,
                        'cover_quality': cover_effect,
                        'disturbance_level': disturbance_effect
                    }
                )
                st.session_state.habitat_manager.add_management_action(action)
                st.success(f"Added management action: {action_name}")
        else:
            st.info("No habitat patches available for management")
    
    # Run simulation section
    st.markdown('<div class="section-header">▶️ Run Simulation</div>', 
                unsafe_allow_html=True)
    
    col_run1, col_run2, col_run3 = st.columns([1, 1, 1])
    
    with col_run1:
        if st.button("🚀 Run Single Simulation", type="primary"):
            run_simulation()
    
    with col_run2:
        if st.button("📊 Run Scenario Comparison"):
            run_scenario_comparison()
    
    with col_run3:
        if st.button("🔄 Reset Simulation"):
            st.session_state.simulation_results = None
            st.session_state.current_simulation = None
            st.success("Simulation reset")

def run_simulation():
    """Execute the deer population simulation"""
    try:
        with st.spinner("Running simulation... This may take a few moments."):
            # Create simulation
            simulation = DeerSimulation(
                parameters=st.session_state.simulation_parameters,
                habitat_manager=st.session_state.habitat_manager
            )
            
            # Progress bar
            progress_bar = st.progress(0)
            
            def update_progress(current_year, total_years):
                progress_bar.progress(current_year / total_years)
            
            # Run simulation
            results = simulation.run_simulation(
                years=st.session_state.simulation_parameters.max_years,
                progress_callback=update_progress
            )
            
            # Store results
            st.session_state.simulation_results = results
            st.session_state.current_simulation = simulation
            
            progress_bar.empty()
            st.success("Simulation completed successfully!")
            
    except Exception as e:
        st.error(f"Simulation failed: {str(e)}")
        logger.error(f"Simulation error: {e}")

def run_scenario_comparison():
    """Run multiple scenarios for comparison"""
    st.info("Scenario comparison feature coming soon!")

def display_results_analysis():
    """Display simulation results and analysis"""
    st.markdown('<div class="section-header">📈 Results Analysis</div>', 
                unsafe_allow_html=True)
    
    if st.session_state.simulation_results is None:
        st.info("No simulation results available. Please run a simulation first.")
        return
    
    results = st.session_state.simulation_results
    
    # Convert results to DataFrames
    dfs = results.to_dataframes()
    pop_df = dfs['population']
    habitat_df = dfs['habitat']
    
    if pop_df.empty:
        st.error("No population data available in results")
        return
    
    # Summary statistics
    summary_stats = results.get_summary_statistics()
    
    st.subheader("Simulation Summary")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Final Population", 
            f"{summary_stats.get('final_population', 0):.0f}",
            delta=f"{summary_stats.get('population_trend', 0):.1f}/year"
        )
    
    with col2:
        st.metric(
            "Peak Population", 
            f"{summary_stats.get('peak_population', 0):.0f}"
        )
    
    with col3:
        st.metric(
            "Average Population", 
            f"{summary_stats.get('average_population', 0):.0f}"
        )
    
    with col4:
        stability = summary_stats.get('population_stability', 0)
        stability_label = "High" if stability < 0.2 else "Medium" if stability < 0.5 else "Low"
        st.metric(
            "Population Stability", 
            stability_label,
            delta=f"{stability:.2f} CV"
        )
    
    # Population time series plot
    st.subheader("Population Dynamics Over Time")
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Total Population', 'Age Structure', 'Sex Ratio', 'Carrying Capacity'),
        specs=[[{"secondary_y": True}, {"type": "bar"}],
               [{"type": "scatter"}, {"secondary_y": True}]]
    )
    
    # Total population
    fig.add_trace(
        go.Scatter(x=pop_df['year'], y=pop_df['total_population'],
                  name='Total Population', line=dict(color='blue', width=3)),
        row=1, col=1
    )
    
    # Age structure
    fig.add_trace(
        go.Bar(x=pop_df['year'], y=pop_df['fawns'], name='Fawns', 
               marker_color='lightgreen'),
        row=1, col=2
    )
    fig.add_trace(
        go.Bar(x=pop_df['year'], y=pop_df['adults'], name='Adults',
               marker_color='darkgreen'),
        row=1, col=2
    )
    fig.add_trace(
        go.Bar(x=pop_df['year'], y=pop_df['seniors'], name='Seniors',
               marker_color='brown'),
        row=1, col=2
    )
    
    # Sex ratio
    fig.add_trace(
        go.Scatter(x=pop_df['year'], y=pop_df['sex_ratio'] * 100,
                  name='% Males', line=dict(color='purple')),
        row=2, col=1
    )
    
    # Carrying capacity comparison
    if not habitat_df.empty:
        fig.add_trace(
            go.Scatter(x=pop_df['year'], y=pop_df['total_population'],
                      name='Population', line=dict(color='blue')),
            row=2, col=2
        )
        
        if 'total_carrying_capacity' in habitat_df.columns:
            fig.add_trace(
                go.Scatter(x=habitat_df['year'], y=habitat_df['total_carrying_capacity'],
                          name='Carrying Capacity', line=dict(color='red', dash='dash')),
                row=2, col=2
            )
    
    fig.update_layout(height=600, showlegend=True, title_text="Population Analysis Dashboard")
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed analysis tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Population Trends", "Habitat Analysis", "Genetic Diversity", "Management Effects"])
    
    with tab1:
        st.subheader("Population Trend Analysis")
        
        # Growth rate analysis
        if len(pop_df) > 1:
            pop_df['growth_rate'] = pop_df['total_population'].pct_change() * 100
            
            fig_growth = px.line(pop_df, x='year', y='growth_rate', 
                               title='Annual Population Growth Rate (%)')
            fig_growth.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_growth, use_container_width=True)
            
            # Statistics
            avg_growth = pop_df['growth_rate'].mean()
            st.write(f"**Average annual growth rate:** {avg_growth:.1f}%")
            
            if avg_growth > 5:
                st.success("Population is growing rapidly")
            elif avg_growth > 0:
                st.info("Population is growing slowly")
            elif avg_growth > -5:
                st.warning("Population is declining slowly")
            else:
                st.error("Population is declining rapidly")
    
    with tab2:
        st.subheader("Habitat Quality Analysis")
        
        if not habitat_df.empty and 'average_forage_quality' in habitat_df.columns:
            fig_habitat = make_subplots(rows=1, cols=2, 
                                      subplot_titles=['Habitat Quality', 'Carrying Capacity'])
            
            fig_habitat.add_trace(
                go.Scatter(x=habitat_df['year'], y=habitat_df['average_forage_quality'],
                          name='Forage Quality', line=dict(color='green')),
                row=1, col=1
            )
            
            if 'average_cover_quality' in habitat_df.columns:
                fig_habitat.add_trace(
                    go.Scatter(x=habitat_df['year'], y=habitat_df['average_cover_quality'],
                              name='Cover Quality', line=dict(color='brown')),
                    row=1, col=1
                )
            
            if 'total_carrying_capacity' in habitat_df.columns:
                fig_habitat.add_trace(
                    go.Scatter(x=habitat_df['year'], y=habitat_df['total_carrying_capacity'],
                              name='Carrying Capacity', line=dict(color='red')),
                    row=1, col=2
                )
            
            st.plotly_chart(fig_habitat, use_container_width=True)
        else:
            st.info("No habitat quality data available")
    
    with tab3:
        st.subheader("Genetic Diversity Analysis")
        
        genetics_df = dfs['genetics']
        if not genetics_df.empty:
            # Plot genetic diversity metrics
            genetic_metrics = [col for col in genetics_df.columns if 'genetic_variance' in col or 'diversity' in col]
            
            if genetic_metrics:
                fig_genetics = px.line(genetics_df, x='year', y=genetic_metrics[0],
                                     title='Genetic Diversity Over Time')
                st.plotly_chart(fig_genetics, use_container_width=True)
            else:
                st.info("Genetic diversity metrics not available")
        else:
            st.info("No genetic data tracked in this simulation")
    
    with tab4:
        st.subheader("Management Effects")
        
        if st.session_state.habitat_manager.management_actions:
            st.write("**Active Management Actions:**")
            for i, action in enumerate(st.session_state.habitat_manager.management_actions):
                with st.expander(f"{action.name} (Years {action.start_year}-{action.start_year + action.duration_years - 1})"):
                    st.write(f"**Target Patches:** {', '.join(action.target_patches)}")
                    st.write("**Effects:**")
                    for effect, value in action.effects.items():
                        st.write(f"  - {effect.replace('_', ' ').title()}: {value:+.2f}")
        else:
            st.info("No management actions were applied in this simulation")
    
    # Export results section
    st.subheader("Export Results")
    
    col_export1, col_export2 = st.columns(2)
    
    with col_export1:
        if st.button("📥 Download CSV Data"):
            # Create zip file with all CSV data
            csv_buffer = io.BytesIO()
            with zipfile.ZipFile(csv_buffer, 'w') as zip_file:
                for name, df in dfs.items():
                    if not df.empty:
                        csv_string = df.to_csv(index=False)
                        zip_file.writestr(f"{name}_data.csv", csv_string)
                
                # Add summary statistics
                summary_df = pd.DataFrame([summary_stats])
                zip_file.writestr("summary_statistics.csv", summary_df.to_csv(index=False))
            
            st.download_button(
                label="Download All Data (ZIP)",
                data=csv_buffer.getvalue(),
                file_name="deer_simulation_results.zip",
                mime="application/zip"
            )
    
    with col_export2:
        if st.button("📊 Generate Report"):
            generate_management_report()

def generate_management_report():
    """Generate a management summary report"""
    if st.session_state.simulation_results is None:
        st.error("No simulation results available")
        return
    
    st.subheader("Management Summary Report")
    
    summary_stats = st.session_state.simulation_results.get_summary_statistics()
    habitat_summary = st.session_state.habitat_manager.get_habitat_summary()
    
    report = f"""
# Deer Population Management Report

## Simulation Overview
- **Duration:** {summary_stats.get('simulation_years', 0)} years
- **Initial Population:** {st.session_state.simulation_parameters.initial_population_size}
- **Final Population:** {summary_stats.get('final_population', 0):.0f}
- **Population Trend:** {summary_stats.get('population_trend', 0):.1f} deer/year

## Key Findings
- **Peak Population:** {summary_stats.get('peak_population', 0):.0f} deer
- **Average Population:** {summary_stats.get('average_population', 0):.0f} deer
- **Population Stability:** {'High' if summary_stats.get('population_stability', 1) < 0.2 else 'Moderate' if summary_stats.get('population_stability', 1) < 0.5 else 'Low'}
- **Extinction Risk:** {'High' if summary_stats.get('extinction_risk', 0) > 0 else 'Low'}

## Habitat Assessment
- **Total Area:** {habitat_summary.get('total_area_hectares', 0):.1f} hectares
- **Carrying Capacity:** {habitat_summary.get('total_carrying_capacity', 0):.0f} deer
- **Average Forage Quality:** {habitat_summary.get('average_forage_quality', 0):.2f}
- **Average Cover Quality:** {habitat_summary.get('average_cover_quality', 0):.2f}

## Management Recommendations
"""
    
    # Add specific recommendations based on results
    final_pop = summary_stats.get('final_population', 0)
    carrying_capacity = habitat_summary.get('total_carrying_capacity', 0)
    
    if final_pop > carrying_capacity * 1.2:
        report += "- **Population Management:** Population exceeds carrying capacity. Consider harvest management or habitat expansion.\n"
    elif final_pop < carrying_capacity * 0.5:
        report += "- **Population Enhancement:** Population below optimal levels. Consider habitat improvement or protection measures.\n"
    else:
        report += "- **Population Status:** Population appears to be within sustainable range.\n"
    
    if summary_stats.get('population_stability', 1) > 0.5:
        report += "- **Stability Concerns:** High population variability detected. Monitor environmental factors and consider buffer habitats.\n"
    
    if habitat_summary.get('average_forage_quality', 0) < 0.6:
        report += "- **Habitat Improvement:** Forage quality could be enhanced through food plots or forest management.\n"
    
    st.markdown(report)

def main():
    """Main application function"""
    # Initialize session state
    initialize_session_state()
    
    # App header
    st.markdown('<div class="main-header">🦌 Deer Habitat Simulation System</div>', 
                unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "🌲 Habitat Setup", "🦌 Population Setup", 
         "🎮 Run Simulation", "📈 Results Analysis"]
    )
    
    # Display current status in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("Current Status")
    
    # Habitat status
    habitat_patches = len(st.session_state.habitat_manager.patches)
    st.sidebar.write(f"**Habitat Patches:** {habitat_patches}")
    if habitat_patches > 0:
        total_area = sum(p.area_hectares for p in st.session_state.habitat_manager.patches.values())
        st.sidebar.write(f"**Total Area:** {total_area:.1f} ha")
    
    # Simulation status
    if st.session_state.simulation_results:
        st.sidebar.success("✅ Simulation Complete")
        summary = st.session_state.simulation_results.get_summary_statistics()
        st.sidebar.write(f"**Final Population:** {summary.get('final_population', 0):.0f}")
    else:
        st.sidebar.info("⏳ No Simulation Run")
    
    # Page routing
    if page == "🏠 Overview":
        display_overview()
    elif page == "🌲 Habitat Setup":
        display_habitat_setup()
    elif page == "🦌 Population Setup":
        display_population_setup()
    elif page == "🎮 Run Simulation":
        display_simulation_control()
    elif page == "📈 Results Analysis":
        display_results_analysis()

def display_overview():
    """Display application overview and instructions"""
    st.markdown("""
    ## Welcome to the Deer Habitat Simulation System
    
    This application helps wildlife managers and researchers model white-tailed deer population dynamics 
    in relation to habitat quality and management interventions.
    
    ### Getting Started
    
    1. **🌲 Habitat Setup:** Configure your study area by uploading spatial data or using sample habitat patches
    2. **🦌 Population Setup:** Set initial population parameters and demographic rates  
    3. **🎮 Run Simulation:** Execute single simulations or compare management scenarios
    4. **📈 Results Analysis:** Analyze population trends, habitat effects, and management outcomes
    
    ### Key Features
    
    - **Spatially-Explicit Modeling:** Incorporates real property boundaries and land cover data
    - **Genetic Tracking:** Models genetic diversity and trait inheritance over time
    - **Management Scenarios:** Test different habitat management strategies
    - **Comprehensive Outputs:** Population trends, habitat metrics, and individual-level data
    - **Export Capabilities:** Download results as CSV files or management reports
    
    ### Scientific Basis
    
    The simulation is based on established principles of population ecology, including:
    - Age and sex-structured population dynamics
    - Density-dependent mortality and reproduction
    - Habitat carrying capacity calculations
    - Environmental stochasticity and climate trends
    - Genetic inheritance and diversity metrics
    
    **Use the navigation menu to begin setting up your simulation.**
    """)
    
    # Quick start with sample data
    st.subheader("Quick Start")
    
    if st.button("🚀 Load Sample Data and Run Demo", type="primary"):
        # Load sample habitat
        st.session_state.habitat_manager = create_sample_habitat()
        
        # Set reasonable parameters
        st.session_state.simulation_parameters = SimulationParameters(
            initial_population_size=75,
            max_years=25,
            random_seed=42
        )
        
        st.success("Sample data loaded! Navigate to 'Run Simulation' to execute the demo.")

if __name__ == "__main__":
    main()
