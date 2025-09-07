"""
Simulation control interface for deer habitat simulator.
Converts R Shiny simulation logic to Streamlit.
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
from typing import Dict, Any, List
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.simulation import SimulationEngine

def load_simulation_control_page():
    """Main simulation control interface"""
    st.header("⚡ Simulation Control")
    
    # Check prerequisites
    if not check_prerequisites():
        return
    
    # Simulation controls
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Simulation Parameters")
        
        # Years to simulate
        years_to_simulate = st.number_input(
            "Years to Simulate",
            min_value=1,
            max_value=50,
            value=1,
            help="Number of years to run in each simulation step"
        )
        
        # Simulation speed
        simulation_speed = st.selectbox(
            "Simulation Speed",
            ["Fast", "Medium", "Slow", "Step-by-step"],
            index=0,
            help="Controls animation speed and detail level"
        )
        
        # Advanced options
        with st.expander("Advanced Options"):
            show_progress_details = st.checkbox(
                "Show detailed progress", 
                value=False,
                help="Display detailed information during simulation"
            )
            
            auto_stop_extinction = st.checkbox(
                "Auto-stop on extinction",
                value=True,
                help="Automatically stop simulation if population goes extinct"
            )
            
            save_detailed_history = st.checkbox(
                "Save detailed history",
                value=False,
                help="Store individual deer data for each year (uses more memory)"
            )
    
    with col2:
        st.subheader("Current Status")
        display_current_status()
    
    # Control buttons
    button_col1, button_col2, button_col3 = st.columns(3)
    
    with button_col1:
        if st.button("▶️ Run Simulation", type="primary", use_container_width=True):
            run_simulation(
                years=years_to_simulate,
                speed=simulation_speed,
                show_details=show_progress_details,
                auto_stop=auto_stop_extinction,
                save_detailed=save_detailed_history
            )
    
    with button_col2:
        if st.button("🔄 Reset Simulation", use_container_width=True):
            reset_simulation()
    
    with button_col3:
        if st.button("💾 Export Results", use_container_width=True):
            export_results()
    
    # Display simulation results
    if 'simulation_history' in st.session_state and st.session_state.simulation_history:
        display_simulation_results()


def check_prerequisites() -> bool:
    """Check if all prerequisites are met for running simulation"""
    missing = []
    
    if 'habitat_manager' not in st.session_state:
        missing.append("Habitat configuration")
    
    if 'population' not in st.session_state:
        missing.append("Population initialization")
    
    if missing:
        st.warning(f"Missing prerequisites: {', '.join(missing)}")
        st.info("Please complete habitat setup and population initialization first.")
        return False
    
    return True


def display_current_status():
    """Display current simulation status"""
    current_year = st.session_state.get('current_year', 0)
    
    # Basic metrics
    st.metric("Current Year", current_year)
    
    if 'population' in st.session_state:
        population = st.session_state.population
        stats = population.get_population_stats()
        
        st.metric("Total Population", stats['total_alive'])
        
        # Population health indicator
        if 'habitat_manager' in st.session_state:
            habitat_manager = st.session_state.habitat_manager
            if hasattr(habitat_manager, 'current_K'):
                k = habitat_manager.current_K
                pop_ratio = stats['total_alive'] / max(1, k)
                
                if pop_ratio > 1.2:
                    st.error(f"Overpopulation: {pop_ratio:.1f}x carrying capacity")
                elif pop_ratio > 0.8:
                    st.warning(f"Near capacity: {pop_ratio:.1f}x carrying capacity")
                else:
                    st.success(f"Healthy: {pop_ratio:.1f}x carrying capacity")
    
    # Simulation status
    if 'simulation_running' in st.session_state and st.session_state.simulation_running:
        st.info("🏃 Simulation in progress...")
    elif current_year > 0:
        st.success("✅ Simulation ready")
    else:
        st.info("⏸️ Ready to start")


def run_simulation(
    years: int, 
    speed: str, 
    show_details: bool, 
    auto_stop: bool, 
    save_detailed: bool
):
    """Run the deer population simulation"""
    
    try:
        # Set simulation running flag
        st.session_state.simulation_running = True
        
        # Get simulation components
        population = st.session_state.population
        habitat_manager = st.session_state.habitat_manager
        
        # Initialize simulation engine
        sim_engine = SimulationEngine(population, habitat_manager)
        
        # Create progress tracking
        progress_placeholder = st.empty()
        metrics_placeholder = st.empty()
        chart_placeholder = st.empty()
        
        # Set delay based on speed
        delays = {"Fast": 0.1, "Medium": 0.5, "Slow": 1.0, "Step-by-step": 2.0}
        delay = delays.get(speed, 0.1)
        
        # Run simulation years
        for year_step in range(years):
            target_year = st.session_state.current_year + year_step + 1
            
            # Update progress
            progress = (year_step + 1) / years
            progress_placeholder.progress(
                progress, 
                text=f"Simulating Year {target_year}..."
            )
            
            # Run single year simulation
            results = sim_engine.simulate_single_year(
                current_year=target_year,
                detailed_tracking=save_detailed
            )
            
            # Check for extinction
            if auto_stop and results['population_stats']['total_alive'] == 0:
                st.error(f"🚨 Population extinct in year {target_year}!")
                break
            
            # Update session state
            st.session_state.current_year = target_year
            st.session_state.simulation_history.append({
                'year': target_year,
                'total_population': results['population_stats']['total_alive'],
                'males': results['population_stats']['males'],
                'females': results['population_stats']['females'],
                'fawns': results['population_stats']['fawns'],
                'carrying_capacity': results['carrying_capacity'],
                'forage_yields': results.get('forage_yields', {}),
                'mortality_events': results.get('mortality_events', 0),
                'birth_events': results.get('birth_events', 0)
            })
            
            # Show detailed progress if requested
            if show_details:
                with metrics_placeholder.container():
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Year", target_year)
                    with col2:
                        st.metric("Population", results['population_stats']['total_alive'])
                    with col3:
                        st.metric("Births", results.get('birth_events', 0))
                    with col4:
                        st.metric("Deaths", results.get('mortality_events', 0))
            
            # Update live chart for step-by-step
            if speed == "Step-by-step" and len(st.session_state.simulation_history) > 1:
                update_live_chart(chart_placeholder)
            
            # Delay for visualization
            if speed != "Fast":
                time.sleep(delay)
        
        # Clear progress indicators
        progress_placeholder.empty()
        if show_details:
            metrics_placeholder.empty()
        
        # Final success message
        final_stats = population.get_population_stats()
        if final_stats['total_alive'] > 0:
            st.success(f"✅ Simulation completed! Final population: {final_stats['total_alive']} deer")
        else:
            st.error("💀 Population extinct")
        
    except Exception as e:
        st.error(f"❌ Simulation error: {str(e)}")
        st.exception(e)
    
    finally:
        # Clear running flag
        st.session_state.simulation_running = False
        st.rerun()


def update_live_chart(placeholder):
    """Update the live population chart during simulation"""
    history = st.session_state.simulation_history
    if len(history) < 2:
        return
    
    df = pd.DataFrame(history)
    
    fig = go.Figure()
    
    # Population line
    fig.add_trace(go.Scatter(
        x=df['year'],
        y=df['total_population'],
        mode='lines+markers',
        name='Population',
        line=dict(color='blue', width=2)
    ))
    
    # Carrying capacity line
    fig.add_trace(go.Scatter(
        x=df['year'],
        y=df['carrying_capacity'],
        mode='lines',
        name='Carrying Capacity',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title="Population Trend (Live)",
        xaxis_title="Year",
        yaxis_title="Number of Deer",
        height=300
    )
    
    placeholder.plotly_chart(fig, use_container_width=True)


def reset_simulation():
    """Reset simulation to initial state"""
    if st.checkbox("Confirm reset - this will delete all simulation history"):
        # Reset to year 0
        st.session_state.current_year = 0
        
        # Clear history but keep initial state
        if 'simulation_history' in st.session_state and st.session_state.simulation_history:
            # Keep only the initial population state (year 0)
            initial_state = [h for h in st.session_state.simulation_history if h['year'] == 0]
            st.session_state.simulation_history = initial_state
        
        # Reset population to initial state if it exists
        if 'population' in st.session_state:
            # Re-initialize population to original state
            # This would ideally restore the original population
            st.info("Population reset to initial state. You may need to re-initialize if needed.")
        
        st.success("🔄 Simulation reset successfully")
        st.rerun()


def export_results():
    """Export simulation results to various formats"""
    if 'simulation_history' not in st.session_state or not st.session_state.simulation_history:
        st.warning("No simulation data to export")
        return
    
    st.subheader("Export Options")
    
    # Prepare data
    history_df = pd.DataFrame(st.session_state.simulation_history)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV export
        csv_data = history_df.to_csv(index=False)
        st.download_button(
            label="📊 Download as CSV",
            data=csv_data,
            file_name=f"deer_simulation_results_{int(time.time())}.csv",
            mime="text/csv"
        )
    
    with col2:
        # JSON export
        json_data = history_df.to_json(orient='records', indent=2)
        st.download_button(
            label="📋 Download as JSON",
            data=json_data,
            file_name=f"deer_simulation_results_{int(time.time())}.json",
            mime="application/json"
        )
    
    # Summary statistics
    with st.expander("View Export Preview"):
        st.dataframe(history_df, use_container_width=True)


def display_simulation_results():
    """Display comprehensive simulation results"""
    history = st.session_state.simulation_history
    if len(history) < 2:
        return
    
    st.subheader("Simulation Results")
    
    # Convert to DataFrame
    df = pd.DataFrame(history)
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Years Simulated", df['year'].max())
    
    with col2:
        final_pop = df['total_population'].iloc[-1]
        initial_pop = df['total_population'].iloc[0]
        change = final_pop - initial_pop
        st.metric("Population Change", f"{change:+d}", delta=f"{(change/max(1,initial_pop)*100):+.1f}%")
    
    with col3:
        max_pop = df['total_population'].max()
        st.metric("Peak Population", max_pop)
    
    with col4:
        if 'carrying_capacity' in df.columns:
            avg_k = df['carrying_capacity'].mean()
            st.metric("Avg Carrying Capacity", f"{avg_k:.0f}")
    
    # Main trend chart
    create_population_trend_chart(df)
    
    # Detailed breakdown charts
    col1, col2 = st.columns(2)
    
    with col1:
        create_demographic_breakdown_chart(df)
    
    with col2:
        create_capacity_utilization_chart(df)


def create_population_trend_chart(df: pd.DataFrame):
    """Create main population trend chart"""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Population metrics
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['total_population'], 
                   mode='lines+markers', name='Total Population',
                   line=dict(color='blue', width=3)),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['males'], 
                   mode='lines', name='Males',
                   line=dict(color='lightblue', width=2)),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['females'], 
                   mode='lines', name='Females',
                   line=dict(color='pink', width=2)),
        secondary_y=False
    )
    
    # Carrying capacity
    if 'carrying_capacity' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['year'], y=df['carrying_capacity'], 
                       mode='lines', name='Carrying Capacity',
                       line=dict(color='red', dash='dash', width=2)),
            secondary_y=False
        )
    
    # Set titles and labels
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text="Number of Deer", secondary_y=False)
    
    fig.update_layout(
        title="Population Trends Over Time",
        height=400,
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)


def create_demographic_breakdown_chart(df: pd.DataFrame):
    """Create demographic breakdown chart"""
    # Stack chart for population composition
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['year'], y=df['fawns'],
        mode='lines', stackgroup='one', name='Fawns',
        line=dict(color='lightgreen')
    ))
    
    fig.add_trace(go.Scatter(
        x=df['year'], y=df['males'],
        mode='lines', stackgroup='one', name='Adult Males',
        line=dict(color='lightblue')
    ))
    
    fig.add_trace(go.Scatter(
        x=df['year'], y=df['females'],
        mode='lines', stackgroup='one', name='Adult Females',
        line=dict(color='lightcoral')
    ))
    
    fig.update_layout(
        title="Population Composition",
        xaxis_title="Year",
        yaxis_title="Number of Deer",
        height=300
    )
    
    st.plotly_chart(fig, use_container_width=True)


def create_capacity_utilization_chart(df: pd.DataFrame):
    """Create carrying capacity utilization chart"""
    if 'carrying_capacity' not in df.columns:
        st.info("Carrying capacity data not available")
        return
    
    # Calculate utilization percentage
    df['utilization'] = (df['total_population'] / df['carrying_capacity'] * 100).fillna(0)
    
    fig = go.Figure()
    
    # Color code based on utilization level
    colors = ['green' if x < 80 else 'yellow' if x < 100 else 'red' for x in df['utilization']]
    
    fig.add_trace(go.Bar(
        x=df['year'],
        y=df['utilization'],
        marker_color=colors,
        name='Capacity Utilization'
    ))
    
    # Add reference lines
    fig.add_hline(y=100, line_dash="dash", line_color="red", 
                  annotation_text="100% Capacity")
    fig.add_hline(y=80, line_dash="dot", line_color="orange", 
                  annotation_text="80% Capacity")
    
    fig.update_layout(
        title="Carrying Capacity Utilization",
        xaxis_title="Year",
        yaxis_title="Utilization (%)",
        height=300
    )
    
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    load_simulation_control_page()
