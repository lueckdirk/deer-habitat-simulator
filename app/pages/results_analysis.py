"""
Results analysis and visualization page for deer habitat simulator.
Provides comprehensive analysis of simulation results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
from typing import Dict, Any, List, Optional

def load_results_analysis_page():
    """Main results analysis page"""
    st.header("📊 Results Analysis")
    
    # Check if simulation data exists
    if not check_simulation_data():
        return
    
    # Analysis options
    analysis_type = st.selectbox(
        "Analysis Type",
        ["Population Dynamics", "Demographic Analysis", "Genetic Analysis", 
         "Habitat Impact", "Statistical Summary", "Trend Analysis"],
        index=0
    )
    
    # Load analysis based on selection
    if analysis_type == "Population Dynamics":
        population_dynamics_analysis()
    elif analysis_type == "Demographic Analysis":
        demographic_analysis()
    elif analysis_type == "Genetic Analysis":
        genetic_analysis()
    elif analysis_type == "Habitat Impact":
        habitat_impact_analysis()
    elif analysis_type == "Statistical Summary":
        statistical_summary()
    elif analysis_type == "Trend Analysis":
        trend_analysis()


def check_simulation_data() -> bool:
    """Check if simulation data is available for analysis"""
    if 'simulation_history' not in st.session_state or not st.session_state.simulation_history:
        st.warning("No simulation data available. Please run a simulation first.")
        return False
    
    if len(st.session_state.simulation_history) < 2:
        st.info("Need at least 2 years of simulation data for meaningful analysis.")
        return False
    
    return True


def population_dynamics_analysis():
    """Analyze population dynamics over time"""
    st.subheader("Population Dynamics Analysis")
    
    # Get simulation data
    df = pd.DataFrame(st.session_state.simulation_history)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        growth_rate = calculate_growth_rate(df)
        st.metric("Average Growth Rate", f"{growth_rate:.2f}%/year")
    
    with col2:
        stability_index = calculate_stability_index(df)
        st.metric("Population Stability", f"{stability_index:.2f}")
    
    with col3:
        carrying_capacity_utilization = df['total_population'].iloc[-1] / df['carrying_capacity'].iloc[-1] * 100
        st.metric("Final K Utilization", f"{carrying_capacity_utilization:.1f}%")
    
    with col4:
        extinction_risk = calculate_extinction_risk(df)
        st.metric("Extinction Risk", f"{extinction_risk:.1f}%")
    
    # Population trajectory analysis
    create_population_trajectory_analysis(df)
    
    # Growth phases analysis
    analyze_growth_phases(df)
    
    # Carrying capacity relationship
    analyze_carrying_capacity_relationship(df)


def demographic_analysis():
    """Analyze demographic structure and changes"""
    st.subheader("Demographic Structure Analysis")
    
    df = pd.DataFrame(st.session_state.simulation_history)
    
    # Age structure analysis if detailed data available
    if 'population' in st.session_state:
        population = st.session_state.population
        pop_df = population.get_population_dataframe()
        alive_df = pop_df[pop_df['alive'] == True]
        
        if len(alive_df) > 0:
            create_age_structure_analysis(alive_df)
            create_sex_ratio_analysis(df)
            create_reproductive_analysis(alive_df)
    
    # Demographic ratios over time
    create_demographic_ratios_analysis(df)


def genetic_analysis():
    """Analyze genetic traits and diversity"""
    st.subheader("Genetic Analysis")
    
    if 'population' not in st.session_state:
        st.info("Detailed genetic analysis requires population data.")
        return
    
    population = st.session_state.population
    pop_df = population.get_population_dataframe()
    alive_df = pop_df[pop_df['alive'] == True]
    
    if len(alive_df) == 0:
        st.warning("No living deer for genetic analysis.")
        return
    
    # Genetic diversity metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        weight_cv = alive_df['genetic_max_weight'].std() / alive_df['genetic_max_weight'].mean()
        st.metric("Weight Genetic Diversity", f"{weight_cv:.3f}")
    
    with col2:
        males = alive_df[alive_df['sex'] == 'Male']
        if len(males) > 0:
            antler_cv = males['genetic_max_antler_score'].std() / males['genetic_max_antler_score'].mean()
            st.metric("Antler Genetic Diversity", f"{antler_cv:.3f}")
    
    with col3:
        avg_weight = alive_df['current_weight'].mean()
        st.metric("Current Avg Weight", f"{avg_weight:.1f} lbs")
    
    # Genetic trait distributions
    create_genetic_trait_distributions(alive_df)
    
    # Phenotype vs genotype analysis
    create_phenotype_genotype_analysis(alive_df)


def habitat_impact_analysis():
    """Analyze habitat impacts and forage dynamics"""
    st.subheader("Habitat Impact Analysis")
    
    df = pd.DataFrame(st.session_state.simulation_history)
    
    # Forage yield analysis if available
    if 'ForestYield' in df.columns:
        create_forage_yield_analysis(df)
    
    # Overgrazing analysis
    analyze_overgrazing_effects(df)
    
    # Habitat quality indicators
    create_habitat_quality_indicators(df)


def statistical_summary():
    """Provide comprehensive statistical summary"""
    st.subheader("Statistical Summary")
    
    df = pd.DataFrame(st.session_state.simulation_history)
    
    # Descriptive statistics
    st.subheader("Population Statistics")
    
    stats_df = df[['total_population', 'males', 'females', 'fawns', 'carrying_capacity']].describe()
    st.dataframe(stats_df.round(2))
    
    # Correlation analysis
    st.subheader("Correlation Analysis")
    create_correlation_analysis(df)
    
    # Normality tests
    st.subheader("Distribution Analysis")
    create_distribution_analysis(df)


def trend_analysis():
    """Analyze trends and patterns in the data"""
    st.subheader("Trend Analysis")
    
    df = pd.DataFrame(st.session_state.simulation_history)
    
    # Linear trend analysis
    create_trend_analysis(df)
    
    # Cyclical pattern analysis
    analyze_cyclical_patterns(df)
    
    # Change point detection
    detect_change_points(df)


def calculate_growth_rate(df: pd.DataFrame) -> float:
    """Calculate average annual population growth rate"""
    if len(df) < 2:
        return 0.0
    
    initial_pop = df['total_population'].iloc[0]
    final_pop = df['total_population'].iloc[-1]
    years = df['year'].iloc[-1] - df['year'].iloc[0]
    
    if initial_pop == 0 or years == 0:
        return 0.0
    
    growth_rate = ((final_pop / initial_pop) ** (1/years) - 1) * 100
    return growth_rate


def calculate_stability_index(df: pd.DataFrame) -> float:
    """Calculate population stability index (inverse of coefficient of variation)"""
    if len(df) < 2:
        return 0.0
    
    cv = df['total_population'].std() / df['total_population'].mean()
    stability = 1 / (1 + cv)  # Higher values indicate more stability
    return stability


def calculate_extinction_risk(df: pd.DataFrame) -> float:
    """Estimate extinction risk based on population trajectory"""
    if len(df) < 5:
        return 0.0
    
    # Simple heuristic: risk increases with declining trend and small population
    recent_trend = np.polyfit(df['year'].tail(5), df['total_population'].tail(5), 1)[0]
    min_pop = df['total_population'].min()
    
    if recent_trend < -1 and min_pop < 20:
        return min(100.0, 50.0 + abs(recent_trend) * 2)
    elif min_pop < 10:
        return min(100.0, 30.0 + (10 - min_pop) * 5)
    else:
        return max(0.0, min(20.0, -recent_trend))


def create_population_trajectory_analysis(df: pd.DataFrame):
    """Create detailed population trajectory analysis"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Population Over Time', 'Growth Rate', 
                       'K Utilization', 'Population Components'),
        specs=[[{"secondary_y": True}, {"type": "scatter"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Population trajectory with K
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['total_population'], name='Population'),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['carrying_capacity'], name='Carrying Capacity', line=dict(dash='dash')),
        row=1, col=1
    )
    
    # Growth rate
    growth_rates = df['total_population'].pct_change() * 100
    fig.add_trace(
        go.Scatter(x=df['year'], y=growth_rates, name='Growth Rate %', mode='lines+markers'),
        row=1, col=2
    )
    
    # K utilization
    k_util = df['total_population'] / df['carrying_capacity'] * 100
    fig.add_trace(
        go.Scatter(x=df['year'], y=k_util, name='K Utilization %', mode='lines+markers'),
        row=2, col=1
    )
    
    # Population components
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['males'], name='Males', stackgroup='one'),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['females'], name='Females', stackgroup='one'),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['fawns'], name='Fawns', stackgroup='one'),
        row=2, col=2
    )
    
    fig.update_layout(height=600, title_text="Population Trajectory Analysis")
    st.plotly_chart(fig, use_container_width=True)


def analyze_growth_phases(df: pd.DataFrame):
    """Analyze different growth phases in population"""
    st.subheader("Growth Phase Analysis")
    
    # Identify growth phases
    phases = identify_growth_phases(df)
    
    if phases:
        phase_df = pd.DataFrame(phases)
        st.dataframe(phase_df)
        
        # Plot growth phases
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['year'], y=df['total_population'],
            mode='lines+markers', name='Population'
        ))
        
        # Add phase annotations
        colors = ['red', 'yellow', 'green', 'blue', 'purple']
        for i, phase in enumerate(phases):
            fig.add_vrect(
                x0=phase['start_year'], x1=phase['end_year'],
                fillcolor=colors[i % len(colors)], opacity=0.2,
                annotation_text=phase['phase_type']
            )
        
        fig.update_layout(title="Population Growth Phases", xaxis_title="Year", yaxis_title="Population")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data to identify distinct growth phases")


def identify_growth_phases(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Identify distinct growth phases in population data"""
    if len(df) < 5:
        return []
    
    phases = []
    growth_rates = df['total_population'].pct_change().fillna(0)
    
    # Simple phase detection based on growth rate patterns
    current_phase = None
    phase_start = df['year'].iloc[0]
    
    for i, rate in enumerate(growth_rates):
        if rate > 0.05:  # Growth phase
            phase_type = "Growth"
        elif rate < -0.05:  # Decline phase
            phase_type = "Decline"
        else:  # Stable phase
            phase_type = "Stable"
        
        if current_phase != phase_type and i > 0:
            # End previous phase
            if current_phase:
                phases.append({
                    'phase_type': current_phase,
                    'start_year': phase_start,
                    'end_year': df['year'].iloc[i-1],
                    'duration': df['year'].iloc[i-1] - phase_start + 1
                })
            
            # Start new phase
            current_phase = phase_type
            phase_start = df['year'].iloc[i]
    
    # Add final phase
    if current_phase:
        phases.append({
            'phase_type': current_phase,
            'start_year': phase_start,
            'end_year': df['year'].iloc[-1],
            'duration': df['year'].iloc[-1] - phase_start + 1
        })
    
    return phases


def analyze_carrying_capacity_relationship(df: pd.DataFrame):
    """Analyze relationship between population and carrying capacity"""
    st.subheader("Carrying Capacity Relationship")
    
    # Scatter plot of population vs K
    fig = px.scatter(
        df, x='carrying_capacity', y='total_population',
        color='year', title='Population vs Carrying Capacity',
        hover_data=['year']
    )
    
    # Add 1:1 line
    max_val = max(df['carrying_capacity'].max(), df['total_population'].max())
    fig.add_shape(
        type="line", line=dict(dash="dash", color="red"),
        x0=0, y0=0, x1=max_val, y1=max_val
    )
    
    fig.update_layout(xaxis_title="Carrying Capacity", yaxis_title="Population")
    st.plotly_chart(fig, use_container_width=True)
    
    # Calculate overshoot periods
    overshoot = df[df['total_population'] > df['carrying_capacity']]
    if len(overshoot) > 0:
        st.warning(f"Population exceeded carrying capacity in {len(overshoot)} years")
        st.dataframe(overshoot[['year', 'total_population', 'carrying_capacity']])


def create_age_structure_analysis(alive_df: pd.DataFrame):
    """Analyze age structure of current population"""
    st.subheader("Current Age Structure")
    
    # Age pyramid
    fig = px.histogram(
        alive_df, x='age', color='sex', 
        title='Age Distribution by Sex',
        nbins=12, barmode='group'
    )
    fig.update_layout(xaxis_title="Age (years)", yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)
    
    # Age statistics by sex
    age_stats = alive_df.groupby('sex')['age'].agg(['mean', 'std', 'min', 'max']).round(2)
    st.dataframe(age_stats)


def create_sex_ratio_analysis(df: pd.DataFrame):
    """Analyze sex ratio trends over time"""
    st.subheader("Sex Ratio Analysis")
    
    # Calculate sex ratios
    df['sex_ratio'] = df['males'] / (df['males'] + df['females'])
    df['adult_total'] = df['males'] + df['females']
    
    fig = make_subplots(rows=2, cols=1, subplot_titles=['Sex Ratio Over Time', 'Adult Population Components'])
    
    # Sex ratio
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['sex_ratio'], name='Male:Female Ratio'),
        row=1, col=1
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="red", row=1, col=1)
    
    # Adult components
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['males'], name='Males'),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['year'], y=df['females'], name='Females'),
        row=2, col=1
    )
    
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)


def create_reproductive_analysis(alive_df: pd.DataFrame):
    """Analyze reproductive potential of current population"""
    st.subheader("Reproductive Analysis")
    
    # Breeding females (assuming age >= 2)
    breeding_females = alive_df[(alive_df['sex'] == 'Female') & (alive_df['age'] >= 2)]
    total_females = alive_df[alive_df['sex'] == 'Female']
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Females", len(total_females))
    with col2:
        st.metric("Breeding Females", len(breeding_females))
    with col3:
        breeding_ratio = len(breeding_females) / max(1, len(total_females))
        st.metric("Breeding Ratio", f"{breeding_ratio:.2f}")


def create_demographic_ratios_analysis(df: pd.DataFrame):
    """Analyze demographic ratios over time"""
    st.subheader("Demographic Ratios")
    
    # Calculate ratios
    df['fawn_ratio'] = df['fawns'] / df['total_population']
    df['adult_ratio'] = (df['males'] + df['females']) / df['total_population']
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(x=df['year'], y=df['fawn_ratio'], name='Fawn Ratio'))
    fig.add_trace(go.Scatter(x=df['year'], y=df['adult_ratio'], name='Adult Ratio'))
    
    fig.update_layout(
        title='Demographic Ratios Over Time',
        xaxis_title='Year',
        yaxis_title='Ratio'
    )
    st.plotly_chart(fig, use_container_width=True)


def create_genetic_trait_distributions(alive_df: pd.DataFrame):
    """Create genetic trait distribution plots"""
    st.subheader("Genetic Trait Distributions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Weight distribution
        fig = px.histogram(
            alive_df, x='genetic_max_weight', color='sex',
            title='Genetic Weight Distribution',
            nbins=20
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Antler distribution (males only)
        males = alive_df[alive_df['sex'] == 'Male']
        if len(males) > 0:
            fig = px.histogram(
                males, x='genetic_max_antler_score',
                title='Genetic Antler Score Distribution (Males)',
                nbins=20
            )
            st.plotly_chart(fig, use_container_width=True)


def create_phenotype_genotype_analysis(alive_df: pd.DataFrame):
    """Analyze relationship between phenotype and genotype"""
    st.subheader("Phenotype vs Genotype Analysis")
    
    # Weight realization
    alive_df['weight_realization'] = alive_df['current_weight'] / alive_df['genetic_max_weight']
    
    fig = px.scatter(
        alive_df, x='genetic_max_weight', y='current_weight',
        color='age', title='Current vs Genetic Weight',
        hover_data=['sex', 'age']
    )
    
    # Add 1:1 line
    max_weight = alive_df['genetic_max_weight'].max()
    fig.add_shape(
        type="line", line=dict(dash="dash", color="red"),
        x0=0, y0=0, x1=max_weight, y1=max_weight
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Weight realization statistics
    st.subheader("Weight Realization Statistics")
    realization_stats = alive_df.groupby(['sex', 'age'])['weight_realization'].agg(['mean', 'std']).round(3)
    st.dataframe(realization_stats)


def create_forage_yield_analysis(df: pd.DataFrame):
    """Analyze forage yield patterns"""
    st.subheader("Forage Yield Analysis")
    
    forage_cols = [col for col in df.columns if 'Yield' in col]
    
    if forage_cols:
        fig = go.Figure()
        
        for col in forage_cols:
            fig.add_trace(go.Scatter(
                x=df['year'], y=df[col], 
                name=col.replace('Yield', ''),
                mode='lines+markers'
            ))
        
        fig.update_layout(
            title='Forage Yields Over Time',
            xaxis_title='Year',
            yaxis_title='Yield (lbs/acre)'
        )
        st.plotly_chart(fig, use_container_width=True)


def analyze_overgrazing_effects(df: pd.DataFrame):
    """Analyze overgrazing impacts"""
    st.subheader("Overgrazing Analysis")
    
    # Calculate overgrazing periods
    df['overpopulated'] = df['total_population'] > df['carrying_capacity']
    df['overpopulation_ratio'] = df['total_population'] / df['carrying_capacity']
    
    overgrazed_years = df[df['overpopulated']]
    
    if len(overgrazed_years) > 0:
        st.warning(f"Overgrazing occurred in {len(overgrazed_years)} of {len(df)} years")
        
        fig = px.bar(
            overgrazed_years, x='year', y='overpopulation_ratio',
            title='Overgrazing Intensity by Year'
        )
        fig.add_hline(y=1.0, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No overgrazing detected in simulation period")


def create_habitat_quality_indicators(df: pd.DataFrame):
    """Create habitat quality indicator metrics"""
    st.subheader("Habitat Quality Indicators")
    
    # Population density
    if 'habitat_manager' in st.session_state:
        total_acres = getattr(st.session_state.habitat_manager, 'total_acreage', 100)
        df['population_density'] = df['total_population'] / total_acres
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['year'], y=df['population_density'],
            name='Population Density (deer/acre)',
            mode='lines+markers'
        ))
        
        fig.update_layout(
            title='Population Density Over Time',
            xaxis_title='Year',
            yaxis_title='Deer per Acre'
        )
        st.plotly_chart(fig, use_container_width=True)


def create_correlation_analysis(df: pd.DataFrame):
    """Create correlation matrix of key variables"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(
        corr_matrix, text_auto=True, aspect="auto",
        title="Variable Correlation Matrix",
        color_continuous_scale="RdBu_r"
    )
    st.plotly_chart(fig, use_container_width=True)


def create_distribution_analysis(df: pd.DataFrame):
    """Analyze distributions of key variables"""
    key_vars = ['total_population', 'males', 'females', 'fawns']
    
    for var in key_vars:
        if var in df.columns:
            col1, col2 = st.columns([3, 1])
            
            with col1:
                fig = px.histogram(df, x=var, title=f'Distribution of {var}')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Normality test
                stat, p_value = stats.shapiro(df[var])
                st.metric(f"{var} Normality Test", f"p={p_value:.3f}")
                if p_value > 0.05:
                    st.success("Normal")
                else:
                    st.warning("Non-normal")


def create_trend_analysis(df: pd.DataFrame):
    """Perform linear trend analysis"""
    st.subheader("Linear Trend Analysis")
    
    key_vars = ['total_population', 'carrying_capacity']
    
    for var in key_vars:
        if var in df.columns and len(df) > 2:
            # Linear regression
            slope, intercept, r_value, p_value, std_err = stats.linregress(df['year'], df[var])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(f"{var} Trend", f"{slope:.2f}/year")
            with col2:
                st.metric("R²", f"{r_value**2:.3f}")
            with col3:
                st.metric("p-value", f"{p_value:.3f}")


def analyze_cyclical_patterns(df: pd.DataFrame):
    """Look for cyclical patterns in population data"""
    st.subheader("Cyclical Pattern Analysis")
    
    if len(df) < 10:
        st.info("Need more years of data to detect cyclical patterns")
        return
    
    # Simple autocorrelation analysis
    population_data = df['total_population'].values
    
    # Calculate autocorrelations for different lags
    max_lag = min(len(population_data) // 3, 10)
    autocorrs = []
    lags = range(1, max_lag + 1)
    
    for lag in lags:
        if len(population_data) > lag:
            corr = np.corrcoef(population_data[:-lag], population_data[lag:])[0, 1]
            autocorrs.append(corr)
    
    if autocorrs:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=list(lags), y=autocorrs, name='Autocorrelation'))
        fig.add_hline(y=0.5, line_dash="dash", line_color="red")
        fig.update_layout(
            title='Population Autocorrelation by Lag',
            xaxis_title='Lag (years)',
            yaxis_title='Autocorrelation'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Look for dominant cycles
    significant_lags = [lag for i, lag in enumerate(lags) if i < len(autocorrs) and autocorrs[i] > 0.5]
    if significant_lags:
        st.info(f"Potential cycles detected at lags: {significant_lags} years")


def detect_change_points(df: pd.DataFrame):
    """Detect significant change points in population trajectory"""
    st.subheader("Change Point Detection")
    
    if len(df) < 8:
        st.info("Need more years of data to detect change points")
        return
    
    # Simple change point detection using rolling statistics
    population_data = df['total_population'].values
    window = min(5, len(population_data) // 3)
    
    # Calculate rolling means
    rolling_mean = pd.Series(population_data).rolling(window=window).mean()
    
    # Find points where trend changes significantly
    changes = []
    for i in range(window, len(rolling_mean) - window):
        before_mean = rolling_mean[i-window:i].mean()
        after_mean = rolling_mean[i:i+window].mean()
        
        if abs(after_mean - before_mean) > population_data.std() * 0.5:
            changes.append({
                'year': df['year'].iloc[i],
                'change_magnitude': after_mean - before_mean,
                'change_type': 'Increase' if after_mean > before_mean else 'Decrease'
            })
    
    if changes:
        change_df = pd.DataFrame(changes)
        st.dataframe(change_df)
    else:
        st.info("No significant change points detected")


if __name__ == "__main__":
    load_results_analysis_page()
