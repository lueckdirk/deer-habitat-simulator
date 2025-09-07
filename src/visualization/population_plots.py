"""
Population Visualization Module

Creates charts and plots for deer population analysis including demographics,
trends, genetic distributions, and mortality patterns.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Union, Tuple
import logging

from ..utils.logger import get_logger

logger = get_logger(__name__)

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class PopulationPlotter:
    """
    Creates visualizations for deer population data and simulation results.
    """
    
    def __init__(self, theme: str = 'plotly_white'):
        self.theme = theme
        self.color_palette = {
            'male': '#1f77b4',
            'female': '#ff7f0e', 
            'total': '#2ca02c',
            'carrying_capacity': '#d62728',
            'birth': '#9467bd',
            'death': '#8c564b',
            'forest': '#228B22',
            'agriculture': '#DAA520',
            'wetlands': '#4682B4',
            'other': '#808080'
        }
    
    def create_age_sex_pyramid(self, population_df: pd.DataFrame, 
                              year: int = None,
                              interactive: bool = True) -> Union[plt.Figure, go.Figure]:
        """
        Create an age-sex population pyramid.
        
        Args:
            population_df: DataFrame with population data
            year: Year to display (for title)
            interactive: Whether to create interactive plotly chart
            
        Returns:
            Matplotlib figure or Plotly figure
        """
        # Filter to alive deer only
        alive_pop = population_df[population_df['alive'] == True].copy()
        
        if len(alive_pop) == 0:
            if interactive:
                fig = go.Figure()
                fig.add_annotation(text="No living population to display", 
                                 xref="paper", yref="paper", x=0.5, y=0.5,
                                 showarrow=False, font_size=16)
                fig.update_layout(title="Population Pyramid - No Data")
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.text(0.5, 0.5, 'No living population to display', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=16)
                ax.set_title('Population Pyramid - No Data')
                return fig
        
        # Aggregate by age and sex
        pyramid_data = alive_pop.groupby(['age', 'sex']).size().reset_index(name='count')
        
        # Pivot to get males and females in separate columns
        pyramid_pivot = pyramid_data.pivot(index='age', columns='sex', values='count').fillna(0)
        
        # Make male counts negative for pyramid effect
        if 'Male' in pyramid_pivot.columns:
            pyramid_pivot['Male'] = -pyramid_pivot['Male']
        
        if interactive:
            return self._create_interactive_pyramid(pyramid_pivot, year)
        else:
            return self._create_static_pyramid(pyramid_pivot, year)
    
    def _create_interactive_pyramid(self, pyramid_pivot: pd.DataFrame, year: int) -> go.Figure:
        """Create interactive population pyramid with Plotly."""
        fig = go.Figure()
        
        ages = pyramid_pivot.index
        
        # Add male bars (negative values)
        if 'Male' in pyramid_pivot.columns:
            fig.add_trace(go.Bar(
                y=ages,
                x=pyramid_pivot['Male'],
                orientation='h',
                name='Males',
                marker_color=self.color_palette['male'],
                hovertemplate='Age %{y}<br>Males: %{text}<extra></extra>',
                text=abs(pyramid_pivot['Male']).astype(int)
            ))
        
        # Add female bars (positive values)
        if 'Female' in pyramid_pivot.columns:
            fig.add_trace(go.Bar(
                y=ages,
                x=pyramid_pivot['Female'],
                orientation='h',
                name='Females',
                marker_color=self.color_palette['female'],
                hovertemplate='Age %{y}<br>Females: %{x}<extra></extra>'
            ))
        
        # Update layout
        max_count = max(
            pyramid_pivot['Female'].max() if 'Female' in pyramid_pivot.columns else 0,
            abs(pyramid_pivot['Male'].min()) if 'Male' in pyramid_pivot.columns else 0
        )
        
        fig.update_layout(
            title=f'Population Age-Sex Pyramid{" - Year " + str(year) if year else ""}',
            xaxis_title='Number of Deer',
            yaxis_title='Age (Years)',
            barmode='overlay',
            xaxis=dict(
                range=[-max_count*1.1, max_count*1.1],
                tickvals=np.arange(-max_count, max_count+1, max(1, max_count//5)),
                ticktext=[str(abs(x)) for x in np.arange(-max_count, max_count+1, max(1, max_count//5))]
            ),
            yaxis=dict(dtick=1),
            template=self.theme,
            showlegend=True
        )
        
        return fig
    
    def _create_static_pyramid(self, pyramid_pivot: pd.DataFrame, year: int) -> plt.Figure:
        """Create static population pyramid with Matplotlib."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ages = pyramid_pivot.index
        
        # Plot bars
        if 'Male' in pyramid_pivot.columns:
            ax.barh(ages, pyramid_pivot['Male'], color=self.color_palette['male'], 
                   label='Males', alpha=0.7)
        
        if 'Female' in pyramid_pivot.columns:
            ax.barh(ages, pyramid_pivot['Female'], color=self.color_palette['female'], 
                   label='Females', alpha=0.7)
        
        # Formatting
        ax.set_xlabel('Number of Deer')
        ax.set_ylabel('Age (Years)')
        ax.set_title(f'Population Age-Sex Pyramid{" - Year " + str(year) if year else ""}')
        
        # Make x-axis labels absolute values
        max_count = max(
            pyramid_pivot['Female'].max() if 'Female' in pyramid_pivot.columns else 0,
            abs(pyramid_pivot['Male'].min()) if 'Male' in pyramid_pivot.columns else 0
        )
        ticks = np.arange(-max_count, max_count+1, max(1, max_count//5))
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(abs(x)) for x in ticks])
        
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return fig
    
    def create_population_trend(self, history_df: pd.DataFrame, 
                              interactive: bool = True) -> Union[plt.Figure, go.Figure]:
        """
        Create population trend over time.
        
        Args:
            history_df: DataFrame with population history
            interactive: Whether to create interactive chart
            
        Returns:
            Figure object
        """
        if len(history_df) == 0:
            if interactive:
                fig = go.Figure()
                fig.add_annotation(text="No historical data available", 
                                 xref="paper", yref="paper", x=0.5, y=0.5,
                                 showarrow=False, font_size=16)
                return fig
            else:
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.text(0.5, 0.5, 'No historical data available', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=16)
                return fig
        
        if interactive:
            return self._create_interactive_trend(history_df)
        else:
            return self._create_static_trend(history_df)
    
    def _create_interactive_trend(self, history_df: pd.DataFrame) -> go.Figure:
        """Create interactive population trend with Plotly."""
        fig = go.Figure()
        
        # Add population line
        if 'Population' in history_df.columns:
            fig.add_trace(go.Scatter(
                x=history_df['Year'],
                y=history_df['Population'],
                mode='lines+markers',
                name='Total Population',
                line=dict(color=self.color_palette['total'], width=3),
                hovertemplate='Year %{x}<br>Population: %{y}<extra></extra>'
            ))
        
        # Add carrying capacity line
        if 'K' in history_df.columns:
            fig.add_trace(go.Scatter(
                x=history_df['Year'],
                y=history_df['K'],
                mode='lines',
                name='Carrying Capacity (K)',
                line=dict(color=self.color_palette['carrying_capacity'], width=2, dash='dash'),
                hovertemplate='Year %{x}<br>Carrying Capacity: %{y}<extra></extra>'
            ))
        
        # Add demographic breakdown if available
        for demographic in ['Bucks', 'Does', 'Fawns']:
            if demographic in history_df.columns:
                fig.add_trace(go.Scatter(
                    x=history_df['Year'],
                    y=history_df[demographic],
                    mode='lines+markers',
                    name=demographic,
                    visible='legendonly',  # Hidden by default
                    hovertemplate=f'Year %{{x}}<br>{demographic}: %{{y}}<extra></extra>'
                ))
        
        fig.update_layout(
            title='Population Trends Over Time',
            xaxis_title='Year',
            yaxis_title='Number of Deer',
            template=self.theme,
            hovermode='x unified'
        )
        
        return fig
    
    def _create_static_trend(self, history_df: pd.DataFrame) -> plt.Figure:
        """Create static population trend with Matplotlib."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot population
        if 'Population' in history_df.columns:
            ax.plot(history_df['Year'], history_df['Population'], 
                   color=self.color_palette['total'], linewidth=3, 
                   marker='o', label='Total Population')
        
        # Plot carrying capacity
        if 'K' in history_df.columns:
            ax.plot(history_df['Year'], history_df['K'], 
                   color=self.color_palette['carrying_capacity'], 
                   linewidth=2, linestyle='--', label='Carrying Capacity (K)')
        
        # Plot demographics
        for demographic, color_key in [('Bucks', 'male'), ('Does', 'female')]:
            if demographic in history_df.columns:
                ax.plot(history_df['Year'], history_df[demographic], 
                       color=self.color_palette[color_key], 
                       linewidth=2, marker='s', markersize=4, 
                       alpha=0.7, label=demographic)
        
        if 'Fawns' in history_df.columns:
            ax.plot(history_df['Year'], history_df['Fawns'], 
                   color='purple', linewidth=2, marker='^', 
                   markersize=4, alpha=0.7, label='Fawns')
        
        ax.set_xlabel('Year')
        ax.set_ylabel('Number of Deer')
        ax.set_title('Population Trends Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        return fig
    
    def create_trait_distribution(self, population_df: pd.DataFrame,
                                trait: str = 'current_weight',
                                interactive: bool = True) -> Union[plt.Figure, go.Figure]:
        """
        Create trait distribution plots (weight, antler score).
        
        Args:
            population_df: DataFrame with population data
            trait: Trait to plot ('current_weight', 'current_antlerscore')
            interactive: Whether to create interactive chart
            
        Returns:
            Figure object
        """
        # Filter to alive deer with valid trait data
        alive_pop = population_df[
            (population_df['alive'] == True) & 
            (population_df[trait].notna()) & 
            (population_df[trait] > 0)
        ].copy()
        
        if len(alive_pop) == 0:
            if interactive:
                fig = go.Figure()
                fig.add_annotation(text=f"No data available for {trait}", 
                                 xref="paper", yref="paper", x=0.5, y=0.5,
                                 showarrow=False, font_size=16)
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.text(0.5, 0.5, f'No data available for {trait}', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=16)
                return fig
        
        if interactive:
            return self._create_interactive_trait_dist(alive_pop, trait)
        else:
            return self._create_static_trait_dist(alive_pop, trait)
    
    def _create_interactive_trait_dist(self, population_df: pd.DataFrame, trait: str) -> go.Figure:
        """Create interactive trait distribution with Plotly."""
        trait_labels = {
            'current_weight': 'Body Weight (lbs)',
            'current_antlerscore': 'Antler Score (inches)',
            'genetic_max_weight': 'Genetic Max Weight (lbs)',
            'genetic_max_antlerscore': 'Genetic Max Antler Score (inches)'
        }
        
        trait_label = trait_labels.get(trait, trait)
        
        # Filter by sex for antler traits
        if 'antler' in trait.lower():
            population_df = population_df[population_df['sex'] == 'Male'].copy()
        
        if len(population_df) == 0:
            fig = go.Figure()
            fig.add_annotation(text="No data available for this trait", 
                             xref="paper", yref="paper", x=0.5, y=0.5,
                             showarrow=False, font_size=16)
            return fig
        
        fig = make_subplots(rows=2, cols=1, 
                           subplot_titles=['Distribution by Sex', 'Age vs Trait'],
                           vertical_spacing=0.1)
        
        # Top plot: Distribution by sex
        for sex in ['Male', 'Female']:
            sex_data = population_df[population_df['sex'] == sex]
            if len(sex_data) > 0:
                fig.add_trace(
                    go.Histogram(
                        x=sex_data[trait],
                        name=f'{sex}s',
                        opacity=0.7,
                        marker_color=self.color_palette[sex.lower()],
                        nbinsx=20
                    ),
                    row=1, col=1
                )
        
        # Bottom plot: Age vs trait scatter
        fig.add_trace(
            go.Scatter(
                x=population_df['age'],
                y=population_df[trait],
                mode='markers',
                name='Individual Deer',
                marker=dict(
                    color=population_df['sex'].map({'Male': self.color_palette['male'], 
                                                   'Female': self.color_palette['female']}),
                    size=6,
                    opacity=0.6
                ),
                hovertemplate='Age: %{x}<br>' + trait_label + ': %{y}<extra></extra>'
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            title=f'{trait_label} Distribution',
            template=self.theme,
            showlegend=True
        )
        
        fig.update_xaxes(title_text=trait_label, row=1, col=1)
        fig.update_yaxes(title_text='Count', row=1, col=1)
        fig.update_xaxes(title_text='Age (Years)', row=2, col=1)
        fig.update_yaxes(title_text=trait_label, row=2, col=1)
        
        return fig
    
    def _create_static_trait_dist(self, population_df: pd.DataFrame, trait: str) -> plt.Figure:
        """Create static trait distribution with Matplotlib."""
        trait_labels = {
            'current_weight': 'Body Weight (lbs)',
            'current_antlerscore': 'Antler Score (inches)',
            'genetic_max_weight': 'Genetic Max Weight (lbs)',
            'genetic_max_antlerscore': 'Genetic Max Antler Score (inches)'
        }
        
        trait_label = trait_labels.get(trait, trait)
        
        # Filter by sex for antler traits
        if 'antler' in trait.lower():
            population_df = population_df[population_df['sex'] == 'Male'].copy()
            title_suffix = ' (Bucks Only)'
        else:
            title_suffix = ''
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Distribution by sex
        for sex in ['Male', 'Female']:
            sex_data = population_df[population_df['sex'] == sex]
            if len(sex_data) > 0:
                ax1.hist(sex_data[trait], alpha=0.7, bins=20, 
                        color=self.color_palette[sex.lower()], label=f'{sex}s')
        
        ax1.set_xlabel(trait_label)
        ax1.set_ylabel('Count')
        ax1.set_title(f'{trait_label} Distribution{title_suffix}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Age vs trait
        colors = population_df['sex'].map({'Male': self.color_palette['male'], 
                                         'Female': self.color_palette['female']})
        ax2.scatter(population_df['age'], population_df[trait], 
                   c=colors, alpha=0.6, s=30)
        ax2.set_xlabel('Age (Years)')
        ax2.set_ylabel(trait_label)
        ax2.set_title(f'Age vs {trait_label}')
        ax2.grid(True, alpha=0.3)
        
        # Box plot by age groups
        age_groups = pd.cut(population_df['age'], bins=[0, 2, 5, 8, 15], 
                          labels=['0-2', '3-5', '6-8', '9+'])
        population_df['age_group'] = age_groups
        
        box_data = [population_df[population_df['age_group'] == group][trait].dropna() 
                   for group in ['0-2', '3-5', '6-8', '9+'] 
                   if group in population_df['age_group'].values]
        box_labels = [group for group in ['0-2', '3-5', '6-8', '9+'] 
                     if group in population_df['age_group'].values]
        
        if box_data:
            ax3.boxplot(box_data, labels=box_labels)
            ax3.set_xlabel('Age Group (Years)')
            ax3.set_ylabel(trait_label)
            ax3.set_title(f'{trait_label} by Age Group')
            ax3.grid(True, alpha=0.3)
        
        # Summary statistics
        stats_text = f"""
        Count: {len(population_df)}
        Mean: {population_df[trait].mean():.1f}
        Median: {population_df[trait].median():.1f}
        Std Dev: {population_df[trait].std():.1f}
        Min: {population_df[trait].min():.1f}
        Max: {population_df[trait].max():.1f}
        """
        ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes, 
                fontsize=12, verticalalignment='center')
        ax4.set_title('Summary Statistics')
        ax4.axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_habitat_summary_chart(self, habitat_summary: Dict, 
                                   interactive: bool = True) -> Union[plt.Figure, go.Figure]:
        """
        Create habitat composition chart.
        
        Args:
            habitat_summary: Dictionary with habitat summary data
            interactive: Whether to create interactive chart
            
        Returns:
            Figure object
        """
        if not habitat_summary:
            if interactive:
                fig = go.Figure()
                fig.add_annotation(text="No habitat data available", 
                                 xref="paper", yref="paper", x=0.5, y=0.5,
                                 showarrow=False, font_size=16)
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.text(0.5, 0.5, 'No habitat data available', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=16)
                return fig
        
        # Extract data
        habitats = list(habitat_summary.keys())
        areas = [habitat_summary[h].get('total_acres', 0) for h in habitats]
        proportions = [habitat_summary[h].get('proportion', 0) for h in habitats]
        
        # Filter out zero areas
        non_zero = [(h, a, p) for h, a, p in zip(habitats, areas, proportions) if a > 0]
        if not non_zero:
            if interactive:
                fig = go.Figure()
                fig.add_annotation(text="No habitat areas to display", 
                                 xref="paper", yref="paper", x=0.5, y=0.5,
                                 showarrow=False, font_size=16)
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.text(0.5, 0.5, 'No habitat areas to display', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=16)
                return fig
        
        habitats, areas, proportions = zip(*non_zero)
        
        if interactive:
            return self._create_interactive_habitat_chart(habitats, areas, proportions)
        else:
            return self._create_static_habitat_chart(habitats, areas, proportions)
    
    def _create_interactive_habitat_chart(self, habitats: List[str], 
                                        areas: List[float], 
                                        proportions: List[float]) -> go.Figure:
        """Create interactive habitat composition chart."""
        colors = [self.color_palette.get(h.lower(), '#808080') for h in habitats]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Habitat Composition', 'Habitat Areas'],
            specs=[[{'type': 'domain'}, {'type': 'bar'}]]
        )
        
        # Pie chart
        fig.add_trace(
            go.Pie(
                labels=habitats,
                values=proportions,
                marker_colors=colors,
                hovertemplate='%{label}<br>%{percent}<br>%{value:.1%}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Bar chart
        fig.add_trace(
            go.Bar(
                x=habitats,
                y=areas,
                marker_color=colors,
                hovertemplate='%{x}<br>Area: %{y:.1f} acres<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title='Habitat Summary',
            template=self.theme,
            showlegend=False
        )
        
        fig.update_yaxes(title_text='Area (Acres)', row=1, col=2)
        
        return fig
    
    def _create_static_habitat_chart(self, habitats: List[str], 
                                   areas: List[float], 
                                   proportions: List[float]) -> plt.Figure:
        """Create static habitat composition chart."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = [self.color_palette.get(h.lower(), '#808080') for h in habitats]
        
        # Pie chart
        ax1.pie(proportions, labels=habitats, colors=colors, autopct='%1.1f%%')
        ax1.set_title('Habitat Composition')
        
        # Bar chart
        bars = ax2.bar(habitats, areas, color=colors)
        ax2.set_xlabel('Habitat Type')
        ax2.set_ylabel('Area (Acres)')
        ax2.set_title('Habitat Areas')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, area in zip(bars, areas):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + max(areas)*0.01,
                    f'{area:.1f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    def create_carrying_capacity_analysis(self, carrying_capacity_data: Dict,
                                        interactive: bool = True) -> Union[plt.Figure, go.Figure]:
        """
        Create carrying capacity analysis visualization.
        
        Args:
            carrying_capacity_data: Dictionary with carrying capacity analysis
            interactive: Whether to create interactive chart
            
        Returns:
            Figure object
        """
        if not carrying_capacity_data or 'habitat_contributions' not in carrying_capacity_data:
            if interactive:
                fig = go.Figure()
                fig.add_annotation(text="No carrying capacity data available", 
                                 xref="paper", yref="paper", x=0.5, y=0.5,
                                 showarrow=False, font_size=16)
                return fig
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.text(0.5, 0.5, 'No carrying capacity data available', 
                       transform=ax.transAxes, ha='center', va='center', fontsize=16)
                return fig
        
        habitat_contrib = carrying_capacity_data['habitat_contributions']
        
        if interactive:
            return self._create_interactive_capacity_chart(carrying_capacity_data, habitat_contrib)
        else:
            return self._create_static_capacity_chart(carrying_capacity_data, habitat_contrib)
    
    def _create_interactive_capacity_chart(self, cc_data: Dict, habitat_contrib: Dict) -> go.Figure:
        """Create interactive carrying capacity chart."""
        habitats = list(habitat_contrib.keys())
        deer_supported = [habitat_contrib[h]['deer_supported'] for h in habitats]
        areas = [habitat_contrib[h]['area_acres'] for h in habitats]
        
        colors = [self.color_palette.get(h.lower(), '#808080') for h in habitats]
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Deer Supported by Habitat',
                'Habitat Areas', 
                'Carrying Capacity Summary',
                'Spatial Adjustments'
            ],
            specs=[[{'type': 'bar'}, {'type': 'domain'}],
                   [{'colspan': 2}, None]]
        )
        
        # Deer supported bar chart
        fig.add_trace(
            go.Bar(
                x=habitats,
                y=deer_supported,
                marker_color=colors,
                name='Deer Supported',
                hovertemplate='%{x}<br>Deer Supported: %{y:.1f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Area pie chart
        fig.add_trace(
            go.Pie(
                labels=habitats,
                values=areas,
                marker_colors=colors,
                hovertemplate='%{label}<br>%{value:.1f} acres<br>%{percent}<extra></extra>'
            ),
            row=1, col=2
        )
        
        # Summary text
        summary_text = f"""
        Base Carrying Capacity: {cc_data.get('base_carrying_capacity', 0):.1f} deer
        Adjusted Carrying Capacity: {cc_data.get('adjusted_carrying_capacity', 0):.1f} deer
        
        Fragmentation Factor: {cc_data.get('fragmentation_factor', 1):.3f}
        Connectivity Factor: {cc_data.get('connectivity_factor', 1):.3f}
        
        Total Forage Production: {cc_data.get('total_forage_production_lbs', 0):,.0f} lbs/year
        """
        
        fig.add_annotation(
            text=summary_text,
            xref="x domain", yref="y domain",
            x=0.1, y=0.8, 
            showarrow=False,
            font_size=12,
            align="left",
            row=2, col=1
        )
        
        fig.update_layout(
            title='Carrying Capacity Analysis',
            template=self.theme,
            showlegend=False
        )
        
        return fig
    
    def _create_static_capacity_chart(self, cc_data: Dict, habitat_contrib: Dict) -> plt.Figure:
        """Create static carrying capacity chart."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        habitats = list(habitat_contrib.keys())
        deer_supported = [habitat_contrib[h]['deer_supported'] for h in habitats]
        areas = [habitat_contrib[h]['area_acres'] for h in habitats]
        colors = [self.color_palette.get(h.lower(), '#808080') for h in habitats]
        
        # Deer supported bar chart
        bars1 = ax1.bar(habitats, deer_supported, color=colors)
        ax1.set_xlabel('Habitat Type')
        ax1.set_ylabel('Deer Supported')
        ax1.set_title('Deer Supported by Habitat')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars1, deer_supported):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(deer_supported)*0.01,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # Area pie chart
        ax2.pie(areas, labels=habitats, colors=colors, autopct='%1.1f%%')
        ax2.set_title('Habitat Areas')
        
        # Summary statistics
        summary_text = f"""
        Base Carrying Capacity: {cc_data.get('base_carrying_capacity', 0):.1f} deer
        Adjusted Carrying Capacity: {cc_data.get('adjusted_carrying_capacity', 0):.1f} deer
        
        Spatial Adjustments:
        • Fragmentation Factor: {cc_data.get('fragmentation_factor', 1):.3f}
        • Connectivity Factor: {cc_data.get('connectivity_factor', 1):.3f}
        
        Total Forage Production: {cc_data.get('total_forage_production_lbs', 0):,.0f} lbs/year
        """
        
        ax3.text(0.1, 0.5, summary_text, transform=ax3.transAxes, 
                fontsize=11, verticalalignment='center')
        ax3.set_title('Carrying Capacity Summary')
        ax3.axis('off')
        
        # Spatial factors visualization
        factors = ['Fragmentation', 'Connectivity'] 
        values = [cc_data.get('fragmentation_factor', 1), cc_data.get('connectivity_factor', 1)]
        
        bars4 = ax4.bar(factors, values, color=['coral', 'lightblue'])
        ax4.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Baseline (1.0)')
        ax4.set_ylabel('Adjustment Factor')
        ax4.set_title('Spatial Adjustment Factors')
        ax4.legend()
        
        # Add value labels
        for bar, value in zip(bars4, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
