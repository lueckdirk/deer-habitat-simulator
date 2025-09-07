"""
Interactive Map Viewer Component for Deer Habitat Simulation System

This module provides interactive mapping functionality using Folium including:
- Parcel boundary visualization
- Habitat type overlays
- Population density maps
- Management scenario comparisons

Author: Deer Habitat Simulation Team
"""

import os
from typing import Dict, List, Optional, Tuple, Union, Any
import logging

import streamlit as st
import pandas as pd
import geopandas as gpd
import numpy as np
import folium
from folium import plugins
import streamlit_folium as st_folium
from branca.colormap import LinearColormap
import json

logger = logging.getLogger(__name__)


class InteractiveMapViewer:
    """
    Creates interactive maps for deer habitat simulation visualization.
    
    Provides functionality for:
    - Displaying parcel boundaries and attributes
    - Visualizing habitat quality and types
    - Showing deer population density
    - Comparing management scenarios
    """
    
    def __init__(self, default_location: Tuple[float, float] = (44.0, -88.5)):
        """
        Initialize the map viewer.
        
        Args:
            default_location: Default center coordinates (lat, lon) for maps
        """
        self.default_location = default_location
        self.default_zoom = 10
        self.color_schemes = self._get_color_schemes()
        
    def _get_color_schemes(self) -> Dict[str, Dict]:
        """
        Get predefined color schemes for different map types.
        
        Returns:
            Dictionary of color scheme configurations
        """
        return {
            'habitat_quality': {
                'colors': ['red', 'orange', 'yellow', 'lightgreen', 'darkgreen'],
                'labels': ['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
            },
            'population_density': {
                'colors': ['lightblue', 'yellow', 'orange', 'red', 'darkred'],
                'labels': ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
            },
            'habitat_types': {
                'forest': '#228B22',      # Forest Green
                'grassland': '#9ACD32',   # Yellow Green
                'agricultural': '#DEB887', # Burlywood
                'wetland': '#4682B4',     # Steel Blue
                'developed': '#A9A9A9',   # Dark Gray
                'shrubland': '#CD853F',   # Peru
                'water': '#0000FF'        # Blue
            },
            'management_scenarios': {
                'baseline': '#808080',    # Gray
                'scenario_1': '#FF6B6B',  # Red
                'scenario_2': '#4ECDC4',  # Teal
                'scenario_3': '#45B7D1',  # Blue
                'scenario_4': '#96CEB4'   # Green
            }
        }
    
    def create_parcel_map(self, parcels_gdf: gpd.GeoDataFrame, 
                         attribute_column: Optional[str] = None,
                         color_scheme: str = 'habitat_quality') -> folium.Map:
        """
        Create an interactive map showing parcel boundaries with optional coloring.
        
        Args:
            parcels_gdf: GeoDataFrame with parcel geometries
            attribute_column: Column to use for coloring (optional)
            color_scheme: Color scheme to use
            
        Returns:
            Folium map object
        """
        # Ensure the GeoDataFrame is in WGS84 for web mapping
        if parcels_gdf.crs != 'EPSG:4326':
            parcels_gdf = parcels_gdf.to_crs('EPSG:4326')
        
        # Calculate map center from data bounds
        bounds = parcels_gdf.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=self.default_zoom,
            tiles=None
        )
        
        # Add multiple tile layers
        folium.TileLayer('OpenStreetMap', name='Street Map').add_to(m)
        folium.TileLayer(
            'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite',
            overlay=False,
            control=True
        ).add_to(m)
        
        folium.TileLayer(
            'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Topographic',
            overlay=False,
            control=True
        ).add_to(m)
        
        # Add parcels layer
        self._add_parcels_layer(m, parcels_gdf, attribute_column, color_scheme)
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        # Fit map to data bounds
        m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
        
        return m
    
    def _add_parcels_layer(self, map_obj: folium.Map, parcels_gdf: gpd.GeoDataFrame,
                          attribute_column: Optional[str], color_scheme: str) -> None:
        """
        Add parcels layer to map with appropriate styling.
        
        Args:
            map_obj: Folium map object
            parcels_gdf: GeoDataFrame with parcels
            attribute_column: Column for coloring
            color_scheme: Color scheme name
        """
        if attribute_column and attribute_column in parcels_gdf.columns:
            # Create choropleth map
            self._add_choropleth_layer(map_obj, parcels_gdf, attribute_column, color_scheme)
        else:
            # Add simple boundary layer
            self._add_boundary_layer(map_obj, parcels_gdf)
    
    def _add_choropleth_layer(self, map_obj: folium.Map, parcels_gdf: gpd.GeoDataFrame,
                             attribute_column: str, color_scheme: str) -> None:
        """
        Add choropleth layer for numeric attributes.
        
        Args:
            map_obj: Folium map object
            parcels_gdf: GeoDataFrame with parcels
            attribute_column: Column for coloring
            color_scheme: Color scheme name
        """
        # Get values for coloring
        values = parcels_gdf[attribute_column].values
        
        if np.issubdtype(values.dtype, np.number):
            # Numeric data - create colormap
            colormap = LinearColormap(
                colors=self.color_schemes[color_scheme]['colors'],
                vmin=values.min(),
                vmax=values.max(),
                caption=attribute_column.replace('_', ' ').title()
            )
            
            def style_function(feature):
                value = feature['properties'][attribute_column]
                return {
                    'fillColor': colormap(value) if pd.notna(value) else 'gray',
                    'color': 'black',
                    'weight': 1,
                    'fillOpacity': 0.7,
                    'opacity': 0.8
                }
        else:
            # Categorical data
            unique_values = parcels_gdf[attribute_column].unique()
            habitat_colors = self.color_schemes.get('habitat_types', {})
            
            def style_function(feature):
                value = feature['properties'][attribute_column]
                color = habitat_colors.get(value, 'gray')
                return {
                    'fillColor': color,
                    'color': 'black',
                    'weight': 1,
                    'fillOpacity': 0.7,
                    'opacity': 0.8
                }
        
        # Add GeoJson layer
        folium.GeoJson(
            parcels_gdf.to_json(),
            style_function=style_function,
            popup=folium.GeoJsonPopup(
                fields=list(parcels_gdf.columns),
                aliases=list(parcels_gdf.columns),
                localize=True,
                labels=True
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=[attribute_column],
                aliases=[attribute_column.replace('_', ' ').title()],
                localize=True
            )
        ).add_to(map_obj)
        
        # Add colormap to map
        if np.issubdtype(values.dtype, np.number):
            colormap.add_to(map_obj)
    
    def _add_boundary_layer(self, map_obj: folium.Map, parcels_gdf: gpd.GeoDataFrame) -> None:
        """
        Add simple boundary layer without coloring.
        
        Args:
            map_obj: Folium map object
            parcels_gdf: GeoDataFrame with parcels
        """
        def style_function(feature):
            return {
                'fillColor': 'lightblue',
                'color': 'blue',
                'weight': 2,
                'fillOpacity': 0.3,
                'opacity': 0.8
            }
        
        folium.GeoJson(
            parcels_gdf.to_json(),
            style_function=style_function,
            popup=folium.GeoJsonPopup(
                fields=list(parcels_gdf.columns),
                aliases=list(parcels_gdf.columns),
                localize=True,
                labels=True
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=['id'] if 'id' in parcels_gdf.columns else [],
                aliases=['Parcel ID'] if 'id' in parcels_gdf.columns else [],
                localize=True
            )
        ).add_to(map_obj)
    
    def create_population_density_map(self, parcels_gdf: gpd.GeoDataFrame,
                                    population_data: Dict[str, float]) -> folium.Map:
        """
        Create map showing deer population density by parcel.
        
        Args:
            parcels_gdf: GeoDataFrame with parcel geometries
            population_data: Dictionary mapping parcel IDs to population densities
            
        Returns:
            Folium map with population density visualization
        """
        # Add population density to parcels
        parcels_with_pop = parcels_gdf.copy()
        parcels_with_pop['population_density'] = parcels_with_pop.index.map(
            lambda x: population_data.get(x, 0)
        )
        
        # Create map
        m = self.create_parcel_map(
            parcels_with_pop,
            attribute_column='population_density',
            color_scheme='population_density'
        )
        
        return m
    
    def create_habitat_quality_map(self, parcels_gdf: gpd.GeoDataFrame) -> folium.Map:
        """
        Create map showing habitat quality scores.
        
        Args:
            parcels_gdf: GeoDataFrame with habitat quality data
            
        Returns:
            Folium map with habitat quality visualization
        """
        # Look for habitat quality columns
        quality_columns = [col for col in parcels_gdf.columns if 'quality' in col.lower()]
        
        if quality_columns:
            return self.create_parcel_map(
                parcels_gdf,
                attribute_column=quality_columns[0],
                color_scheme='habitat_quality'
            )
        else:
            # Fall back to simple boundary map
            return self.create_parcel_map(parcels_gdf)
    
    def create_scenario_comparison_map(self, scenarios: Dict[str, gpd.GeoDataFrame],
                                     comparison_attribute: str = 'population_density') -> folium.Map:
        """
        Create map comparing different management scenarios.
        
        Args:
            scenarios: Dictionary of scenario names and their GeoDataFrames
            comparison_attribute: Attribute to compare across scenarios
            
        Returns:
            Folium map with scenario comparison layers
        """
        if not scenarios:
            raise ValueError("No scenarios provided for comparison")
        
        # Use first scenario as base for map bounds
        first_scenario = list(scenarios.values())[0]
        bounds = first_scenario.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=self.default_zoom,
            tiles='OpenStreetMap'
        )
        
        # Add each scenario as a separate layer
        for scenario_name, scenario_gdf in scenarios.items():
            self._add_scenario_layer(m, scenario_gdf, scenario_name, comparison_attribute)
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        # Fit map to bounds
        m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
        
        return m
    
    def _add_scenario_layer(self, map_obj: folium.Map, scenario_gdf: gpd.GeoDataFrame,
                           scenario_name: str, attribute_column: str) -> None:
        """
        Add a scenario layer to the comparison map.
        
        Args:
            map_obj: Folium map object
            scenario_gdf: GeoDataFrame for this scenario
            scenario_name: Name of the scenario
            attribute_column: Attribute to visualize
        """
        # Ensure proper CRS
        if scenario_gdf.crs != 'EPSG:4326':
            scenario_gdf = scenario_gdf.to_crs('EPSG:4326')
        
        # Get scenario color
        scenario_colors = self.color_schemes['management_scenarios']
        base_color = scenario_colors.get(scenario_name.lower(), '#808080')
        
        def style_function(feature):
            return {
                'fillColor': base_color,
                'color': 'black',
                'weight': 1,
                'fillOpacity': 0.6,
                'opacity': 0.8
            }
        
        # Create feature group for this scenario
        scenario_group = folium.FeatureGroup(name=scenario_name, show=True)
        
        folium.GeoJson(
            scenario_gdf.to_json(),
            style_function=style_function,
            popup=folium.GeoJsonPopup(
                fields=list(scenario_gdf.columns),
                aliases=list(scenario_gdf.columns),
                localize=True,
                labels=True
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=[attribute_column] if attribute_column in scenario_gdf.columns else [],
                aliases=[f"{scenario_name}: {attribute_column.replace('_', ' ').title()}"],
                localize=True
            )
        ).add_to(scenario_group)
        
        scenario_group.add_to(map_obj)
    
    def add_point_data(self, map_obj: folium.Map, points_df: pd.DataFrame,
                      lat_col: str = 'latitude', lon_col: str = 'longitude',
                      popup_cols: Optional[List[str]] = None) -> folium.Map:
        """
        Add point data (e.g., deer observations) to an existing map.
        
        Args:
            map_obj: Existing Folium map
            points_df: DataFrame with point data
            lat_col: Column name for latitude
            lon_col: Column name for longitude
            popup_cols: Columns to include in popups
            
        Returns:
            Updated Folium map
        """
        if popup_cols is None:
            popup_cols = [col for col in points_df.columns if col not in [lat_col, lon_col]]
        
        # Create marker cluster
        marker_cluster = plugins.MarkerCluster(name="Observations").add_to(map_obj)
        
        for idx, row in points_df.iterrows():
            lat = row[lat_col]
            lon = row[lon_col]
            
            # Create popup content
            popup_html = "<br>".join([
                f"<b>{col}:</b> {row[col]}" for col in popup_cols if pd.notna(row[col])
            ])
            
            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"Observation {idx + 1}",
                icon=folium.Icon(color='red', icon='info-sign')
            ).add_to(marker_cluster)
        
        return map_obj
    
    def create_streamlit_map(self, folium_map: folium.Map, 
                           height: int = 500, key: str = "map") -> Dict[str, Any]:
        """
        Display Folium map in Streamlit with interaction handling.
        
        Args:
            folium_map: Folium map object to display
            height: Height of the map in pixels
            key: Unique key for the Streamlit component
            
        Returns:
            Dictionary with map interaction data
        """
        # Display map in Streamlit
        map_data = st_folium.st_folium(
            folium_map,
            width=None,
            height=height,
            returned_objects=["last_object_clicked_popup", "last_clicked", "bounds"],
            key=key
        )
        
        return map_data


def create_map_controls(map_viewer: InteractiveMapViewer, 
                       parcels_gdf: Optional[gpd.GeoDataFrame] = None) -> Dict[str, Any]:
    """
    Create Streamlit controls for map customization.
    
    Args:
        map_viewer: InteractiveMapViewer instance
        parcels_gdf: GeoDataFrame with parcel data (optional)
        
    Returns:
        Dictionary with selected control values
    """
    st.sidebar.subheader("🗺️ Map Controls")
    
    controls = {}
    
    # Map type selection
    controls['map_type'] = st.sidebar.selectbox(
        "Map Type",
        ["Parcel Boundaries", "Habitat Quality", "Population Density", "Scenario Comparison"],
        key="map_type_select"
    )
    
    # Attribute column selection (if parcels provided)
    if parcels_gdf is not None:
        numeric_columns = parcels_gdf.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_columns:
            controls['attribute_column'] = st.sidebar.selectbox(
                "Color by Attribute",
                ["None"] + numeric_columns,
                key="attribute_select"
            )
        else:
            controls['attribute_column'] = "None"
    
    # Color scheme selection
    controls['color_scheme'] = st.sidebar.selectbox(
        "Color Scheme",
        ["habitat_quality", "population_density", "habitat_types"],
        key="color_scheme_select"
    )
    
    # Map height control
    controls['map_height'] = st.sidebar.slider(
        "Map Height (pixels)",
        min_value=300,
        max_value=800,
        value=500,
        step=50,
        key="map_height_slider"
    )
    
    # Additional options
    controls['show_popups'] = st.sidebar.checkbox(
        "Show detailed popups",
        value=True,
        key="show_popups_check"
    )
    
    controls['show_tooltips'] = st.sidebar.checkbox(
        "Show tooltips on hover",
        value=True,
        key="show_tooltips_check"
    )
    
    return controls


def main():
    """
    Example usage of the InteractiveMapViewer in Streamlit.
    """
    st.set_page_config(
        page_title="Interactive Map Demo",
        page_icon="🗺️",
        layout="wide"
    )
    
    st.title("🦌 Deer Habitat Simulation - Interactive Map Demo")
    
    # Initialize map viewer
    map_viewer = InteractiveMapViewer()
    
    # Create sample data for demonstration
    st.subheader("📊 Demo with Sample Data")
    
    if st.button("Generate Sample Data", key="generate_sample"):
        try:
            from src.geospatial.data_loader import GeospatialDataLoader
            
            # Create sample parcels
            loader = GeospatialDataLoader()
            import tempfile
            temp_dir = tempfile.mkdtemp()
            sample_file = loader.create_sample_parcels(temp_dir, n_parcels=8)
            
            # Load sample data
            parcels_gdf = gpd.read_file(sample_file)
            
            # Add sample attributes
            np.random.seed(42)  # For reproducible results
            parcels_gdf['habitat_quality'] = np.random.uniform(0.2, 1.0, len(parcels_gdf))
            parcels_gdf['population_density'] = np.random.uniform(0, 15, len(parcels_gdf))
            parcels_gdf['forest_pct'] = np.random.uniform(20, 80, len(parcels_gdf))
            parcels_gdf['grassland_pct'] = 100 - parcels_gdf['forest_pct'] - np.random.uniform(0, 20, len(parcels_gdf))
            
            # Store in session state
            st.session_state['demo_parcels'] = parcels_gdf
            st.success("✅ Sample data generated successfully!")
            
        except Exception as e:
            st.error(f"❌ Error generating sample data: {str(e)}")
            st.info("This demo requires the geospatial data loader module.")
    
    # Display maps if data is available
    if 'demo_parcels' in st.session_state:
        parcels_gdf = st.session_state['demo_parcels']
        
        # Create map controls
        controls = create_map_controls(map_viewer, parcels_gdf)
        
        st.subheader(f"🗺️ {controls['map_type']}")
        
        # Create appropriate map based on selection
        try:
            if controls['map_type'] == "Parcel Boundaries":
                attr_col = controls['attribute_column'] if controls['attribute_column'] != "None" else None
                folium_map = map_viewer.create_parcel_map(
                    parcels_gdf, 
                    attribute_column=attr_col,
                    color_scheme=controls['color_scheme']
                )
                
            elif controls['map_type'] == "Habitat Quality":
                folium_map = map_viewer.create_habitat_quality_map(parcels_gdf)
                
            elif controls['map_type'] == "Population Density":
                # Create sample population data
                pop_data = {i: parcels_gdf.iloc[i]['population_density'] for i in range(len(parcels_gdf))}
                folium_map = map_viewer.create_population_density_map(parcels_gdf, pop_data)
                
            elif controls['map_type'] == "Scenario Comparison":
                # Create sample scenarios
                scenario1 = parcels_gdf.copy()
                scenario1['population_density'] *= 1.2  # 20% increase
                
                scenario2 = parcels_gdf.copy()
                scenario2['population_density'] *= 0.8  # 20% decrease
                
                scenarios = {
                    "baseline": parcels_gdf,
                    "scenario_1": scenario1,
                    "scenario_2": scenario2
                }
                
                folium_map = map_viewer.create_scenario_comparison_map(scenarios)
            
            # Display map
            map_data = map_viewer.create_streamlit_map(
                folium_map, 
                height=controls['map_height'],
                key="demo_map"
            )
            
            # Display map interaction data
            if map_data['last_clicked']:
                st.subheader("🎯 Last Clicked Location")
                st.json(map_data['last_clicked'])
            
            if map_data['last_object_clicked_popup']:
                st.subheader("📋 Selected Feature")
                st.json(map_data['last_object_clicked_popup'])
            
        except Exception as e:
            st.error(f"❌ Error creating map: {str(e)}")
            st.info("Make sure all required dependencies are installed.")
    
    else:
        st.info("👆 Click 'Generate Sample Data' to see the interactive map demo.")
    
    # Instructions section
    st.divider()
    st.subheader("📖 How to Use Interactive Maps")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("""
        **Map Features:**
        - 🔍 Zoom in/out with mouse wheel
        - 🖱️ Pan by clicking and dragging
        - 🗂️ Switch between different map layers
        - 📍 Click on parcels for detailed information
        - 🎨 Hover over features for quick tooltips
        """)
    
    with col2:
        st.write("""
        **Visualization Options:**
        - **Parcel Boundaries**: Basic property outlines
        - **Habitat Quality**: Color-coded habitat scores
        - **Population Density**: Deer population per area
        - **Scenario Comparison**: Side-by-side management options
        """)
    
    # Technical information
    with st.expander("🔧 Technical Details", expanded=False):
        st.write("""
        **Map Components:**
        - **Base Maps**: OpenStreetMap, Satellite imagery, Topographic
        - **Vector Data**: Shapefiles converted to GeoJSON for web display
        - **Styling**: Dynamic coloring based on data attributes
        - **Interactivity**: Click handlers, popups, tooltips, layer controls
        - **Performance**: Optimized for datasets up to ~1000 parcels
        
        **Data Requirements:**
        - Parcels must have valid geometry (Polygon or MultiPolygon)
        - Coordinate system will be converted to WGS84 (EPSG:4326) for web display
        - Attribute data should be numeric for choropleth mapping
        - Missing values are handled gracefully with default colors
        """)


if __name__ == "__main__":
    main()
