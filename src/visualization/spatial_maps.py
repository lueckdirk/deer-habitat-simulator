"""
Spatial Mapping Module

Creates interactive maps for habitat visualization, parcel display,
and spatial analysis results for deer population modeling.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium import plugins
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shapely.geometry import Point, Polygon
from typing import Dict, List, Optional, Union, Tuple, Any
import logging
import json

from ..utils.logger import get_logger

logger = get_logger(__name__)


class SpatialMapper:
    """
    Creates interactive maps and spatial visualizations for deer habitat data.
    """
    
    def __init__(self):
        self.habitat_colors = {
            'forest': '#228B22',
            'agriculture': '#DAA520', 
            'wetlands': '#4682B4',
            'urban': '#696969',
            'water': '#0066CC',
            'other': '#D3D3D3'
        }
        
        self.default_map_style = "OpenStreetMap"
        self.default_zoom = 12
    
    def create_habitat_map(self, gdf: gpd.GeoDataFrame, 
                          center: Optional[Tuple[float, float]] = None) -> folium.Map:
        """
        Create interactive habitat map with Folium.
        
        Args:
            gdf: GeoDataFrame with habitat classification
            center: Optional center point (lat, lon)
            
        Returns:
            Folium map object
        """
        if len(gdf) == 0:
            # Create empty map centered on US
            center = center or (39.8283, -98.5795)
            m = folium.Map(location=center, zoom_start=4)
            folium.Marker(
                center,
                popup="No habitat data to display",
                icon=folium.Icon(color='red', icon='info-sign')
            ).add_to(m)
            return m
        
        # Calculate center if not provided
        if center is None:
            bounds = gdf.total_bounds
            center = ((bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2)
        
        # Create base map
        m = folium.Map(
            location=center,
            zoom_start=self.default_zoom,
            tiles=self.default_map_style
        )
        
        # Add habitat polygons
        self._add_habitat_polygons(m, gdf)
        
        # Add legend
        self._add_habitat_legend(m, gdf)
        
        # Add summary statistics
        self._add_summary_control(m, gdf)
        
        # Fit bounds to data
        if len(gdf) > 0:
            bounds = gdf.total_bounds
            m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
        
        return m
    
    def _add_habitat_polygons(self, map_obj: folium.Map, gdf: gpd.GeoDataFrame):
        """Add habitat polygons to folium map."""
        for idx, row in gdf.iterrows():
            habitat_type = row.get('habitat_type', 'other')
            color = self.habitat_colors.get(habitat_type, '#D3D3D3')
            
            # Create popup content
            popup_content = self._create_popup_content(row)
            
            # Add polygon
            folium.GeoJson(
                row.geometry.__geo_interface__,
                style_function=lambda feature, color=color: {
                    'fillColor': color,
                    'color': 'black',
                    'weight': 1,
                    'fillOpacity': 0.7,
                    'opacity': 0.8
                },
                popup=folium.Popup(popup_content, max_width=300),
                tooltip=f"{habitat_type.title()}: {row.get('area_acres', 0):.1f} acres"
            ).add_to(map_obj)
    
    def _create_popup_content(self, row: pd.Series) -> str:
        """Create HTML popup content for habitat polygon."""
        habitat_type = row.get('habitat_type', 'Unknown')
        area_acres = row.get('area_acres', 0)
        quality = row.get('habitat_quality', 0)
        
        content = f"""
        <div style="font-family: Arial, sans-serif; font-size: 12px;">
            <h4 style="margin: 0; color: #333;">{habitat_type.title()} Habitat</h4>
            <hr style="margin: 5px 0;">
            <p><strong>Area:</strong> {area_acres:.1f} acres</p>
            <p><strong>Quality:</strong> {quality:.2f}</p>
        """
        
        # Add additional attributes if available
        if 'effective_area' in row and pd.notna(row['effective_area']):
            content += f"<p><strong>Effective Area:</strong> {row['effective_area']:.1f} acres</p>"
        
        if 'parcel_id' in row and pd.notna(row['parcel_id']):
            content += f"<p><strong>Parcel ID:</strong> {row['parcel_id']}</p>"
        
        content += "</div>"
        return content
    
    def _add_habitat_legend(self, map_obj: folium.Map, gdf: gpd.GeoDataFrame):
        """Add habitat legend to map."""
        # Get unique habitat types in the data
        unique_habitats = gdf['habitat_type'].unique() if 'habitat_type' in gdf.columns else []
        
        if len(unique_habitats) == 0:
            return
        
        legend_html = """
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 150px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px;">
            <h4 style="margin-top:0;">Habitat Types</h4>
        """
        
        for habitat in sorted(unique_habitats):
            color = self.habitat_colors.get(habitat, '#D3D3D3')
            count = len(gdf[gdf['habitat_type'] == habitat])
            total_area = gdf[gdf['habitat_type'] == habitat]['area_acres'].sum()
            
            legend_html += f"""
                <div style="margin: 5px 0;">
                    <span style="background-color:{color}; width: 20px; height: 15px; 
                                display: inline-block; margin-right: 5px; border: 1px solid black;"></span>
                    <span style="font-size: 12px;">{habitat.title()} ({count} patches, {total_area:.0f} ac)</span>
                </div>
            """
        
        legend_html += "</div>"
        map_obj.get_root().html.add_child(folium.Element(legend_html))
    
    def _add_summary_control(self, map_obj: folium.Map, gdf: gpd.GeoDataFrame):
        """Add summary statistics control to map."""
        total_area = gdf['area_acres'].sum() if 'area_acres' in gdf.columns else 0
        patch_count = len(gdf)
        
        summary_html = f"""
        <div style="position: fixed; 
                    top: 10px; right: 10px; width: 200px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:12px; padding: 10px;">
            <h4 style="margin-top:0;">Property Summary</h4>
            <p><strong>Total Area:</strong> {total_area:.1f} acres</p>
            <p><strong>Habitat Patches:</strong> {patch_count}</p>
            <p><strong>Mean Patch Size:</strong> {(total_area/patch_count if patch_count > 0 else 0):.1f} acres</p>
        </div>
        """
        
        map_obj.get_root().html.add_child(folium.Element(summary_html))
    
    def create_connectivity_map(self, gdf: gpd.GeoDataFrame, 
                               connectivity_analysis: Dict,
                               center: Optional[Tuple[float, float]] = None) -> folium.Map:
        """
        Create map showing habitat connectivity analysis.
        
        Args:
            gdf: GeoDataFrame with habitat data
            connectivity_analysis: Results from spatial connectivity analysis
            center: Optional center point
            
        Returns:
            Folium map with connectivity visualization
        """
        # Create base habitat map
        m = self.create_habitat_map(gdf, center)
        
        # Add connectivity visualization
        self._add_connectivity_lines(m, gdf)
        self._add_isolated_patch_markers(m, gdf, connectivity_analysis)
        
        return m
    
    def _add_connectivity_lines(self, map_obj: folium.Map, gdf: gpd.GeoDataFrame):
        """Add lines showing habitat connectivity."""
        if len(gdf) < 2:
            return
        
        # Get centroids
        centroids = gdf.geometry.centroid
        max_distance = 5000  # 5km max connection distance
        
        # Add connection lines between nearby patches
        for i, centroid1 in enumerate(centroids):
            for j, centroid2 in enumerate(centroids[i+1:], i+1):
                # Calculate distance
                distance = centroid1.distance(centroid2) * 111000  # Rough conversion to meters
                
                if distance <= max_distance:
                    # Add line
                    folium.PolyLine(
                        locations=[[centroid1.y, centroid1.x], [centroid2.y, centroid2.x]],
                        color='blue',
                        weight=2,
                        opacity=0.5,
                        popup=f"Connection: {distance:.0f}m"
                    ).add_to(map_obj)
    
    def _add_isolated_patch_markers(self, map_obj: folium.Map, 
                                   gdf: gpd.GeoDataFrame, 
                                   connectivity_analysis: Dict):
        """Add markers for isolated habitat patches."""
        if 'cluster_labels' not in connectivity_analysis:
            return
        
        cluster_labels = connectivity_analysis['cluster_labels']
        
        for idx, label in enumerate(cluster_labels):
            if idx < len(gdf):
                # Check if this is an isolated patch (cluster size = 1)
                cluster_size = sum(1 for l in cluster_labels if l == label)
                
                if cluster_size == 1:
                    centroid = gdf.iloc[idx].geometry.centroid
                    folium.Marker(
                        location=[centroid.y, centroid.x],
                        popup="Isolated Habitat Patch",
                        icon=folium.Icon(color='red', icon='exclamation-sign'),
                        tooltip="This patch has no nearby connections"
                    ).add_to(map_obj)
    
    def create_carrying_capacity_heatmap(self, gdf: gpd.GeoDataFrame,
                                        carrying_capacity_data: Dict) -> folium.Map:
        """
        Create heatmap showing carrying capacity contribution by area.
        
        Args:
            gdf: GeoDataFrame with habitat data
            carrying_capacity_data: Carrying capacity analysis results
            
        Returns:
            Folium map with heatmap overlay
        """
        if len(gdf) == 0:
            center = (39.8283, -98.5795)
            m = folium.Map(location=center, zoom_start=4)
            return m
        
        # Calculate center
        bounds = gdf.total_bounds
        center = ((bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2)
        
        # Create base map
        m = folium.Map(
            location=center,
            zoom_start=self.default_zoom
        )
        
        # Add habitat polygons with capacity-based coloring
        self._add_capacity_polygons(m, gdf, carrying_capacity_data)
        
        # Add capacity legend
        self._add_capacity_legend(m, carrying_capacity_data)
        
        # Fit bounds
        if len(gdf) > 0:
            bounds = gdf.total_bounds
            m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
        
        return m
    
    def _add_capacity_polygons(self, map_obj: folium.Map, 
                              gdf: gpd.GeoDataFrame,
                              carrying_capacity_data: Dict):
        """Add polygons colored by carrying capacity contribution."""
        habitat_contrib = carrying_capacity_data.get('habitat_contributions', {})
        
        # Calculate deer per acre for each habitat type
        deer_per_acre = {}
        for habitat, data in habitat_contrib.items():
            area = data.get('area_acres', 1)
            deer_supported = data.get('deer_supported', 0)
            deer_per_acre[habitat] = deer_supported / area if area > 0 else 0
        
        # Color based on productivity
        max_productivity = max(deer_per_acre.values()) if deer_per_acre else 1
        
        for idx, row in gdf.iterrows():
            habitat_type = row.get('habitat_type', 'other')
            productivity = deer_per_acre.get(habitat_type, 0)
            
            # Color intensity based on productivity
            if max_productivity > 0:
                intensity = min(1.0, productivity / max_productivity)
                color = self._get_heatmap_color(intensity)
            else:
                color = '#D3D3D3'
            
            # Create popup
            popup_content = f"""
            <div style="font-family: Arial, sans-serif; font-size: 12px;">
                <h4 style="margin: 0; color: #333;">{habitat_type.title()}</h4>
                <hr style="margin: 5px 0;">
                <p><strong>Area:</strong> {row.get('area_acres', 0):.1f} acres</p>
                <p><strong>Productivity:</strong> {productivity:.3f} deer/acre</p>
            </div>
            """
            
            folium.GeoJson(
                row.geometry.__geo_interface__,
                style_function=lambda feature, color=color: {
                    'fillColor': color,
                    'color': 'black',
                    'weight': 1,
                    'fillOpacity': 0.7,
                    'opacity': 0.8
                },
                popup=folium.Popup(popup_content, max_width=300)
            ).add_to(map_obj)
    
    def _get_heatmap_color(self, intensity: float) -> str:
        """Get color for heatmap based on intensity (0-1)."""
        # Color gradient from light yellow (low) to dark red (high)
        if intensity < 0.25:
            return '#FFFF99'  # Light yellow
        elif intensity < 0.5:
            return '#FFB366'  # Orange
        elif intensity < 0.75:
            return '#FF6B6B'  # Light red
        else:
            return '#CC0000'  # Dark red
    
    def _add_capacity_legend(self, map_obj: folium.Map, carrying_capacity_data: Dict):
        """Add carrying capacity legend."""
        base_k = carrying_capacity_data.get('base_carrying_capacity', 0)
        adjusted_k = carrying_capacity_data.get('adjusted_carrying_capacity', 0)
        
        legend_html = f"""
        <div style="position: fixed; 
                    bottom: 50px; right: 50px; width: 200px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:12px; padding: 10px;">
            <h4 style="margin-top:0;">Carrying Capacity</h4>
            <p><strong>Base K:</strong> {base_k:.1f} deer</p>
            <p><strong>Adjusted K:</strong> {adjusted_k:.1f} deer</p>
            <div style="margin-top: 10px;">
                <h5 style="margin: 5px 0;">Productivity Scale:</h5>
                <div style="display: flex; align-items: center; margin: 2px 0;">
                    <div style="width: 20px; height: 15px; background-color: #FFFF99; border: 1px solid black; margin-right: 5px;"></div>
                    <span>Low</span>
                </div>
                <div style="display: flex; align-items: center; margin: 2px 0;">
                    <div style="width: 20px; height: 15px; background-color: #FF6B6B; border: 1px solid black; margin-right: 5px;"></div>
                    <span>High</span>
                </div>
            </div>
        </div>
        """
        
        map_obj.get_root().html.add_child(folium.Element(legend_html))
    
    def create_plotly_habitat_map(self, gdf: gpd.GeoDataFrame) -> go.Figure:
        """
        Create interactive habitat map using Plotly.
        
        Args:
            gdf: GeoDataFrame with habitat classification
            
        Returns:
            Plotly figure with interactive map
        """
        if len(gdf) == 0:
            fig = go.Figure()
            fig.add_annotation(
                text="No habitat data to display",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False, font_size=16
            )
            fig.update_layout(title="Habitat Map - No Data")
            return fig
        
        # Convert to GeoJSON format for Plotly
        gdf_wgs84 = gdf.to_crs('EPSG:4326')  # Ensure WGS84 for web mapping
        
        # Create color mapping
        color_map = {}
        unique_habitats = gdf_wgs84['habitat_type'].unique()
        for i, habitat in enumerate(unique_habitats):
            color_map[habitat] = self.habitat_colors.get(habitat, '#D3D3D3')
        
        # Create the map
        fig = px.choropleth_mapbox(
            gdf_wgs84,
            geojson=gdf_wgs84.geometry,
            locations=gdf_wgs84.index,
            color='habitat_type',
            color_discrete_map=color_map,
            mapbox_style="open-street-map",
            hover_data=['area_acres', 'habitat_quality'] if 'habitat_quality' in gdf_wgs84.columns else ['area_acres'],
            title="Habitat Classification Map"
        )
        
        # Update layout
        center_lat = gdf_wgs84.geometry.centroid.y.mean()
        center_lon = gdf_wgs84.geometry.centroid.x.mean()
        
        fig.update_layout(
            mapbox=dict(
                center=dict(lat=center_lat, lon=center_lon),
                zoom=12
            ),
            margin=dict(r=0, t=30, l=0, b=0),
            height=600
        )
        
        return fig
    
    def create_fragmentation_analysis_map(self, gdf: gpd.GeoDataFrame,
                                         fragmentation_metrics: Dict) -> folium.Map:
        """
        Create map highlighting fragmentation patterns.
        
        Args:
            gdf: GeoDataFrame with habitat data
            fragmentation_metrics: Fragmentation analysis results
            
        Returns:
            Folium map showing fragmentation analysis
        """
        # Create base map
        m = self.create_habitat_map(gdf)
        
        # Add patch size visualization
        self._add_patch_size_circles(m, gdf)
        
        # Add fragmentation statistics
        self._add_fragmentation_stats(m, fragmentation_metrics)
        
        return m
    
    def _add_patch_size_circles(self, map_obj: folium.Map, gdf: gpd.GeoDataFrame):
        """Add circles showing relative patch sizes."""
        if 'area_acres' not in gdf.columns:
            return
        
        areas = gdf['area_acres']
        max_area = areas.max()
        min_radius = 5
        max_radius = 50
        
        for idx, row in gdf.iterrows():
            area = row['area_acres']
            centroid = row.geometry.centroid
            
            # Scale radius by area
            if max_area > 0:
                radius = min_radius + (max_radius - min_radius) * (area / max_area)
            else:
                radius = min_radius
            
            folium.CircleMarker(
                location=[centroid.y, centroid.x],
                radius=radius,
                color='black',
                fillColor='yellow',
                fillOpacity=0.3,
                weight=2,
                popup=f"Patch Size: {area:.1f} acres",
                tooltip=f"{area:.1f} acres"
            ).add_to(map_obj)
    
    def _add_fragmentation_stats(self, map_obj: folium.Map, metrics: Dict):
        """Add fragmentation statistics to map."""
        stats_html = f"""
        <div style="position: fixed; 
                    top: 10px; left: 10px; width: 250px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:12px; padding: 10px;">
            <h4 style="margin-top:0; color: #8B4513;">Fragmentation Analysis</h4>
            <p><strong>Patch Density:</strong> {metrics.get('patch_density', 0):.4f} patches/acre</p>
            <p><strong>Mean Patch Size:</strong> {metrics.get('mean_patch_size', 0):.1f} acres</p>
            <p><strong>Largest Patch:</strong> {metrics.get('largest_patch_index', 0):.1%} of total</p>
            <p><strong>Habitat Diversity:</strong> {metrics.get('habitat_diversity', 0):.3f}</p>
            <p><strong>Edge Density:</strong> {metrics.get('edge_density_m_per_acre', 0):.1f} m/acre</p>
        </div>
        """
        
        map_obj.get_root().html.add_child(folium.Element(stats_html))
    
    def export_map_html(self, map_obj: folium.Map, output_path: str) -> bool:
        """
        Export Folium map to HTML file.
        
        Args:
            map_obj: Folium map object
            output_path: Path for output HTML file
            
        Returns:
            Success status
        """
        try:
            map_obj.save(output_path)
            logger.info(f"Map exported to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to export map: {str(e)}")
            return False
    
    def create_multi_year_comparison_map(self, yearly_data: Dict[int, gpd.GeoDataFrame]) -> folium.Map:
        """
        Create map comparing habitat changes over multiple years.
        
        Args:
            yearly_data: Dictionary mapping years to GeoDataFrames
            
        Returns:
            Folium map with year comparison controls
        """
        if not yearly_data:
            center = (39.8283, -98.5795)
            m = folium.Map(location=center, zoom_start=4)
            return m
        
        # Use first year as base
        base_year = min(yearly_data.keys())
        base_gdf = yearly_data[base_year]
        
        # Calculate center
        bounds = base_gdf.total_bounds
        center = ((bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2)
        
        # Create base map
        m = folium.Map(location=center, zoom_start=self.default_zoom)
        
        # Add layer control
        feature_groups = {}
        
        for year, gdf in yearly_data.items():
            fg = folium.FeatureGroup(name=f"Year {year}")
            
            for idx, row in gdf.iterrows():
                habitat_type = row.get('habitat_type', 'other')
                color = self.habitat_colors.get(habitat_type, '#D3D3D3')
                
                popup_content = f"""
                <div style="font-family: Arial, sans-serif; font-size: 12px;">
                    <h4 style="margin: 0; color: #333;">Year {year} - {habitat_type.title()}</h4>
                    <hr style="margin: 5px 0;">
                    <p><strong>Area:</strong> {row.get('area_acres', 0):.1f} acres</p>
                </div>
                """
                
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda feature, color=color: {
                        'fillColor': color,
                        'color': 'black',
                        'weight': 1,
                        'fillOpacity': 0.7,
                        'opacity': 0.8
                    },
                    popup=folium.Popup(popup_content, max_width=300)
                ).add_to(fg)
            
            fg.add_to(m)
            feature_groups[year] = fg
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        return m
