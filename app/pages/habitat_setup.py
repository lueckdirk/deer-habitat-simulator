"""
Streamlit page for habitat setup - parcel upload and configuration
"""

import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
from typing import Dict, List, Optional
import tempfile
import os
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# Import your modules (adjust paths as needed)
try:
    from src.geospatial.data_loader import load_shapefile, validate_shapefile
    from src.geospatial.habitat_classifier import classify_habitat_types
    from app.components.map_viewer import create_habitat_map
except ImportError:
    st.error("Could not import required modules. Please check your project structure.")


def render_habitat_setup():
    """Main function to render the habitat setup page"""
    
    st.title("🌲 Habitat Setup & Configuration")
    st.markdown("Upload parcel data and configure habitat parameters for your deer population simulation.")
    
    # Sidebar for navigation
    with st.sidebar:
        st.header("Setup Steps")
        setup_step = st.selectbox(
            "Choose setup step:",
            ["1. Upload Data", "2. Classify Habitat", "3. Set Parameters", "4. Review & Confirm"]
        )
    
    if setup_step == "1. Upload Data":
        render_data_upload()
    elif setup_step == "2. Classify Habitat":
        render_habitat_classification()
    elif setup_step == "3. Set Parameters":
        render_parameter_setup()
    else:
        render_review_confirm()


def render_data_upload():
    """Handle shapefile upload and initial validation"""
    
    st.header("📁 Upload Parcel Data")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Upload shapefile components (.shp, .shx, .dbf, .prj, .cpg)",
        type=['shp', 'shx', 'dbf', 'prj', 'cpg'],
        accept_multiple_files=True,
        help="Upload all components of your shapefile. At minimum, you need .shp, .shx, and .dbf files."
    )
    
    if uploaded_files:
        # Create temporary directory for files
        temp_dir = tempfile.mkdtemp()
        file_paths = {}
        
        # Save uploaded files
        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            
            # Store path by extension
            ext = uploaded_file.name.split('.')[-1].lower()
            file_paths[ext] = file_path
        
        # Validate required files
        required_files = ['shp', 'shx', 'dbf']
        missing_files = [ext for ext in required_files if ext not in file_paths]
        
        if missing_files:
            st.error(f"Missing required files: {', '.join(missing_files)}")
            return
        
        try:
            # Load shapefile
            shapefile_path = file_paths['shp']
            gdf = gpd.read_file(shapefile_path)
            
            # Store in session state
            st.session_state.parcel_data = gdf
            st.session_state.temp_dir = temp_dir
            
            st.success(f"✅ Successfully loaded {len(gdf)} parcels!")
            
            # Display basic info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Parcels", len(gdf))
            with col2:
                total_area = gdf.geometry.area.sum() / 10000  # Convert to hectares
                st.metric("Total Area (ha)", f"{total_area:.1f}")
            with col3:
                st.metric("Coordinate System", gdf.crs.to_string() if gdf.crs else "Unknown")
            
            # Show attribute table sample
            st.subheader("Parcel Attributes Preview")
            st.dataframe(gdf.drop(columns='geometry').head(10))
            
            # Display map
            st.subheader("Parcel Map Preview")
            display_parcel_map(gdf)
            
        except Exception as e:
            st.error(f"Error loading shapefile: {str(e)}")


def render_habitat_classification():
    """Handle habitat type classification"""
    
    st.header("🏞️ Classify Habitat Types")
    
    if 'parcel_data' not in st.session_state:
        st.warning("Please upload parcel data first.")
        return
    
    gdf = st.session_state.parcel_data
    
    # Show available attributes for classification
    st.subheader("Available Parcel Attributes")
    attributes = [col for col in gdf.columns if col != 'geometry']
    
    classification_method = st.radio(
        "Choose classification method:",
        ["Manual Assignment", "Attribute-Based Classification", "Land Cover Data"]
    )
    
    if classification_method == "Manual Assignment":
        render_manual_classification(gdf, attributes)
    elif classification_method == "Attribute-Based Classification":
        render_attribute_classification(gdf, attributes)
    else:
        render_landcover_classification(gdf)


def render_manual_classification(gdf: gpd.GeoDataFrame, attributes: List[str]):
    """Manual habitat type assignment"""
    
    st.subheader("Manual Habitat Classification")
    
    # Habitat type definitions
    habitat_types = {
        'deciduous_forest': {'quality': 0.9, 'color': '#228B22', 'description': 'Oak, maple, hickory forests'},
        'mixed_forest': {'quality': 0.8, 'color': '#32CD32', 'description': 'Mixed deciduous/coniferous'},
        'forest_edge': {'quality': 1.0, 'color': '#9ACD32', 'description': 'Forest-field transition zones'},
        'grassland': {'quality': 0.6, 'color': '#FFFF00', 'description': 'Open grasslands and prairies'},
        'agricultural': {'quality': 0.7, 'color': '#DEB887', 'description': 'Crop fields and agricultural areas'},
        'shrubland': {'quality': 0.5, 'color': '#D2691E', 'description': 'Dense shrub and brush areas'},
        'wetlands': {'quality': 0.3, 'color': '#4682B4', 'description': 'Wetlands and marshy areas'},
        'developed': {'quality': 0.1, 'color': '#A9A9A9', 'description': 'Residential and commercial areas'}
    }
    
    # Display habitat types
    st.subheader("Habitat Type Definitions")
    habitat_df = pd.DataFrame([
        {'Type': k, 'Quality Score': v['quality'], 'Description': v['description']}
        for k, v in habitat_types.items()
    ])
    st.dataframe(habitat_df)
    
    # Manual assignment interface
    st.subheader("Assign Habitat Types")
    
    # Select attribute to use for grouping (if desired)
    group_by_attr = st.selectbox(
        "Group parcels by attribute (optional):",
        ['None'] + attributes
    )
    
    if group_by_attr != 'None' and group_by_attr in gdf.columns:
        # Group-based assignment
        unique_values = gdf[group_by_attr].unique()
        habitat_assignments = {}
        
        for value in unique_values:
            count = len(gdf[gdf[group_by_attr] == value])
            habitat_assignments[value] = st.selectbox(
                f"Habitat type for '{value}' ({count} parcels):",
                list(habitat_types.keys()),
                key=f"habitat_{value}"
            )
        
        # Apply assignments
        if st.button("Apply Habitat Classifications"):
            gdf['habitat_type'] = gdf[group_by_attr].map(habitat_assignments)
            gdf['habitat_quality'] = gdf['habitat_type'].map(
                lambda x: habitat_types[x]['quality']
            )
            st.session_state.parcel_data = gdf
            st.success("✅ Habitat classifications applied!")
            
    else:
        # Individual parcel assignment (for small datasets)
        if len(gdf) <= 50:
            st.info("Assign habitat types to individual parcels:")
            
            habitat_assignments = {}
            for idx, row in gdf.iterrows():
                habitat_assignments[idx] = st.selectbox(
                    f"Parcel {idx}:",
                    list(habitat_types.keys()),
                    key=f"parcel_{idx}"
                )
            
            if st.button("Apply Individual Classifications"):
                gdf['habitat_type'] = pd.Series(habitat_assignments)
                gdf['habitat_quality'] = gdf['habitat_type'].map(
                    lambda x: habitat_types[x]['quality']
                )
                st.session_state.parcel_data = gdf
                st.success("✅ Individual habitat classifications applied!")
        else:
            st.warning("Too many parcels for individual assignment. Please use attribute-based grouping.")


def render_attribute_classification(gdf: gpd.GeoDataFrame, attributes: List[str]):
    """Attribute-based habitat classification"""
    
    st.subheader("Attribute-Based Classification")
    
    # Select attribute for classification
    class_attribute = st.selectbox(
        "Select attribute to use for habitat classification:",
        attributes
    )
    
    if class_attribute:
        unique_values = gdf[class_attribute].unique()
        st.write(f"Found {len(unique_values)} unique values in '{class_attribute}':")
        st.write(list(unique_values))
        
        # Create classification rules
        st.subheader("Classification Rules")
        classification_rules = {}
        
        for value in unique_values:
            count = len(gdf[gdf[class_attribute] == value])
            
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**{value}** ({count} parcels)")
            with col2:
                habitat_types = ['deciduous_forest', 'mixed_forest', 'forest_edge', 
                               'grassland', 'agricultural', 'shrubland', 'wetlands', 'developed']
                classification_rules[value] = st.selectbox(
                    f"Classify as:",
                    habitat_types,
                    key=f"rule_{value}"
                )
        
        # Apply classification
        if st.button("Apply Classification Rules"):
            habitat_qualities = {
                'deciduous_forest': 0.9, 'mixed_forest': 0.8, 'forest_edge': 1.0,
                'grassland': 0.6, 'agricultural': 0.7, 'shrubland': 0.5,
                'wetlands': 0.3, 'developed': 0.1
            }
            
            gdf['habitat_type'] = gdf[class_attribute].map(classification_rules)
            gdf['habitat_quality'] = gdf['habitat_type'].map(habitat_qualities)
            
            st.session_state.parcel_data = gdf
            st.success("✅ Classification rules applied!")


def render_landcover_classification(gdf: gpd.GeoDataFrame):
    """Land cover data-based classification"""
    
    st.subheader("Land Cover Data Classification")
    st.info("This feature would integrate with land cover datasets like NLCD or regional land use data.")
    
    # Placeholder for future implementation
    st.markdown("""
    **Future Implementation:**
    - Integration with NLCD (National Land Cover Database)
    - Support for custom land cover rasters
    - Automated habitat quality assignment
    - Spatial overlay analysis
    """)


def render_parameter_setup():
    """Set up simulation parameters"""
    
    st.header("⚙️ Simulation Parameters")
    
    if 'parcel_data' not in st.session_state:
        st.warning("Please complete habitat classification first.")
        return
    
    gdf = st.session_state.parcel_data
    
    if 'habitat_type' not in gdf.columns:
        st.warning("Please classify habitat types first.")
        return
    
    # Carrying capacity parameters
    st.subheader("Carrying Capacity Settings")
    
    col1, col2 = st.columns(2)
    with col1:
        base_density = st.slider(
            "Base deer density (deer/km²):",
            min_value=1.0, max_value=20.0, value=8.0, step=0.5
        )
    with col2:
        seasonal_variation = st.slider(
            "Seasonal capacity variation:",
            min_value=0.0, max_value=0.5, value=0.2, step=0.05
        )
    
    # Edge effects
    st.subheader("Edge Effects")
    edge_effect_distance = st.slider(
        "Edge effect distance (meters):",
        min_value=0, max_value=500, value=100, step=25
    )
    
    # Connectivity parameters
    st.subheader("Habitat Connectivity")
    col1, col2 = st.columns(2)
    with col1:
        min_patch_size = st.slider(
            "Minimum viable patch size (hectares):",
            min_value=1, max_value=50, value=10, step=1
        )
    with col2:
        corridor_width = st.slider(
            "Minimum corridor width (meters):",
            min_value=10, max_value=200, value=50, step=10
        )
    
    # Store parameters
    if st.button("Save Parameters"):
        parameters = {
            'base_density': base_density,
            'seasonal_variation': seasonal_variation,
            'edge_effect_distance': edge_effect_distance,
            'min_patch_size': min_patch_size,
            'corridor_width': corridor_width
        }
        st.session_state.simulation_parameters = parameters
        st.success("✅ Parameters saved!")


def render_review_confirm():
    """Review and confirm setup"""
    
    st.header("📋 Review & Confirm Setup")
    
    if 'parcel_data' not in st.session_state:
        st.error("No parcel data found. Please complete the setup process.")
        return
    
    gdf = st.session_state.parcel_data
    
    # Summary statistics
    st.subheader("Setup Summary")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Parcels", len(gdf))
    with col2:
        total_area = gdf.geometry.area.sum() / 10000  # Convert to hectares
        st.metric("Total Area (ha)", f"{total_area:.1f}")
    with col3:
        if 'habitat_type' in gdf.columns:
            habitat_types = len(gdf['habitat_type'].unique())
            st.metric("Habitat Types", habitat_types)
    
    # Habitat distribution
    if 'habitat_type' in gdf.columns:
        st.subheader("Habitat Type Distribution")
        
        # Calculate areas by habitat type
        gdf['area_ha'] = gdf.geometry.area / 10000
        habitat_summary = gdf.groupby('habitat_type')['area_ha'].agg(['count', 'sum']).round(2)
        habitat_summary.columns = ['Parcel Count', 'Total Area (ha)']
        
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(habitat_summary)
        
        with col2:
            # Pie chart of habitat distribution
            fig = px.pie(
                values=habitat_summary['Total Area (ha)'],
                names=habitat_summary.index,
                title="Habitat Distribution by Area"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Final habitat map
        st.subheader("Final Habitat Map")
        display_classified_habitat_map(gdf)
    
    # Confirm setup
    if st.button("✅ Confirm Setup & Proceed to Simulation", type="primary"):
        st.session_state.setup_complete = True
        st.success("Setup confirmed! You can now proceed to population initialization.")
        st.balloons()


def display_parcel_map(gdf: gpd.GeoDataFrame):
    """Display basic parcel map"""
    try:
        # Calculate center point
        bounds = gdf.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2
        
        # Create map
        m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
        
        # Add parcels
        folium.GeoJson(
            gdf.to_json(),
            style_function=lambda feature: {
                'fillColor': 'lightblue',
                'color': 'black',
                'weight': 1,
                'fillOpacity': 0.5
            }
        ).add_to(m)
        
        # Display map
        st_folium(m, width=700, height=500)
        
    except Exception as e:
        st.error(f"Error displaying map: {str(e)}")


def display_classified_habitat_map(gdf: gpd.GeoDataFrame):
    """Display map with habitat classifications"""
    try:
        # Color mapping for habitat types
        habitat_colors = {
            'deciduous_forest': '#228B22',
            'mixed_forest': '#32CD32', 
            'forest_edge': '#9ACD32',
            'grassland': '#FFFF00',
            'agricultural': '#DEB887',
            'shrubland': '#D2691E',
            'wetlands': '#4682B4',
            'developed': '#A9A9A9'
        }
        
        # Calculate center point
        bounds = gdf.total_bounds
        center_lat = (bounds[1] + bounds[3]) / 2
        center_lon = (bounds[0] + bounds[2]) / 2
        
        # Create map
        m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
        
        # Add parcels with habitat-based colors
        for idx, row in gdf.iterrows():
            habitat = row.get('habitat_type', 'developed')
            color = habitat_colors.get(habitat, '#A9A9A9')
            
            folium.GeoJson(
                row.geometry.__geo_interface__,
                style_function=lambda feature, color=color: {
                    'fillColor': color,
                    'color': 'black',
                    'weight': 1,
                    'fillOpacity': 0.7
                },
                tooltip=f"Habitat: {habitat}"
            ).add_to(m)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 150px; height: 200px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <h4>Habitat Types</h4>
        '''
        for habitat, color in habitat_colors.items():
            legend_html += f'<p><i class="fa fa-square" style="color:{color}"></i> {habitat}</p>'
        legend_html += '</div>'
        
        m.get_root().html.add_child(folium.Element(legend_html))
        
        # Display map
        st_folium(m, width=700, height=500)
        
    except Exception as e:
        st.error(f"Error displaying classified habitat map: {str(e)}")


if __name__ == "__main__":
    render_habitat_setup()
