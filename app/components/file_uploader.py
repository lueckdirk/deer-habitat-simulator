"""
File uploader component for the deer habitat simulator.
Handles shapefile uploads, validation, and file management.
"""

import streamlit as st
import tempfile
import os
import zipfile
import shutil
from typing import List, Dict, Optional, Tuple
import geopandas as gpd
import pandas as pd
from pathlib import Path


class FileUploader:
    """
    Enhanced file uploader with validation and processing capabilities
    """
    
    def __init__(self):
        self.supported_formats = {
            'shapefile': ['.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'],
            'geojson': ['.geojson', '.json'],
            'csv': ['.csv'],
            'excel': ['.xlsx', '.xls'],
            'zip': ['.zip']
        }
        
        self.required_shapefile_components = ['.shp', '.shx', '.dbf']
    
    def render_file_uploader(self, upload_type: str = "spatial", 
                           accept_multiple: bool = True) -> Optional[Dict]:
        """
        Render file upload interface based on type
        
        Args:
            upload_type: Type of files to upload ('spatial', 'tabular', 'any')
            accept_multiple: Whether to accept multiple files
            
        Returns:
            Dictionary with processed file information or None
        """
        
        if upload_type == "spatial":
            return self._render_spatial_uploader(accept_multiple)
        elif upload_type == "tabular":
            return self._render_tabular_uploader(accept_multiple)
        else:
            return self._render_general_uploader(accept_multiple)
    
    def _render_spatial_uploader(self, accept_multiple: bool = True) -> Optional[Dict]:
        """Render uploader specifically for spatial data"""
        
        st.subheader("📍 Upload Spatial Data")
        
        # Instructions
        with st.expander("📋 Upload Instructions", expanded=False):
            st.markdown("""
            **Accepted formats:**
            - **Shapefile**: Upload all components (.shp, .shx, .dbf, .prj recommended)
            - **GeoJSON**: Single .geojson or .json file
            - **Zipped Shapefile**: All components in a .zip file
            
            **Shapefile Requirements:**
            - .shp (geometry)
            - .shx (index) 
            - .dbf (attributes)
            - .prj (projection - recommended)
            """)
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose spatial data files",
            type=['shp', 'shx', 'dbf', 'prj', 'cpg', 'sbn', 'sbx', 'geojson', 'json', 'zip'],
            accept_multiple_files=accept_multiple,
            help="Upload shapefile components or GeoJSON files"
        )
        
        if not uploaded_files:
            return None
        
        # Process uploaded files
        if not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]
        
        return self._process_spatial_files(uploaded_files)
    
    def _render_tabular_uploader(self, accept_multiple: bool = True) -> Optional[Dict]:
        """Render uploader for tabular data"""
        
        st.subheader("📊 Upload Tabular Data")
        
        # Instructions
        with st.expander("📋 Upload Instructions", expanded=False):
            st.markdown("""
            **Accepted formats:**
            - **CSV**: Comma-separated values (.csv)
            - **Excel**: Excel workbooks (.xlsx, .xls)
            
            **Data Requirements:**
            - First row should contain column headers
            - Data should be clean and properly formatted
            - For population data: include age, sex, and location columns
            """)
        
        uploaded_files = st.file_uploader(
            "Choose tabular data files",
            type=['csv', 'xlsx', 'xls'],
            accept_multiple_files=accept_multiple,
            help="Upload CSV or Excel files with tabular data"
        )
        
        if not uploaded_files:
            return None
        
        if not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]
        
        return self._process_tabular_files(uploaded_files)
    
    def _render_general_uploader(self, accept_multiple: bool = True) -> Optional[Dict]:
        """Render general file uploader"""
        
        st.subheader("📁 Upload Files")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            accept_multiple_files=accept_multiple,
            help="Upload any supported file type"
        )
        
        if not uploaded_files:
            return None
        
        if not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]
        
        return self._process_general_files(uploaded_files)
    
    def _process_spatial_files(self, uploaded_files: List) -> Optional[Dict]:
        """Process uploaded spatial files"""
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        file_info = {
            'temp_dir': temp_dir,
            'file_paths': {},
            'data': None,
            'metadata': {},
            'status': 'success',
            'messages': []
        }
        
        try:
            # Check for zip files first
            zip_files = [f for f in uploaded_files if f.name.lower().endswith('.zip')]
            
            if zip_files:
                return self._process_zip_file(zip_files[0], temp_dir)
            
            # Check for GeoJSON
            geojson_files = [f for f in uploaded_files if f.name.lower().endswith(('.geojson', '.json'))]
            
            if geojson_files:
                return self._process_geojson_file(geojson_files[0], temp_dir)
            
            # Process shapefile components
            return self._process_shapefile_components(uploaded_files, temp_dir)
            
        except Exception as e:
            file_info['status'] = 'error'
            file_info['messages'].append(f"Error processing files: {str(e)}")
            return file_info
    
    def _process_zip_file(self, zip_file, temp_dir: str) -> Dict:
        """Process zipped shapefile"""
        
        file_info = {
            'temp_dir': temp_dir,
            'file_paths': {},
            'data': None,
            'metadata': {},
            'status': 'success',
            'messages': []
        }
        
        try:
            # Save zip file
            zip_path = os.path.join(temp_dir, zip_file.name)
            with open(zip_path, 'wb') as f:
                f.write(zip_file.getbuffer())
            
            # Extract zip
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Find shapefile components
            extracted_files = os.listdir(temp_dir)
            shp_files = [f for f in extracted_files if f.lower().endswith('.shp')]
            
            if not shp_files:
                file_info['status'] = 'error'
                file_info['messages'].append("No shapefile (.shp) found in zip archive")
                return file_info
            
            # Use first shapefile found
            shp_file = shp_files[0]
            shp_path = os.path.join(temp_dir, shp_file)
            
            # Load shapefile
            gdf = gpd.read_file(shp_path)
            
            file_info['data'] = gdf
            file_info['metadata'] = self._get_spatial_metadata(gdf)
            file_info['messages'].append(f"Successfully loaded shapefile from zip: {len(gdf)} features")
            
            # Display preview
            self._display_spatial_preview(gdf)
            
            return file_info
            
        except Exception as e:
            file_info['status'] = 'error'
            file_info['messages'].append(f"Error processing zip file: {str(e)}")
            return file_info
    
    def _process_geojson_file(self, geojson_file, temp_dir: str) -> Dict:
        """Process GeoJSON file"""
        
        file_info = {
            'temp_dir': temp_dir,
            'file_paths': {'geojson': None},
            'data': None,
            'metadata': {},
            'status': 'success',
            'messages': []
        }
        
        try:
            # Save GeoJSON file
            geojson_path = os.path.join(temp_dir, geojson_file.name)
            with open(geojson_path, 'wb') as f:
                f.write(geojson_file.getbuffer())
            
            file_info['file_paths']['geojson'] = geojson_path
            
            # Load GeoJSON
            gdf = gpd.read_file(geojson_path)
            
            file_info['data'] = gdf
            file_info['metadata'] = self._get_spatial_metadata(gdf)
            file_info['messages'].append(f"Successfully loaded GeoJSON: {len(gdf)} features")
            
            # Display preview
            self._display_spatial_preview(gdf)
            
            return file_info
            
        except Exception as e:
            file_info['status'] = 'error'
            file_info['messages'].append(f"Error processing GeoJSON: {str(e)}")
            return file_info
    
    def _process_shapefile_components(self, uploaded_files: List, temp_dir: str) -> Dict:
        """Process individual shapefile components"""
        
        file_info = {
            'temp_dir': temp_dir,
            'file_paths': {},
            'data': None,
            'metadata': {},
            'status': 'success',
            'messages': []
        }
        
        try:
            # Save all uploaded files
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                
                # Store path by extension
                ext = '.' + uploaded_file.name.split('.')[-1].lower()
                file_info['file_paths'][ext] = file_path
            
            # Validate required components
            missing_components = [
                ext for ext in self.required_shapefile_components 
                if ext not in file_info['file_paths']
            ]
            
            if missing_components:
                file_info['status'] = 'error'
                file_info['messages'].append(f"Missing required shapefile components: {', '.join(missing_components)}")
                return file_info
            
            # Load shapefile
            shp_path = file_info['file_paths']['.shp']
            gdf = gpd.read_file(shp_path)
            
            file_info['data'] = gdf
            file_info['metadata'] = self._get_spatial_metadata(gdf)
            file_info['messages'].append(f"Successfully loaded shapefile: {len(gdf)} features")
            
            # Check for projection file
            if '.prj' not in file_info['file_paths']:
                file_info['messages'].append("Warning: No projection file (.prj) found. Coordinate system may be undefined.")
            
            # Display preview
            self._display_spatial_preview(gdf)
            
            return file_info
            
        except Exception as e:
            file_info['status'] = 'error'
            file_info['messages'].append(f"Error processing shapefile: {str(e)}")
            return file_info
    
    def _process_tabular_files(self, uploaded_files: List) -> Dict:
        """Process uploaded tabular files"""
        
        temp_dir = tempfile.mkdtemp()
        file_info = {
            'temp_dir': temp_dir,
            'file_paths': {},
            'data': {},
            'metadata': {},
            'status': 'success',
            'messages': []
        }
        
        try:
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                
                # Save file
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                
                # Load data based on file extension
                file_ext = uploaded_file.name.lower().split('.')[-1]
                
                if file_ext == 'csv':
                    df = pd.read_csv(file_path)
                elif file_ext in ['xlsx', 'xls']:
                    df = pd.read_excel(file_path)
                else:
                    continue
                
                file_info['file_paths'][uploaded_file.name] = file_path
                file_info['data'][uploaded_file.name] = df
                file_info['metadata'][uploaded_file.name] = self._get_tabular_metadata(df)
                
                # Display preview
                self._display_tabular_preview(df, uploaded_file.name)
            
            file_info['messages'].append(f"Successfully loaded {len(file_info['data'])} tabular files")
            return file_info
            
        except Exception as e:
            file_info['status'] = 'error'
            file_info['messages'].append(f"Error processing tabular files: {str(e)}")
            return file_info
    
    def _process_general_files(self, uploaded_files: List) -> Dict:
        """Process general files"""
        
        temp_dir = tempfile.mkdtemp()
        file_info = {
            'temp_dir': temp_dir,
            'file_paths': {},
            'data': None,
            'metadata': {},
            'status': 'success',
            'messages': []
        }
        
        try:
            for uploaded_file in uploaded_files:
                file_path = os.path.join(temp_dir, uploaded_file.name)
                
                with open(file_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                
                file_info['file_paths'][uploaded_file.name] = file_path
            
            file_info['messages'].append(f"Successfully uploaded {len(uploaded_files)} files")
            return file_info
            
        except Exception as e:
            file_info['status'] = 'error'
            file_info['messages'].append(f"Error processing files: {str(e)}")
            return file_info
    
    def _get_spatial_metadata(self, gdf: gpd.GeoDataFrame) -> Dict:
        """Extract metadata from spatial data"""
        
        metadata = {
            'feature_count': len(gdf),
            'coordinate_system': str(gdf.crs) if gdf.crs else "Unknown",
            'geometry_type': str(gdf.geometry.geom_type.iloc[0]) if len(gdf) > 0 else "Unknown",
            'bounds': gdf.total_bounds.tolist() if len(gdf) > 0 else None,
            'columns': list(gdf.columns),
            'attribute_count': len([col for col in gdf.columns if col != 'geometry'])
        }
        
        # Calculate total area if polygons
        if len(gdf) > 0 and gdf.geometry.geom_type.iloc[0] in ['Polygon', 'MultiPolygon']:
            # Convert to square meters, then to hectares
            if gdf.crs and gdf.crs.is_geographic:
                # For geographic CRS, use approximate area
                metadata['total_area_ha'] = "Area calculation requires projected CRS"
            else:
                total_area_m2 = gdf.geometry.area.sum()
                metadata['total_area_ha'] = round(total_area_m2 / 10000, 2)
        
        return metadata
    
    def _get_tabular_metadata(self, df: pd.DataFrame) -> Dict:
        """Extract metadata from tabular data"""
        
        metadata = {
            'row_count': len(df),
            'column_count': len(df.columns),
            'columns': list(df.columns),
            'data_types': df.dtypes.to_dict(),
            'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            'missing_values': df.isnull().sum().to_dict()
        }
        
        # Numeric column summary
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            metadata['numeric_summary'] = df[numeric_cols].describe().to_dict()
        
        return metadata
    
    def _display_spatial_preview(self, gdf: gpd.GeoDataFrame):
        """Display preview of spatial data"""
        
        st.success(f"✅ Spatial data loaded successfully!")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Features", len(gdf))
        with col2:
            st.metric("Attributes", len([col for col in gdf.columns if col != 'geometry']))
        with col3:
            geometry_type = str(gdf.geometry.geom_type.iloc[0]) if len(gdf) > 0 else "Unknown"
            st.metric("Geometry Type", geometry_type)
        with col4:
            crs_name = str(gdf.crs).split(':')[-1] if gdf.crs else "Unknown"
            st.metric("Coordinate System", crs_name)
        
        # Show attribute table preview
        if len(gdf) > 0:
            st.subheader("Attribute Preview")
            preview_cols = [col for col in gdf.columns if col != 'geometry']
            if preview_cols:
                st.dataframe(gdf[preview_cols].head(10))
            else:
                st.info("No attributes found (geometry only)")
        
        # Show bounds
        if len(gdf) > 0:
            bounds = gdf.total_bounds
            st.subheader("Spatial Extent")
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Min X:** {bounds[0]:.6f}")
                st.write(f"**Min Y:** {bounds[1]:.6f}")
            with col2:
                st.write(f"**Max X:** {bounds[2]:.6f}")
                st.write(f"**Max Y:** {bounds[3]:.6f}")
    
    def _display_tabular_preview(self, df: pd.DataFrame, filename: str):
        """Display preview of tabular data"""
        
        st.success(f"✅ {filename} loaded successfully!")
        
        # Metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", len(df))
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
            st.metric("Missing Data %", f"{missing_pct:.1f}%")
        
        # Show data preview
        st.subheader(f"Data Preview - {filename}")
        st.dataframe(df.head(10))
        
        # Show column info
        with st.expander("Column Information"):
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes,
                'Missing Count': df.isnull().sum(),
                'Missing %': (df.isnull().sum() / len(df) * 100).round(1)
            })
            st.dataframe(col_info)


def render_drag_drop_interface():
    """
    Render a drag-and-drop file upload interface
    """
    
    uploader = FileUploader()
    
    st.markdown("""
    <style>
    .upload-box {
        border: 2px dashed #cccccc;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 20px 0;
        background-color: #f9f9f9;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Upload type selector
    upload_type = st.selectbox(
        "Select upload type:",
        ["Spatial Data (Shapefiles, GeoJSON)", "Tabular Data (CSV, Excel)", "Any File Type"],
        help="Choose the type of data you want to upload"
    )
    
    type_mapping = {
        "Spatial Data (Shapefiles, GeoJSON)": "spatial",
        "Tabular Data (CSV, Excel)": "tabular", 
        "Any File Type": "any"
    }
    
    # Render appropriate uploader
    file_info = uploader.render_file_uploader(
        upload_type=type_mapping[upload_type],
        accept_multiple=True
    )
    
    # Display results
    if file_info:
        if file_info['status'] == 'success':
            st.success("Files processed successfully!")
            for message in file_info['messages']:
                st.info(message)
        else:
            st.error("Error processing files:")
            for message in file_info['messages']:
                st.error(message)
        
        # Store in session state for use in other parts of the app
        st.session_state['uploaded_file_info'] = file_info
    
    return file_info


# Utility functions
def cleanup_temp_files(temp_dir: str):
    """Clean up temporary files"""
    try:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
    except Exception as e:
        st.warning(f"Could not clean up temporary files: {str(e)}")


def validate_shapefile_completeness(file_paths: Dict[str, str]) -> Tuple[bool, List[str]]:
    """
    Validate that shapefile has all required components
    
    Returns:
        Tuple of (is_valid, missing_components)
    """
    required = ['.shp', '.shx', '.dbf']
    missing = [ext for ext in required if ext not in file_paths]
    return len(missing) == 0, missing


if __name__ == "__main__":
    st.title("File Upload Demo")
    render_drag_drop_interface()
