import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import cv2
from PIL import Image
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Maritime Ship Detection & Tracking Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CACHED DATA LOADING ---
@st.cache_data
def load_data(file_path):
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        # Clean columns if necessary
        df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], errors='coerce')
        return df
    return None

# Attempt to load dataset automatically if in the same folder
DATA_FILENAME = "airbus_ship_detection_dataset.csv"
df = load_data(DATA_FILENAME)

# --- SIDEBAR PANEL ---
st.sidebar.title("🚢 Navigation & Filters")
st.sidebar.markdown("---")

# File uploader fallback
uploaded_file = st.sidebar.file_uploader("Upload custom dataset (CSV)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], errors='coerce')

if df is None:
    st.warning("Please place 'airbus_ship_detection_dataset.csv' in the same folder or upload it via the sidebar.")
    st.stop()

# Interactive Filter Controls
regions = ["All"] + sorted(df['region'].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Filter by Region", regions)

ship_types = ["All"] + sorted(df['ship_type'].dropna().unique().tolist())
selected_ship_type = st.sidebar.multiselect("Filter by Ship Type", ship_types, default="All")

confidence_levels = ["All"] + sorted(df['confidence_level'].dropna().unique().tolist())
selected_conf = st.sidebar.selectbox("Filter by Confidence Level", confidence_levels)

# --- DATA FILTERING LOGIC ---
filtered_df = df.copy()
if selected_region != "All":
    filtered_df = filtered_df[filtered_df['region'] == selected_region]

if selected_ship_type and "All" not in selected_ship_type:
    filtered_df = filtered_df[filtered_df['ship_type'].isin(selected_ship_type)]

if selected_conf != "All":
    filtered_df = filtered_df[filtered_df['confidence_level'] == selected_conf]

# --- MAIN APP LAYOUT ---
st.title("🛰️ Maritime Ship Detection & Tracking Dashboard")
st.markdown("An interactive platform for visualizing space-borne ship detection analytics, geospatial tracking, and AIS telemetry verification.")

# Top Row KPI Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(label="Total Targets Detected", value=len(filtered_df))
with kpi2:
    ais_match_rate = (filtered_df['ais_matched'].sum() / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
    st.metric(label="AIS Verification Rate", value=f"{ais_match_rate:.1f}%")
with kpi3:
    avg_speed = filtered_df['speed_knots'].mean() if len(filtered_df) > 0 else 0
    st.metric(label="Avg Vessel Speed", value=f"{avg_speed:.1f} knots")
with kpi4:
    high_conf = (filtered_df['confidence_level'] == 'High').sum()
    st.metric(label="High-Confidence Targets", value=high_conf)

# Tab Selection Navigation
tab_map, tab_analytics, tab_viewer = st.tabs([
    "🗺️ Geospatial Tracking Map", 
    "📊 Analytics Dashboard", 
    "🔍 Ship Target Detection Viewer"
])

# --- TAB 1: GEOSPATIAL MAP TRACKING ---
with tab_map:
    st.subheader("Global Vessel Trajectory and Tracking Coordinates")
    st.markdown("This map shows the real-time or historical telemetry points of detected objects. Points are color-coded by ship class.")
    
    if not filtered_df.empty:
        # Create interactive tracking map using Plotly Express Mapbox
        fig_map = px.scatter_mapbox(
            filtered_df,
            lat="latitude",
            lon="longitude",
            color="ship_type",
            size="length_m",
            hover_name="vessel_name",
            hover_data={
                "detection_id": True,
                "speed_knots": True,
                "heading_deg": True,
                "confidence_score": True,
                "latitude": False,
                "longitude": False
            },
            zoom=2,
            height=600,
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        # Using open-source map style that doesn't require a Mapbox access token
        fig_map.update_layout(
            mapbox_style="open-street-map",
            margin={"r":0,"t":0,"l":0,"b":0}
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("No geospatial data available for the selected filters.")

# --- TAB 2: ANALYTICS DASHBOARD ---
with tab_analytics:
    st.subheader("Data Distribution & Satellite Analytics")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("**Distribution of Detected Ship Types**")
        type_counts = filtered_df['ship_type'].value_counts().reset_index()
        fig_type = px.bar(type_counts, x='ship_type', y='count', color='ship_type', 
                          labels={'count': 'Number of Detections', 'ship_type': 'Ship Category'})
        st.plotly_chart(fig_type, use_container_width=True)
        
    with col_chart2:
        st.markdown("**Vessel Size Analysis: Length vs. Width**")
        fig_scatter = px.scatter(filtered_df, x="length_m", y="width_m", color="vessel_class",
                                 hover_data=["ship_type", "speed_knots"],
                                 labels={'length_m': 'Length (m)', 'width_m': 'Width (m)'})
        st.plotly_chart(fig_scatter, use_container_width=True)

    col_chart3, col_chart4 = st.columns(2)
    with col_chart3:
        st.markdown("**Radar Backscatter ($dB$) vs. Confidence Score**")
        fig_backscatter = px.scatter(filtered_df, x="backscatter_db", y="confidence_score", color="confidence_level",
                                     labels={'backscatter_db': 'Backscatter Intensity (dB)', 'confidence_score': 'Confidence Score'})
        st.plotly_chart(fig_backscatter, use_container_width=True)
        
    with col_chart4:
        st.markdown("**Vessel Speed (Knots) Distribution**")
        fig_hist = px.histogram(filtered_df, x="speed_knots", nbins=20, color_discrete_sequence=['#00CC96'],
                                labels={'speed_knots': 'Speed (Knots)'})
        st.plotly_chart(fig_hist, use_container_width=True)

# --- TAB 3: DETECTION CHIP VIEWER ---
with tab_viewer:
    st.subheader("Target Inspection Panel")
    
    if filtered_df.empty:
        st.info("No targets found matching filters.")
    else:
        selected_id = st.selectbox("Select a Detection ID to Inspect:", filtered_df['detection_id'].unique())
        target_row = filtered_df[filtered_df['detection_id'] == selected_id].iloc[0]
        
        detail_col, img_col = st.columns([2, 3])
        
        with detail_col:
            st.markdown(f"### Target Metadata: `{selected_id}`")
            st.markdown(f"**Vessel Identifier:** {target_row['vessel_name'] if pd.notna(target_row['vessel_name']) else 'Unknown/Unregistered'}")
            st.markdown(f"**Ship Type:** `{target_row['ship_type']}` ({target_row['vessel_class']})")
            st.markdown(f"**Satellite Platform:** {target_row['satellite_id']} ({target_row['imaging_mode']} Mode)")
            st.markdown(f"**Coordinates:** Long {target_row['longitude']:.4f}° , Lat {target_row['latitude']:.4f}°")
            st.markdown(f"**Speed & Heading:** {target_row['speed_knots']} knots at {target_row['heading_deg']}°")
            st.markdown(f"**AIS Telemetry Match:** {'✅ Matched' if target_row['ais_matched'] else '❌ No AIS Broadcast Data'}")
            st.markdown(f"**Confidence Score:** `{target_row['confidence_score']:.3f}`")
            
        with img_col:
            st.markdown("**Imagery Target Frame View**")
            
            # Fetch bounding boxes
            x1, y1, x2, y2 = int(target_row['bbox_x1_px']), int(target_row['bbox_y1_px']), int(target_row['bbox_x2_px']), int(target_row['bbox_y2_px'])
            img_file = target_row['image_chip_file']
            
            # Check if file exists, if not construct a synthetic high-tech radar chip image
            if os.path.exists(img_file):
                img = cv2.imread(img_file)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                # Create a synthetic image canvas based on bounding box constraints
                canvas_w = max(x2, 512) + 60
                canvas_h = max(y2, 512) + 60
                
                # Generate custom ocean backscatter texture matrix
                np.random.seed(x1 + y1) # Persistent random seed for the same detection
                base_noise = np.random.normal(loc=40, scale=8, size=(canvas_h, canvas_w, 3)).astype(np.uint8)
                # Apply blur to simulate sea surface noise conditions
                img = cv2.GaussianBlur(base_noise, (5, 5), 0)
                
                # Synthetic ship signature blob inside bounding box
                box_w = x2 - x1
                box_h = y2 - y1
                cv2.ellipse(img, ((x1+x2)//2, (y1+y2)//2), (box_w//3, box_h//2), int(target_row['heading_deg']), 0, 360, (200, 240, 255), -1)
                img = cv2.GaussianBlur(img, (3, 3), 0)
            
            # Draw primary tracking crosshairs & bounding boxes
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 50, 50), 3)
            label_text = f"{target_row['ship_type']} ({target_row['confidence_level']})"
            cv2.putText(img, label_text, (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 50, 50), 2)
            
            # Display image in Streamlit
            st.image(img, use_container_width=True, caption=f"Chip Viewport Simulation for file: {img_file}")

# --- FOOTER ---
st.markdown("---")
st.caption("Developed for Local Execution via VS Code. Fully compatible with free OpenStreetMap rendering toolchains.")