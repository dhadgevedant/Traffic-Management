import streamlit as st
from analytics.statistics import get_traffic_flow_stats

st.set_page_config(page_title="Traffic Flow Analytics", page_icon="📊", layout="wide")

st.title("📊 Traffic Flow Analytics & Congestion Analysis")
st.markdown("Visualizing hourly trends, vehicle type distributions, peak hours, and overall road density.")

# Fetch statistics
stats = get_traffic_flow_stats()

# Key Metric Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Vehicles Logged", stats["total_vehicles"])
col2.metric("Peak Rush Hour", stats["peak_hour"])
col3.metric("Average Speed", stats["avg_speed"])
col4.metric("Logged Violations", stats["total_violations"])

st.markdown("---")

# Charts Layout
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("Vehicle Volume by Type")
    st.plotly_chart(stats["bar_chart"], use_container_width=True)

with col_chart2:
    st.subheader("Vehicle Type Share (%)")
    st.plotly_chart(stats["pie_chart"], use_container_width=True)

st.markdown("---")

st.subheader("Hourly Traffic Trends")
st.plotly_chart(stats["line_chart"], use_container_width=True)

st.markdown("---")
st.subheader("🔥 Heatmap & Density Analysis")
st.info("Live heatmap overlays are generated in real-time on the **Dashboard** page using Gaussian accumulation buffers based on vehicle paths and stopping locations.")
