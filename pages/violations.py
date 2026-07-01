import os
import streamlit as st
import pandas as pd
from database.database import get_violations_df

st.set_page_config(page_title="Violation Records", page_icon="⚠", layout="wide")

st.title("⚠ Traffic Violation Records")
st.markdown("Database of logged traffic infractions including Over Speeding, Red Light Crossing, Wrong Direction, and Illegal Parking.")

# Fetch data
df = get_violations_df()

if df.empty:
    st.success("🎉 No traffic violations recorded in the database yet!")
else:
    # Filter controls
    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        v_types = ["All"] + list(df["violation_type"].unique())
        selected_type = st.selectbox("Filter by Violation Type", v_types)
    
    with col_filter2:
        search_track = st.text_input("Search by Track ID", value="")

    # Apply filters
    filtered_df = df.copy()
    if selected_type != "All":
        filtered_df = filtered_df[filtered_df["violation_type"] == selected_type]
    
    if search_track.strip():
        try:
            track_id_int = int(search_track.strip())
            filtered_df = filtered_df[filtered_df["track_id"] == track_id_int]
        except ValueError:
            st.warning("Please enter a valid integer for Track ID search.")

    st.subheader(f"Showing {len(filtered_df)} Violation Records")
    
    # Display table without image path column directly
    display_df = filtered_df[["id", "timestamp", "violation_type", "track_id"]]
    st.dataframe(display_df, use_container_width=True)

    st.markdown("---")
    st.subheader("📸 Violation Evidence Screenshots")

    # Display image gallery in columns
    cols = st.columns(3)
    for index, row in filtered_df.iterrows():
        col = cols[index % 3]
        with col:
            img_path = row["image_path"]
            if os.path.exists(img_path):
                st.image(img_path, caption=f"{row['violation_type']} (Track #{row['track_id']}) | {row['timestamp']}", use_container_width=True)
            else:
                st.info(f"Screenshot file missing/pending: {img_path}")
