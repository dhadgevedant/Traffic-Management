import os
import streamlit as st
import pandas as pd
from database.database import get_plates_df
from analytics.reports import generate_pdf_report, export_excel_report, export_csv_reports

st.set_page_config(page_title="ANPR & Reports", page_icon="📑", layout="wide")

st.title("📑 ANPR Search & Executive Reports")
st.markdown("Search recognized license plates and generate exportable reports in PDF, Excel, and CSV formats.")

# --- 1. License Plate Search System ---
st.subheader("🔍 License Plate (ANPR) Search System")
plates_df = get_plates_df()

if plates_df.empty:
    st.info("No license plates logged in the database yet.")
else:
    search_plate = st.text_input("Search Plate Number (exact or partial match)", value="")
    
    filtered_plates = plates_df.copy()
    if search_plate.strip():
        filtered_plates = filtered_plates[filtered_plates["plate_number"].str.contains(search_plate.strip().upper(), na=False)]
    
    st.write(f"Showing {len(filtered_plates)} matching records:")
    
    display_plates = filtered_plates[["id", "plate_number", "timestamp"]]
    st.dataframe(display_plates, use_container_width=True)

    # Gallery of plate screenshots
    st.markdown("**ANPR Detection Screenshots**")
    cols = st.columns(4)
    for idx, row in filtered_plates.head(12).iterrows():
        col = cols[idx % 4]
        with col:
            img_path = row["image_path"]
            if os.path.exists(img_path):
                st.image(img_path, caption=f"Plate: {row['plate_number']} | {row['timestamp']}", use_container_width=True)
            else:
                st.write(f"Image missing: {row['plate_number']}")

st.markdown("---")

# --- 2. Report Download Center ---
st.subheader("📥 Report Generation & Downloads")
st.markdown("Generate full traffic analysis reports, executive PDF summaries, and database backups.")

col_pdf, col_excel, col_csv = st.columns(3)

with col_pdf:
    if st.button("📄 Generate Executive PDF Report", use_container_width=True):
        with st.spinner("Generating PDF Report..."):
            pdf_path = generate_pdf_report()
            with open(pdf_path, "rb") as f:
                st.download_button("⬇ Download Executive Report (PDF)", f, file_name=os.path.basename(pdf_path), mime="application/pdf", use_container_width=True)

with col_excel:
    if st.button("📊 Generate Excel Workbook", use_container_width=True):
        with st.spinner("Generating Excel Report..."):
            excel_path = export_excel_report()
            with open(excel_path, "rb") as f:
                st.download_button("⬇ Download Traffic Summary (Excel)", f, file_name=os.path.basename(excel_path), mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

with col_csv:
    if st.button("📁 Generate CSV Tables", use_container_width=True):
        with st.spinner("Exporting CSVs..."):
            csv_paths = export_csv_reports()
            st.success("CSVs generated successfully in outputs/ directory!")
            for name, path in csv_paths.items():
                with open(path, "rb") as f:
                    st.download_button(f"⬇ Download {name.capitalize()}.csv", f, file_name=os.path.basename(path), mime="text/csv", use_container_width=True)
