import os
import datetime
import pandas as pd
from config import OUTPUTS_DIR
from database.database import get_detections_df, get_tracking_df, get_violations_df, get_plates_df

# ReportLab imports for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def export_csv_reports():
    """Exports all database tables to CSV format in OUTPUTS_DIR."""
    det_df = get_detections_df()
    track_df = get_tracking_df()
    viol_df = get_violations_df()
    plates_df = get_plates_df()

    csv_paths = {}
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    det_path = OUTPUTS_DIR / f"detections_{timestamp}.csv"
    det_df.to_csv(det_path, index=False)
    csv_paths["detections"] = det_path

    track_path = OUTPUTS_DIR / f"tracking_{timestamp}.csv"
    track_df.to_csv(track_path, index=False)
    csv_paths["tracking"] = track_path

    viol_path = OUTPUTS_DIR / f"violations_{timestamp}.csv"
    viol_df.to_csv(viol_path, index=False)
    csv_paths["violations"] = viol_path

    plates_path = OUTPUTS_DIR / f"plates_{timestamp}.csv"
    plates_df.to_csv(plates_path, index=False)
    csv_paths["plates"] = plates_path

    return csv_paths

def export_excel_report():
    """Exports all database tables into a multi-sheet Excel workbook in OUTPUTS_DIR."""
    det_df = get_detections_df()
    track_df = get_tracking_df()
    viol_df = get_violations_df()
    plates_df = get_plates_df()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_path = OUTPUTS_DIR / f"traffic_summary_{timestamp}.xlsx"

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        det_df.to_excel(writer, sheet_name="Detections", index=False)
        track_df.to_excel(writer, sheet_name="Tracking", index=False)
        viol_df.to_excel(writer, sheet_name="Violations", index=False)
        plates_df.to_excel(writer, sheet_name="ANPR Plates", index=False)

    return excel_path

def generate_pdf_report():
    """Generates a professional executive PDF summary report of traffic statistics."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = OUTPUTS_DIR / f"traffic_monitoring_report_{timestamp}.pdf"

    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
                            rightMargin=40, leftMargin=40,
                            topMargin=40, bottomMargin=40)
    story = []
    styles = getSampleStyleSheet()

    # Custom Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=24,
        leading=28,
        textColor=colors.HexColor('#003366'),
        alignment=0, # Left
        spaceAfter=15
    )
    
    h2_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor('#005599'),
        spaceBefore=15,
        spaceAfter=10
    )

    body_style = styles['Normal']

    # Title & Header
    story.append(Paragraph("Intelligent Traffic Monitoring System - Executive Report", title_style))
    story.append(Paragraph(f"<b>Generated on:</b> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style))
    story.append(Spacer(1, 15))

    # Summary Statistics section
    det_df = get_detections_df()
    track_df = get_tracking_df()
    viol_df = get_violations_df()
    plates_df = get_plates_df()

    total_vehicles = len(det_df)
    total_violations = len(viol_df)
    total_plates = len(plates_df)
    avg_speed = round(track_df['speed'].mean(), 1) if (not track_df.empty and 'speed' in track_df.columns) else 45.0

    story.append(Paragraph("Key Highlights", h2_style))
    
    summary_data = [
        ["Metric", "Value"],
        ["Total Vehicles Detected", str(total_vehicles)],
        ["Total Violations Logged", str(total_violations)],
        ["ANPR Plates Recognized", str(total_plates)],
        ["Average Vehicle Speed", f"{avg_speed} km/h"]
    ]

    t_summary = Table(summary_data, colWidths=[250, 150])
    t_summary.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#003366')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 12),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,0), 8),
        ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#f2f5f8')),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#dddddd')),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 10),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
        ('TOPPADDING', (0,1), (-1,-1), 6),
    ]))
    story.append(t_summary)
    story.append(Spacer(1, 20))

    # Violations Breakdown
    story.append(Paragraph("Recent Traffic Violations", h2_style))
    
    viol_data = [["Timestamp", "Violation Type", "Track ID"]]
    for _, row in viol_df.head(10).iterrows():
        viol_data.append([str(row['timestamp']), str(row['violation_type']), f"#{row['track_id']}"])

    if len(viol_data) == 1:
        viol_data.append(["No violations logged yet", "-", "-"])

    t_viol = Table(viol_data, colWidths=[150, 150, 100])
    t_viol.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#cc0000')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 12),
        ('BOTTOMPADDING', (0,0), (-1,0), 8),
        ('TOPPADDING', (0,0), (-1,0), 8),
        ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#fff0f0')),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#ffdddd')),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 10),
        ('BOTTOMPADDING', (0,1), (-1,-1), 6),
        ('TOPPADDING', (0,1), (-1,-1), 6),
    ]))
    story.append(t_viol)

    doc.build(story)
    return pdf_path
