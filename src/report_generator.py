import pandas as pd
import numpy as np
from datetime import datetime
import os
from io import BytesIO
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT


def generate_csv_report(data, predictions, metrics, symbol, filename="report.csv"):
    """
    Generate CSV report with predictions and metrics.
    """
    os.makedirs('report', exist_ok=True)
    
    report_data = {
        'Symbol': [symbol],
        'Date': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        'Current_Price': [data['close'].iloc[-1]],
        'Last_10_Days_Avg': [data['close'].tail(10).mean()],
        'Last_30_Days_Avg': [data['close'].tail(30).mean()],
        'High_52W': [data['close'].tail(252).max()],
        'Low_52W': [data['close'].tail(252).min()],
        'MAE': [metrics['MAE'].values[0] if isinstance(metrics['MAE'], pd.Series) else metrics['MAE']],
        'RMSE': [metrics['RMSE'].values[0] if isinstance(metrics['RMSE'], pd.Series) else metrics['RMSE']],
        'R2_Score': [metrics['R2'].values[0] if isinstance(metrics['R2'], pd.Series) else metrics['R2']]
    }
    
    report_df = pd.DataFrame(report_data)
    report_df.to_csv(f'report/{filename}', index=False)
    
    # Add predictions
    pred_df = predictions.copy()
    pred_df.to_csv(f'report/{filename[:-4]}_predictions.csv', index=False)
    
    return f'report/{filename}'


def generate_pdf_report(data, predictions, metrics, symbol, model_name, filename="stock_report.pdf"):
    """
    Generate comprehensive PDF report.
    """
    os.makedirs('report', exist_ok=True)
    
    filepath = f'report/{filename}'
    doc = SimpleDocTemplate(filepath, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    
    # Custom style
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    
    # Title
    story.append(Paragraph("Stock Price Prediction Report", title_style))
    story.append(Spacer(1, 0.3 * inch))
    
    # Key Information
    info_data = [
        ['Stock Symbol', symbol],
        ['Report Date', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        ['Model Used', model_name.upper()],
        ['Current Price', f"₹{data['close'].iloc[-1]:.2f}"],
        ['52-Week High', f"₹{data['close'].tail(252).max():.2f}"],
        ['52-Week Low', f"₹{data['close'].tail(252).min():.2f}"],
    ]
    
    info_table = Table(info_data)
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e6f2ff')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.3 * inch))
    
    # Model Metrics
    story.append(Paragraph("Model Performance Metrics", styles['Heading2']))
    metrics_data = [
        ['Metric', 'Value'],
        ['Mean Absolute Error (MAE)', f"₹{metrics['MAE'].values[0]:.2f}" if isinstance(metrics['MAE'], pd.Series) else f"₹{metrics['MAE']:.2f}"],
        ['Root Mean Squared Error (RMSE)', f"₹{metrics['RMSE'].values[0]:.2f}" if isinstance(metrics['RMSE'], pd.Series) else f"₹{metrics['RMSE']:.2f}"],
        ['R² Score', f"{metrics['R2'].values[0]:.4f}" if isinstance(metrics['R2'], pd.Series) else f"{metrics['R2']:.4f}"],
    ]
    
    metrics_table = Table(metrics_data)
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#66b3ff')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 0.3 * inch))
    
    # Predictions
    story.append(Paragraph("Price Predictions (Next Days)", styles['Heading2']))
    
    pred_data = [['Date', 'Predicted Price']]
    for idx, row in predictions.iterrows():
        pred_data.append([
            row['Date'].strftime('%Y-%m-%d'),
            f"₹{row['Predicted_Price']:.2f}"
        ])
    
    pred_table = Table(pred_data)
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#66b3ff')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 0.2 * inch))
    
    # Footer
    story.append(Spacer(1, 0.3 * inch))
    footer_text = "Disclaimer: This report is for informational purposes only and should not be considered as financial advice."
    story.append(Paragraph(footer_text, styles['Normal']))
    
    doc.build(story)
    return filepath


def generate_comparison_report(compare_data_dict, filename="comparison_report.csv"):
    """
    Generate CSV report comparing multiple stocks.
    """
    os.makedirs('report', exist_ok=True)
    
    data_list = []
    for symbol, data in compare_data_dict.items():
        data_list.append({
            'Symbol': symbol,
            'Current_Price': data['close'].iloc[-1],
            '7Day_Avg': data['close'].tail(7).mean(),
            '30Day_Avg': data['close'].tail(30).mean(),
            'Volatility': data['close'].tail(30).std(),
            'Change_%': ((data['close'].iloc[-1] - data['close'].iloc[-30]) / data['close'].iloc[-30] * 100)
        })
    
    compare_df = pd.DataFrame(data_list)
    compare_df.to_csv(f'report/{filename}', index=False)
    
    return f'report/{filename}'
