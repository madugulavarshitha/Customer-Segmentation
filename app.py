# ══════════════════════════════════════════════════════════════════════════════
# 📊 AI Customer Segmentation Dashboard
# Modern ML-Powered Customer Analytics & Marketing Intelligence Platform
# Theme: Light Pink & Lavender Glassmorphism
# ══════════════════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING & DATA PREPROCESSING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
def preprocess_and_engineer_features(df):
    """Clean data (remove missing/duplicates) and calculate engineered features."""
    df_clean = df.copy()
    
    # Define columns to check for missing values
    essential_cols = ["Year_Birth", "Income", "Kidhome", "Teenhome", "Recency", "NumWebVisitsMonth", "Education", "Marital_Status"]
    spending_cols = ["MntWines", "MntFruits", "MntMeatProducts",
                    "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    purchase_cols = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
    
    cols_to_check = [c for c in essential_cols + spending_cols + purchase_cols if c in df_clean.columns]
    
    # Calculate missing records
    initial_rows = len(df_clean)
    df_clean_subset = df_clean.dropna(subset=cols_to_check)
    missing_removed = initial_rows - len(df_clean_subset)
    df_clean = df_clean_subset
    
    # Calculate and remove duplicates
    before_dup = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    duplicates_removed = before_dup - len(df_clean)
    
    # Parse dates
    if "Dt_Customer" in df_clean.columns:
        df_clean["Dt_Customer"] = pd.to_datetime(df_clean["Dt_Customer"], dayfirst=True, errors="coerce")
        df_clean = df_clean.dropna(subset=["Dt_Customer"])
        df_clean["Customer_Tenure"] = 2026 - df_clean["Dt_Customer"].dt.year
        
    # Age
    if "Year_Birth" in df_clean.columns:
        df_clean["Age"] = 2026 - df_clean["Year_Birth"]
        
    # Total Spending
    if all(c in df_clean.columns for c in spending_cols):
        df_clean["Total_Spending"] = df_clean[spending_cols].sum(axis=1)
        
    # Total Purchases
    if all(c in df_clean.columns for c in purchase_cols):
        df_clean["Total_Purchases"] = df_clean[purchase_cols].sum(axis=1)
        
    # Family Size
    if "Kidhome" in df_clean.columns and "Teenhome" in df_clean.columns:
        df_clean["Family_Size"] = df_clean["Kidhome"] + df_clean["Teenhome"] + 1
        
    # Store stats in session state
    st.session_state["cleaning_stats"] = {
        "missing_removed": missing_removed,
        "duplicates_removed": duplicates_removed,
        "final_count": len(df_clean)
    }
    
    return df_clean

# Initialize active page state
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "🏠 Home"

# Auto-load local dataset if present
if "df" not in st.session_state:
    local_dataset = "dataset-01.xlsx"
    if os.path.exists(local_dataset):
        try:
            raw_df = pd.read_excel(local_dataset)
            st.session_state["df"] = preprocess_and_engineer_features(raw_df)
        except Exception as e:
            pass

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="📊 AI Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════════════════
# COLOR PALETTE
# ══════════════════════════════════════════════════════════════════════════════
COLORS = {
    "pink_light": "#FFF0F5",
    "pink_medium": "#FFB6C1",
    "pink_accent": "#FF69B4",
    "pink_deep": "#DB7093",
    "lavender_light": "#F0E6FF",
    "lavender_medium": "#D8B4FE",
    "lavender_accent": "#A855F7",
    "lavender_deep": "#7C3AED",
    "gradient_start": "#FFB6C1",
    "gradient_end": "#C4B5FD",
    "text_dark": "#2D1B4E",
    "text_medium": "#6B5B7B",
    "text_light": "#9B8FB0",
    "card_bg": "rgba(255, 255, 255, 0.65)",
    "white": "#FFFFFF",
    "success": "#10B981",
    "warning": "#F59E0B",
    "error": "#EF4444",
    "info": "#8B5CF6",
}

CHART_COLORS = ["#FF69B4", "#A855F7", "#F472B6", "#C084FC", "#EC4899", "#8B5CF6", "#FB7185", "#7C3AED"]

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — GLASSMORPHISM PINK & LAVENDER THEME
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* ── Lavender Background ── */
.stApp {
    background: #f7f2ff !important;
    font-family: 'Inter', sans-serif;
}

/* ── Force Dark Text for Readability in Main Area ── */
section[data-testid="stMain"] p,
section[data-testid="stMain"] span,
section[data-testid="stMain"] label,
section[data-testid="stMain"] li,
section[data-testid="stMain"] h1,
section[data-testid="stMain"] h2,
section[data-testid="stMain"] h3,
section[data-testid="stMain"] h4,
section[data-testid="stMain"] h5,
section[data-testid="stMain"] h6,
section[data-testid="stMain"] td,
section[data-testid="stMain"] th,
section[data-testid="stMain"] small,
section[data-testid="stMain"] input,
section[data-testid="stMain"] select,
section[data-testid="stMain"] textarea,
section[data-testid="stMain"] .section-sub,
section[data-testid="stMain"] .overview-title,
section[data-testid="stMain"] .feature-desc,
section[data-testid="stMain"] .insight-text,
section[data-testid="stMain"] .footer-text,
section[data-testid="stMain"] .timeline-label,
section[data-testid="stMain"] .preview-desc,
section[data-testid="stMain"] .algo-item,
section[data-testid="stMain"] .insight-meta,
section[data-testid="stMain"] .step-text,
section[data-testid="stMain"] .strategy-item,
section[data-testid="stMain"] [data-testid="stMetricLabel"],
section[data-testid="stMain"] [data-testid="stMetricValue"] {
    color: #000000 !important;
}

/* ── Restore text color/visibility for specific components ── */
.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: inherit !important;
}
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span,
.stTabs [data-baseweb="tab"] div {
    color: inherit !important;
}
.premium-cta-section,
.premium-cta-section p,
.premium-cta-section span,
.premium-cta-section h1,
.premium-cta-section h2,
.premium-cta-section h3,
.premium-cta-section h4 {
    color: white !important;
}
.premium-hero-badge,
.premium-hero-badge * {
    color: #000000 !important;
}
.feature-chip,
.feature-chip * {
    color: #000000 !important;
}
.step-num,
.step-num * {
    color: white !important;
}
.timeline-node,
.timeline-node * {
    color: #000000 !important;
}
.insight-rec,
.insight-rec * {
    color: #000000 !important;
}

/* ── ML Pipeline Custom Styling ── */
.process-container {
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: rgba(255, 255, 255, 0.5);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 182, 193, 0.2);
    border-radius: 14px;
    padding: 20px;
}
.process-step {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 10px 14px;
    border-radius: 10px;
    transition: all 0.3s ease;
}
.process-step:hover {
    background: rgba(255, 255, 255, 0.75);
    transform: translateX(5px);
}
.step-number {
    background: linear-gradient(135deg, #EC4899, #A855F7);
    color: white !important;
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 14px;
    flex-shrink: 0;
}
.step-name {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    font-weight: 500;
    color: #000000 !important;
}


/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #3B1554 0%, #2D1B4E 30%, #1E0A3C 100%) !important;
    border-right: 1px solid rgba(168, 85, 247, 0.2);
    box-shadow: 4px 0 25px rgba(168, 85, 247, 0.1);
}

section[data-testid="stSidebar"] * {
    color: #E8D5F5 !important;
}

section[data-testid="stSidebar"] .stRadio label {
    padding: 10px 16px;
    border-radius: 12px;
    transition: all 0.3s ease;
    margin: 3px 0;
    font-weight: 500;
}

section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(168, 85, 247, 0.2);
    transform: translateX(5px);
}

section[data-testid="stSidebar"] .stRadio label[data-checked="true"] {
    background: linear-gradient(135deg, #A855F7, #EC4899);
    color: white !important;
    box-shadow: 0 4px 15px rgba(168, 85, 247, 0.3);
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #F5F0FF; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #FFB6C1, #C4B5FD); border-radius: 10px; }

/* ── Metric Cards ── */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 182, 193, 0.3);
    border-radius: 16px;
    padding: 20px 18px;
    box-shadow: 0 8px 32px rgba(168, 85, 247, 0.08);
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
}

[data-testid="stMetric"]:hover {
    transform: translateY(-6px) scale(1.02);
    box-shadow: 0 16px 40px rgba(168, 85, 247, 0.18);
    border-color: rgba(168, 85, 247, 0.4);
}

[data-testid="stMetricLabel"] {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    color: #6B5B7B !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

[data-testid="stMetricValue"] {
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    color: #2D1B4E !important;
    font-size: 28px !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #EC4899 0%, #A855F7 100%);
    color: white !important;
    border: none;
    border-radius: 14px;
    padding: 14px 32px;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 15px;
    letter-spacing: 0.5px;
    box-shadow: 0 6px 25px rgba(168, 85, 247, 0.25);
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
}

.stButton > button:hover {
    transform: translateY(-3px) scale(1.03);
    box-shadow: 0 12px 35px rgba(168, 85, 247, 0.4);
    background: linear-gradient(135deg, #DB2777 0%, #9333EA 100%);
}

.stButton > button:active {
    transform: translateY(0px);
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(168, 85, 247, 0.08);
    border: 1px solid rgba(255, 182, 193, 0.2);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255, 255, 255, 0.5);
    backdrop-filter: blur(10px);
    border-radius: 14px;
    padding: 6px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 10px 24px;
    font-family: 'Inter', sans-serif;
    font-weight: 500;
    transition: all 0.3s ease;
    color: #000000 !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #EC4899, #A855F7) !important;
    color: #000000 !important;
}

/* ── File Uploader ── */
[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.5);
    backdrop-filter: blur(15px);
    border: 2px dashed rgba(168, 85, 247, 0.3);
    border-radius: 20px;
    padding: 30px;
    transition: all 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(236, 72, 153, 0.5);
    background: rgba(255, 255, 255, 0.7);
}

/* ── Select Box ── */
[data-testid="stSelectbox"] {
    font-family: 'Inter', sans-serif;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.5);
    backdrop-filter: blur(15px);
    border: 1px solid rgba(255, 182, 193, 0.3);
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(168, 85, 247, 0.06);
}

/* ── Progress Bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #EC4899, #A855F7) !important;
    border-radius: 10px;
}

/* ── Alerts ── */
[data-testid="stAlert"] {
    border-radius: 14px;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 182, 193, 0.2);
}

/* ── Divider ── */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(168, 85, 247, 0.2), rgba(236, 72, 153, 0.2), transparent);
    margin: 24px 0;
}

/* ── Custom Glass Card ── */
.glass-card {
    background: rgba(255, 255, 255, 0.55);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 182, 193, 0.25);
    border-radius: 20px;
    padding: 28px;
    box-shadow: 0 8px 32px rgba(168, 85, 247, 0.08);
    transition: all 0.4s ease;
    margin-bottom: 20px;
}

.glass-card:hover {
    box-shadow: 0 12px 40px rgba(168, 85, 247, 0.15);
    transform: translateY(-2px);
}

/* ── Hero Section ── */
.hero-container {
    text-align: center;
    padding: 60px 40px;
    position: relative;
    background: #ffffff !important;
    border: 1px solid rgba(124, 58, 237, 0.08);
    border-radius: 25px !important;
    box-shadow: 0 8px 32px rgba(124, 58, 237, 0.04) !important;
    margin-bottom: 40px;
}

.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, #FDF2F8, #F3E8FF);
    border: 1px solid rgba(168, 85, 247, 0.2);
    border-radius: 50px;
    padding: 8px 20px;
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    font-weight: 600;
    color: #7C3AED;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 20px;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 52px;
    font-weight: 800;
    background: linear-gradient(135deg, #d946ef 0%, #7c3aed 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    line-height: 1.2;
    margin-bottom: 16px;
    animation: fadeInUp 0.8s ease;
}

.hero-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 18px;
    color: #6B5B7B;
    font-weight: 400;
    max-width: 700px;
    margin: 0 auto 30px;
    line-height: 1.7;
    animation: fadeInUp 1s ease;
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}

@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50%      { transform: translateY(-10px); }
}

/* ── Feature Cards ── */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 20px;
    padding: 10px 0;
}

.feature-card {
    background: #ffffff !important;
    border: 1px solid rgba(124, 58, 237, 0.08);
    border-radius: 25px !important;
    padding: 28px 22px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(124, 58, 237, 0.03) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: default;
}

.feature-card:hover {
    transform: translateY(-5px) scale(1.02) !important;
    box-shadow: 0 16px 32px rgba(124, 58, 237, 0.1) !important;
    border-color: rgba(124, 58, 237, 0.2) !important;
}

.feature-icon {
    font-size: 36px;
    margin-bottom: 14px;
    animation: float 3s ease-in-out infinite;
}

.feature-title {
    font-family: 'Outfit', sans-serif;
    font-size: 17px;
    font-weight: 700;
    color: #2D1B4E;
    margin-bottom: 8px;
}

.feature-desc {
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: #6B5B7B;
    line-height: 1.5;
}

/* ── Section Headers ── */
.section-header {
    font-family: 'Outfit', sans-serif;
    font-size: 28px;
    font-weight: 700;
    color: #2D1B4E;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.section-sub {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    color: #9B8FB0;
    margin-bottom: 20px;
}

/* ── Workflow Steps ── */
.workflow-step {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 14px 20px;
    background: rgba(255, 255, 255, 0.5);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 182, 193, 0.2);
    border-radius: 14px;
    margin-bottom: 10px;
    transition: all 0.3s ease;
}

.workflow-step:hover {
    transform: translateX(8px);
    background: rgba(255, 255, 255, 0.75);
    border-color: rgba(168, 85, 247, 0.3);
}

.step-num {
    background: linear-gradient(135deg, #EC4899, #A855F7);
    color: white;
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 15px;
    flex-shrink: 0;
}

.step-text {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    font-weight: 500;
    color: #2D1B4E;
}

/* ── Stat Pill ── */
.stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 182, 193, 0.3);
    border-radius: 50px;
    padding: 8px 18px;
    margin: 4px;
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: #2D1B4E;
    font-weight: 500;
}

/* ── Insight Card ── */
.insight-card {
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 182, 193, 0.25);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 16px;
    transition: all 0.4s ease;
    position: relative;
    overflow: hidden;
}

.insight-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    width: 4px;
    height: 100%;
    border-radius: 20px 0 0 20px;
}

.insight-card.premium::before { background: linear-gradient(180deg, #EC4899, #A855F7); }
.insight-card.loyal::before { background: linear-gradient(180deg, #8B5CF6, #6366F1); }
.insight-card.budget::before { background: linear-gradient(180deg, #F59E0B, #F97316); }
.insight-card.risk::before { background: linear-gradient(180deg, #EF4444, #DC2626); }

.insight-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 35px rgba(168, 85, 247, 0.12);
}

.insight-title {
    font-family: 'Outfit', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #2D1B4E;
    margin-bottom: 10px;
}

.insight-text {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    color: #6B5B7B;
    line-height: 1.7;
}

.insight-tag {
    display: inline-block;
    background: linear-gradient(135deg, #FDF2F8, #F3E8FF);
    color: #7C3AED;
    font-family: 'Inter', sans-serif;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 4px 4px 4px 0;
}

/* ── Marketing Strategy Card ── */
.strategy-card {
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 182, 193, 0.25);
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 20px;
    transition: all 0.4s ease;
}

.strategy-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 40px rgba(168, 85, 247, 0.12);
}

.strategy-header {
    font-family: 'Outfit', sans-serif;
    font-size: 22px;
    font-weight: 700;
    color: #2D1B4E;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.strategy-item {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 10px 0;
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    color: #4A3A5C;
    line-height: 1.5;
}

.strategy-check {
    color: #A855F7;
    font-weight: bold;
    font-size: 16px;
    flex-shrink: 0;
}

.goal-badge {
    display: inline-block;
    background: linear-gradient(135deg, #EC4899, #A855F7);
    color: black;
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    font-weight: 600;
    padding: 8px 20px;
    border-radius: 50px;
    margin-top: 16px;
}

/* ── Pag/* ── Premium Landing Page Redesign (Simple & Unique) ── */
.premium-hero-section {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 60px;
    padding: 60px 0;
}
@media (max-width: 992px) {
    .premium-hero-section {
        flex-direction: column-reverse;
        text-align: center;
        gap: 30px;
    }
}
.hero-text-side {
    flex: 1.1;
}
.hero-ill-side {
    flex: 0.9;
    display: flex;
    justify-content: center;
    align-items: center;
}
.premium-hero-badge {
    display: inline-flex;
    align-items: center;
    background: #F1F5F9;
    border-radius: 30px;
    padding: 6px 14px;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
    margin-bottom: 20px;
    letter-spacing: 0.5px;
}
.premium-hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 52px;
    font-weight: 800;
    line-height: 1.1;
    color: #0F172A;
    margin-bottom: 20px;
}
.premium-hero-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 16px;
    color: #475569;
    line-height: 1.6;
    margin-bottom: 30px;
}
.feature-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 30px;
}
@media (max-width: 992px) {
    .feature-chips {
        justify-content: center;
    }
}
.feature-chip {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 30px;
    padding: 6px 14px;
    font-size: 12px;
    color: #475569;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 4px;
}

/* ── Platform Overview Cards ── */
.overview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 24px;
    margin-bottom: 60px;
}
.overview-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 24px;
    transition: all 0.3s ease;
}
.overview-card:hover {
    border-color: #7C3AED;
    transform: translateY(-2px);
}
.overview-icon {
    font-size: 24px;
    margin-bottom: 12px;
}
.overview-title {
    font-size: 13px;
    color: #64748B;
    font-weight: 500;
    margin-bottom: 4px;
}
.overview-val {
    font-family: 'Outfit', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
}

/* ── Platform Features ── */
.premium-features-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 24px;
    margin-bottom: 60px;
}
.premium-feature-card {
    background: white;
    border-radius: 16px;
    padding: 28px 24px;
    border: 1px solid #E2E8F0;
    transition: all 0.3s ease;
}
.premium-feature-card:hover {
    border-color: #7C3AED;
    transform: translateY(-3px);
}
.premium-feature-icon {
    font-size: 28px;
    margin-bottom: 16px;
}
.premium-feature-title {
    font-family: 'Outfit', sans-serif;
    font-size: 17px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 8px;
}
.premium-feature-desc {
    font-size: 13.5px;
    color: #475569;
    line-height: 1.5;
}

/* ── Horizontal Timeline ── */
.timeline-horizontal {
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: relative;
    padding: 40px 0;
    overflow-x: auto;
    gap: 20px;
    scrollbar-width: none;
}
.timeline-horizontal::-webkit-scrollbar {
    display: none;
}
.timeline-horizontal::before {
    content: '';
    position: absolute;
    top: 25px;
    left: 40px;
    right: 40px;
    height: 2px;
    background: #E2E8F0;
    z-index: 1;
}
.timeline-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    min-width: 120px;
    position: relative;
    z-index: 2;
}
.timeline-node {
    background: white;
    border: 2px solid #CBD5E1;
    border-radius: 50%;
    width: 50px;
    height: 50px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    transition: all 0.3s ease;
}
.timeline-item:hover .timeline-node {
    border-color: #7C3AED;
    background: #F5F3FF;
    transform: scale(1.05);
}
.timeline-label {
    margin-top: 12px;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
    max-width: 120px;
}

/* ── Dashboard Previews ── */
.preview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 24px;
    margin-bottom: 60px;
}
.preview-card {
    background: white;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    padding: 16px;
    transition: all 0.3s ease;
}
.preview-card:hover {
    border-color: #7C3AED;
    transform: translateY(-3px);
}
.preview-thumbnail {
    width: 100%;
    height: 140px;
    border-radius: 10px;
    background: #F8FAFC;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.preview-title {
    font-family: 'Outfit', sans-serif;
    font-size: 15px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 4px;
}
.preview-desc {
    font-size: 12px;
    color: #64748B;
}

/* ── Premium Algorithms ── */
.algo-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 24px;
    margin-bottom: 60px;
}
.algo-card {
    background: white;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    padding: 24px;
    transition: all 0.3s ease;
}
.algo-card:hover {
    border-color: #7C3AED;
    transform: translateY(-3px);
}
.algo-header {
    font-family: 'Outfit', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.algo-tag {
    font-size: 11px;
    background: #F1F5F9;
    color: #475569;
    padding: 2px 8px;
    border-radius: 20px;
    font-weight: 600;
}
.algo-item {
    font-size: 13px;
    color: #475569;
    padding: 8px 0;
    border-bottom: 1px solid #F1F5F9;
    display: flex;
    align-items: center;
    gap: 6px;
}
.algo-item:last-child {
    border-bottom: none;
}
.algo-bullet {
    color: #7C3AED;
    font-weight: bold;
}

/* ── Beautiful Insights ── */
.insight-grid-redesign {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 20px;
    margin-bottom: 60px;
}
.redesign-insight-card {
    background: white;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    padding: 20px;
    transition: all 0.3s ease;
    border-left: 4px solid #7C3AED;
}
.redesign-insight-card:hover {
    border-color: #7C3AED;
    transform: translateY(-2px);
}
.insight-segment-1 { border-left-color: #EC4899; }
.insight-segment-2 { border-left-color: #A855F7; }
.insight-segment-3 { border-left-color: #7C3AED; }
.insight-segment-4 { border-left-color: #64748B; }

.insight-header {
    font-family: 'Outfit', sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 4px;
}
.insight-meta {
    font-size: 12px;
    color: #64748B;
    margin-bottom: 10px;
}
.insight-rec {
    background: #F8FAFC;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: #0F172A;
    font-weight: 500;
    border-left: 2px solid #10B981;
}

/* ── CTA Redesign ── */
.premium-cta-section {
    background: #0F172A;
    border-radius: 20px;
    padding: 60px 40px;
    text-align: center;
    color: white;
    margin-bottom: 40px;
}
.premium-cta-title {
    font-family: 'Outfit', sans-serif;
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 12px;
    color: white !important;
}
.premium-cta-sub {
    font-size: 15px;
    max-width: 500px;
    margin: 0 auto 30px;
    opacity: 0.8;
    line-height: 1.6;
    color: white !important;
}

/* ── Premium Footer ── */
.premium-footer {
    border-top: 1px solid #E2E8F0;
    padding: 30px 0;
    margin-top: 60px;
    text-align: center;
}
.footer-text {
    font-size: 13px;
    color: #64748B;
}

/* ── Button overrides ── */
.primary-btn .stButton > button {
    background: #7C3AED !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    height: 44px !important;
    font-size: 14px !important;
}
.primary-btn .stButton > button:hover {
    background: #6D28D9 !important;
    transform: translateY(-1px) !important;
}

.secondary-btn .stButton > button {
    background: white !important;
    color: #0F172A !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    height: 44px !important;
    font-size: 14px !important;
}
.secondary-btn .stButton > button:hover {
    background: #F8FAFC !important;
    border-color: #CBD5E1 !important;
}

.cta-primary-btn .stButton > button {
    background: white !important;
    color: #0F172A !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    height: 44px !important;
}
.cta-primary-btn .stButton > button:hover {
    background: #F1F5F9 !important;
}

.cta-secondary-btn .stButton > button {
    background: transparent !important;
    color: white !important;
    border: 1px solid rgba(255, 255, 255, 0.3) !important;
    border-radius: 12px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    height: 44px !important;
}
.cta-secondary-btn .stButton > button:hover {
    border-color: white !important;
    background: rgba(255, 255, 255, 0.05) !important;
}

/* ── Quality Status Boxes ── */
.quality-excellent {
    border-left: 5px solid #10B981;
    padding: 16px;
    margin-bottom: 20px;
    background-color: rgba(16, 185, 129, 0.08);
    border-radius: 4px;
    color: #000000 !important;
}
.quality-warning {
    border-left: 5px solid #F59E0B;
    padding: 16px;
    margin-bottom: 20px;
    background-color: rgba(245, 158, 11, 0.08);
    border-radius: 4px;
    color: #000000 !important;
}
.quality-error {
    border-left: 5px solid #EF4444;
    padding: 16px;
    margin-bottom: 20px;
    background-color: rgba(239, 68, 68, 0.08);
    border-radius: 4px;
    color: #000000 !important;
}

/* ── Custom Homepage Statistics Cards ── */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 24px;
    margin-bottom: 40px;
    width: 100%;
}
.stat-card {
    background: #ffffff !important;
    border-radius: 25px !important;
    padding: 24px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(124, 58, 237, 0.03) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    border: 1px solid rgba(124, 58, 237, 0.08);
}
.stat-card:hover {
    transform: translateY(-5px) scale(1.02) !important;
    box-shadow: 0 16px 32px rgba(124, 58, 237, 0.1) !important;
    border-color: rgba(124, 58, 237, 0.2) !important;
}
.stat-icon {
    font-size: 32px;
    margin-bottom: 12px;
}
.stat-label {
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    font-weight: 600;
    color: #6b5b7b !important;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
}
.stat-value {
    font-family: 'Outfit', sans-serif;
    font-size: 28px;
    font-weight: 800;
    color: #2d1b4e !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def assign_business_labels(df, cluster_col="Cluster"):
    """
    Dynamically maps numeric clusters to the 4 business segments based on a composite score
    of average spending, income, purchases, and recency (RFM).
    """
    unique_clusters = [c for c in df[cluster_col].unique() if c != -1]
    
    if not unique_clusters:
        df["Customer_Segment"] = "At-Risk Customers"
        return df
        
    # Calculate mean features for each cluster
    cluster_means = {}
    for c in unique_clusters:
        c_data = df[df[cluster_col] == c]
        cluster_means[c] = {
            "spending": c_data["Total_Spending"].mean() if "Total_Spending" in df.columns else 0,
            "income": c_data["Income"].mean() if "Income" in df.columns else 0,
            "purchases": c_data["Total_Purchases"].mean() if "Total_Purchases" in df.columns else 0,
            "recency": c_data["Recency"].mean() if "Recency" in df.columns else 0
        }
        
    # Standardize values across clusters to compute a fair composite score
    # Find max values for normalization
    max_spending = max([cluster_means[c]["spending"] for c in unique_clusters]) or 1.0
    max_income = max([cluster_means[c]["income"] for c in unique_clusters]) or 1.0
    max_purchases = max([cluster_means[c]["purchases"] for c in unique_clusters]) or 1.0
    max_recency = max([cluster_means[c]["recency"] for c in unique_clusters]) or 1.0
    
    # Calculate composite score (higher spending/income/purchases and lower recency is higher value)
    scores = {}
    for c in unique_clusters:
        norm_spend = cluster_means[c]["spending"] / max_spending
        norm_income = cluster_means[c]["income"] / max_income
        norm_purch = cluster_means[c]["purchases"] / max_purchases
        norm_recency = cluster_means[c]["recency"] / max_recency
        
        # Composite formula: 40% spending + 30% income + 20% purchases - 10% recency
        scores[c] = (norm_spend * 0.4) + (norm_income * 0.3) + (norm_purch * 0.2) - (norm_recency * 0.1)
        
    # Sort clusters by composite score descending (highest value first)
    sorted_clusters = sorted(unique_clusters, key=lambda x: scores[x], reverse=True)
    
    # Map to business segments
    mapping = {}
    num_clusters = len(sorted_clusters)
    
    for rank, c in enumerate(sorted_clusters):
        if rank == 0:
            mapping[c] = "Premium Customers"
        elif rank == num_clusters - 1 and num_clusters > 1:
            mapping[c] = "At-Risk Customers"
        elif rank == 1:
            mapping[c] = "Loyal Customers"
        else:
            mapping[c] = "Budget Customers"
            
    # DBSCAN noise points (-1) always map to At-Risk
    mapping[-1] = "At-Risk Customers"
    
    df["Customer_Segment"] = df[cluster_col].map(mapping)
    return df

def render_section_header(icon, title, subtitle=""):
    """Render a beautifully styled section header."""
    st.markdown(f"""
    <div class='section-header'>{icon} {title}</div>
    <div class='section-sub'>{subtitle}</div>
    """, unsafe_allow_html=True)


def render_glass_card(content):
    """Render content inside a glass card."""
    st.markdown(f"<div class='glass-card'>{content}</div>", unsafe_allow_html=True)


def make_plotly_theme(fig, height=500):
    """Apply consistent pink-lavender theme to Plotly charts with full black text visibility."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="black"),
        title_font=dict(family="Outfit, sans-serif", size=18, color="black"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=height,
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(168,85,247,0.1)",
            borderwidth=1,
            font=dict(size=12, color="black"),
            title_font=dict(color="black")
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=13,
            font_family="Inter, sans-serif",
            font=dict(color="black")
        )
    )
    
    # Update axes to force black tick and title fonts
    fig.update_xaxes(
        title_font=dict(color="black"),
        tickfont=dict(color="black")
    )
    fig.update_yaxes(
        title_font=dict(color="black"),
        tickfont=dict(color="black")
    )

    # Force black text for trace labels/texts (e.g. heatmap text annotations, bar text)
    try:
        fig.update_traces(textfont=dict(color="black"))
    except Exception:
        pass

    # Ensure all annotations (e.g. subplot titles, custom text labels) are black
    if hasattr(fig, "layout") and hasattr(fig.layout, "annotations"):
        for ann in fig.layout.annotations:
            if hasattr(ann, "font") and ann.font:
                ann.font.color = "black"

    # For colorbars on layout.coloraxis
    if hasattr(fig, "layout") and hasattr(fig.layout, "coloraxis") and fig.layout.coloraxis:
        if hasattr(fig.layout.coloraxis, "colorbar") and fig.layout.coloraxis.colorbar:
            fig.layout.coloraxis.colorbar.tickfont = dict(color="black")
            if hasattr(fig.layout.coloraxis.colorbar, "title") and fig.layout.coloraxis.colorbar.title:
                if hasattr(fig.layout.coloraxis.colorbar.title, "font") and fig.layout.coloraxis.colorbar.title.font:
                    fig.layout.coloraxis.colorbar.title.font.color = "black"
                else:
                    fig.layout.coloraxis.colorbar.title.font = dict(color="black")

    # For colorbars on individual traces
    if hasattr(fig, "data") and fig.data:
        for trace in fig.data:
            if hasattr(trace, "colorbar") and trace.colorbar:
                trace.colorbar.tickfont = dict(color="black")
                if hasattr(trace.colorbar, "title") and trace.colorbar.title:
                    if hasattr(trace.colorbar.title, "font") and trace.colorbar.title.font:
                        trace.colorbar.title.font.color = "black"
                    else:
                        trace.colorbar.title.font = dict(color="black")

    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:


    options = [
        "🏠 Home",
        "📂 Upload Dataset",
        "📊 Analytics Dashboard",
        "🤖 Customer Segmentation",
        "📈 Business Insights",
        "🎯 Marketing Engine"
    ]

    current_idx = 0
    if st.session_state.get("current_page", "🏠 Home") in options:
        current_idx = options.index(st.session_state.get("current_page", "🏠 Home"))

    page = st.radio(
        "Navigation",
        options,
        index=current_idx,
        label_visibility="collapsed"
    )

    st.session_state["current_page"] = page




# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":

    # ── HERO SECTION ──
    st.markdown("""
    <div class='hero-container'>
        <div class='hero-badge'>✨ MACHINE LEARNING POWERED</div>
        <h1 class='hero-title'>Customer Segmentation<br>Intelligence Platform</h1>
        <p class='hero-subtitle'>
            Harness the power of unsupervised machine learning to discover hidden customer segments, unlock actionable business insights, and drive personalized marketing strategies — all in one elegant dashboard.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── 4 METRICS CARDS ──
    st.markdown("""
    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-icon">🎯</div>
            <div class="stat-label">SEGMENTS</div>
            <div class="stat-value">4</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">🧠</div>
            <div class="stat-label">ALGORITHMS</div>
            <div class="stat-value">3 Models</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">📊</div>
            <div class="stat-label">MODELS EVALUATED</div>
            <div class="stat-value">3</div>
        </div>
        <div class="stat-card">
            <div class="stat-icon">🧬</div>
            <div class="stat-label">PCA COMPONENTS</div>
            <div class="stat-value">2</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── 6 FEATURE CARDS ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class='feature-grid'>
        <div class='feature-card'>
            <div class='feature-icon'>🧠</div>
            <div class='feature-title'>Smart Clustering</div>
            <div class='feature-desc'>Supports K-Means, Hierarchical, & DBSCAN algorithms for behavior-based customer grouping</div>
        </div>
        <div class='feature-card'>
            <div class='feature-icon'>📉</div>
            <div class='feature-title'>PCA Visualization</div>
            <div class='feature-desc'>Dimensionality reduction for intuitive 2D cluster mapping</div>
        </div>
        <div class='feature-card'>
            <div class='feature-icon'>📊</div>
            <div class='feature-title'>Interactive Analytics</div>
            <div class='feature-desc'>Rich Plotly dashboards with drill-down capabilities</div>
        </div>
        <div class='feature-card'>
            <div class='feature-icon'>🎯</div>
            <div class='feature-title'>Marketing Engine</div>
            <div class='feature-desc'>AI-powered strategies tailored to each customer segment</div>
        </div>
        <div class='feature-card'>
            <div class='feature-icon'>📈</div>
            <div class='feature-title'>Business Insights</div>
            <div class='feature-desc'>Deep-dive analytics with comparative segment analysis</div>
        </div>
        <div class='feature-card'>
            <div class='feature-icon'>🔍</div>
            <div class='feature-title'>Model Evaluation</div>
            <div class='feature-desc'>Silhouette, Davies-Bouldin & Calinski-Harabasz scoring</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── READY TO EXPLORE? ──
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center; font-family: Outfit; font-weight: 700; color: #2D1B4E;'>Ready to Explore?</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6B5B7B; font-family: Inter; margin-bottom: 30px;'>Select your starting point below to begin the analysis pipeline.</p>", unsafe_allow_html=True)

    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.markdown("""
        <div class='glass-card' style='text-align: center; padding: 40px 20px;'>
            <div style='font-size: 40px; margin-bottom: 10px;'>📂</div>
            <h3 style='font-family: Outfit; color: #2D1B4E;'>Import Dataset</h3>
            <p style='color: #6B5B7B; font-size: 14px;'>Upload a new CSV/Excel file to train and visualize customized customer segments.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("📂 Upload New Dataset", use_container_width=True):
            st.session_state["current_page"] = "📂 Upload Dataset"
            st.rerun()

    with col_exp2:
        st.markdown("""
        <div class='glass-card' style='text-align: center; padding: 40px 20px;'>
            <div style='font-size: 40px; margin-bottom: 10px;'>📊</div>
            <h3 style='font-family: Outfit; color: #2D1B4E;'>Run Analytics</h3>
            <p style='color: #6B5B7B; font-size: 14px;'>Explore pre-loaded customer behaviors, spending distributions, and profiles.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("📊 Explore Analytics", use_container_width=True):
            st.session_state["current_page"] = "📊 Analytics Dashboard"
            st.rerun()

    # ── HOW IT WORKS ──
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='display: flex; align-items: center; gap: 10px; margin-bottom: 10px;'>
        <div style='font-size: 28px; color: #F59E0B;'>⚡</div>
        <h2 style='font-family: Outfit; font-weight: 700; color: #2D1B4E; margin: 0;'>How It Works</h2>
    </div>
    <p style='color: #9B8FB0; font-family: Inter; font-size: 14px; margin-bottom: 20px;'>A streamlined 6-step pipeline from raw data to actionable insights</p>

    <div class='workflow-step'>
        <div class='step-num'>1</div>
        <div class='step-text'>Upload your customer dataset (CSV / Excel)</div>
    </div>
    <div class='workflow-step'>
        <div class='step-num'>2</div>
        <div class='step-text'>Explore data with interactive analytics dashboard</div>
    </div>
    <div class='workflow-step'>
        <div class='step-num'>3</div>
        <div class='step-text'>Automated data cleaning & feature engineering</div>
    </div>
    <div class='workflow-step'>
        <div class='step-num'>4</div>
        <div class='step-text'>PCA dimensionality reduction to 2 principal components</div>
    </div>
    <div class='workflow-step'>
        <div class='step-num'>5</div>
        <div class='step-text'>Run unsupervised clustering (K-Means, Hierarchical, or DBSCAN)</div>
    </div>
    <div class='workflow-step'>
        <div class='step-num'>6</div>
        <div class='step-text'>Get tailored marketing strategies for each segment</div>
    </div>
    """, unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD DATASET
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📂 Upload Dataset":

    st.markdown("<div class='page-enter'>", unsafe_allow_html=True)

    render_section_header("📂", "Upload Customer Dataset",
                          "Import your customer data to begin the segmentation journey")

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop your dataset here",
        type=["csv", "xlsx"],
        help="Supported formats: CSV, Excel (.xlsx)"
    )

    if uploaded_file is not None:
        # Read
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.session_state["df"] = preprocess_and_engineer_features(df)

        # ── Animated Progress ──
        progress = st.progress(0)
        for i in range(100):
            time.sleep(0.008)
            progress.progress(i + 1)
        progress.empty()

        st.success("✅ Dataset uploaded successfully!")
        st.markdown("<br>", unsafe_allow_html=True)

        # ── KPI Cards ──
        render_section_header("📋", "Dataset Summary")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("📄 Rows", f"{df.shape[0]:,}")
        with c2:
            st.metric("📑 Columns", df.shape[1])
        with c3:
            st.metric("⚠️ Missing Values", int(df.isnull().sum().sum()))
        with c4:
            st.metric("🗂️ Duplicate Rows", int(df.duplicated().sum()))

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Tabs for Dataset Info ──
        tab1, tab2, tab3, tab4 = st.tabs(["👀 Preview", "📑 Schema", "📊 Statistics", "🔍 Quality"])

        with tab1:
            st.dataframe(df.head(15), use_container_width=True)

        with tab2:
            info_df = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing": df.isnull().sum().values,
                "Unique Values": df.nunique().values,
                "Sample Value": [str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else "—" for col in df.columns]
            })
            st.dataframe(info_df, use_container_width=True, hide_index=True)

        with tab3:
            st.dataframe(df.describe().round(2), use_container_width=True)

        with tab4:
            total_missing = df.isnull().sum().sum()
            if total_missing == 0:
                st.markdown("""
                <div class='quality-excellent'>
                    ✅ <strong>Excellent!</strong> No missing values detected. Your dataset is clean and ready for analysis.
                </div>
                """, unsafe_allow_html=True)
            elif total_missing < 10:
                st.markdown(f"""
                <div class='quality-warning'>
                    ⚠️ <strong>Minor Issues:</strong> {total_missing} missing value(s) found. Auto-cleaning will handle this.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='quality-error'>
                    ❌ <strong>Attention Needed:</strong> {total_missing} missing values found. Rows with missing data will be dropped.
                </div>
                """, unsafe_allow_html=True)

            # Missing values chart
            missing = df.isnull().sum()
            missing = missing[missing > 0]
            if len(missing) > 0:
                fig = px.bar(
                    x=missing.index, y=missing.values,
                    labels={"x": "Column", "y": "Missing Count"},
                    color=missing.values,
                    color_continuous_scale=["#F9A8D4", "#A855F7"],
                )
                fig = make_plotly_theme(fig, height=350)
                fig.update_layout(title="Missing Values by Column", showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.success("🎉 Dataset is ready! Navigate to **Analytics Dashboard** or **Customer Segmentation** to continue.")

    if "df" in st.session_state:
        st.markdown("<hr>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("💡 Next Step: Analyze customer behaviors and trends in the Analytics Dashboard.")
        with col2:
            if st.button("📊 Go to Analytics Dashboard ➔", key="upload_next_btn", use_container_width=True):
                st.session_state["current_page"] = "📊 Analytics Dashboard"
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Analytics Dashboard":

    st.markdown("<div class='page-enter'>", unsafe_allow_html=True)

    render_section_header("📊", "Analytics Dashboard",
                          "Comprehensive exploratory data analysis with interactive visualizations")

    if "df" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first from the **Upload Dataset** page.")
    else:
        # Preprocess dataset if engineered columns are missing from stale session
        df = st.session_state["df"]
        if "Total_Spending" not in df.columns or "Total_Purchases" not in df.columns:
            df = preprocess_and_engineer_features(df)
            st.session_state["df"] = df

        # ── KPI Row 1 ──
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("👥 Customers", f"{df.shape[0]:,}")
        with c2:
            st.metric("📑 Features", df.shape[1])
        with c3:
            if "Income" in df.columns:
                st.metric("💰 Avg Income", f"₹{df['Income'].mean():,.0f}")
            else:
                st.metric("💰 Avg Income", "N/A")
        with c4:
            st.metric("⚠️ Missing", int(df.isnull().sum().sum()))

        st.markdown("<br>", unsafe_allow_html=True)

        # ── KPI Row 2 ──
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("🗂️ Duplicates", int(df.duplicated().sum()))
        with c2:
            if "Total_Spending" in df.columns:
                st.metric("🛒 Avg Spending", f"₹{df['Total_Spending'].mean():,.0f}")
            else:
                st.metric("🛒 Avg Spending", "N/A")
        with c3:
            if "Total_Purchases" in df.columns:
                st.metric("🛍️ Avg Purchases", round(df["Total_Purchases"].mean(), 1))
            else:
                st.metric("🛍️ Avg Purchases", "N/A")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Distribution Charts ──
        render_section_header("🎨", "Distribution Analysis")

        col1, col2 = st.columns(2)

        with col1:
            if "Education" in df.columns:
                edu = df["Education"].value_counts().reset_index()
                edu.columns = ["Education", "Count"]
                fig = px.pie(
                    edu, names="Education", values="Count", hole=0.6,
                    color_discrete_sequence=CHART_COLORS,
                )
                fig = make_plotly_theme(fig, 420)
                fig.update_layout(title="🎓 Education Distribution")
                fig.update_traces(textinfo="percent+label", textfont_size=12)
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if "Marital_Status" in df.columns:
                mar = df["Marital_Status"].value_counts().reset_index()
                mar.columns = ["Marital Status", "Count"]
                fig = px.bar(
                    mar, x="Marital Status", y="Count",
                    color="Marital Status",
                    color_discrete_sequence=CHART_COLORS,
                )
                fig = make_plotly_theme(fig, 420)
                fig.update_layout(title="💍 Marital Status Distribution", showlegend=False)
                fig.update_traces(
                    marker=dict(line=dict(width=0), cornerradius=8),
                    texttemplate="%{y}", textposition="outside"
                )
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Income & Spending ──
        col1, col2 = st.columns(2)

        with col1:
            if "Income" in df.columns:
                fig = px.histogram(
                    df, x="Income", nbins=40,
                    color_discrete_sequence=["#EC4899"],
                    opacity=0.8,
                )
                fig = make_plotly_theme(fig, 420)
                fig.update_layout(title="💰 Income Distribution")
                fig.update_traces(marker=dict(line=dict(color="#DB2777", width=1)))
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            cols_to_try = ["Total_Spending", "MntWines"]
            spend_col = next((c for c in cols_to_try if c in df.columns), None)
            if spend_col:
                fig = px.histogram(
                    df, x=spend_col, nbins=40,
                    color_discrete_sequence=["#A855F7"],
                    opacity=0.8,
                )
                fig = make_plotly_theme(fig, 420)
                title = "🛒 Total Spending Distribution" if spend_col == "Total_Spending" else f"🛒 {spend_col} Distribution"
                fig.update_layout(title=title)
                fig.update_traces(marker=dict(line=dict(color="#7C3AED", width=1)))
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Age & Purchases ──
        col1, col2 = st.columns(2)

        with col1:
            ignore_cols = ["ID", "Cluster", "Cluster_KMeans", "Cluster_HC", "Cluster_DBSCAN"]
            numeric_cols = [c for c in df.select_dtypes(include="number").columns if c not in ignore_cols]
            default_col = "Age" if "Age" in df.columns else (numeric_cols[0] if numeric_cols else None)
            
            selected_col = st.selectbox(
                "📊 Select Feature to Analyze Distribution",
                options=numeric_cols,
                index=numeric_cols.index(default_col) if default_col in numeric_cols else 0,
                key="analytics_distribution_select"
            )
            
            if selected_col:
                fig = px.box(
                    df, y=selected_col,
                    color_discrete_sequence=["#F472B6"],
                )
                fig = make_plotly_theme(fig, 420)
                fig.update_layout(title=f"📊 {selected_col.replace('_', ' ')} Distribution")
                st.plotly_chart(fig, use_container_width=True, key=f"dist_box_{selected_col}")

        with col2:
            purchase_col = next((c for c in ["Total_Purchases", "NumWebPurchases"] if c in df.columns), None)
            if purchase_col:
                fig = px.histogram(
                    df, x=purchase_col,
                    color_discrete_sequence=["#C084FC"],
                    opacity=0.8,
                )
                fig = make_plotly_theme(fig, 420)
                fig.update_layout(title=f"🛍️ {purchase_col} Distribution")
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Correlation Heatmap ──
        render_section_header("🔥", "Correlation Matrix",
                              "Discover relationships between numerical features")

        numeric_df = df.select_dtypes(include="number")
        if not numeric_df.empty:
            corr = numeric_df.corr()
            fig = px.imshow(
                corr, text_auto=".2f",
                color_continuous_scale=["#FDF2F8", "#F9A8D4", "#EC4899", "#A855F7", "#7C3AED"],
                aspect="auto",
            )
            fig.update_traces(textfont=dict(color="black"))
            fig = make_plotly_theme(fig, 600)
            fig.update_layout(title="Feature Correlation Heatmap")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Data Preview ──
        with st.expander("📋 Full Dataset Preview", expanded=False):
            st.dataframe(df.head(30), use_container_width=True)

        with st.expander("📈 Statistical Summary", expanded=False):
            st.dataframe(df.describe().round(2), use_container_width=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("💡 Next Step: Run machine learning models to cluster and segment customers.")
        with col2:
            if st.button("🤖 Go to Customer Segmentation ➔", key="analytics_next_btn", use_container_width=True):
                st.session_state["current_page"] = "🤖 Customer Segmentation"
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CUSTOMER SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🤖 Customer Segmentation":

    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

    st.markdown("<div class='page-enter'>", unsafe_allow_html=True)

    render_section_header("🤖", "AI Customer Segmentation",
                          "Unsupervised machine learning pipeline for intelligent customer clustering")

    if "df" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first from the **Upload Dataset** page.")
    else:
        df_original = st.session_state["df"]
        
        # Check features shape requirement before showing tabs
        features = ["Income", "Age", "Recency", "Total_Spending",
                    "Total_Purchases", "Family_Size", "Customer_Tenure", "NumWebVisitsMonth"]
        available_features = [f for f in features if f in df_original.columns]
        
        if len(available_features) < 1:
            st.error("⚠️ The dataset has no features to perform clustering. Please upload a dataset with more columns.")
            st.stop()
            
        # Ensure we have run preprocessing to gather cleanliness stats
        if "cleaning_stats" not in st.session_state:
            _ = preprocess_and_engineer_features(df_original.copy())
            
        stats = st.session_state["cleaning_stats"]
        
        # Display data cleanliness card
        st.markdown(f"""
        <div class='quality-excellent' style='border-left: 5px solid #8B5CF6; padding: 15px; margin-bottom: 20px; background-color: rgba(139, 92, 246, 0.05);'>
            <div style='font-family: Outfit, sans-serif; font-size: 16px; font-weight: 700; color: #5B21B6; margin-bottom: 6px;'>
                🧹 Data Preprocessing & Cleanliness Verified
            </div>
            <div style='font-family: Inter, sans-serif; font-size: 14px; color: #6D28D9; line-height: 1.5;'>
                • Missing records removed: <strong>{stats["missing_removed"]:,}</strong><br>
                • Duplicate rows removed: <strong>{stats["duplicates_removed"]:,}</strong><br>
                • Cleaned samples ready for modeling: <strong>{stats["final_count"]:,} customers</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        tab_run, tab_compare = st.tabs(["🤖 Run Clustering Model", "⚔️ Compare All Models"])
        
        with tab_run:
            # ── Model Info Cards (Dynamic) ──
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("🤖 Algorithm", st.session_state.get("active_algorithm", "K-Means"))
            with c2:
                st.metric("🧬 PCA Dims", "2")
            with c3:
                st.metric("🎯 Features", "8")
            with c4:
                if "segmented_df" in st.session_state:
                    n_clusters_val = st.session_state["segmented_df"]["Customer_Segment"].nunique()
                else:
                    n_clusters_val = 4
                st.metric("📁 Clusters", str(n_clusters_val))

            st.markdown("<br>", unsafe_allow_html=True)



            # ── Selected Features Preview ──
            with st.expander("🎯 Selected Features for Clustering", expanded=False):
                st.markdown("""
                The models run on **8 standardized behavioral and demographic features**:
                1. **Income** (Standardized annual household income)
                2. **Age** (Customer age derived from Year of Birth)
                3. **Recency** (Days since last purchase)
                4. **Total Spending** (Sum of Wine, Fruit, Meat, Fish, Sweet, and Gold purchases)
                5. **Total Purchases** (Sum of Web, Catalog, and Store transactions)
                6. **Family Size** (Sum of Kidhome and Teenhome + 1)
                7. **Customer Tenure** (Relationship length calculated from enrollment date)
                8. **NumWebVisitsMonth** (Visits to the company's website in the last month)
                """)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Model Settings ──
            render_section_header("⚙️", "Model Settings", "Tune hyperparameters for clustering algorithms")

            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

            # Selectbox to switch algorithm
            algorithm = st.selectbox(
                "Select Clustering Algorithm",
                ["K-Means", "Hierarchical Clustering", "DBSCAN"],
                index=["K-Means", "Hierarchical Clustering", "DBSCAN"].index(st.session_state.get("active_algorithm", "K-Means")),
                help="Choose which algorithm to train and evaluate"
            )

            # Update session state algorithm parameter immediately on change
            if algorithm != st.session_state.get("active_algorithm", "K-Means"):
                st.session_state["active_algorithm"] = algorithm

            st.markdown("<br>", unsafe_allow_html=True)

            c_param1, c_param2 = st.columns(2)

            if algorithm == "K-Means":
                with c_param1:
                    n_clusters = st.slider("Number of Clusters (K)", min_value=2, max_value=8, value=st.session_state.get("kmeans_k_val", 4), step=1)
                    st.session_state["kmeans_k_val"] = n_clusters
                with c_param2:
                    n_init = st.selectbox("Initialization Trials", [5, 10, 15, 20], index=1)
            elif algorithm == "Hierarchical Clustering":
                with c_param1:
                    n_clusters = st.slider("Number of Clusters (K)", min_value=2, max_value=8, value=st.session_state.get("kmeans_k_val", 4), step=1)
                with c_param2:
                    linkage = st.selectbox("Linkage Method", ["ward", "complete", "average", "single"], index=0)
            elif algorithm == "DBSCAN":
                with c_param1:
                    eps = st.slider("Epsilon (Radius)", min_value=0.1, max_value=2.0, value=0.5, step=0.05, help="Radius of neighborhood")
                with c_param2:
                    min_samples = st.slider("Min Samples", min_value=2, max_value=20, value=5, step=1, help="Minimum points to form a cluster")

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            run = st.button("🚀 Run Clustering Model", use_container_width=True)

            # Execute model if button clicked
            if run:
                # ── Animated Progress ──
                progress = st.progress(0)
                status = st.empty()
                stages = [
                    (20, "🧹 Cleaning dataset..."),
                    (40, "📐 Scaling behavioral and demographic features..."),
                    (60, "🧬 Applying PCA dimension reduction..."),
                    (80, f"🧠 Training {algorithm} clustering model..."),
                    (100, "🎯 Mapping dynamic business segments..."),
                ]
                import time
                for pct, text in stages:
                    status.markdown(f"<div style='font-family: Inter, sans-serif; font-size: 14px; color: #7C3AED; font-weight: 500;'>{text}</div>", unsafe_allow_html=True)
                    progress.progress(pct)
                    time.sleep(0.3)
                progress.empty()
                status.empty()

                # ── DATA PROCESSING ──
                df = preprocess_and_engineer_features(df_original.copy())

                # Select features
                features = ["Income", "Age", "Recency", "Total_Spending",
                            "Total_Purchases", "Family_Size", "Customer_Tenure", "NumWebVisitsMonth"]
                available_features = [f for f in features if f in df.columns]
                df = df.dropna(subset=available_features)
                X = df[available_features]

                if X.shape[0] < 2:
                    st.error("⚠️ The dataset has too few valid samples (less than 2) to perform clustering. Please check your data.")
                    st.stop()
                if X.shape[1] < 1:
                    st.error("⚠️ The dataset has no features to perform clustering.")
                    st.stop()

                # Scale
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                # PCA: Apply PCA only if we have 2 or more features
                if X.shape[1] >= 2:
                    pca = PCA(n_components=2)
                    X_pca = pca.fit_transform(X_scaled)
                else:
                    # If 1 feature, create dummy 2D representation: [feature, 0] for scatter plot
                    import numpy as np
                    X_pca = np.column_stack((X_scaled, np.zeros_like(X_scaled)))

                # Run selected clustering algorithm
                if algorithm == "K-Means":
                    model_inst = KMeans(n_clusters=n_clusters, random_state=42, n_init=n_init)
                    df["Cluster"] = model_inst.fit_predict(X_scaled)
                elif algorithm == "Hierarchical Clustering":
                    model_inst = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
                    df["Cluster"] = model_inst.fit_predict(X_scaled)
                elif algorithm == "DBSCAN":
                    model_inst = DBSCAN(eps=eps, min_samples=min_samples)
                    df["Cluster"] = model_inst.fit_predict(X_scaled)

                # Dynamically assign target business labels
                df = assign_business_labels(df, cluster_col="Cluster")

                # Compute metrics safely
                labels = df["Cluster"].values
                num_valid_clusters = len([c for c in np.unique(labels) if c != -1])
                mask = labels != -1
                if num_valid_clusters >= 2 and mask.sum() > 10:
                    sil = silhouette_score(X_scaled[mask], labels[mask])
                    db = davies_bouldin_score(X_scaled[mask], labels[mask])
                    ch = calinski_harabasz_score(X_scaled[mask], labels[mask])
                else:
                    sil, db, ch = 0.0, 0.0, 0.0

                # Cache in session state
                st.session_state["segmented_df"] = df
                st.session_state["segment_X_pca"] = X_pca
                st.session_state["metrics"] = (sil, db, ch)
                st.session_state["has_run_model"] = True

            # Display cached results if they exist
            if st.session_state.get("has_run_model", False):
                df = st.session_state["segmented_df"]
                X_pca = st.session_state["segment_X_pca"]
                sil, db, ch = st.session_state["metrics"]

                st.success(f"🎉 Model executed successfully using **{algorithm}**!")

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Visual Analytics ──
                render_section_header("📊", "Cluster Visualizations", "2D PCA mapping and cluster sizes")

                # Create PCA scatter dataframe
                plot_df = pd.DataFrame({
                    "PC1": X_pca[:, 0],
                    "PC2": X_pca[:, 1],
                    "Segment": df["Customer_Segment"]
                })

                # Plot PCA scatter
                fig = px.scatter(
                    plot_df, x="PC1", y="PC2",
                    color="Segment",
                    symbol="Segment",
                    color_discrete_map={
                        "Premium Customers": "#EC4899",
                        "Loyal Customers": "#8B5CF6",
                        "Budget Customers": "#F59E0B",
                        "At-Risk Customers": "#EF4444"
                    },
                    opacity=0.75,
                )
                fig = make_plotly_theme(fig, 500)
                fig.update_layout(title="PCA Cluster Visualization (2D Projection)")
                fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
                st.plotly_chart(fig, use_container_width=True, key="single_run_pca_scatter")

                st.markdown("<br>", unsafe_allow_html=True)

                # Segment distribution pie & bar charts
                col1, col2 = st.columns(2)
                with col1:
                    seg_counts = df["Customer_Segment"].value_counts().reset_index()
                    seg_counts.columns = ["Segment", "Customers"]
                    fig = px.pie(
                        seg_counts, names="Segment", values="Customers",
                        hole=0.6,
                        color="Segment",
                        color_discrete_map={
                            "Premium Customers": "#EC4899",
                            "Loyal Customers": "#8B5CF6",
                            "Budget Customers": "#F59E0B",
                            "At-Risk Customers": "#EF4444"
                        },
                    )
                    fig = make_plotly_theme(fig, 450)
                    fig.update_layout(title="Segment Distribution")
                    fig.update_traces(textinfo="percent+label", textfont_size=12)
                    st.plotly_chart(fig, use_container_width=True, key="single_run_dist_pie")

                with col2:
                    fig = px.bar(
                        seg_counts, x="Segment", y="Customers",
                        color="Segment",
                        text="Customers",
                        color_discrete_map={
                            "Premium Customers": "#EC4899",
                            "Loyal Customers": "#8B5CF6",
                            "Budget Customers": "#F59E0B",
                            "At-Risk Customers": "#EF4444"
                        },
                    )
                    fig = make_plotly_theme(fig, 450)
                    fig.update_layout(title="Customers per Segment", showlegend=False)
                    fig.update_traces(
                        textposition="outside",
                        marker=dict(line=dict(width=0), cornerradius=8)
                    )
                    st.plotly_chart(fig, use_container_width=True, key="single_run_dist_bar")

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Radar Chart ──
                render_section_header("🕸️", "Segment Radar Profile",
                                      "Multi-dimensional comparison of customer segment characteristics")

                # Dynamic feature selector for radar chart segment comparison
                all_numeric_radar_cols = [c for c in df.select_dtypes(include="number").columns if c not in ["Cluster", "Cluster_Target", "Cluster_KMeans", "Cluster_HC", "Cluster_DBSCAN"]]
                default_radar_feats = [f for f in ["Income", "Age", "Total_Spending", "Total_Purchases", "Recency"] if f in all_numeric_radar_cols]
                
                radar_features = st.multiselect(
                    "Select Radar Chart Metrics (min 3 required)",
                    options=all_numeric_radar_cols,
                    default=default_radar_feats,
                    key="radar_feats_selector"
                )
                
                if len(radar_features) >= 3:
                    radar_data = df.groupby("Customer_Segment")[radar_features].mean()
                    # Normalize for radar chart scaling
                    radar_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min() + 1e-9)

                    fig = go.Figure()
                    colors_map = {
                        "Premium Customers": "#EC4899",
                        "Loyal Customers": "#8B5CF6",
                        "Budget Customers": "#F59E0B",
                        "At-Risk Customers": "#EF4444"
                    }
                    for segment, row in radar_norm.iterrows():
                        color_hex = colors_map.get(segment, "#6B5B7B")
                        # hex to rgb list for transparency
                        r_val = int(color_hex[1:3], 16)
                        g_val = int(color_hex[3:5], 16)
                        b_val = int(color_hex[5:7], 16)
                        
                        fig.add_trace(go.Scatterpolar(
                            r=row.values.tolist() + [row.values[0]],
                            theta=radar_features + [radar_features[0]],
                            name=segment,
                            fill="toself",
                            fillcolor=f"rgba({r_val},{g_val},{b_val},0.15)",
                            line=dict(color=color_hex, width=2)
                        ))
                    fig = make_plotly_theme(fig, 550)
                    fig.update_layout(
                        polar=dict(
                            radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(0,0,0,0.1)", tickfont=dict(color="black")),
                            angularaxis=dict(gridcolor="rgba(0,0,0,0.1)", tickfont=dict(color="black"))
                        ),
                        showlegend=True
                    )
                    st.plotly_chart(fig, use_container_width=True, key="single_run_radar_chart")

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Model Evaluation metrics ──
                render_section_header("🔍", "Model Evaluation Metrics", "Mathematical separation score cards")

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("🎯 Silhouette Score", round(sil, 4))
                    st.caption("Higher is better (max 1.0)")
                with c2:
                    st.metric("📉 Davies-Bouldin", round(db, 4))
                    st.caption("Lower is better (min 0)")
                with c3:
                    st.metric("📈 Calinski-Harabasz", f"{ch:,.1f}")
                    st.caption("Higher is better")

                # Evaluation gauge charts
                st.markdown("<br>", unsafe_allow_html=True)
                metric_tab1, metric_tab2, metric_tab3 = st.tabs([
                    "🎯 Silhouette Score Graph", 
                    "📉 Davies-Bouldin Graph", 
                    "📈 Calinski-Harabasz Graph"
                ])
                
                with metric_tab1:
                    fig1 = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=round(sil, 3),
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": "Silhouette Score", "font": {"family": "Outfit", "size": 18, "color": "black"}},
                        gauge={
                            "axis": {"range": [-1, 1], "tickcolor": "black", "tickfont": {"color": "black"}},
                            "bar": {"color": "#A855F7"},
                            "bgcolor": "rgba(255,255,255,0.5)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [-1, 0], "color": "#FEE2E2"},
                                {"range": [0, 0.5], "color": "#FEF3C7"},
                                {"range": [0.5, 1], "color": "#D1FAE5"},
                            ],
                        }
                    ))
                    fig1 = make_plotly_theme(fig1, 280)
                    fig1.update_layout(margin=dict(l=50, r=50, t=50, b=50))
                    st.plotly_chart(fig1, use_container_width=True, key="single_run_gauge_sil")
                    
                with metric_tab2:
                    fig2 = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=round(db, 3),
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": "Davies-Bouldin Index", "font": {"family": "Outfit", "size": 18, "color": "black"}},
                        gauge={
                            "axis": {"range": [0, max(5, db)], "tickcolor": "black", "tickfont": {"color": "black"}},
                            "bar": {"color": "#EC4899"},
                            "bgcolor": "rgba(255,255,255,0.5)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 1], "color": "#D1FAE5"},
                                {"range": [1, 2], "color": "#FEF3C7"},
                                {"range": [2, max(5, db)], "color": "#FEE2E2"},
                            ],
                        }
                    ))
                    fig2 = make_plotly_theme(fig2, 280)
                    fig2.update_layout(margin=dict(l=50, r=50, t=50, b=50))
                    st.plotly_chart(fig2, use_container_width=True, key="single_run_gauge_db")
                    
                with metric_tab3:
                    fig3 = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=round(ch, 1),
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": "Calinski-Harabasz Score", "font": {"family": "Outfit", "size": 18, "color": "black"}},
                        gauge={
                            "axis": {"range": [0, max(1000, ch)], "tickcolor": "black", "tickfont": {"color": "black"}},
                            "bar": {"color": "#F59E0B"},
                            "bgcolor": "rgba(255,255,255,0.5)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 500], "color": "#FEE2E2"},
                                {"range": [500, 1000], "color": "#FEF3C7"},
                                {"range": [1000, max(1000, ch)], "color": "#D1FAE5"},
                            ],
                        }
                    ))
                    fig3 = make_plotly_theme(fig3, 280)
                    fig3.update_layout(margin=dict(l=50, r=50, t=50, b=50))
                    st.plotly_chart(fig3, use_container_width=True, key="single_run_gauge_ch")

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Customer Search ──
                render_section_header("🔍", "Customer Explorer",
                                      "Filter and explore customers by segment")

                segment_choice = st.selectbox(
                    "Select Segment to Inspect",
                    ["Premium Customers", "Loyal Customers", "Budget Customers", "At-Risk Customers"]
                )
                filtered = df[df["Customer_Segment"] == segment_choice]

                display_cols = [c for c in ["Income", "Age", "Total_Spending", "Total_Purchases",
                                            "Family_Size", "Customer_Tenure", "Customer_Segment"]
                               if c in filtered.columns]
                st.dataframe(filtered[display_cols].head(25), use_container_width=True)

                avg_income_val = f"₹{filtered['Income'].mean():,.0f}" if "Income" in filtered.columns else "N/A"
                st.markdown(f"""
                <div style='text-align: center; margin-top: 10px;'>
                    <span class='stat-pill'>👥 {len(filtered)} customers</span>
                    <span class='stat-pill'>💰 Avg Income: {avg_income_val}</span>
                </div>
                """, unsafe_allow_html=True)

        with tab_compare:
            render_section_header("⚔️", "Clustering Model Comparison",
                                  "Compare K-Means, Hierarchical Clustering, and DBSCAN side-by-side to find the most accurate model")
            
            df_comp = df_original.copy()
            
            # Prepare feature matrix
            features = ["Income", "Age", "Recency", "Total_Spending",
                        "Total_Purchases", "Family_Size", "Customer_Tenure", "NumWebVisitsMonth"]
            available_features = [f for f in features if f in df_comp.columns]
            df_comp_clean = df_comp.dropna(subset=available_features)
            X_comp = df_comp_clean[available_features]
            
            if X_comp.shape[0] < 2:
                st.error("⚠️ The dataset has too few valid samples (less than 2) to perform model comparisons.")
            elif X_comp.shape[1] < 1:
                st.error("⚠️ The dataset has no features to perform model comparisons.")
            else:
                # Scale
                scaler = StandardScaler()
                X_comp_scaled = scaler.fit_transform(X_comp)
                
                # PCA: Apply PCA only if we have 2 or more features
                if X_comp.shape[1] >= 2:
                    pca = PCA(n_components=2)
                    X_comp_pca = pca.fit_transform(X_comp_scaled)
                else:
                    # If 1 feature, create dummy 2D representation: [feature, 0] for scatter plot
                    import numpy as np
                    X_comp_pca = np.column_stack((X_comp_scaled, np.zeros_like(X_comp_scaled)))
                
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("""
                <div style='font-family: Outfit, sans-serif; font-size: 20px; font-weight: 700; color: #2D1B4E; margin-bottom: 8px;'>
                    🚀 Run All Models for Comparison
                </div>
                <div style='font-family: Inter, sans-serif; font-size: 14px; color: #6B5B7B; line-height: 1.6; margin-bottom: 12px;'>
                    Click the button below to train K-Means, Hierarchical Clustering, and DBSCAN models simultaneously
                    on your dataset and compare their performance metrics.
                </div>
                """, unsafe_allow_html=True)
                
                run_comp = st.button("🚀 Compare All Models", use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
                # We can store comparison results in session state so they persist
                if run_comp or "comp_results" in st.session_state:
                    if run_comp:
                        with st.spinner("Training models and calculating metrics..."):
                            n_cls = st.session_state.get("kmeans_k_val", 4)
                            
                            # Train all 3
                            kmeans_comp = KMeans(n_clusters=n_cls, random_state=42, n_init=10)
                            lbl_kmeans = kmeans_comp.fit_predict(X_comp_scaled)
                            
                            hc_comp = AgglomerativeClustering(n_clusters=n_cls)
                            lbl_hc = hc_comp.fit_predict(X_comp_scaled)
                            
                            dbscan_comp = DBSCAN(eps=0.5, min_samples=5)
                            lbl_dbscan = dbscan_comp.fit_predict(X_comp_scaled)
                            
                            # Evaluate all 3
                            import numpy as np
                            def eval_model(labels):
                                valid_cls = [c for c in np.unique(labels) if c != -1]
                                if len(valid_cls) >= 2:
                                    mask = labels != -1
                                    if mask.sum() > 10:
                                        s = silhouette_score(X_comp_scaled[mask], labels[mask])
                                        d = davies_bouldin_score(X_comp_scaled[mask], labels[mask])
                                        c = calinski_harabasz_score(X_comp_scaled[mask], labels[mask])
                                        return s, d, c
                                return -1.0, 999.0, 0.0
                                
                            s_km, d_km, c_km = eval_model(lbl_kmeans)
                            s_hc, d_hc, c_hc = eval_model(lbl_hc)
                            s_db, d_db, c_db = eval_model(lbl_dbscan)
                            
                            comp_results = {
                                "K-Means": {"silhouette": s_km, "db": d_km, "ch": c_km, "labels": lbl_kmeans.tolist()},
                                "Hierarchical": {"silhouette": s_hc, "db": d_hc, "ch": c_hc, "labels": lbl_hc.tolist()},
                                "DBSCAN": {"silhouette": s_db, "db": d_db, "ch": c_db, "labels": lbl_dbscan.tolist()}
                            }
                            st.session_state["comp_results"] = comp_results
                            st.session_state["comp_X_pca"] = X_comp_pca
                            
                            # Save labels to clean df
                            df_comp_clean["Cluster_KMeans"] = lbl_kmeans
                            df_comp_clean["Cluster_HC"] = lbl_hc
                            df_comp_clean["Cluster_DBSCAN"] = lbl_dbscan
                            
                            st.session_state["comp_df_clean"] = df_comp_clean
                            st.rerun()
                            
                    # Load results
                    comp_results = st.session_state["comp_results"]
                    X_comp_pca = st.session_state["comp_X_pca"]
                    df_comp_clean = st.session_state["comp_df_clean"]
                    
                    # ── Optimal Model Banner ──
                    sil_scores = {m: comp_results[m]["silhouette"] for m in comp_results}
                    best_model = max(sil_scores, key=sil_scores.get)
                    best_score = sil_scores[best_model]
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(f"""
                    <div class='quality-excellent' style='border-left: 5px solid #10B981; padding: 20px;'>
                        <div style='font-family: Outfit, sans-serif; font-size: 20px; font-weight: 700; color: #065F46; margin-bottom: 6px;'>
                            🏆 Most Accurate Model: {best_model}
                        </div>
                        <div style='font-family: Inter, sans-serif; font-size: 14px; color: #047857; line-height: 1.6;'>
                            Based on your dataset, <strong>{best_model} Clustering</strong> is the most mathematically optimal and accurate model, 
                            achieving the highest Silhouette Score of <strong>{best_score:.4f}</strong>.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # ── Bar Chart Comparison ──
                    render_section_header("📊", "Performance Metrics Comparison", "Side-by-side mathematical evaluation of all algorithms")
                    
                    # Create comparison dataframe
                    metric_data = []
                    for model in comp_results:
                        metric_data.append({
                            "Model": model,
                            "Silhouette Score": comp_results[model]["silhouette"],
                            "Davies-Bouldin Index": comp_results[model]["db"],
                            "Calinski-Harabasz Score": comp_results[model]["ch"]
                        })
                    comp_df = pd.DataFrame(metric_data)
                    
                    # Plots with unique keys
                    col1, col2 = st.columns(2)
                    with col1:
                        fig = px.bar(
                            comp_df, x="Model", y="Silhouette Score",
                            color="Model",
                            text=comp_df["Silhouette Score"].round(4),
                            color_discrete_map={"K-Means": "#EC4899", "Hierarchical": "#8B5CF6", "DBSCAN": "#F59E0B"},
                        )
                        fig = make_plotly_theme(fig, 380)
                        fig.update_layout(title="🎯 Silhouette Score (Higher is Better)", showlegend=False)
                        fig.update_traces(textposition="outside", marker=dict(cornerradius=8, line=dict(width=0)))
                        st.plotly_chart(fig, use_container_width=True, key="compare_silhouette_bar")
                        
                    with col2:
                        fig = px.bar(
                            comp_df, x="Model", y="Davies-Bouldin Index",
                            color="Model",
                            text=comp_df["Davies-Bouldin Index"].round(4),
                            color_discrete_map={"K-Means": "#EC4899", "Hierarchical": "#8B5CF6", "DBSCAN": "#F59E0B"},
                        )
                        fig = make_plotly_theme(fig, 380)
                        fig.update_layout(title="📉 Davies-Bouldin Index (Lower is Better)", showlegend=False)
                        fig.update_traces(textposition="outside", marker=dict(cornerradius=8, line=dict(width=0)))
                        st.plotly_chart(fig, use_container_width=True, key="compare_db_bar")
                        
                    fig = px.bar(
                        comp_df, x="Model", y="Calinski-Harabasz Score",
                        color="Model",
                        text=comp_df["Calinski-Harabasz Score"].round(1),
                        color_discrete_map={"K-Means": "#EC4899", "Hierarchical": "#8B5CF6", "DBSCAN": "#F59E0B"},
                    )
                    fig = make_plotly_theme(fig, 380)
                    fig.update_layout(title="📈 Calinski-Harabasz Score (Higher is Better)", showlegend=False)
                    fig.update_traces(textposition="outside", marker=dict(cornerradius=8, line=dict(width=0)))
                    st.plotly_chart(fig, use_container_width=True, key="compare_ch_bar")
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # ── Compare PCA Plots ──
                    render_section_header("🧬", "Side-by-Side PCA Clusters Map", "Visual cluster separation mapping for each algorithm")
                    
                    select_pca_algo = st.radio("Select Model to View PCA Clusters:", ["K-Means", "Hierarchical", "DBSCAN"], horizontal=True)
                    
                    df_viz = df_comp_clean.copy()
                    if select_pca_algo == "K-Means":
                        df_viz["Cluster_Target"] = df_viz["Cluster_KMeans"]
                    elif select_pca_algo == "Hierarchical":
                        df_viz["Cluster_Target"] = df_viz["Cluster_HC"]
                    else:
                        df_viz["Cluster_Target"] = df_viz["Cluster_DBSCAN"]
                        
                    df_viz = assign_business_labels(df_viz, cluster_col="Cluster_Target")
                    
                    plot_df_comp = pd.DataFrame({
                        "PC1": X_comp_pca[:, 0],
                        "PC2": X_comp_pca[:, 1],
                        "Segment": df_viz["Customer_Segment"]
                    })
                    
                    fig = px.scatter(
                        plot_df_comp, x="PC1", y="PC2",
                        color="Segment",
                        symbol="Segment",
                        color_discrete_map={
                            "Premium Customers": "#EC4899",
                            "Loyal Customers": "#8B5CF6",
                            "Budget Customers": "#F59E0B",
                            "At-Risk Customers": "#EF4444"
                        },
                        opacity=0.75,
                    )
                    fig = make_plotly_theme(fig, 500)
                    fig.update_layout(title=f"PCA Visualization — {select_pca_algo} Clusters")
                    fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
                    st.plotly_chart(fig, use_container_width=True, key="compare_pca_scatter")

        st.markdown("<hr>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("💡 Next Step: Deep-dive into segment comparisons and discover business trends.")
        with col2:
            if st.button("📈 Go to Business Insights ➔", key="segment_next_btn", use_container_width=True):
                st.session_state["current_page"] = "📈 Business Insights"
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
elif page == "📈 Business Insights":

    st.markdown("<div class='page-enter'>", unsafe_allow_html=True)

    render_section_header("📈", "Business Insights Dashboard",
                          "Deep-dive analytics and actionable intelligence from customer segments")

    if "segmented_df" not in st.session_state:
        st.warning("⚠️ Please run **Customer Segmentation** first.")
    else:
        df = st.session_state["segmented_df"]

        # ── KPI Row ──
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("👥 Total Customers", f"{len(df):,}")
        with c2:
            st.metric("📁 Segments", df["Customer_Segment"].nunique())
        with c3:
            st.metric("💰 Total Revenue", f"₹{df['Total_Spending'].sum():,.0f}" if "Total_Spending" in df.columns else "N/A")
        with c4:
            st.metric("🛍️ Total Purchases", f"{df['Total_Purchases'].sum():,}" if "Total_Purchases" in df.columns else "N/A")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Segment Distribution ──
        render_section_header("📊", "Segment Breakdown")

        col1, col2 = st.columns(2)
        with col1:
            seg = df["Customer_Segment"].value_counts().reset_index()
            seg.columns = ["Segment", "Count"]
            fig = px.pie(
                seg, names="Segment", values="Count", hole=0.6,
                color_discrete_sequence=["#EF4444", "#EC4899", "#F59E0B", "#8B5CF6"],
            )
            fig = make_plotly_theme(fig, 420)
            fig.update_layout(title="Customer Distribution")
            fig.update_traces(textinfo="percent+label", textfont_size=12)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                seg, x="Segment", y="Count", color="Segment",
                text="Count",
                color_discrete_sequence=["#EF4444", "#EC4899", "#F59E0B", "#8B5CF6"],
            )
            fig = make_plotly_theme(fig, 420)
            fig.update_layout(title="Segment Sizes", showlegend=False)
            fig.update_traces(textposition="outside", marker=dict(cornerradius=8, line=dict(width=0)))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Comparative Charts ──
        render_section_header("📉", "Comparative Analysis",
                              "Side-by-side segment comparisons across key metrics")

        # Extract numeric columns for selection
        ignore_cols = ["Cluster", "Cluster_Target", "Cluster_KMeans", "Cluster_HC", "Cluster_DBSCAN", "ID"]
        all_numeric_cols = [c for c in df.select_dtypes(include="number").columns if c not in ignore_cols]
        
        nice_titles = {
            "Income": "💰 Average Income by Segment",
            "Total_Spending": "🛒 Average Spending by Segment",
            "Total_Purchases": "🛍️ Average Purchases by Segment",
            "Age": "🎂 Average Age by Segment",
            "Recency": "⏱️ Average Recency (Days) by Segment",
            "Customer_Tenure": "📅 Average Customer Tenure (Years) by Segment",
            "Family_Size": "👨‍👩‍👧‍👦 Average Family Size by Segment",
            "NumWebVisitsMonth": "🌐 Average Web Visits/Month by Segment",
            "NumWebPurchases": "💻 Average Web Purchases by Segment",
            "NumStorePurchases": "🏪 Average Store Purchases by Segment",
            "NumCatalogPurchases": "📖 Average Catalog Purchases by Segment",
            "NumDealsPurchases": "🏷️ Average Deals Purchases by Segment",
            "MntWines": "🍷 Average Wine Spending by Segment",
            "MntFruits": "🍎 Average Fruit Spending by Segment",
            "MntMeatProducts": "🥩 Average Meat Spending by Segment",
            "MntFishProducts": "🐟 Average Fish Spending by Segment",
            "MntSweetProducts": "🍬 Average Sweet Spending by Segment",
            "MntGoldProds": "✨ Average Gold Spending by Segment",
            "Kidhome": "👶 Average Kids at Home by Segment",
            "Teenhome": "👦 Average Teens at Home by Segment"
        }

        # Multi-select for Comparative Analysis Columns
        default_compare_cols = [c for c in ["Income", "Total_Spending", "Total_Purchases", "Age", "Recency", "Customer_Tenure", "Family_Size"] if c in all_numeric_cols]
        selected_compare_cols = st.multiselect(
            "Select Columns to Compare (Bar Charts)",
            options=all_numeric_cols,
            default=default_compare_cols,
            help="Select the columns to visualize in side-by-side segment bar charts"
        )

        if selected_compare_cols:
            for i in range(0, len(selected_compare_cols), 2):
                col1, col2 = st.columns(2)
                for j, col in enumerate([col1, col2]):
                    idx = i + j
                    if idx < len(selected_compare_cols):
                        metric = selected_compare_cols[idx]
                        title = nice_titles.get(metric, f"📊 Average {metric.replace('_', ' ')} by Segment")
                        if metric in df.columns:
                            with col:
                                seg_agg = df.groupby("Customer_Segment")[metric].mean().reset_index()
                                seg_agg.columns = ["Segment", metric]
                                fig = px.bar(
                                    seg_agg, x="Segment", y=metric,
                                    color="Segment",
                                    text=seg_agg[metric].round(1),
                                    color_discrete_sequence=["#EF4444", "#EC4899", "#F59E0B", "#8B5CF6"],
                                )
                                fig = make_plotly_theme(fig, 420)
                                fig.update_layout(title=title, showlegend=False)
                                fig.update_traces(textposition="outside", marker=dict(cornerradius=8, line=dict(width=0)))
                                st.plotly_chart(fig, use_container_width=True, key=f"compare_bar_{metric}")
        else:
            st.info("ℹ️ Please select at least one column to compare segments in bar charts.")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Box Plots for Distribution ──
        render_section_header("📦", "Distribution Insights",
                              "Understand the spread and outliers within each segment")

        default_box_cols = [c for c in ["Income", "Total_Spending", "Age"] if c in all_numeric_cols]
        selected_box_cols = st.multiselect(
            "Select Columns for Box Plots",
            options=all_numeric_cols,
            default=default_box_cols,
            help="Choose the variables to see the distribution spread across segments"
        )

        if selected_box_cols:
            for i in range(0, len(selected_box_cols), 2):
                col1, col2 = st.columns(2)
                for j, col in enumerate([col1, col2]):
                    idx = i + j
                    if idx < len(selected_box_cols):
                        metric = selected_box_cols[idx]
                        title = nice_titles.get(metric, f"📊 {metric.replace('_', ' ')} Distribution by Segment")
                        if metric in df.columns:
                            with col:
                                fig = px.box(
                                    df, x="Customer_Segment", y=metric,
                                    color="Customer_Segment",
                                    color_discrete_sequence=["#EF4444", "#EC4899", "#F59E0B", "#8B5CF6"],
                                )
                                fig = make_plotly_theme(fig, 420)
                                fig.update_layout(title=title, showlegend=False)
                                st.plotly_chart(fig, use_container_width=True, key=f"compare_box_{metric}")
        else:
            st.info("ℹ️ Please select at least one column to view box plot distributions.")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Summary Table ──
        render_section_header("📋", "Segment Summary Table")

        default_summary_cols = [c for c in ["Income", "Total_Spending", "Total_Purchases", "Age", "Recency", "Family_Size", "Customer_Tenure"] if c in all_numeric_cols]
        selected_summary_cols = st.multiselect(
            "Select Columns for Summary Stats Table",
            options=all_numeric_cols,
            default=default_summary_cols,
            help="Select columns to include in the average/median stats breakdown table"
        )
        if selected_summary_cols:
            summary = df.groupby("Customer_Segment")[selected_summary_cols].agg(["mean", "median", "std"]).round(2)
            st.dataframe(summary, use_container_width=True)
        else:
            st.info("ℹ️ Please select at least one column to display the stats table.")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Key Insights Cards ──
        render_section_header("💡", "Key Business Insights",
                              "Actionable intelligence derived from segment analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            <div class='insight-card premium'>
                <div class='insight-title'>⭐ Premium Customers</div>
                <div class='insight-text'>
                    Highest income & spending — your most valuable segment.
                    Focus on exclusive VIP rewards, early product access, and
                    personalized concierge experiences to maximize lifetime value.
                </div>
                <div style='margin-top: 12px;'>
                    <span class='insight-tag'>High LTV</span>
                    <span class='insight-tag'>VIP Rewards</span>
                    <span class='insight-tag'>Exclusive Access</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class='insight-card budget'>
                <div class='insight-title'>💰 Budget Customers</div>
                <div class='insight-text'>
                    Price-sensitive with lower spending. Attract with value bundles,
                    seasonal promotions, cashback offers, and BOGO deals to
                    increase average order value and purchase frequency.
                </div>
                <div style='margin-top: 12px;'>
                    <span class='insight-tag'>Price Sensitive</span>
                    <span class='insight-tag'>Discount Driven</span>
                    <span class='insight-tag'>Bundle Offers</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class='insight-card loyal'>
                <div class='insight-title'>🤝 Loyal Customers</div>
                <div class='insight-text'>
                    Frequent buyers with consistent purchase patterns.
                    Strengthen loyalty through reward programs, referral bonuses,
                    membership tiers, and personalized email campaigns.
                </div>
                <div style='margin-top: 12px;'>
                    <span class='insight-tag'>High Frequency</span>
                    <span class='insight-tag'>Loyalty Program</span>
                    <span class='insight-tag'>Referral Bonus</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class='insight-card risk'>
                <div class='insight-title'>⚠️ At-Risk Customers</div>
                <div class='insight-text'>
                    Low engagement and declining activity. Deploy win-back
                    campaigns, personalized re-engagement emails, feedback surveys,
                    and limited-time exclusive offers to reactivate.
                </div>
                <div style='margin-top: 12px;'>
                    <span class='insight-tag'>Churn Risk</span>
                    <span class='insight-tag'>Win-Back</span>
                    <span class='insight-tag'>Re-Engagement</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("💡 Next Step: Generate segment-specific marketing strategies and campaigns.")
        with col2:
            if st.button("🎯 Go to Marketing Engine ➔", key="insights_next_btn", use_container_width=True):
                st.session_state["current_page"] = "🎯 Marketing Engine"
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MARKETING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🎯 Marketing Engine":

    st.markdown("<div class='page-enter'>", unsafe_allow_html=True)

    render_section_header("🎯", "Marketing Recommendation Engine",
                          "AI-powered, segment-specific marketing strategies")

    if "segmented_df" not in st.session_state:
        st.warning("⚠️ Please run **Customer Segmentation** first.")
    else:
        df = st.session_state["segmented_df"]

        # ── Segment Selector ──
        segment = st.selectbox(
            "🎯 Select Customer Segment",
            sorted(df["Customer_Segment"].unique())
        )

        filtered = df[df["Customer_Segment"] == segment]

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Segment KPIs ──
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("👥 Customers", f"{len(filtered):,}")
        with c2:
            if "Income" in filtered.columns:
                st.metric("💰 Avg Income", f"₹{filtered['Income'].mean():,.0f}")
            else:
                st.metric("💰 Avg Income", "N/A")
        with c3:
            if "Total_Spending" in df.columns:
                st.metric("🛒 Avg Spending", f"₹{filtered['Total_Spending'].mean():,.0f}")
        with c4:
            if "Total_Purchases" in df.columns:
                st.metric("🛍️ Avg Purchases", round(filtered['Total_Purchases'].mean(), 1))

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Strategy Cards ──
        strategies = {
            "Premium Customers": {
                "icon": "⭐",
                "color": "premium",
                "title": "Premium Customer Strategy",
                "desc": "These are your highest-value customers with significant income and spending power.",
                "actions": [
                    "Launch **VIP Membership** tiers with exclusive perks",
                    "Provide **early access** to new product launches",
                    "Create **personalized shopping experiences** with AI recommendations",
                    "Offer **premium concierge services** and priority support",
                    "Design **luxury loyalty rewards** with experiential benefits",
                    "Host **exclusive events** and private sales previews",
                ],
                "goal": "🎯 Maximize Customer Lifetime Value (CLV)",
                "kpi": "Target: +25% CLV | +15% Repeat Purchase Rate"
            },
            "Loyal Customers": {
                "icon": "🤝",
                "color": "loyal",
                "title": "Loyal Customer Strategy",
                "desc": "Consistent buyers who form the backbone of your revenue stream.",
                "actions": [
                    "Implement **tiered loyalty program** with escalating rewards",
                    "Launch **referral bonus program** to drive organic growth",
                    "Send **personalized email campaigns** based on purchase history",
                    "Create **membership discounts** for subscription products",
                    "Offer **birthday rewards** and anniversary perks",
                    "Deploy **cross-sell recommendations** based on buying patterns",
                ],
                "goal": "🎯 Strengthen Retention & Drive Referrals",
                "kpi": "Target: 90% Retention Rate | +20% Referral Revenue"
            },
            "Budget Customers": {
                "icon": "💰",
                "color": "budget",
                "title": "Budget Customer Strategy",
                "desc": "Price-conscious shoppers who respond well to value-driven offers.",
                "actions": [
                    "Create **value bundles** and combo packages",
                    "Launch **seasonal mega-sales** with flash deals",
                    "Offer **cashback rewards** on minimum purchase thresholds",
                    "Deploy **Buy-One-Get-One (BOGO)** promotions",
                    "Implement **price-drop alerts** for wishlisted items",
                    "Design **budget-friendly subscription** boxes",
                ],
                "goal": "🎯 Increase Purchase Frequency & Average Order Value",
                "kpi": "Target: +30% Order Frequency | +15% AOV"
            },
            "At-Risk Customers": {
                "icon": "⚠️",
                "color": "risk",
                "title": "At-Risk Recovery Strategy",
                "desc": "Disengaged customers showing declining activity — high churn probability.",
                "actions": [
                    "Deploy **automated win-back email** sequences",
                    "Offer **personalized comeback discounts** (15-25% off)",
                    "Send **feedback surveys** to understand pain points",
                    "Create **urgency with limited-time** exclusive offers",
                    "Launch **re-engagement push notifications** on mobile",
                    "Provide **free shipping** on next order as incentive",
                ],
                "goal": "🎯 Re-Engage & Reduce Churn Rate",
                "kpi": "Target: Reactivate 40% | Reduce Churn by 25%"
            }
        }

        strat = strategies.get(segment, strategies["Budget Customers"])

        st.markdown(f"""
        <div class='strategy-card'>
            <div class='strategy-header'>{strat['icon']} {strat['title']}</div>
            <div style='font-family: Inter, sans-serif; font-size: 14px; color: #6B5B7B; margin-bottom: 20px;
                        line-height: 1.6;'>{strat['desc']}</div>
            <div style='font-family: Outfit, sans-serif; font-size: 16px; font-weight: 600; color: #2D1B4E;
                        margin-bottom: 12px;'>Recommended Actions</div>
            {"".join([f"<div class='strategy-item'><span class='strategy-check'>✦</span><span>{a}</span></div>" for a in strat['actions']])}
            <div class='goal-badge'>{strat['goal']}</div>
            <div style='font-family: Inter, sans-serif; font-size: 12px; color: #9B8FB0; margin-top: 10px;'>
                {strat['kpi']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Segment Comparison Radar ──
        render_section_header("🕸️", "Segment Comparison",
                              "How this segment compares across key dimensions")

        radar_features = [f for f in ["Income", "Age", "Total_Spending", "Total_Purchases", "Recency"]
                          if f in df.columns]
        if len(radar_features) >= 3:
            all_means = df.groupby("Customer_Segment")[radar_features].mean()
            all_norm = (all_means - all_means.min()) / (all_means.max() - all_means.min() + 1e-9)

            fig = go.Figure()
            segment_colors = {
                "Premium Customers": "#EC4899",
                "Loyal Customers": "#8B5CF6",
                "Budget Customers": "#F59E0B",
                "At-Risk Customers": "#EF4444"
            }

            for seg_name, row in all_norm.iterrows():
                color = segment_colors.get(seg_name, "#6B5B7B")
                is_selected = (seg_name == segment)
                fig.add_trace(go.Scatterpolar(
                    r=row.values.tolist() + [row.values[0]],
                    theta=radar_features + [radar_features[0]],
                    name=seg_name,
                    fill="toself",
                    fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},{'0.25' if is_selected else '0.05'})",
                    line=dict(color=color, width=3 if is_selected else 1),
                    opacity=1.0 if is_selected else 0.4,
                ))

            fig = make_plotly_theme(fig, 500)
            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(255,255,255,0)",
                    radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(168,85,247,0.1)"),
                    angularaxis=dict(gridcolor="rgba(168,85,247,0.1)")
                )
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Customer Table ──
        render_section_header("📋", "Customer Details",
                              f"Showing top customers in the {segment} segment")

        all_display_cols = list(filtered.columns)
        default_display_cols = [c for c in ["Income", "Age", "Total_Spending", "Total_Purchases",
                                            "Family_Size", "Customer_Tenure", "Recency", "Customer_Segment"]
                               if c in all_display_cols]
        if not default_display_cols:
            default_display_cols = [c for c in ["Age", "Customer_Segment"] if c in all_display_cols]

        selected_display_cols = st.multiselect(
            "Select Columns to Display in Customer Details Table",
            options=all_display_cols,
            default=default_display_cols,
            key="marketing_details_cols_select",
            help="Choose which customer properties/features to show in the details table below"
        )

        if selected_display_cols:
            st.dataframe(filtered[selected_display_cols].head(25), use_container_width=True)
        else:
            st.info("ℹ️ Please select at least one column to display customer details.")

        # ── Download ──
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Download {segment} Data (CSV)",
            data=csv,
            file_name=f"{segment.lower().replace(' ', '_')}_data.csv",
            mime="text/csv",
        )

        st.markdown("<hr>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info("🔄 Pipeline completed! You can restart the process or upload a new dataset.")
        with col2:
            if st.button("🏠 Go Back to Home Page ➔", key="marketing_next_btn", use_container_width=True):
                st.session_state["current_page"] = "🏠 Home"
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
