import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import numpy as np
import plotly.figure_factory as ff
from concurrent.futures import ThreadPoolExecutor
import threading
from queue import Queue
import time
from pathlib import Path
import gc
from functools import lru_cache
import logging
import traceback
import sys
import os
import asyncio
import warnings
from sqlalchemy import create_engine

# Suppress FutureWarnings for observed in groupby
warnings.filterwarnings("ignore", message="The default of observed=False is deprecated")

# --- Configure Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("TSiPASSApp")

# --- Configuration ---
st.set_page_config(
    page_title="TS-iPASS Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Server Configuration ---
SERVER_HOST = "180.149.32.146"
SERVER_PORT = 8502

# --- Database Configuration ---
DB_HOST = '31.56.21.82'
DB_PORT = '5432'
DB_USER = 'postgres'
DB_PWD = 'BreezeHost123!'
DB_NAME = 'aumtech_Ekam_db'
TABLE_NAME = 'Telangana Industries TS-iPASS Data'
# Create SQLAlchemy engine for database connection
DB_CONNECTION_STRING = f'postgresql://{DB_USER}:{DB_PWD}@{DB_HOST}:{DB_PORT}/{DB_NAME}'

# --- Error Handling ---
def handle_exception(exc_type, exc_value, exc_traceback):
    """Global exception handler"""
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    return sys.__excepthook__(exc_type, exc_value, exc_traceback)

sys.excepthook = handle_exception

# --- WebSocket Error Handling ---
try:
    import tornado.websocket
    original_write_message = tornado.websocket.WebSocketHandler.write_message
    
    def safe_write_message(self, message, binary=False):
        try:
            return original_write_message(self, message, binary)
        except tornado.websocket.WebSocketClosedError:
            logger.warning("WebSocket connection closed")
            return None
        except Exception as e:
            logger.error(f"Error in WebSocket communication: {str(e)}")
            return None
    
    tornado.websocket.WebSocketHandler.write_message = safe_write_message
    logger.info("Successfully patched Tornado WebSocket handlers")
except Exception as e:
    logger.warning(f"Could not patch Tornado WebSocket handlers: {str(e)}")

# --- Memory Management ---
def clear_memory():
    """Clear memory by running garbage collection"""
    gc.collect()

def get_db_connection():
    """Establish a connection to the PostgreSQL database using SQLAlchemy."""
    try:
        engine = create_engine(DB_CONNECTION_STRING)
        return engine
    except Exception as e:
        logger.error(f"Database connection failed: {str(e)}")
        st.error(f"Failed to connect to database: {str(e)}")
        return None

# --- Optimized Data Loading from Database ---
@st.cache_resource(ttl=3600)
def initialize_data():
    """Initialize data by loading from database (no Parquet conversion needed)."""
    try:
        engine = get_db_connection()
        if engine is None:
            return False
        query = f"""
            SELECT district_name, mandal_name, village_name, name_of_the_unit, line_of_activity, sector,
                   investment, number_of_employees, application_date, approval_date,
                   progress_of_implementation, is_online, social_status
            FROM "{TABLE_NAME}"
        """
        df = pd.read_sql_query(query, engine)
        if df.empty:
            logger.warning("No data retrieved from database.")
            return False
        # Convert data types as in original
        dtype_dict = {
            'district_name': 'category',
            'mandal_name': 'category',
            'village_name': 'category',
            'name_of_the_unit': 'object',
            'line_of_activity': 'category',
            'sector': 'category',
            'investment': 'float64',
            'number_of_employees': 'int32',
            'application_date': 'object',
            'approval_date': 'object',
            'progress_of_implementation': 'category',
            'is_online': 'category',
            'social_status': 'category'
        }
        df = df.astype(dtype_dict)
        # Convert date columns
        date_columns = ['application_date', 'approval_date']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)
        # Ensure numeric columns
        df['investment'] = pd.to_numeric(df['investment'], errors='coerce').fillna(0)
        df['number_of_employees'] = pd.to_numeric(df['number_of_employees'], errors='coerce').fillna(0)
        return True
    except Exception as e:
        logger.error(f"Error initializing data from DB: {str(e)}")
        st.error(f"Error loading data from database: {str(e)}")
        return False

def optimize_memory_usage(df):
    """Optimize DataFrame memory usage with proper categorical handling"""
    try:
        df = df.copy()
        
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    unique_count = df[col].nunique()
                    if unique_count < len(df) * 0.5 and unique_count < 1000:
                        categories = sorted(df[col].dropna().unique().tolist())
                        if 'Unknown' not in categories:
                            categories.append('Unknown')
                        df[col] = pd.Categorical(df[col].fillna('Unknown'), categories=categories, ordered=False)
                except Exception as e:
                    logger.warning(f"Skipping categorical conversion for {col}: {str(e)}")
                    continue
            elif df[col].dtype == 'float64':
                df[col] = pd.to_numeric(df[col], downcast='float')
            elif df[col].dtype == 'int64':
                df[col] = pd.to_numeric(df[col], downcast='integer')
        
        return df
    except Exception as e:
        logger.error(f"Error optimizing memory usage: {str(e)}")
        return df

def process_dataset(df):
    """Process dataset with optimized transformations and proper categorical handling"""
    try:
        df = df.copy()
        
        # Ensure numeric columns are properly typed first (redundancy for safety)
        df['investment'] = pd.to_numeric(df['investment'], errors='coerce').fillna(0)
        df['number_of_employees'] = pd.to_numeric(df['number_of_employees'], errors='coerce').fillna(0)
        
        # Feature engineering (cast to int to avoid categorical warnings)
        if 'application_date' in df.columns:
            df['application_date'] = pd.to_datetime(df['application_date'], errors='coerce')
            df['year'] = df['application_date'].dt.year.astype('Int64')  # Nullable int to handle NaT
            df['month'] = df['application_date'].dt.month.astype('Int64')
            df['month_year'] = df['application_date'].dt.to_period('M').astype(str)
            df['quarter'] = df['application_date'].dt.quarter.astype('Int64')
            df['weekday'] = df['application_date'].dt.day_name().astype('category')
        
        # Handle investment and employees (already done above, but ensure)
        df['investment'] = pd.to_numeric(df['investment'], errors='coerce').fillna(0)
        df['number_of_employees'] = pd.to_numeric(df['number_of_employees'], errors='coerce').fillna(0)
        
        # Categorical columns (limit categories)
        categorical_columns = ['sector', 'progress_of_implementation', 'social_status', 'is_online']
        for col in categorical_columns:
            if col in df.columns:
                try:
                    categories = sorted(df[col].dropna().unique().tolist())
                    if len(categories) > 1000:
                        categories = categories[:1000]  # Limit to avoid memory issues
                    if 'Unknown' not in categories:
                        categories.append('Unknown')
                    df[col] = pd.Categorical(df[col].fillna('Unknown'), categories=categories, ordered=False)
                except Exception as e:
                    logger.warning(f"Skipping categorical for {col}: {str(e)}")
                    continue
        
        # Add derived columns for analysis (ensure numeric types)
        df['investment_per_job'] = np.where(
            pd.to_numeric(df['number_of_employees'], errors='coerce') > 0,
            df['investment'] / pd.to_numeric(df['number_of_employees'], errors='coerce'),
            0
        )
        df['approval_status'] = pd.to_datetime(df['approval_date'], errors='coerce').notna().map({True: 'Approved', False: 'Pending'})
        
        return df
    except Exception as e:
        logger.error(f"Error processing dataset: {str(e)}")
        st.error(f"Error processing data: {str(e)}")
        return df

def process_large_dataset(df):
    """Process large datasets in chunks with memory management"""
    try:
        chunk_size = 100000
        processed_chunks = []
        chunks = np.array_split(df, max(1, len(df) // chunk_size))
        
        for chunk in chunks:
            processed_chunk = process_dataset(chunk)
            processed_chunks.append(processed_chunk)
            clear_memory()
        
        result = pd.concat(processed_chunks, ignore_index=True)
        clear_memory()
        return result
    except Exception as e:
        logger.error(f"Error processing large dataset: {str(e)}")
        st.error(f"Error processing large dataset: {str(e)}")
        return df

@st.cache_data(ttl=1800, show_spinner=True)
def load_data():
    """Load and preprocess data from database"""
    try:
        if not initialize_data():
            st.error("Failed to initialize data from database.")
            return pd.DataFrame()
        
        engine = get_db_connection()
        if engine is None:
            return pd.DataFrame()
        query = f"""
            SELECT district_name, mandal_name, village_name, name_of_the_unit, line_of_activity, sector,
                   investment, number_of_employees, application_date, approval_date,
                   progress_of_implementation, is_online, social_status
            FROM "{TABLE_NAME}"
        """
        df = pd.read_sql_query(query, engine)
        
        # Ensure numeric columns are fixed early (prevents type errors downstream)
        df['investment'] = pd.to_numeric(df['investment'], errors='coerce').fillna(0)
        df['number_of_employees'] = pd.to_numeric(df['number_of_employees'], errors='coerce').fillna(0)
        
        df = optimize_memory_usage(df)
        
        if len(df) > 100000:
            df = process_large_dataset(df)
        else:
            df = process_dataset(df)
        
        return df
    except Exception as e:
        logger.error(f"Error loading data from DB: {str(e)}\n{traceback.format_exc()}")
        st.error(f"Error loading data from database: {str(e)}")
        return pd.DataFrame()

# --- Theme Configuration ---
def get_theme_colors():
    """Get color scheme based on current theme"""
    if st.session_state.get('theme', 'light') == 'dark':
        return {
            'background': '#000000',
            'text': '#FFFFFF',
            'primary': '#138808',
            'secondary': '#FFD700',
            'tab_color': '#FFFFFF',
            'accent': '#E31937',
            'success': '#138808',
            'warning': '#FFD700',
            'error': '#E31937',
            'card_bg': '#1E1E1E',
            'border': '#2D2D2D'
        }
    else:
        return {
            'background': '#FFFFFF',
            'text': '#000000',
            'primary': '#138808',
            'secondary': '#FFD700',
            'tab_color': '#FFFFFF',
            'accent': '#E31937',
            'success': '#138808',
            'warning': '#FFD700',
            'error': '#E31937',
            'card_bg': '#F8F9FA',
            'border': '#DADCE0'
        }

# --- Theme Management ---
if 'theme' not in st.session_state:
    query_params = st.query_params
    if 'theme' in query_params:
        theme_param = query_params['theme']
        if theme_param.lower() in ['light', 'dark']:
            st.session_state.theme = theme_param.lower()
        else:
            st.session_state.theme = 'light'
    else:
        st.session_state.theme = 'light'
    st.session_state.theme_initialized = False

colors = get_theme_colors()

# --- Custom CSS ---
st.markdown(f"""
<style>
    .main-header-container {{
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 999;
        background-color: {colors['card_bg']};
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        padding: 10px 0;
        border-bottom: 1px solid {colors['border']};
    }}
    .stApp {{
        margin-top: 75px !important;
    }}
    .main-header-card {{
        max-width: 1400px;
        margin: 0 auto;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 20px;
    }}
    .main-header-card .title {{
        font-size: 1.5rem;
        color: {colors['primary']};
        margin: 0;
        font-weight: 900;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.1);
    }}
    .main-header-card img {{
        height: 45px;
        margin-right: 15px;
    }}
    .stApp > header {{
        display: none !important;
    }}
    .main {{
        background-color: {colors['background']};
        color: {colors['text']};
        padding-top: 1.5px;
    }}
    .header-text {{
        color: {colors['primary']};
        font-weight: 700;
        font-size: 1.5em;
        margin: 5px 0 8px 0;
        padding-bottom: 5px;
        border-bottom: 2px solid {colors['primary']};
    }}
    .stMetric {{
        background-color: {colors['card_bg']};
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border: 1px solid {colors['border']};
        transition: transform 0.2s;
        margin: 10px 0;
    }}
    .stMetric:hover {{
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }}
    .stPlotlyChart {{
        border-radius: 18px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        background-color: {colors['card_bg']};
        padding: 20px;
        border: 1px solid {colors['border']};
        margin: 18px 0;
        overflow: hidden;
    }}
    .highlight {{
        background-color: {colors['card_bg']};
        padding: 25px;
        border-radius: 15px;
        margin: 20px 0;
        border: 1px solid {colors['border']};
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }}
    .highlight h4 {{
        color: {colors['primary']};
        margin-bottom: 15px;
        font-size: 1.2em;
    }}
    .highlight ul {{
        list-style-type: none;
        padding-left: 0;
    }}
    .highlight li {{
        margin: 10px 0;
        padding: 10px;
        background-color: {colors['background']};
        border-radius: 8px;
        border: 1px solid {colors['border']};
    }}
    .highlight li strong {{
        color: {colors['accent']};
    }}
    .metric-value {{
        font-size: 2em;
        font-weight: 700;
        color: {colors['primary']};
        margin-bottom: 5px;
    }}
    .metric-label {{
        font-size: 1.1em;
        color: {colors['text']};
        opacity: 0.8;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        padding: 0 10px;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 50px;
        white-space: pre-wrap;
        background-color: {colors['card_bg']};
        border-radius: 10px 10px 0
                10px 0 0;
        gap: 1px;
        padding: 10px 20px;
        margin: 0 5px;
        border: 1px solid {colors['border']};
        transition: all 0.3s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        background-color: {colors['background']};
        transform: translateY(-2px);
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {colors['primary']};
        color: #FFFFFF !important;
        font-weight: 600;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }}
    .stTabs [aria-selected="true"] span, .stTabs [aria-selected="true"] div, .stTabs [aria-selected="true"] * {{
        color: #FFFFFF !important;
    }}
    .stTabs [data-baseweb="tab-panel"] {{
        padding: 20px 0;
    }}
    .stSidebar {{
        background-color: {colors['card_bg']};
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0 10px 10px;
        border: 1px solid {colors['border']};
    }}
    .stSidebar .sidebar-content {{
        background-color: {colors['card_bg']};
    }}
    .stSidebar [data-testid="stSidebarNav"] {{
        margin-top: 1.5px !important;
    }}
    .stSidebar .sidebar-header {{
        margin-top: 0;
        padding-top: 0;
    }}
    .stButton button {{
        background-color: {colors['primary']};
        color: {colors['background']};
        border-radius: 10px;
        padding: 10px 20px;
        border: none;
        transition: all 0.3s ease;
    }}
    .stButton button:hover {{
        background-color: {colors['accent']};
        transform: translateY(-2px);
    }}
    .stSelectbox, .stMultiselect {{
        background-color: {colors['card_bg']};
        border-radius: 10px;
        border: 1px solid {colors['border']};
    }}
    .stSlider {{
        background-color: {colors['card_bg']};
        padding: 10px;
        border-radius: 10px;
        border: 1px solid {colors['border']};
    }}
    .stSidebar [data-testid="stSidebarContent"] {{
        padding-right: 0 !important;
    }}
    .main .block-container [data-testid="stVerticalBlock"] {{
        padding-left: 0 !important;
    }}
    .main .block-container {{
        padding-top: 1px !important;
        padding-left: 1px !important;
        max-width: 100% !important;
    }}
    [data-testid="stDataFrame"] {{
        background-color: {colors['card_bg']} !important;
        border: 1px solid {colors['border']} !important;
        border-radius: 15px !important;
        padding: 20px !important;
        margin: 18px 0 !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
        overflow: auto !important;
    }}
    [data-testid="stDataFrame"] table {{
        width: 100% !important;
        border-collapse: collapse !important;
        border: 1px solid {colors['border']} !important;
    }}
    [data-testid="stDataFrame"] thead tr th {{
        background-color: {colors['card_bg']} !important;
        color: {colors['text']} !important;
        font-weight: 600 !important;
        padding: 12px 15px !important;
        text-align: center !important;
        border: 1px solid {colors['border']} !important;
        position: sticky !important;
        top: 0 !important;
        z-index: 10 !important;
    }}
    [data-testid="stDataFrame"] tbody tr td {{
        background-color: {colors['card_bg']} !important;
        color: {colors['text']} !important;
        padding: 10px 15px !important;
        border: 1px solid {colors['border']} !important;
    }}
    [data-testid="stDataFrame"] tbody tr:hover td {{
        background-color: {colors['background']} !important;
        filter: brightness(0.95);
        transition: all 0.2s ease;
    }}
    [data-testid="stDataFrame"]::-webkit-scrollbar {{
        width: 8px !important;
        height: 8px !important;
    }}
    [data-testid="stDataFrame"]::-webkit-scrollbar-track {{
        background: {colors['card_bg']} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stDataFrame"]::-webkit-scrollbar-thumb {{
        background: {colors['primary']} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stDataFrame"]::-webkit-scrollbar-thumb:hover {{
        background: {colors['primary']} !important;
        opacity: 0.8;
    }}
    .stDataFrame .dataframe th {{
        background-color: {colors['card_bg']} !important;
        color: {colors['text']} !important;
        border: 1px solid {colors['border']} !important;
    }}
    .stDataFrame .dataframe td {{
        background-color: {colors['card_bg']} !important;
        color: {colors['text']} !important;
        border: 1px solid {colors['border']} !important;
    }}
    h4 {{
        color: {colors['primary']} !important;
        font-weight: 600 !important;
        margin-bottom: 15px !important;
    }}
    .smart-insights-header, .summary-header {{
        color: {colors['primary']} !important;
        font-weight: 700 !important;
        font-size: 1.2em !important;
        margin-bottom: 15px !important;
        padding-bottom: 5px !important;
        border-bottom: 2px solid {colors['primary']} !important;
    }}
</style>

<!-- Main header container -->
<div class="main-header-container">
    <div class="main-header-card">
        <img src="https://ipass.telangana.gov.in/viewpdf.aspx?filepathnew=D:/TS-iPASSFinal/images/logo.jpg" alt="Telangana Logo">
        <div class="title">TS-iPASS Analytics Dashboard</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Load Data with Progress Indicator ---
with st.spinner('Loading and optimizing TS-iPASS data...'):
    df = load_data()

if df.empty:
    st.error("No data loaded. Please check the CSV file path and format.")
    st.stop()

# --- Sidebar Filters ---
st.sidebar.header("🔍 Smart Filters")

with st.sidebar:
    theme_selection = st.radio(
        "Choose Theme",
        ('Light', 'Dark'),
        index=0 if st.session_state.theme == 'light' else 1,
        key='theme_selector'
    )
    
    new_theme = 'light' if theme_selection == 'Light' else 'dark'
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.session_state.theme_initialized = True
        st.query_params['theme'] = new_theme
        st.session_state.css_refresh = True
        st.rerun()

    # Year Filter
    if 'year' in df.columns and not df['year'].empty:
        min_year = int(df['year'].min())
        max_year = int(df['year'].max())
        selected_years = st.sidebar.slider(
            "Select Year Range",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year)
        )
    else:
        selected_years = (None, None)

    # District Filter
    district_options = ['All'] + sorted(df['district_name'].cat.categories.tolist()) if 'district_name' in df.columns else ['All']
    selected_districts = st.sidebar.multiselect("Select Districts", district_options, default=['All'])

    # Sector Filter
    sector_options = ['All'] + sorted(df['sector'].cat.categories.tolist()) if 'sector' in df.columns else ['All']
    selected_sectors = st.sidebar.multiselect("Select Sectors", sector_options, default=['All'])

    # Progress Status Filter
    progress_options = ['All'] + sorted(df['progress_of_implementation'].cat.categories.tolist()) if 'progress_of_implementation' in df.columns else ['All']
    selected_progress = st.sidebar.multiselect("Select Progress Status", progress_options, default=['All'])

# --- Force CSS Refresh on Theme Change ---
if st.session_state.get('css_refresh', False):
    st.session_state.css_refresh = False
    time.sleep(0.1)

# --- Dynamic CSS Injection for Theme ---
def inject_theme_css():
    colors = get_theme_colors()
    css_id = f"theme-css-{st.session_state.get('theme', 'light')}-{int(time.time())}"
    
    base_css = """
    <style>
        .stMetric { border-radius: 15px; padding: 20px; transition: transform 0.2s; margin: 10px 0; }
        .stPlotlyChart { border-radius: 15px; padding: 20px; margin: 15px 0; }
    </style>
    """
    
    theme_css = f"""
    <style id="{css_id}">
        .main {{ background-color: {colors['background']} !important; color: {colors['text']} !important; }}
        .stMetric {{ background-color: {colors['card_bg']} !important; border: 1px solid {colors['border']} !important; box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important; }}
        body, p, h1, h2, h3, h4, h5, h6, div, span {{ color: {colors['text']} !important; }}
        .title, .header-text {{ color: {colors['primary']} !important; }}
        .stPlotlyChart {{ background-color: {colors['card_bg']} !important; border: 1px solid {colors['border']} !important; }}
        .stApp {{ background-color: {colors['background']} !important; }}
        .main .block-container {{ background-color: {colors['background']} !important; }}
        * {{ transition: background-color 0.3s ease, color 0.3s ease !important; }}
        .stMarkdown, .stText, .stDataFrame, .stPlotlyChart, .stMetric {{ background-color: {colors['card_bg']} !important; color: {colors['text']} !important; }}
        .stSidebar {{ background-color: {colors['card_bg']} !important; }}
        .stSidebar .stSelectbox, .stSidebar .stMultiselect {{ background-color: {colors['card_bg']} !important; border: 1px solid {colors['border']} !important; border-radius: 10px !important; color: {colors['text']} !important; }}
        .stSidebar [data-baseweb="select"] {{ background-color: {colors['card_bg']} !important; border: 1px solid {colors['border']} !important; color: {colors['text']} !important; }}
        .stSidebar [data-baseweb="option"] {{ background-color: {colors['card_bg']} !important; color: {colors['text']} !important; }}
        .stSidebar [data-baseweb="option"]:hover {{ background-color: {colors['background']} !important; color: {colors['text']} !important; }}
        .stSidebar [data-baseweb="popover"] {{ background-color: {colors['card_bg']} !important; border: 1px solid {colors['border']} !important; color: {colors['text']} !important; }}
        .stSidebar .stSlider {{ background-color: {colors['card_bg']} !important; border: 1px solid {colors['border']} !important; border-radius: 10px !important; padding: 10px !important; }}
        .stSidebar .stRadio {{ background-color: {colors['card_bg']} !important; color: {colors['text']} !important; }}
        .stSidebar .stRadio [data-baseweb="radio"] {{ color: {colors['primary']} !important; }}
        .stSidebar .sidebar-header {{ color: {colors['primary']} !important; font-weight: 600 !important; }}
        .stSidebar label {{ color: {colors['text']} !important; font-weight: 500 !important; }}
        .main p, .main h1, .main h2, .main h3, .main h4, .main h5, .main h6, .main span, .main label {{ color: {colors['text']} !important; }}
    </style>
    """
    
    st.markdown(base_css + theme_css, unsafe_allow_html=True)

inject_theme_css()

# --- Plot Styling Function ---
def apply_plot_theme(fig):
    colors = get_theme_colors()
    
    fig.update_layout(
        paper_bgcolor=colors['card_bg'],
        plot_bgcolor=colors['card_bg'],
        font=dict(color=colors['text']),
        title_font=dict(color=colors['primary']),
        xaxis=dict(
            gridcolor=colors['border'],
            linecolor=colors['border'],
            tickfont=dict(color=colors['text'])
        ),
        yaxis=dict(
            gridcolor=colors['border'],
            linecolor=colors['border'],
            tickfont=dict(color=colors['text'])
        ),
        legend=dict(
            bgcolor=colors['card_bg'],
            font=dict(color=colors['text'])
        ),
        margin=dict(t=50, l=50, r=50, b=50),
        hovermode='x unified',
        hoverlabel=dict(
            bgcolor=colors['card_bg'],
            font=dict(color=colors['text'])
        )
    )
    return fig

def update_plot_style(fig):
    """Update plot styling based on theme"""
    fig.update_layout(
        paper_bgcolor=colors['card_bg'],
        plot_bgcolor=colors['card_bg'],
        font=dict(color=colors['text']),
        title=dict(
            font=dict(
                color=colors['primary'],
                size=20
            ),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            gridcolor=colors['border'],
            zerolinecolor=colors['border'],
            tickfont=dict(color=colors['text']),
            title_font=dict(color=colors['text'])
        ),
        yaxis=dict(
            gridcolor=colors['border'],
            zerolinecolor=colors['border'],
            tickfont=dict(color=colors['text']),
            title_font=dict(color=colors['text'])
        ),
        legend=dict(
            bgcolor=colors['card_bg'],
            bordercolor=colors['border'],
            borderwidth=1,
            font=dict(color=colors['text'])
        ),
        margin=dict(t=50, l=50, r=50, b=50),
        hovermode='x unified',
        hoverlabel=dict(
            bgcolor=colors['card_bg'],
            font=dict(color=colors['text'])
        )
    )
    return fig

# --- Apply Filters ---
filtered_df = df.copy()

if 'year' in filtered_df.columns and selected_years[0] is not None:
    filtered_df = filtered_df[(filtered_df['year'] >= selected_years[0]) & 
                              (filtered_df['year'] <= selected_years[1])]

if 'district_name' in filtered_df.columns and 'All' not in selected_districts:
    filtered_df = filtered_df[filtered_df['district_name'].isin(selected_districts)]

if 'sector' in filtered_df.columns and 'All' not in selected_sectors:
    filtered_df = filtered_df[filtered_df['sector'].isin(selected_sectors)]

if 'progress_of_implementation' in filtered_df.columns and 'All' not in selected_progress:
    filtered_df = filtered_df[filtered_df['progress_of_implementation'].isin(selected_progress)]

if filtered_df.empty:
    st.warning("No data available for the selected filters. Please adjust your filter selections.")
    st.stop()

# --- Key Metrics ---
st.markdown('<div class="header-text">📊 Key Metrics</div>', unsafe_allow_html=True)

total_applications = len(filtered_df)
total_investment = filtered_df['investment'].sum()
total_jobs = filtered_df['number_of_employees'].sum()
avg_investment = filtered_df['investment'].mean() if len(filtered_df) > 0 else 0
top_sector = filtered_df['sector'].mode()[0] if 'sector' in filtered_df.columns and not filtered_df['sector'].mode().empty else 'N/A'
top_district = filtered_df['district_name'].mode()[0] if 'district_name' in filtered_df.columns and not filtered_df['district_name'].mode().empty else 'N/A'

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-value">{total_applications:,}</div>
        <div class="metric-label">Total Applications</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-value">₹{total_investment:,.2f} Cr</div>
        <div class="metric-label">Total Investment</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-value">{total_jobs:,}</div>
        <div class="metric-label">Total Jobs</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-value">₹{avg_investment:,.2f} Cr</div>
        <div class="metric-label">Avg Investment</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-value">{top_sector}</div>
        <div class="metric-label">Top Sector</div>
    </div>
    """, unsafe_allow_html=True)
    # --- Trends & Time-Based Insights ---
st.markdown('<div class="header-text">📈 Trends & Time-Based Insights</div>', unsafe_allow_html=True)

trend_tab1, trend_tab2, trend_tab3 = st.tabs(["Cumulative Applications", "Investment Growth", "Job Creation"])

with trend_tab1:
    if 'month_year' in filtered_df.columns and not filtered_df.empty:
        monthly_apps = filtered_df.groupby('month_year', observed=False).size().reset_index(name='applications')
        if not monthly_apps.empty:
            monthly_apps['cumulative'] = monthly_apps['applications'].cumsum()
            fig_cumulative = px.line(monthly_apps, x='month_year', y='cumulative', 
                                     title='Cumulative Applications Over Time',
                                     markers=True)
            fig_cumulative.update_layout(xaxis_title="Month-Year", yaxis_title="Cumulative Applications")
            fig_cumulative = update_plot_style(fig_cumulative)
            st.plotly_chart(fig_cumulative, use_container_width=True)
        else:
            st.warning("No data available for cumulative applications.")
    else:
        st.warning("No suitable data for cumulative applications.")

with trend_tab2:
    if 'year' in filtered_df.columns and not filtered_df.empty:
        yearly_investment = filtered_df.groupby('year', observed=False)['investment'].sum().reset_index()
        if not yearly_investment.empty:
            fig_investment = px.line(yearly_investment, x='year', y='investment', 
                                     title='Investment Growth Trend',
                                     markers=True)
            fig_investment.update_layout(xaxis_title="Year", yaxis_title="Total Investment (Cr)")
            fig_investment = update_plot_style(fig_investment)
            st.plotly_chart(fig_investment, use_container_width=True)
        else:
            st.warning("No data available for investment growth.")
    else:
        st.warning("No suitable data for investment growth.")

with trend_tab3:
    if 'year' in filtered_df.columns and not filtered_df.empty:
        yearly_jobs = filtered_df.groupby('year', observed=False)['number_of_employees'].sum().reset_index()
        if not yearly_jobs.empty:
            fig_jobs = px.line(yearly_jobs, x='year', y='number_of_employees', 
                               title='Job Creation Trend',
                               markers=True)
            fig_jobs.update_layout(xaxis_title="Year", yaxis_title="Total Jobs Created")
            fig_jobs = update_plot_style(fig_jobs)
            st.plotly_chart(fig_jobs, use_container_width=True)
        else:
            st.warning("No data available for job creation.")
    else:
        st.warning("No suitable data for job creation.")

# --- Geographic Analysis ---
st.markdown('<div class="header-text">🗺️ Geographic Analysis</div>', unsafe_allow_html=True)

geo_tab1, geo_tab2, geo_tab3 = st.tabs(["Applications by District (Map)", "Top 10 Districts by Investment", "Avg Investment per Application"])

with geo_tab1:
    if 'district_name' in filtered_df.columns and 'investment' in filtered_df.columns and not filtered_df.empty:
        district_apps = filtered_df.groupby('district_name', observed=False).size().reset_index(name='applications')
        if not district_apps.empty:
            # For choropleth, use a simple bar for now; in production, load Telangana geojson
            fig_map = px.bar(district_apps, x='district_name', y='applications',
                             title='Applications by District',
                             color='applications')
            fig_map.update_layout(xaxis_title="District", yaxis_title="Number of Applications")
            fig_map = update_plot_style(fig_map)
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.warning("No data available for district applications.")
    else:
        st.warning("No suitable data for geographic analysis.")

with geo_tab2:
    if 'district_name' in filtered_df.columns and 'investment' in filtered_df.columns and not filtered_df.empty:
        district_investment = filtered_df.groupby('district_name', observed=False)['investment'].sum().reset_index().sort_values('investment', ascending=False).head(10)
        if not district_investment.empty:
            fig_top_districts = px.bar(district_investment, x='investment', y='district_name',
                                       title='Top 10 Districts by Investment',
                                       orientation='h',
                                       color='investment')
            fig_top_districts.update_layout(xaxis_title="Total Investment (Cr)", yaxis_title="District")
            fig_top_districts = update_plot_style(fig_top_districts)
            st.plotly_chart(fig_top_districts, use_container_width=True)
        else:
            st.warning("No data available for top districts.")
    else:
        st.warning("No suitable data for top districts.")

with geo_tab3:
    if 'district_name' in filtered_df.columns and 'investment' in filtered_df.columns and not filtered_df.empty:
        district_avg = filtered_df.groupby('district_name', observed=False)['investment'].mean().reset_index().sort_values('investment', ascending=False)
        if not district_avg.empty:
            fig_avg_invest = px.bar(district_avg, x='investment', y='district_name',
                                    title='Average Investment per Application by District',
                                    orientation='h',
                                    color='investment')
            fig_avg_invest.update_layout(xaxis_title="Average Investment (Cr)", yaxis_title="District")
            fig_avg_invest = update_plot_style(fig_avg_invest)
            st.plotly_chart(fig_avg_invest, use_container_width=True)
        else:
            st.warning("No data available for average investment.")
    else:
        st.warning("No suitable data for average investment.")

# --- Sectoral Analysis ---
st.markdown('<div class="header-text">🏭 Sectoral Analysis</div>', unsafe_allow_html=True)

sector_tab1, sector_tab2, sector_tab3 = st.tabs(["Sector-wise Applications", "Sector-wise Investment", "Sector-wise Job Creation"])

with sector_tab1:
    if 'sector' in filtered_df.columns and not filtered_df.empty:
        sector_apps = filtered_df['sector'].value_counts().reset_index()
        sector_apps.columns = ['sector', 'applications']
        if not sector_apps.empty:
            fig_sector_apps = px.bar(sector_apps, x='sector', y='applications',
                                     title='Sector-wise Total Applications',
                                     color='applications')
            fig_sector_apps.update_layout(xaxis_title="Sector", yaxis_title="Number of Applications")
            fig_sector_apps = update_plot_style(fig_sector_apps)
            st.plotly_chart(fig_sector_apps, use_container_width=True)
        else:
            st.warning("No data available for sector applications.")
    else:
        st.warning("No suitable data for sectoral analysis.")

with sector_tab2:
    if 'sector' in filtered_df.columns and 'investment' in filtered_df.columns and not filtered_df.empty:
        sector_investment = filtered_df.groupby('sector', observed=False)['investment'].sum().reset_index()
        if not sector_investment.empty:
            fig_sector_invest = px.treemap(sector_investment, path=['sector'], values='investment',
                                            title='Sector-wise Investment (Treemap)',
                                            color='investment')
            fig_sector_invest.update_layout(title_x=0.5)
            fig_sector_invest = update_plot_style(fig_sector_invest)
            st.plotly_chart(fig_sector_invest, use_container_width=True)
        else:
            st.warning("No data available for sector investment.")
    else:
        st.warning("No suitable data for sector investment.")

with sector_tab3:
    if 'sector' in filtered_df.columns and 'number_of_employees' in filtered_df.columns and not filtered_df.empty:
        sector_jobs = filtered_df.groupby('sector', observed=False)['number_of_employees'].sum().reset_index()
        if not sector_jobs.empty:
            fig_sector_jobs = px.bar(sector_jobs, x='sector', y='number_of_employees',
                                     title='Sector-wise Job Creation',
                                     color='number_of_employees')
            fig_sector_jobs.update_layout(xaxis_title="Sector", yaxis_title="Total Jobs Created")
            fig_sector_jobs = update_plot_style(fig_sector_jobs)
            st.plotly_chart(fig_sector_jobs, use_container_width=True)
        else:
            st.warning("No data available for sector jobs.")
    else:
        st.warning("No suitable data for sector jobs.")

# --- Implementation & Progress Insights ---
st.markdown('<div class="header-text">⚙️ Implementation & Progress Insights</div>', unsafe_allow_html=True)

progress_tab1, progress_tab2 = st.tabs(["Progress Status Distribution", "Status by Sector"])

with progress_tab1:
    if 'progress_of_implementation' in filtered_df.columns and not filtered_df.empty:
        progress_dist = filtered_df['progress_of_implementation'].value_counts().reset_index()
        progress_dist.columns = ['status', 'count']
        if not progress_dist.empty:
            fig_progress_pie = px.pie(progress_dist, values='count', names='status',
                                      title='Progress of Implementation Status',
                                      hole=0.3)
            fig_progress_pie = update_plot_style(fig_progress_pie)
            st.plotly_chart(fig_progress_pie, use_container_width=True)
        else:
            st.warning("No data available for progress distribution.")
    else:
        st.warning("No suitable data for progress insights.")

with progress_tab2:
    if 'progress_of_implementation' in filtered_df.columns and 'sector' in filtered_df.columns and not filtered_df.empty:
        progress_sector = filtered_df.groupby(['sector', 'progress_of_implementation'], observed=False).size().reset_index(name='count')
        if not progress_sector.empty:
            fig_progress_stacked = px.bar(progress_sector, x='sector', y='count',
                                          color='progress_of_implementation',
                                          title='Implementation Status by Sector',
                                          barmode='stack')
            fig_progress_stacked.update_layout(xaxis_title="Sector", yaxis_title="Number of Applications")
            fig_progress_stacked = update_plot_style(fig_progress_stacked)
            st.plotly_chart(fig_progress_stacked, use_container_width=True)
        else:
            st.warning("No data available for progress by sector.")
    else:
        st.warning("No suitable data for progress by sector.")

# --- Efficiency & Ratio Metrics ---
st.markdown('<div class="header-text">💰 Efficiency & Ratio Metrics</div>', unsafe_allow_html=True)

efficiency_tab1, efficiency_tab2 = st.tabs(["Investment per Job Ratio by Sector", "Applications Approved vs Pending"])

with efficiency_tab1:
    if 'sector' in filtered_df.columns and 'investment_per_job' in filtered_df.columns and not filtered_df.empty:
        sector_ratio = filtered_df.groupby('sector', observed=False)['investment_per_job'].mean().reset_index()
        if not sector_ratio.empty:
            fig_ratio = px.bar(sector_ratio, x='sector', y='investment_per_job',
                               title='Investment per Job Ratio by Sector',
                               color='investment_per_job')
            fig_ratio.update_layout(xaxis_title="Sector", yaxis_title="Avg Investment per Job (Cr)")
            fig_ratio = update_plot_style(fig_ratio)
            st.plotly_chart(fig_ratio, use_container_width=True)
        else:
            st.warning("No data available for investment per job ratio.")
    else:
        st.warning("No suitable data for efficiency metrics.")

with efficiency_tab2:
    if 'approval_status' in filtered_df.columns and not filtered_df.empty:
        approval_dist = filtered_df['approval_status'].value_counts().reset_index()
        approval_dist.columns = ['status', 'count']
        if not approval_dist.empty:
            fig_approval = px.pie(approval_dist, values='count', names='status',
                                  title='Applications Approved vs Pending',
                                  hole=0.4)
            fig_approval = update_plot_style(fig_approval)
            st.plotly_chart(fig_approval, use_container_width=True)
        else:
            st.warning("No data available for approval status.")
    else:
        st.warning("No suitable data for approval status.")

# --- Smart Insights ---
st.markdown('<div class="header-text">💡 Smart Insights</div>', unsafe_allow_html=True)

if not filtered_df.empty:
    total_applications = len(filtered_df)
    total_investment = filtered_df['investment'].sum()
    total_jobs = filtered_df['number_of_employees'].sum()
    avg_jobs_per_app = total_jobs / total_applications if total_applications > 0 else 0
    top_sector_jobs = filtered_df.loc[filtered_df['sector'] == top_sector, 'number_of_employees'].sum() if 'sector' in filtered_df.columns else 0
    top_district_invest = filtered_df.loc[filtered_df['district_name'] == top_district, 'investment'].sum() if 'district_name' in filtered_df.columns else 0
    
    insights = f"""
    <div class="highlight">
        <h4>🔍 Key Findings for TS-iPASS Data</h4>
        <ul>
            <li>📊 Total <strong>{total_applications:,}</strong> applications analyzed with <strong>₹{total_investment:,.2f} Cr</strong> in sanctioned investment</li>
            <li>💼 Generated <strong>{total_jobs:,}</strong> jobs, averaging <strong>{avg_jobs_per_app:.1f}</strong> jobs per application</li>
            <li>🏭 <strong>{top_sector}</strong> leads with highest applications and <strong>{top_sector_jobs:,}</strong> jobs created</li>
            <li>🗺️ <strong>{top_district}</strong> district attracts maximum investment at <strong>₹{top_district_invest:,.2f} Cr</strong></li>
            <li>⚙️ {len(filtered_df[filtered_df['progress_of_implementation'] == 'COMMENCED OPERATIONS']):,} projects have commenced operations</li>
        </ul>
    </div>
    """
    st.markdown(insights, unsafe_allow_html=True)
else:
    st.warning("No data available for insights.")

# --- Footer ---
current_year = datetime.now().year
st.markdown(f"""
<hr>
<div style="text-align: center; color: {colors['text']}; opacity: 0.7; padding: 20px;">
    <p>TS-iPASS Analytics Dashboard • Powered By <strong><u>Data Lead, Aumtech.io</u></strong> © {current_year}</p>
</div>
""", unsafe_allow_html=True)

# --- Main Function ---
def main():
    pass  # Streamlit handles execution

if __name__ == "__main__":
    main()
