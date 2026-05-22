import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from datetime import timedelta

# Page configuration
st.set_page_config(
    page_title="Fatality Data Analysis Dashboard",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #3498db;
    }
    .stMetric label {
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #3498db !important;
        font-size: 1.8rem !important;
        font-weight: bold !important;
    }
    .stMetric [data-testid="stMetricDelta"] {
        color: #2ecc71 !important;
    }
    h1 {
        color: #1f77b4;
        text-align: center;
    }
    h2 {
        color: #2c3e50;
        border-bottom: 2px solid #3498db;
        padding-bottom: 10px;
    }
    div[data-testid="metric-container"] {
        background-color: #2c3e50;
        border: 2px solid #3498db;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    div[data-testid="metric-container"] label {
        color: #ecf0f1 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 2rem !important;
    }
    div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
        color: #2ecc71 !important;
        font-size: 0.85rem !important;
    }
    </style>
    """, unsafe_allow_html=True)

# Load data with caching
@st.cache_data
def load_data():
    df = pd.read_csv('fatality_data.csv')
    df['event_date'] = pd.to_datetime(df['event_date'], format='%d-%m-%Y')
    df['year_month'] = df['event_date'].dt.to_period('M').astype(str)
    df['month'] = df['event_date'].dt.month
    df['day_of_week'] = df['event_date'].dt.day_name()
    return df

# Load the data
with st.spinner('Loading data...'):
    df = load_data()

# Title and header
st.markdown("<h1>Fatality Data Analysis Dashboard</h1>", unsafe_allow_html=True)
st.markdown("---")

# Sidebar filters
st.sidebar.header("Filters")
st.sidebar.markdown("Use these filters to customize your analysis")

# Year filter
years = sorted(df['year'].unique())
selected_years = st.sidebar.multiselect(
    "Select Year(s)",
    options=years,
    default=years
)

# Event type filter
event_types = sorted(df['event_type'].unique())
selected_event_types = st.sidebar.multiselect(
    "Select Event Type(s)",
    options=event_types,
    default=event_types
)

# Disorder type filter
disorder_types = sorted(df['disorder_type'].unique())
selected_disorder_types = st.sidebar.multiselect(
    "Select Disorder Type(s)",
    options=disorder_types,
    default=disorder_types
)

# Apply filters
filtered_df = df[
    (df['year'].isin(selected_years)) &
    (df['event_type'].isin(selected_event_types)) &
    (df['disorder_type'].isin(selected_disorder_types))
]

# Sidebar statistics
st.sidebar.markdown("---")
st.sidebar.markdown("### Filtered Data Statistics")
st.sidebar.metric("Total Events", f"{len(filtered_df):,}")
st.sidebar.metric("Total Fatalities", f"{filtered_df['fatalities'].sum():,}")
st.sidebar.metric("Unique Locations", f"{filtered_df['location'].nunique():,}")
st.sidebar.metric("Avg Fatalities/Event", f"{filtered_df['fatalities'].mean():.2f}")

# Main dashboard
if len(filtered_df) == 0:
    st.warning("No data available for the selected filters. Please adjust your selection.")
else:
    # Key Metrics Row
    st.markdown("<h2>Key Metrics</h2>", unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="Total Events",
            value=f"{len(filtered_df):,}",
            delta=f"{len(filtered_df) - len(df)}" if len(filtered_df) != len(df) else "All data"
        )
    
    with col2:
        st.metric(
            label="Total Fatalities",
            value=f"{filtered_df['fatalities'].sum():,}",
            delta=f"{filtered_df['fatalities'].sum() - df['fatalities'].sum()}" if len(filtered_df) != len(df) else None
        )
    
    with col3:
        max_fatal_year = filtered_df.groupby('year')['fatalities'].sum().idxmax()
        st.metric(
            label="Most Fatal Year",
            value=str(max_fatal_year),
            delta=f"{filtered_df[filtered_df['year']==max_fatal_year]['fatalities'].sum():,} deaths"
        )
    
    with col4:
        top_location = filtered_df.groupby('location')['fatalities'].sum().idxmax()
        st.metric(
            label="Most Affected Location",
            value=top_location,
            delta=f"{filtered_df[filtered_df['location']==top_location]['fatalities'].sum():,} deaths"
        )
    
    with col5:
        date_range = f"{filtered_df['event_date'].min().strftime('%Y-%m-%d')} to {filtered_df['event_date'].max().strftime('%Y-%m-%d')}"
        st.metric(
            label="Date Range",
            value=f"{(filtered_df['event_date'].max() - filtered_df['event_date'].min()).days} days",
            delta=date_range
        )
    
    st.markdown("---")
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Temporal Analysis", 
        "Geographic Analysis", 
        "Event Analysis", 
        "Comparative Analysis",
        "Predictive Analysis",
        "Data Explorer"
    ])
    
    # TAB 1: Temporal Analysis
    with tab1:
        st.markdown("<h2>Temporal Analysis</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Yearly fatalities
            yearly_fatalities = filtered_df.groupby('year')['fatalities'].sum().reset_index()
            fig1 = px.bar(
                yearly_fatalities, 
                x='year', 
                y='fatalities',
                title='Total Fatalities by Year',
                labels={'fatalities': 'Number of Fatalities', 'year': 'Year'},
                color='fatalities',
                color_continuous_scale='Reds',
                text='fatalities'
            )
            fig1.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
            fig1.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Event count by year
            yearly_events = filtered_df.groupby('year').size().reset_index(name='count')
            fig2 = px.line(
                yearly_events,
                x='year',
                y='count',
                title='Number of Events by Year',
                labels={'count': 'Number of Events', 'year': 'Year'},
                markers=True
            )
            fig2.update_traces(line=dict(width=3), marker=dict(size=10))
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)
        
        # Monthly trend
        st.markdown("### Monthly Fatalities Trend")
        monthly_fatalities = filtered_df.groupby('year_month')['fatalities'].sum().reset_index()
        fig3 = px.area(
            monthly_fatalities,
            x='year_month',
            y='fatalities',
            title='Monthly Fatalities Over Time',
            labels={'fatalities': 'Number of Fatalities', 'year_month': 'Month'},
        )
        fig3.update_layout(height=400, hovermode='x unified')
        fig3.update_traces(line=dict(color='crimson'), fillcolor='rgba(220,20,60,0.3)')
        st.plotly_chart(fig3, use_container_width=True)
        
        # Day of week analysis
        col1, col2 = st.columns(2)
        
        with col1:
            dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_data = filtered_df.groupby('day_of_week')['fatalities'].sum().reindex(dow_order).reset_index()
            fig4 = px.bar(
                dow_data,
                x='day_of_week',
                y='fatalities',
                title='Fatalities by Day of Week',
                labels={'fatalities': 'Fatalities', 'day_of_week': 'Day of Week'},
                color='fatalities',
                color_continuous_scale='Blues'
            )
            fig4.update_layout(height=350)
            st.plotly_chart(fig4, use_container_width=True)
        
        with col2:
            month_data = filtered_df.groupby('month')['fatalities'].sum().reset_index()
            month_names = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun',
                          7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
            month_data['month_name'] = month_data['month'].map(month_names)
            fig5 = px.bar(
                month_data,
                x='month_name',
                y='fatalities',
                title='Fatalities by Month',
                labels={'fatalities': 'Fatalities', 'month_name': 'Month'},
                color='fatalities',
                color_continuous_scale='Oranges'
            )
            fig5.update_layout(height=350)
            st.plotly_chart(fig5, use_container_width=True)
    
    # TAB 2: Geographic Analysis
    with tab2:
        st.markdown("<h2>Geographic Analysis</h2>", unsafe_allow_html=True)
        
        # Geographic map
        map_df = filtered_df[(filtered_df['fatalities'] > 0) & 
                             (filtered_df['latitude'].notna()) & 
                             (filtered_df['longitude'].notna())]
        location_map = map_df.groupby(['location', 'latitude', 'longitude'])['fatalities'].sum().reset_index()
        
        # Map size control
        map_size = st.slider("Adjust Map Marker Size", 1, 50, 30)
        
        fig_map = px.scatter_mapbox(
            location_map,
            lat='latitude',
            lon='longitude',
            size='fatalities',
            color='fatalities',
            hover_name='location',
            hover_data={'fatalities': True, 'latitude': False, 'longitude': False},
            title='Geographic Distribution of Fatalities',
            color_continuous_scale='Reds',
            size_max=map_size,
            zoom=5
        )
        fig_map.update_layout(mapbox_style="open-street-map", height=600)
        st.plotly_chart(fig_map, use_container_width=True)
        
        # Top locations
        st.markdown("### Top Locations by Fatalities")
        n_locations = st.slider("Number of top locations to display", 5, 50, 20)
        
        location_fatalities = filtered_df.groupby('location')['fatalities'].sum().reset_index()
        location_fatalities = location_fatalities.sort_values('fatalities', ascending=False).head(n_locations)
        
        fig_loc = px.bar(
            location_fatalities,
            y='location',
            x='fatalities',
            orientation='h',
            title=f'Top {n_locations} Locations by Fatalities',
            labels={'fatalities': 'Number of Fatalities', 'location': 'Location'},
            color='fatalities',
            color_continuous_scale='Reds',
            text='fatalities'
        )
        fig_loc.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
        fig_loc.update_layout(height=max(400, n_locations * 20), showlegend=False)
        st.plotly_chart(fig_loc, use_container_width=True)
    
    # TAB 3: Event Analysis
    with tab3:
        st.markdown("<h2>Event Analysis</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Event type distribution
            event_fatalities = filtered_df.groupby('event_type')['fatalities'].sum().reset_index()
            event_fatalities = event_fatalities.sort_values('fatalities', ascending=False)
            
            fig_event = px.pie(
                event_fatalities,
                values='fatalities',
                names='event_type',
                title='Fatalities by Event Type',
                color_discrete_sequence=px.colors.sequential.RdBu,
                hole=0.4
            )
            fig_event.update_traces(textposition='inside', textinfo='percent+label')
            fig_event.update_layout(height=400)
            st.plotly_chart(fig_event, use_container_width=True)
        
        with col2:
            # Disorder type distribution
            disorder_fatalities = filtered_df.groupby('disorder_type')['fatalities'].sum().reset_index()
            
            fig_disorder = px.pie(
                disorder_fatalities,
                values='fatalities',
                names='disorder_type',
                title='Fatalities by Disorder Type',
                color_discrete_sequence=px.colors.sequential.Oranges,
                hole=0.4
            )
            fig_disorder.update_traces(textposition='inside', textinfo='percent+label')
            fig_disorder.update_layout(height=400)
            st.plotly_chart(fig_disorder, use_container_width=True)
        
        # Sub-event type analysis
        st.markdown("### Sub-Event Type Analysis")
        n_subevents = st.slider("Number of top sub-event types to display", 5, 30, 15)
        
        sub_event_fatalities = filtered_df.groupby('sub_event_type')['fatalities'].sum().reset_index()
        sub_event_fatalities = sub_event_fatalities.sort_values('fatalities', ascending=False).head(n_subevents)
        
        fig_sub = px.bar(
            sub_event_fatalities,
            y='sub_event_type',
            x='fatalities',
            orientation='h',
            title=f'Top {n_subevents} Sub-Event Types by Fatalities',
            labels={'fatalities': 'Number of Fatalities', 'sub_event_type': 'Sub-Event Type'},
            color='fatalities',
            color_continuous_scale='Viridis',
            text='fatalities'
        )
        fig_sub.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
        fig_sub.update_layout(height=max(400, n_subevents * 20), showlegend=False)
        st.plotly_chart(fig_sub, use_container_width=True)
        
        # Event frequency
        col1, col2 = st.columns(2)
        
        with col1:
            event_counts = filtered_df.groupby('event_type').size().reset_index(name='count')
            event_counts = event_counts.sort_values('count', ascending=False)
            
            fig_freq = px.bar(
                event_counts,
                x='event_type',
                y='count',
                title='Event Frequency by Type',
                labels={'count': 'Number of Events', 'event_type': 'Event Type'},
                color='count',
                color_continuous_scale='Blues',
                text='count'
            )
            fig_freq.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
            fig_freq.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig_freq, use_container_width=True)
        
        with col2:
            # Average fatalities per event type
            avg_fatalities = filtered_df.groupby('event_type')['fatalities'].mean().reset_index()
            avg_fatalities = avg_fatalities.sort_values('fatalities', ascending=False)
            
            fig_avg = px.bar(
                avg_fatalities,
                x='event_type',
                y='fatalities',
                title='Average Fatalities per Event Type',
                labels={'fatalities': 'Avg Fatalities', 'event_type': 'Event Type'},
                color='fatalities',
                color_continuous_scale='Greens',
                text='fatalities'
            )
            fig_avg.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            fig_avg.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig_avg, use_container_width=True)
    
    # TAB 4: Comparative Analysis
    with tab4:
        st.markdown("<h2>Comparative Analysis</h2>", unsafe_allow_html=True)
        
        # Heatmap - Events by Year and Event Type
        st.markdown("### Event Frequency Heatmap")
        heatmap_data = filtered_df.groupby(['year', 'event_type']).size().reset_index(name='count')
        heatmap_pivot = heatmap_data.pivot(index='event_type', columns='year', values='count')
        
        fig_heatmap = px.imshow(
            heatmap_pivot,
            title='Event Frequency Heatmap (Year vs Event Type)',
            labels=dict(x="Year", y="Event Type", color="Count"),
            color_continuous_scale='YlOrRd',
            aspect='auto'
        )
        fig_heatmap.update_layout(height=500)
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Year-over-year comparison
        st.markdown("### Year-over-Year Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Fatalities comparison
            yearly_comparison = filtered_df.groupby(['year', 'event_type'])['fatalities'].sum().reset_index()
            
            fig_yoy = px.bar(
                yearly_comparison,
                x='year',
                y='fatalities',
                color='event_type',
                title='Fatalities by Year and Event Type',
                labels={'fatalities': 'Fatalities', 'year': 'Year', 'event_type': 'Event Type'},
                barmode='stack'
            )
            fig_yoy.update_layout(height=450)
            st.plotly_chart(fig_yoy, use_container_width=True)
        
        with col2:
            # Event count comparison
            yearly_event_comparison = filtered_df.groupby(['year', 'event_type']).size().reset_index(name='count')
            
            fig_yoy2 = px.bar(
                yearly_event_comparison,
                x='year',
                y='count',
                color='event_type',
                title='Event Count by Year and Event Type',
                labels={'count': 'Event Count', 'year': 'Year', 'event_type': 'Event Type'},
                barmode='group'
            )
            fig_yoy2.update_layout(height=450)
            st.plotly_chart(fig_yoy2, use_container_width=True)
        
        # Sunburst chart
        st.markdown("### Hierarchical View")
        sunburst_data = filtered_df.groupby(['disorder_type', 'event_type', 'sub_event_type'])['fatalities'].sum().reset_index()
        
        fig_sun = px.sunburst(
            sunburst_data,
            path=['disorder_type', 'event_type', 'sub_event_type'],
            values='fatalities',
            title='Hierarchical Distribution of Fatalities',
            color='fatalities',
            color_continuous_scale='Reds'
        )
        fig_sun.update_layout(height=600)
        st.plotly_chart(fig_sun, use_container_width=True)
    
    # TAB 5: Predictive Analysis
    with tab5:
        st.markdown("<h2>Predictive Analysis</h2>", unsafe_allow_html=True)
        
        st.info("🎯 This section uses machine learning algorithms to predict future trends, classify events, and identify high-risk locations.")
        
        # Quick Navigation
        st.markdown("### 📍 Quick Navigation")
        nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)
        with nav_col1:
            st.markdown("**🗺️ [Jump to Risk Map ↓](#interactive-risk-prediction-map)**")
        with nav_col2:
            st.markdown("**⏰ ARIMA Forecasting**")
        with nav_col3:
            st.markdown("**🎲 Event Classification**")
        with nav_col4:
            st.markdown("**🎯 Attack Probability**")
        
        st.markdown("---")
        
        # Create two main sections
        pred_col1, pred_col2 = st.columns(2)
        
        with pred_col1:
            st.markdown("### Time Series Forecasting (ARIMA)")
            st.markdown("Predict future fatalities based on historical trends")
        
        with pred_col2:
            st.markdown("### Event Classification (Random Forest)")
            st.markdown("Predict event types and fatality severity")
        
        st.markdown("---")
        
        # ARIMA Time Series Forecasting
        st.markdown("### 1. ARIMA Time Series Forecasting")
        
        with st.expander("ARIMA Model Configuration", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                forecast_days = st.slider("Forecast Period (days)", 30, 365, 90)
            with col2:
                arima_order = st.selectbox("ARIMA Order (p,d,q)", 
                                          ["(1,1,1)", "(2,1,1)", "(1,1,2)", "(2,1,2)", "(3,1,1)"],
                                          index=0)
        
        if st.button("Generate ARIMA Forecast", type="primary"):
            with st.spinner("Training ARIMA model... This may take a moment."):
                try:
                    # Prepare daily time series data
                    daily_fatalities = filtered_df.groupby(filtered_df['event_date'].dt.date)['fatalities'].sum().reset_index()
                    daily_fatalities.columns = ['date', 'fatalities']
                    daily_fatalities['date'] = pd.to_datetime(daily_fatalities['date'])
                    daily_fatalities = daily_fatalities.set_index('date').sort_index()
                    
                    # Fill missing dates with 0
                    idx = pd.date_range(daily_fatalities.index.min(), daily_fatalities.index.max())
                    daily_fatalities = daily_fatalities.reindex(idx, fill_value=0)
                    
                    # Parse ARIMA order
                    order = tuple(map(int, arima_order.strip("()").split(",")))
                    
                    # Fit ARIMA model
                    model = ARIMA(daily_fatalities['fatalities'], order=order)
                    fitted_model = model.fit()
                    
                    # Generate forecast
                    forecast = fitted_model.forecast(steps=forecast_days)
                    forecast_dates = pd.date_range(daily_fatalities.index[-1] + timedelta(days=1), 
                                                   periods=forecast_days, freq='D')
                    
                    # Create forecast dataframe
                    forecast_df = pd.DataFrame({
                        'date': forecast_dates,
                        'forecasted_fatalities': forecast.values
                    })
                    
                    # Plot results
                    fig_arima = go.Figure()
                    
                    # Historical data
                    fig_arima.add_trace(go.Scatter(
                        x=daily_fatalities.index[-365:],
                        y=daily_fatalities['fatalities'][-365:],
                        mode='lines',
                        name='Historical Data (Last Year)',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Forecast
                    fig_arima.add_trace(go.Scatter(
                        x=forecast_df['date'],
                        y=forecast_df['forecasted_fatalities'],
                        mode='lines',
                        name='Forecast',
                        line=dict(color='red', width=2, dash='dash')
                    ))
                    
                    fig_arima.update_layout(
                        title=f'ARIMA{order} Forecast: Next {forecast_days} Days',
                        xaxis_title='Date',
                        yaxis_title='Fatalities',
                        hovermode='x unified',
                        height=500
                    )
                    
                    st.plotly_chart(fig_arima, use_container_width=True)
                    
                    # Model statistics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Model Order", f"ARIMA{order}")
                    with col2:
                        st.metric("AIC Score", f"{fitted_model.aic:.2f}")
                    with col3:
                        avg_forecast = forecast_df['forecasted_fatalities'].mean()
                        st.metric("Avg Daily Forecast", f"{avg_forecast:.1f}")
                    with col4:
                        total_forecast = forecast_df['forecasted_fatalities'].sum()
                        st.metric("Total Forecasted", f"{total_forecast:.0f}")
                    
                    # Summary statistics
                    st.markdown("#### Forecast Summary")
                    summary_col1, summary_col2 = st.columns(2)
                    
                    with summary_col1:
                        st.write("**Historical Statistics (Last Year):**")
                        st.write(f"- Mean Daily Fatalities: {daily_fatalities['fatalities'][-365:].mean():.2f}")
                        st.write(f"- Max Daily Fatalities: {daily_fatalities['fatalities'][-365:].max():.0f}")
                        st.write(f"- Total Fatalities: {daily_fatalities['fatalities'][-365:].sum():.0f}")
                    
                    with summary_col2:
                        st.write("**Forecast Statistics:**")
                        st.write(f"- Mean Daily Forecast: {avg_forecast:.2f}")
                        st.write(f"- Max Forecast: {forecast_df['forecasted_fatalities'].max():.1f}")
                        st.write(f"- Min Forecast: {forecast_df['forecasted_fatalities'].min():.1f}")
                    
                    # Download forecast
                    csv_forecast = forecast_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Forecast Data",
                        data=csv_forecast,
                        file_name=f"arima_forecast_{forecast_days}days.csv",
                        mime="text/csv",
                    )
                    
                except Exception as e:
                    st.error(f"Error in ARIMA modeling: {str(e)}")
                    st.info("Try adjusting the ARIMA order or date range.")
        
        st.markdown("---")
        
        # Random Forest Classification
        st.markdown("### 2. Random Forest Classification & Prediction")
        
        with st.expander("Random Forest Model Configuration", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                prediction_type = st.radio("Prediction Type", 
                                          ["Event Type Classification", "Fatality Severity Prediction"])
            with col2:
                test_size = st.slider("Test Data Size (%)", 10, 40, 20) / 100
                n_estimators = st.slider("Number of Trees", 50, 300, 100, 50)
        
        if st.button("Train Random Forest Model", type="primary"):
            with st.spinner("Training Random Forest model..."):
                try:
                    # Prepare features
                    rf_df = filtered_df.copy()
                    
                    # Create features
                    rf_df['month'] = rf_df['event_date'].dt.month
                    rf_df['day_of_week'] = rf_df['event_date'].dt.dayofweek
                    rf_df['day_of_year'] = rf_df['event_date'].dt.dayofyear
                    
                    # Encode categorical variables
                    le_disorder = LabelEncoder()
                    le_location = LabelEncoder()
                    
                    rf_df['disorder_encoded'] = le_disorder.fit_transform(rf_df['disorder_type'])
                    rf_df['location_encoded'] = le_location.fit_transform(rf_df['location'])
                    
                    if prediction_type == "Event Type Classification":
                        # Classification task
                        le_target = LabelEncoder()
                        rf_df['target'] = le_target.fit_transform(rf_df['event_type'])
                        
                        # Features
                        features = ['year', 'month', 'day_of_week', 'day_of_year', 
                                  'disorder_encoded', 'location_encoded', 'geo_precision', 'fatalities']
                        X = rf_df[features]
                        y = rf_df['target']
                        
                        # Split data
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=42
                        )
                        
                        # Train model
                        rf_model = RandomForestClassifier(
                            n_estimators=n_estimators, 
                            random_state=42,
                            max_depth=10,
                            n_jobs=-1
                        )
                        rf_model.fit(X_train, y_train)
                        
                        # Predictions
                        y_pred = rf_model.predict(X_test)
                        accuracy = accuracy_score(y_test, y_pred)
                        
                        # Display results
                        st.success(f"Model trained successfully! Accuracy: {accuracy*100:.2f}%")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Model Accuracy", f"{accuracy*100:.2f}%")
                        with col2:
                            st.metric("Training Samples", f"{len(X_train):,}")
                        with col3:
                            st.metric("Test Samples", f"{len(X_test):,}")
                        
                        # Feature importance
                        st.markdown("#### Feature Importance")
                        importance_df = pd.DataFrame({
                            'Feature': features,
                            'Importance': rf_model.feature_importances_
                        }).sort_values('Importance', ascending=False)
                        
                        fig_importance = px.bar(
                            importance_df,
                            x='Importance',
                            y='Feature',
                            orientation='h',
                            title='Feature Importance in Event Type Prediction',
                            color='Importance',
                            color_continuous_scale='Viridis'
                        )
                        fig_importance.update_layout(height=400)
                        st.plotly_chart(fig_importance, use_container_width=True)
                        
                        # Classification report
                        st.markdown("#### Classification Performance")
                        report = classification_report(y_test, y_pred, 
                                                      target_names=le_target.classes_, 
                                                      output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)
                        
                        # Confusion Matrix
                        from sklearn.metrics import confusion_matrix
                        cm = confusion_matrix(y_test, y_pred)
                        
                        fig_cm = px.imshow(
                            cm,
                            labels=dict(x="Predicted", y="Actual", color="Count"),
                            x=le_target.classes_,
                            y=le_target.classes_,
                            title="Confusion Matrix",
                            color_continuous_scale='Blues',
                            text_auto=True
                        )
                        fig_cm.update_layout(height=500)
                        st.plotly_chart(fig_cm, use_container_width=True)
                        
                    else:
                        # Regression task - Predict fatality count
                        # Create severity categories
                        rf_df['severity'] = pd.cut(rf_df['fatalities'], 
                                                   bins=[-1, 0, 5, 20, 1000],
                                                   labels=['No Casualties', 'Low', 'Medium', 'High'])
                        
                        # Remove rows with no severity
                        rf_df = rf_df.dropna(subset=['severity'])
                        
                        le_event = LabelEncoder()
                        rf_df['event_encoded'] = le_event.fit_transform(rf_df['event_type'])
                        
                        # Features
                        features = ['year', 'month', 'day_of_week', 'day_of_year',
                                  'disorder_encoded', 'event_encoded', 'location_encoded', 'geo_precision']
                        X = rf_df[features]
                        y = rf_df['fatalities']
                        
                        # Split data
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=42
                        )
                        
                        # Train model
                        rf_model = RandomForestRegressor(
                            n_estimators=n_estimators,
                            random_state=42,
                            max_depth=10,
                            n_jobs=-1
                        )
                        rf_model.fit(X_train, y_train)
                        
                        # Predictions
                        y_pred = rf_model.predict(X_test)
                        mse = mean_squared_error(y_test, y_pred)
                        rmse = np.sqrt(mse)
                        r2 = r2_score(y_test, y_pred)
                        
                        # Display results
                        st.success(f"Model trained successfully! R² Score: {r2:.4f}")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("R² Score", f"{r2:.4f}")
                        with col2:
                            st.metric("RMSE", f"{rmse:.2f}")
                        with col3:
                            st.metric("Training Samples", f"{len(X_train):,}")
                        with col4:
                            st.metric("Test Samples", f"{len(X_test):,}")
                        
                        # Feature importance
                        st.markdown("#### Feature Importance")
                        importance_df = pd.DataFrame({
                            'Feature': features,
                            'Importance': rf_model.feature_importances_
                        }).sort_values('Importance', ascending=False)
                        
                        fig_importance = px.bar(
                            importance_df,
                            x='Importance',
                            y='Feature',
                            orientation='h',
                            title='Feature Importance in Fatality Prediction',
                            color='Importance',
                            color_continuous_scale='Reds'
                        )
                        fig_importance.update_layout(height=400)
                        st.plotly_chart(fig_importance, use_container_width=True)
                        
                        # Actual vs Predicted
                        st.markdown("#### Actual vs Predicted Fatalities")
                        comparison_df = pd.DataFrame({
                            'Actual': y_test[:500],
                            'Predicted': y_pred[:500]
                        })
                        
                        fig_scatter = px.scatter(
                            comparison_df,
                            x='Actual',
                            y='Predicted',
                            title='Actual vs Predicted Fatalities (Sample of 500)',
                            trendline='ols',
                            opacity=0.6
                        )
                        fig_scatter.add_trace(go.Scatter(
                            x=[0, comparison_df['Actual'].max()],
                            y=[0, comparison_df['Actual'].max()],
                            mode='lines',
                            name='Perfect Prediction',
                            line=dict(color='red', dash='dash')
                        ))
                        fig_scatter.update_layout(height=500)
                        st.plotly_chart(fig_scatter, use_container_width=True)
                        
                        # Prediction distribution
                        st.markdown("#### Prediction Distribution")
                        fig_dist = go.Figure()
                        fig_dist.add_trace(go.Histogram(x=y_test, name='Actual', opacity=0.7, marker_color='blue', nbinsx=30))
                        fig_dist.add_trace(go.Histogram(x=y_pred, name='Predicted', opacity=0.7, marker_color='red', nbinsx=30))
                        fig_dist.update_layout(
                            title='Distribution of Actual vs Predicted Fatalities',
                            xaxis_title='Fatalities',
                            yaxis_title='Frequency',
                            barmode='overlay',
                            height=400
                        )
                        st.plotly_chart(fig_dist, use_container_width=True)
                        
                        # Error Analysis
                        st.markdown("#### Prediction Error Analysis")
                        error_df = pd.DataFrame({
                            'Actual': y_test[:1000],
                            'Predicted': y_pred[:1000],
                            'Error': y_test[:1000] - y_pred[:1000],
                            'Absolute_Error': np.abs(y_test[:1000] - y_pred[:1000])
                        })
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            fig_error = px.histogram(
                                error_df,
                                x='Error',
                                title='Prediction Error Distribution',
                                labels={'Error': 'Prediction Error (Actual - Predicted)'},
                                color_discrete_sequence=['purple'],
                                nbins=40
                            )
                            fig_error.update_layout(height=350)
                            st.plotly_chart(fig_error, use_container_width=True)
                        
                        with col2:
                            # Show sample predictions
                            st.markdown("**Sample Predictions:**")
                            sample_pred = error_df.head(10)[['Actual', 'Predicted', 'Absolute_Error']]
                            sample_pred['Accuracy'] = (100 - (sample_pred['Absolute_Error'] / (sample_pred['Actual'] + 1) * 100)).round(2)
                            st.dataframe(sample_pred, use_container_width=True, hide_index=True)
                    
                    # Model insights
                    st.markdown("#### Model Insights")
                    st.write(f"**Algorithm:** Random Forest with {n_estimators} trees")
                    st.write(f"**Training/Test Split:** {int((1-test_size)*100)}% / {int(test_size*100)}%")
                    st.write(f"**Total Features Used:** {len(features)}")
                    st.write(f"**Most Important Feature:** {importance_df.iloc[0]['Feature']}")
                    
                except Exception as e:
                    st.error(f"Error in Random Forest modeling: {str(e)}")
                    st.info("Please check your data and try again.")
        
        st.markdown("---")
        
        # Attack Probability Prediction
        st.markdown("### 3. Attack Probability & Risk Prediction")
        st.info("Predict the likelihood of high-casualty events occurring in specific locations and time periods")
        
        with st.expander("Attack Probability Configuration", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                pred_year = st.selectbox("Select Year", sorted(filtered_df['year'].unique(), reverse=True))
            with col2:
                pred_month = st.selectbox("Select Month", list(range(1, 13)), 
                                         format_func=lambda x: ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][x-1])
            with col3:
                high_casualty_threshold = st.slider("High Casualty Threshold", 5, 100, 20)
        
        if st.button("Generate Attack Probability Predictions", type="primary"):
            with st.spinner("Analyzing attack patterns and calculating probabilities..."):
                try:
                    # Prepare data for probability prediction
                    prob_df = filtered_df.copy()
                    prob_df['high_casualty'] = (prob_df['fatalities'] >= high_casualty_threshold).astype(int)
                    
                    # Create features
                    prob_df['month'] = prob_df['event_date'].dt.month
                    prob_df['day_of_week'] = prob_df['event_date'].dt.dayofweek
                    prob_df['quarter'] = prob_df['event_date'].dt.quarter
                    
                    # Encode categorical variables
                    le_event_prob = LabelEncoder()
                    le_location_prob = LabelEncoder()
                    le_disorder_prob = LabelEncoder()
                    
                    prob_df['event_encoded'] = le_event_prob.fit_transform(prob_df['event_type'])
                    prob_df['location_encoded'] = le_location_prob.fit_transform(prob_df['location'])
                    prob_df['disorder_encoded'] = le_disorder_prob.fit_transform(prob_df['disorder_type'])
                    
                    # Features for probability prediction
                    prob_features = ['year', 'month', 'day_of_week', 'quarter', 'event_encoded', 
                                   'location_encoded', 'disorder_encoded', 'geo_precision']
                    
                    X_prob = prob_df[prob_features]
                    y_prob = prob_df['high_casualty']
                    
                    # Train probability model
                    X_train_prob, X_test_prob, y_train_prob, y_test_prob = train_test_split(
                        X_prob, y_prob, test_size=0.2, random_state=42
                    )
                    
                    rf_prob = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                    rf_prob.fit(X_train_prob, y_train_prob)
                    
                    # Predict probabilities
                    y_prob_pred = rf_prob.predict_proba(X_test_prob)[:, 1]
                    
                    # Calculate metrics
                    from sklearn.metrics import roc_auc_score, roc_curve
                    auc_score = roc_auc_score(y_test_prob, y_prob_pred)
                    
                    st.success(f"Attack Probability Model trained successfully! AUC Score: {auc_score:.4f}")
                    
                    # Display key metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Model AUC", f"{auc_score:.3f}")
                    with col2:
                        high_risk_pct = (y_prob_pred > 0.5).sum() / len(y_prob_pred) * 100
                        st.metric("High Risk Events", f"{high_risk_pct:.1f}%")
                    with col3:
                        actual_high = y_test_prob.sum() / len(y_test_prob) * 100
                        st.metric("Actual High-Casualty", f"{actual_high:.1f}%")
                    with col4:
                        st.metric("Casualty Threshold", f"≥{high_casualty_threshold}")
                    
                    # ROC Curve
                    st.markdown("#### ROC Curve - Model Performance")
                    fpr, tpr, thresholds = roc_curve(y_test_prob, y_prob_pred)
                    
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(
                        x=fpr, y=tpr,
                        mode='lines',
                        name=f'ROC Curve (AUC = {auc_score:.3f})',
                        line=dict(color='blue', width=3)
                    ))
                    fig_roc.add_trace(go.Scatter(
                        x=[0, 1], y=[0, 1],
                        mode='lines',
                        name='Random Classifier',
                        line=dict(color='red', dash='dash', width=2)
                    ))
                    fig_roc.update_layout(
                        title='ROC Curve - Attack Probability Model',
                        xaxis_title='False Positive Rate',
                        yaxis_title='True Positive Rate',
                        height=400
                    )
                    st.plotly_chart(fig_roc, use_container_width=True)
                    
                    # Location-based risk analysis
                    st.markdown("#### High-Risk Locations Analysis")
                    
                    # Get top locations
                    top_locations = prob_df.groupby('location').agg({
                        'high_casualty': 'mean',
                        'fatalities': ['sum', 'mean', 'count']
                    }).round(3)
                    top_locations.columns = ['High_Casualty_Rate', 'Total_Fatalities', 'Avg_Fatalities', 'Event_Count']
                    top_locations = top_locations.sort_values('High_Casualty_Rate', ascending=False).head(20)
                    top_locations['Risk_Score'] = (top_locations['High_Casualty_Rate'] * 100).round(1)
                    
                    # Risk classification
                    def classify_risk(rate):
                        if rate >= 0.5:
                            return 'Very High'
                        elif rate >= 0.3:
                            return 'High'
                        elif rate >= 0.15:
                            return 'Medium'
                        else:
                            return 'Low'
                    
                    top_locations['Risk_Level'] = top_locations['High_Casualty_Rate'].apply(classify_risk)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Risk score bar chart
                        risk_chart_df = top_locations.reset_index().head(15)
                        fig_risk = px.bar(
                            risk_chart_df,
                            x='Risk_Score',
                            y='location',
                            orientation='h',
                            title='Top 15 High-Risk Locations',
                            labels={'Risk_Score': 'Risk Score (%)', 'location': 'Location'},
                            color='Risk_Score',
                            color_continuous_scale='Reds',
                            text='Risk_Score'
                        )
                        fig_risk.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                        fig_risk.update_layout(height=500)
                        st.plotly_chart(fig_risk, use_container_width=True)
                    
                    with col2:
                        # Risk level distribution
                        risk_dist = top_locations['Risk_Level'].value_counts()
                        fig_risk_pie = px.pie(
                            values=risk_dist.values,
                            names=risk_dist.index,
                            title='Risk Level Distribution (Top 20 Locations)',
                            color=risk_dist.index,
                            color_discrete_map={'Very High': '#d62728', 'High': '#ff7f0e', 
                                              'Medium': '#ffbb78', 'Low': '#2ca02c'}
                        )
                        fig_risk_pie.update_layout(height=500)
                        st.plotly_chart(fig_risk_pie, use_container_width=True)
                    
                    # Future predictions for selected period
                    st.markdown(f"#### Risk Predictions for {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][pred_month-1]} {pred_year}")
                    
                    # Get historical data for the selected period
                    period_data = prob_df[(prob_df['year'] == pred_year) & (prob_df['month'] == pred_month)]
                    
                    if len(period_data) > 0:
                        period_stats = period_data.groupby('location').agg({
                            'fatalities': ['sum', 'mean', 'count'],
                            'high_casualty': 'mean'
                        }).round(2)
                        period_stats.columns = ['Total_Fatalities', 'Avg_Fatalities', 'Events', 'Attack_Rate']
                        period_stats = period_stats.sort_values('Attack_Rate', ascending=False).head(10)
                        period_stats['Probability_%'] = (period_stats['Attack_Rate'] * 100).round(1)
                        
                        st.write(f"**Top 10 Locations by Attack Probability in {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][pred_month-1]} {pred_year}:**")
                        display_stats = period_stats.reset_index()[['location', 'Probability_%', 'Total_Fatalities', 'Events']]
                        display_stats.columns = ['Location', 'Attack Probability (%)', 'Total Fatalities', 'Number of Events']
                        st.dataframe(display_stats, use_container_width=True, hide_index=True)
                    else:
                        st.warning(f"No data available for {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][pred_month-1]} {pred_year}")
                    
                    # Temporal risk patterns
                    st.markdown("#### Temporal Risk Patterns")
                    
                    # Monthly risk trend
                    monthly_risk = prob_df.groupby('month')['high_casualty'].mean() * 100
                    month_names = {i: name for i, name in enumerate(['Jan','Feb','Mar','Apr','May','Jun',
                                                                     'Jul','Aug','Sep','Oct','Nov','Dec'], 1)}
                    
                    fig_monthly = go.Figure()
                    fig_monthly.add_trace(go.Scatter(
                        x=[month_names[i] for i in monthly_risk.index],
                        y=monthly_risk.values,
                        mode='lines+markers',
                        name='Attack Probability',
                        line=dict(color='crimson', width=3),
                        marker=dict(size=10)
                    ))
                    fig_monthly.update_layout(
                        title='Attack Probability by Month',
                        xaxis_title='Month',
                        yaxis_title='Probability of High-Casualty Event (%)',
                        height=400,
                        hovermode='x unified'
                    )
                    st.plotly_chart(fig_monthly, use_container_width=True)
                    
                    # Key Insights
                    st.markdown("#### Key Insights")
                    highest_risk_loc = top_locations.index[0]
                    highest_risk_score = top_locations.iloc[0]['Risk_Score']
                    safest_loc = top_locations.index[-1]
                    safest_score = top_locations.iloc[-1]['Risk_Score']
                    most_dangerous_month = month_names[monthly_risk.idxmax()]
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown(f"**🔴 Highest Risk Location:**")
                        st.write(f"{highest_risk_loc}")
                        st.write(f"Risk Score: {highest_risk_score}%")
                    
                    with col2:
                        st.markdown(f"**🟢 Lowest Risk (Top 20):**")
                        st.write(f"{safest_loc}")
                        st.write(f"Risk Score: {safest_score}%")
                    
                    with col3:
                        st.markdown(f"**📅 Most Dangerous Month:**")
                        st.write(f"{most_dangerous_month}")
                        st.write(f"Risk Level: {monthly_risk.max():.1f}%")
                    
                    # Download predictions
                    pred_download = top_locations.reset_index()
                    csv_pred = pred_download.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Risk Analysis Report",
                        data=csv_pred,
                        file_name=f"attack_probability_analysis_{pred_year}_{pred_month}.csv",
                        mime="text/csv",
                    )
                    
                    # INTERACTIVE PREDICTION MAP
                    st.markdown("---")
                    st.markdown("### Interactive Risk Prediction Map")
                    st.info("🗺️ This map shows predicted risk levels for each location based on historical attack patterns and fatality rates.")
                    
                    # Prepare map data with coordinates
                    map_risk_data = prob_df.groupby('location').agg({
                        'latitude': 'first',
                        'longitude': 'first',
                        'high_casualty': 'mean',
                        'fatalities': ['sum', 'mean', 'count']
                    }).round(3)
                    
                    map_risk_data.columns = ['latitude', 'longitude', 'attack_probability', 
                                            'total_fatalities', 'avg_fatalities', 'event_count']
                    map_risk_data = map_risk_data.reset_index()
                    
                    # Calculate risk score (0-100)
                    map_risk_data['risk_score'] = (map_risk_data['attack_probability'] * 100).round(1)
                    
                    # Classify risk levels
                    def classify_risk_map(score):
                        if score >= 50:
                            return 'Very High Risk'
                        elif score >= 30:
                            return 'High Risk'
                        elif score >= 15:
                            return 'Medium Risk'
                        else:
                            return 'Low Risk'
                    
                    map_risk_data['risk_level'] = map_risk_data['risk_score'].apply(classify_risk_map)
                    
                    # Create prediction text for tooltips
                    map_risk_data['prediction_text'] = (
                        '<b>' + map_risk_data['location'] + '</b><br>' +
                        'Risk Level: <b>' + map_risk_data['risk_level'] + '</b><br>' +
                        'Attack Probability: <b>' + map_risk_data['risk_score'].astype(str) + '%</b><br>' +
                        'Total Fatalities: <b>' + map_risk_data['total_fatalities'].astype(int).astype(str) + '</b><br>' +
                        'Avg Fatalities/Event: <b>' + map_risk_data['avg_fatalities'].round(1).astype(str) + '</b><br>' +
                        'Historical Events: <b>' + map_risk_data['event_count'].astype(int).astype(str) + '</b>'
                    )
                    
                    # Map display options
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        map_filter = st.selectbox(
                            "Filter by Risk Level",
                            ["All Locations", "Very High Risk", "High Risk", "Medium Risk", "Low Risk"]
                        )
                    with col2:
                        min_events = st.slider("Minimum Events", 1, 50, 5)
                    with col3:
                        map_size = st.selectbox("Marker Size By", ["Risk Score", "Total Fatalities", "Event Count"])
                    
                    # Filter data
                    if map_filter != "All Locations":
                        map_display_data = map_risk_data[map_risk_data['risk_level'] == map_filter]
                    else:
                        map_display_data = map_risk_data.copy()
                    
                    map_display_data = map_display_data[map_display_data['event_count'] >= min_events]
                    
                    # Set marker size
                    if map_size == "Risk Score":
                        size_col = 'risk_score'
                        size_label = 'Risk Score (%)'
                    elif map_size == "Total Fatalities":
                        size_col = 'total_fatalities'
                        size_label = 'Total Fatalities'
                    else:
                        size_col = 'event_count'
                        size_label = 'Event Count'
                    
                    # Create the prediction map
                    fig_pred_map = px.scatter_mapbox(
                        map_display_data,
                        lat='latitude',
                        lon='longitude',
                        size=size_col,
                        color='risk_score',
                        hover_name='location',
                        hover_data={
                            'latitude': False,
                            'longitude': False,
                            'risk_score': ':.1f',
                            'total_fatalities': ':,',
                            'avg_fatalities': ':.1f',
                            'event_count': ':,',
                            'risk_level': True
                        },
                        color_continuous_scale=[
                            [0, '#2ca02c'],      # Green - Low risk
                            [0.15, '#ffbb78'],   # Light orange - Medium risk
                            [0.30, '#ff7f0e'],   # Orange - High risk
                            [0.50, '#d62728'],   # Red - Very high risk
                            [1, '#8b0000']       # Dark red - Extreme risk
                        ],
                        size_max=30,
                        zoom=5,
                        title=f'Predicted Attack Risk Map - {map_filter}',
                        labels={
                            'risk_score': 'Risk Score (%)',
                            'total_fatalities': 'Total Fatalities',
                            'avg_fatalities': 'Avg Fatalities',
                            'event_count': 'Events',
                            'risk_level': 'Risk Level'
                        }
                    )
                    
                    fig_pred_map.update_layout(
                        mapbox_style="open-street-map",
                        height=700,
                        margin={"r":0,"t":40,"l":0,"b":0}
                    )
                    
                    st.plotly_chart(fig_pred_map, use_container_width=True)
                    
                    # Map legend and statistics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        very_high = len(map_display_data[map_display_data['risk_level'] == 'Very High Risk'])
                        st.metric("Very High Risk Locations", very_high, delta=None, delta_color="inverse")
                    with col2:
                        high = len(map_display_data[map_display_data['risk_level'] == 'High Risk'])
                        st.metric("High Risk Locations", high)
                    with col3:
                        medium = len(map_display_data[map_display_data['risk_level'] == 'Medium Risk'])
                        st.metric("Medium Risk Locations", medium)
                    with col4:
                        low = len(map_display_data[map_display_data['risk_level'] == 'Low Risk'])
                        st.metric("Low Risk Locations", low, delta_color="normal")
                    
                    # Top predictions table
                    st.markdown("#### Top 20 Predicted High-Risk Locations")
                    top_predictions = map_display_data.nlargest(20, 'risk_score')[
                        ['location', 'risk_level', 'risk_score', 'total_fatalities', 'avg_fatalities', 'event_count']
                    ].copy()
                    top_predictions.columns = ['Location', 'Risk Level', 'Risk Score (%)', 
                                              'Total Fatalities', 'Avg Fatalities/Event', 'Historical Events']
                    
                    # Color-code the risk level column
                    def color_risk_level(val):
                        if val == 'Very High Risk':
                            return 'background-color: #d62728; color: white'
                        elif val == 'High Risk':
                            return 'background-color: #ff7f0e; color: white'
                        elif val == 'Medium Risk':
                            return 'background-color: #ffbb78; color: black'
                        else:
                            return 'background-color: #2ca02c; color: white'
                    
                    styled_predictions = top_predictions.style.applymap(
                        color_risk_level, 
                        subset=['Risk Level']
                    ).format({
                        'Risk Score (%)': '{:.1f}',
                        'Total Fatalities': '{:,.0f}',
                        'Avg Fatalities/Event': '{:.1f}',
                        'Historical Events': '{:,.0f}'
                    })
                    
                    st.dataframe(styled_predictions, use_container_width=True, hide_index=True)
                    
                    # Download map data
                    csv_map = map_display_data.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Prediction Map Data",
                        data=csv_map,
                        file_name=f"risk_prediction_map_{map_filter.replace(' ', '_')}.csv",
                        mime="text/csv",
                    )
                    
                except Exception as e:
                    st.error(f"Error in probability prediction: {str(e)}")
                    st.info("Please ensure you have sufficient data for the selected period.")
        
        st.markdown("---")
        st.info("💡 **Note:** These predictions are based on historical patterns. Actual risk may vary based on current geopolitical conditions, security measures, and other external factors not captured in the data.")
    
    # TAB 6: Data Explorer
    with tab6:
        st.markdown("<h2>Data Explorer</h2>", unsafe_allow_html=True)
        
        # Summary statistics
        st.markdown("### Summary Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Temporal Statistics")
            st.write(f"**First Event:** {filtered_df['event_date'].min().strftime('%Y-%m-%d')}")
            st.write(f"**Last Event:** {filtered_df['event_date'].max().strftime('%Y-%m-%d')}")
            st.write(f"**Total Days:** {(filtered_df['event_date'].max() - filtered_df['event_date'].min()).days}")
            st.write(f"**Unique Years:** {filtered_df['year'].nunique()}")
        
        with col2:
            st.markdown("#### Event Statistics")
            st.write(f"**Total Events:** {len(filtered_df):,}")
            st.write(f"**Event Types:** {filtered_df['event_type'].nunique()}")
            st.write(f"**Sub-Event Types:** {filtered_df['sub_event_type'].nunique()}")
            st.write(f"**Disorder Types:** {filtered_df['disorder_type'].nunique()}")
        
        with col3:
            st.markdown("#### Fatality Statistics")
            st.write(f"**Total Fatalities:** {filtered_df['fatalities'].sum():,}")
            st.write(f"**Mean per Event:** {filtered_df['fatalities'].mean():.2f}")
            st.write(f"**Median per Event:** {filtered_df['fatalities'].median():.0f}")
            st.write(f"**Max in Single Event:** {filtered_df['fatalities'].max():,}")
        
        st.markdown("---")
        
        # Top statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Top 10 Statistics")
            
            # Top years
            st.markdown("#### Most Fatal Years")
            top_years = filtered_df.groupby('year')['fatalities'].sum().sort_values(ascending=False).head(10)
            st.dataframe(top_years.reset_index().rename(columns={'year': 'Year', 'fatalities': 'Fatalities'}), 
                        use_container_width=True, hide_index=True)
            
            # Top event types
            st.markdown("#### Most Fatal Event Types")
            top_events = filtered_df.groupby('event_type')['fatalities'].sum().sort_values(ascending=False).head(10)
            st.dataframe(top_events.reset_index().rename(columns={'event_type': 'Event Type', 'fatalities': 'Fatalities'}),
                        use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### Location Statistics")
            
            # Top locations
            st.markdown("#### Most Affected Locations")
            top_locs = filtered_df.groupby('location')['fatalities'].sum().sort_values(ascending=False).head(10)
            st.dataframe(top_locs.reset_index().rename(columns={'location': 'Location', 'fatalities': 'Fatalities'}),
                        use_container_width=True, hide_index=True)
            
            # Geographic precision
            st.markdown("#### Geographic Precision Distribution")
            geo_precision = filtered_df['geo_precision'].value_counts().sort_index()
            st.dataframe(geo_precision.reset_index().rename(columns={'geo_precision': 'Precision Level', 'count': 'Count'}),
                        use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Raw data view
        st.markdown("### Raw Data View")
        
        # Search functionality
        search_term = st.text_input("Search in locations:", "")
        
        if search_term:
            display_df = filtered_df[filtered_df['location'].str.contains(search_term, case=False, na=False)]
        else:
            display_df = filtered_df
        
        # Column selector
        available_columns = list(display_df.columns)
        default_columns = ['event_date', 'year', 'event_type', 'sub_event_type', 'location', 'fatalities']
        selected_columns = st.multiselect(
            "Select columns to display:",
            options=available_columns,
            default=[col for col in default_columns if col in available_columns]
        )
        
        if selected_columns:
            # Sort options
            sort_by = st.selectbox("Sort by:", selected_columns, index=selected_columns.index('event_date') if 'event_date' in selected_columns else 0)
            sort_order = st.radio("Sort order:", ["Descending", "Ascending"], horizontal=True)
            
            display_df_sorted = display_df[selected_columns].sort_values(
                by=sort_by, 
                ascending=(sort_order == "Ascending")
            )
            
            # Show row count
            st.write(f"Showing {len(display_df_sorted):,} records")
            
            # Display data
            st.dataframe(display_df_sorted, use_container_width=True, height=400)
            
            # Download button
            csv = display_df_sorted.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Filtered Data as CSV",
                data=csv,
                file_name="filtered_fatality_data.csv",
                mime="text/csv",
            )
