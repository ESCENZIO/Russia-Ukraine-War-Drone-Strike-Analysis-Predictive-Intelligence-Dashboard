# Fatality Data Analysis Dashboard

An interactive Streamlit dashboard for analyzing conflict fatality data with advanced predictive analytics and risk mapping.

## 🎯 Features

### 📊 Data Analysis
- **Temporal Analysis**: Yearly, monthly, and daily fatality trends
- **Geographic Analysis**: Interactive maps with location-based insights
- **Event Analysis**: Comprehensive event type and sub-type breakdowns
- **Comparative Analysis**: Year-over-year comparisons and heatmaps

### 🤖 Predictive Analytics
- **ARIMA Time Series Forecasting**: Predict future fatality trends
- **Random Forest Classification**: Event type prediction with accuracy metrics
- **Random Forest Regression**: Fatality severity prediction
- **Attack Probability Modeling**: Risk assessment with ROC curves

### 🗺️ Interactive Risk Map
- Color-coded risk levels (Very High, High, Medium, Low)
- Location-based attack probability predictions
- Filterable by risk level and event count
- Downloadable risk analysis reports

## 📦 Installation

### Prerequisites
- Python 3.11 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Place your dataset:
   - Add `fatality_data.csv` to the project root directory

## 🚀 Usage

Run the Streamlit dashboard:
```bash
streamlit run streamlit_dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📋 Dataset Format

The dashboard expects a CSV file with the following columns:
- `event_date`: Date of the event
- `year`: Year of the event
- `disorder_type`: Type of disorder
- `event_type`: Type of event
- `sub_event_type`: Sub-category of event
- `location`: Location name
- `latitude`: Latitude coordinate
- `longitude`: Longitude coordinate
- `geo_precision`: Geographic precision level
- `fatalities`: Number of fatalities

## 🛠️ Technologies Used

- **Python 3.11**
- **Streamlit**: Web dashboard framework
- **Pandas**: Data manipulation
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Machine learning models
- **Statsmodels**: ARIMA time series analysis
- **NumPy**: Numerical computing

## 📊 Dashboard Sections

1. **Temporal Analysis**: Time-based patterns and trends
2. **Geographic Analysis**: Location-based insights with maps
3. **Event Analysis**: Event type distributions and frequencies
4. **Comparative Analysis**: Year-over-year comparisons
5. **Predictive Analysis**: ML-based forecasting and risk prediction
6. **Data Explorer**: Raw data viewer with search and filters

## 🎨 Features Highlights

- 📈 Interactive charts and graphs
- 🗺️ Geographic mapping with risk levels
- 🎯 Attack probability predictions
- 📥 Downloadable reports (CSV)
- 🔍 Advanced filtering options
- 📊 Feature importance analysis
- 🎨 Professional dark-themed UI

## 📝 License

This project is for educational purposes.

## 👤 Author

DSV Experiment 6 Project

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## ⭐ Show your support

Give a ⭐️ if this project helped you!
