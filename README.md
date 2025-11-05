# TrendTrack

TrendTrack is an AI-based analytics system that provides real-time insights into product pricing, promotions, and competitor strategies. It integrates data scraping, time series forecasting, and NLP-based sentiment analysis to help businesses make informed, data-driven pricing and marketing decisions.

Key Features

Real-Time Price Monitoring: Scrapes daily data for selected products and competitors.
Promotion Detection (NLP): Analyzes promotion text to classify and evaluate sentiment.
Hybrid Forecasting Model: Combines SARIMAX for temporal trends and Random Forest Regressor for complex patterns.
Interactive Dashboard: Displays trends, comparisons, and forecasting results dynamically.
Competitor Benchmarking: Compares prices across multiple platforms to identify opportunities.

 Tech Stack
Languages: Python
Libraries: Pandas, NumPy, Scikit-learn, Statsmodels, Matplotlib, Plotly, Streamlit
Data Handling: CSV-based structured data from scraping
Visualization: Interactive dashboard (Streamlit / Power BI style)

 Project Workflow
Data Collection: Synthetic dataset generated for Amazon, Noon, and eBay competitors.
Data Cleaning & Preprocessing: Missing values handled with forward/backward fill; encoding applied for categorical data.
EDA & Visualization: Trend, seasonality, and sentiment correlation explored.

Model Development:
SARIMAX for time series forecasting.
Random Forest Regressor for price prediction.
Hybrid Model combines both for accuracy.
Dashboard Implementation: Displays pricing trends, competitor comparison, sentiment scores, and forecasts.

 Expected Outcomes
Accurate future price forecasting
Promotion impact analysis using NLP sentiment
Enhanced strategic decision-making for pricing
Optimized marketing campaigns and competitive analysis

 Applications
E-commerce & Retail: Dynamic pricing and competitor tracking
Consumer Electronics: Forecast demand and optimize promotions
Hospitality & Travel: Seasonal price prediction
Fashion & Apparel: Trend-based inventory planning
