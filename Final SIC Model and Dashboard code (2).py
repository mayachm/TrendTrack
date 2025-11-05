# Import necessary libraries
# SECTION 1: Import Libraries
!pip install dash
!pip install dash-bootstrap-components
!pip install plotly
!pip install statsmodels

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
import random
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math
import plotly.graph_objs as go
from sklearn.ensemble import RandomForestRegressor
import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
import plotly.graph_objs as go

# Set up plotting style
sns.set(style="whitegrid")

# SECTION 2: Define Variables and Generate Dataset
# Define date range for dataset from 01/01/2024 to 30/11/2024
start_date = datetime(2024, 1, 1)
end_date = datetime(2024, 11, 30)
date_range = pd.date_range(start=start_date, end=end_date, freq='D')

# Define products and competitors
products = [
    {'id': 1, 'name': 'SmartThings Hub', 'category': 'Electronics'},
    {'id': 2, 'name': 'SmartThings Motion Sensor', 'category': 'Electronics'},
    {'id': 3, 'name': 'SmartThings Camera', 'category': 'Electronics'}
]
competitors = ['Amazon', 'Noon', 'Ebay']

# Modify data generation to add more variability
time_series_data = []
for date in date_range:
    for product in products:
        trend = 0.05 * (date - start_date).days
        seasonality = 10 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365.25)
        base_price = 100 + trend + seasonality
        price = round(base_price + random.uniform(-10, 10), 2)  # Increase variability by increasing range
        discount_price = round(price * random.uniform(0.7, 1.0), 2) if random.random() > 0.5 else np.nan
        competitor = random.choice(competitors)
        competitor_price = round(price * random.uniform(0.85, 1.15), 2)
        stock_status = random.choice(['In Stock', 'Out of Stock'])
        reviews_count = random.randint(20, 800)  # Increase range of reviews count to add more variability
        time_series_data.append([
            date, product['id'], product['name'], product['category'], price, discount_price,
            competitor, stock_status, reviews_count
        ])

# Create DataFrame for time series data
time_series_columns = [
    'Date', 'Product ID', 'Product Name', 'Category', 'Price', 'Discount Price',
    'Competitor Name', 'Stock Availability', 'Ratings/Reviews Count'
]
time_series_df = pd.DataFrame(time_series_data, columns=time_series_columns)

# Visualize the Time Series DataFrame
print("First 5 rows of the time series data:")
print(time_series_df.head())

# SECTION 3: Generate NLP Promotions Data
promotion_texts = ["50% OFF", "Buy One Get One Free", "Limited Time Offer", "Clearance Sale", "Special Bundle"]
nlp_data = []
for date in date_range:
    for product in products:
        promotion_text = random.choice(promotion_texts)
        promotion_type = random.choice(['Discount', 'Bundle Offer', 'Clearance'])
        sentiment_score = round(random.uniform(-1, 1), 2)
        competitor = random.choice(competitors)
        nlp_data.append([
            promotion_text, promotion_type, date, competitor, product['id'], sentiment_score
        ])

# Create DataFrame for NLP promotions data
nlp_columns = ['Promotion Text', 'Promotion Type', 'Date', 'Competitor Name', 'Product ID', 'Sentiment Score']
nlp_df = pd.DataFrame(nlp_data, columns=nlp_columns)

# Visualize the NLP Promotions DataFrame
print("First 5 rows of the NLP promotions data:")
print(nlp_df.head())

# Save datasets to CSV files
time_series_df.to_csv("time_series_forecasting_data.csv", index=False)
nlp_df.to_csv("nlp_promotions_data.csv", index=False)

# SECTION 4: Load Datasets
# Load the datasets
time_series_df = pd.read_csv("time_series_forecasting_data.csv", parse_dates=["Date"])
nlp_df = pd.read_csv("nlp_promotions_data.csv", parse_dates=["Date"])

# Filter and set index with frequency for a specific product (e.g., SmartThings Hub)
smartthings_hub_data = time_series_df[time_series_df['Product Name'] == 'SmartThings Hub'].copy()
smartthings_hub_data.set_index('Date', inplace=True)
smartthings_hub_data = smartthings_hub_data.asfreq('D')

# SECTION 5: Integrate Data for Modeling
# Integrate promotion sentiment data with more robust merging and filling techniques
merged_data = pd.merge(smartthings_hub_data, nlp_df[nlp_df['Product ID'] == 1], on=['Date', 'Product ID'], how='outer')

# Fill missing values in 'Sentiment Score' and 'Average Competitor Price' with 0 or forward fill/backward fill
merged_data['Sentiment Score'] = merged_data['Sentiment Score'].fillna(0)

# Calculate average competitor price for all dates and fill missing values accordingly
average_competitor_price = time_series_df[time_series_df['Product ID'] == 1].groupby('Date')['Price'].mean()
merged_data['Average Competitor Price'] = merged_data['Date'].map(average_competitor_price)
merged_data['Average Competitor Price'] = merged_data['Average Competitor Price'].fillna(method='ffill').fillna(method='bfill')

# Drop any remaining NaN values in key columns
merged_data.dropna(subset=['Price', 'Sentiment Score', 'Average Competitor Price'], inplace=True)

# Log the number of rows after cleaning
print(f"Rows after cleaning merged_data: {len(merged_data)}")

# Prepare data for modeling
endog = merged_data['Price']
exog = merged_data[['Sentiment Score', 'Average Competitor Price']]

# Train-test split
split_index = int(0.8 * len(merged_data))
train_data = merged_data.iloc[:split_index]
test_data = merged_data.iloc[split_index:]

# Check for empty train or test sets
if train_data.empty or test_data.empty:
    raise ValueError("Train or test dataset is empty. Ensure the data contains sufficient non-null values.")

    # SECTION 6: SARIMAX Model with Exogenous Variables
# Adjust model parameters to make it simpler for the data
model = SARIMAX(train_data['Price'], order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), exog=train_data[['Sentiment Score', 'Average Competitor Price']])
fitted_model = model.fit(disp=False)

# Forecast on test data
forecast = fitted_model.forecast(steps=len(test_data), exog=test_data[['Sentiment Score', 'Average Competitor Price']])
forecast = pd.Series(forecast, index=test_data.index)

# Calculate evaluation metrics
mae = mean_absolute_error(test_data['Price'], forecast)
rmse = math.sqrt(mean_squared_error(test_data['Price'], forecast))
mape = np.mean(np.abs((test_data['Price'] - forecast) / test_data['Price'])) * 100

# SECTION 7: Hybrid Model with Random Forest
# Calculate residuals from SARIMAX model
residuals = train_data['Price'] - fitted_model.fittedvalues

# Prepare features for Random Forest to model residuals
residual_features = train_data[['Sentiment Score', 'Average Competitor Price']]
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(residual_features, residuals)

# Predict residuals on the test set using Random Forest
rf_residuals = rf_model.predict(test_data[['Sentiment Score', 'Average Competitor Price']])

# Add the residual predictions to the SARIMAX forecast
hybrid_forecast = forecast + rf_residuals

# SECTION 8: Plotting the Forecasts
# Plot the hybrid model forecast
plt.figure(figsize=(10, 6))
plt.plot(train_data.index, train_data['Price'], label='Training Data', color='blue')
plt.plot(test_data.index, test_data['Price'], label='Testing Data', color='green')
plt.plot(forecast.index, forecast, label='SARIMAX Forecast', linestyle='--', color='red')
plt.plot(forecast.index, hybrid_forecast, label='Hybrid Model Forecast', linestyle='--', color='purple')
plt.xlabel('Date')
plt.ylabel('Price')
plt.title('Hybrid Model - SARIMAX & Random Forest Regressor')
plt.legend()
plt.grid(True)
plt.show()

# SECTION 9: Interactive Visualization using Plotly
fig = go.Figure()

# Training Data
fig.add_trace(go.Scatter(x=train_data.index, y=train_data['Price'],
                         mode='lines', name='Training Data', line=dict(color='blue')))

# Testing Data
fig.add_trace(go.Scatter(x=test_data.index, y=test_data['Price'],
                         mode='lines', name='Testing Data', line=dict(color='green')))

# SARIMAX Forecast
fig.add_trace(go.Scatter(x=forecast.index, y=forecast,
                         mode='lines', name='SARIMAX Forecast', line=dict(color='red', dash='dash')))

# Hybrid Model Forecast
fig.add_trace(go.Scatter(x=hybrid_forecast.index, y=hybrid_forecast,
                         mode='lines', name='Hybrid Forecast', line=dict(color='purple', dash='dash')))

fig.update_layout(title="Forecasting with SARIMAX and Hybrid Model (Interactive)",
                  xaxis_title="Date", yaxis_title="Price",
                  legend_title="Legend", template="plotly_white")

fig.show()

# SECTION 10: Updated Dashboard Code
# Initialize the app with a Bootstrap theme and suppress callback exceptions
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)

# Define empty containers for each tab to avoid "component not found" issues
app.layout = dbc.Container([
    html.H1("Trend Track Dashboard", className="text-center my-4"),
    dcc.Tabs(id='tabs', value='price-trends', children=[
        dcc.Tab(label='Price Trends', value='price-trends'),
        dcc.Tab(label='Promotions Analysis', value='promotions-analysis'),
        dcc.Tab(label='Summary', value='summary')
    ]),
    html.Div(id='tabs-content'),
    # Add placeholder divs for all the components used by callbacks
    dcc.DatePickerRange(id='date-picker-range', style={'display': 'none'}),
    dcc.Dropdown(id='product-dropdown', style={'display': 'none'}),
    dcc.Graph(id='price-trends-graph', style={'display': 'none'}),
    dcc.Graph(id='promotions-graph', style={'display': 'none'}),
    html.Div(id='average-price', style={'display': 'none'}),
    html.Div(id='most-frequent-promotion', style={'display': 'none'})
])

# Define tab contents
def create_price_trends_tab():
    return dbc.Container([
        html.H5("Select Date Range"),
        dcc.DatePickerRange(
            id='date-picker-range',
            start_date=time_series_df['Date'].min(),
            end_date=time_series_df['Date'].max(),
            display_format='YYYY-MM-DD'
        ),
        html.Div([
            dcc.Dropdown(
                id='product-dropdown',
                options=[{'label': product, 'value': product} for product in time_series_df['Product Name'].unique()],
                value='SmartThings Hub',
                clearable=False
            )
        ], style={'margin-top': '20px'}),
        dcc.Graph(id='price-trends-graph')
    ], fluid=True)

def create_promotions_tab():
    return dbc.Container([
        html.H5("Promotions Analysis"),
        dcc.Graph(id='promotions-graph')
    ], fluid=True)

def create_summary_tab():
    return dbc.Container([
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5("Average Price", className="card-title"),
                    html.P(id='average-price', className="card-text")
                ])
            ]), width=4),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5("Most Frequent Promotion", className="card-title"),
                    html.P(id='most-frequent-promotion', className="card-text")
                ])
            ]), width=4)
        ], className="my-4"),
    ], fluid=True)

# Callback for updating tabs
@app.callback(
    dash.dependencies.Output('tabs-content', 'children'),
    [dash.dependencies.Input('tabs', 'value')]
)
def update_tab_content(tab_name):
    if tab_name == 'price-trends':
        return create_price_trends_tab()
    elif tab_name == 'promotions-analysis':
        return create_promotions_tab()
    elif tab_name == 'summary':
        return create_summary_tab()

# Callback for updating price trends graph
@app.callback(
    dash.dependencies.Output('price-trends-graph', 'figure'),
    [dash.dependencies.Input('product-dropdown', 'value'),
     dash.dependencies.Input('date-picker-range', 'start_date'),
     dash.dependencies.Input('date-picker-range', 'end_date')]
)
def update_price_trends_graph(product_name, start_date, end_date):
    filtered_df = time_series_df[(time_series_df['Product Name'] == product_name) & 
                                 (time_series_df['Date'] >= start_date) & 
                                 (time_series_df['Date'] <= end_date)]
    figure = {
        'data': [
            go.Scatter(x=filtered_df['Date'], y=filtered_df['Price'], mode='lines+markers', name='Price')
        ],
        'layout': {
            'title': f'Price Trends for {product_name}',
            'xaxis': {'title': 'Date'},
            'yaxis': {'title': 'Price'},
            'template': 'plotly_white'
        }
    }
    return figure

# Callback for promotions analysis graph
@app.callback(
    dash.dependencies.Output('promotions-graph', 'figure'),
    [dash.dependencies.Input('tabs', 'value')]
)
def update_promotions_graph(tab_name):
    if tab_name == 'promotions-analysis':
        # Calculate the frequency of each promotion type
        promotion_counts = nlp_df['Promotion Type'].value_counts()

        # Create the bar chart
        figure = {
            'data': [
                go.Bar(x=promotion_counts.index, y=promotion_counts.values, marker=dict(color='blue'))
            ],
            'layout': {
                'title': 'Frequency of Different Promotion Types',
                'xaxis': {'title': 'Promotion Type'},
                'yaxis': {'title': 'Count'},
                'template': 'plotly_white'
            }
        }
        return figure
    return {}

# Callback for summary metrics
@app.callback(
    [dash.dependencies.Output('average-price', 'children'),
     dash.dependencies.Output('most-frequent-promotion', 'children')],
    [dash.dependencies.Input('tabs', 'value')]
)
def update_summary_metrics(tab_name):
    if tab_name == 'summary':
        avg_price = time_series_df['Price'].mean()
        most_frequent_promotion = nlp_df['Promotion Text'].mode()[0]
        return f"${avg_price:.2f}", most_frequent_promotion
    return "", ""

# Run the app
if __name__ == "__main__":
    app.run_server(debug=True)