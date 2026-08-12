Solari Demand Forecasting — End-to-End Machine Learning Project

📌 Project Overview

Solari operates a network of micro-fulfillment hubs delivering groceries and household essentials within 15–30 minutes. Accurate demand forecasting is critical for inventory replenishment, workforce planning, hub capacity management, and delivery fleet allocation.

This project builds an end-to-end machine learning demand forecasting pipeline to predict daily OrderVolume for each HubID over a future time period.

The problem is treated as a time-series regression problem because the model is evaluated on a held-out future period. Therefore, chronological validation is used instead of a random train/test split.

🎯 Business Objective

The objective is to forecast:

Daily OrderVolume for each HubID and Date.

The forecasts can support:

📦 Inventory and replenishment planning

👷 Picker/packer staffing

🚚 Delivery fleet allocation

🏢 Hub capacity planning

📉 Reduction of stock-outs

🗑️ Reduction of overstock and wastage

📊 Operational demand planning

🏗️ End-to-End ML Architecture

Raw Data
    ↓
Data Validation
    ↓
EDA
    ↓
Metadata Join
    ↓
Calendar Feature Engineering
    ↓
Lag & Rolling Features
    ↓
Leakage Prevention
    ↓
Time-Based Train/Validation Split
    ↓
Seasonal Naive Baseline
    ↓
LightGBM + XGBoost
    ↓
RMSPE / MAE / RMSE / WAPE
    ↓
Feature Importance + SHAP
    ↓
Residual Analysis
    ↓
Final Model Training
    ↓
Recursive Future Forecasting
    ↓
Prediction Validation
    ↓
Submission
    ↓
Production Monitoring

📂 Dataset

The project uses the following provided files:

File

Description

orders_train.csv

Historical daily data including OrderVolume

orders_test.csv

Future records without OrderVolume

hub_metadata.csv

Supplemental hub-level information

sample_submission.csv

Required submission format

Target Variable

OrderVolume

Forecasting Grain

HubID + Date

📊 Dataset Features

Historical / Operational Features

HubID

Date

OrderVolume

IsOpen

Weekday

RegionalHoliday

SchoolClosureFlag

PromoActive

Hub Metadata

HubFormat

AssortmentTier

CompetitorDistance

CompetitorOpenSinceMonth

CompetitorOpenSinceYear

LoyaltyProgram

LoyaltyProgramSinceWeek

LoyaltyProgramSinceYear

LoyaltyProgramInterval

AppSessions is available in the training data as a proxy for customer activity. It is inspected during EDA, but the final forecasting feature set is restricted to information available in the future test data.

📓 Project Notebooks

The project is divided into three notebooks to make the workflow modular and production-oriented.

1️⃣ Notebook 1 — Data Preparation & Feature Engineering

File: 01_data_preparation.ipynb

Workflow

Load Data
   ↓
Data Quality Checks
   ↓
EDA
   ↓
Metadata Join
   ↓
Calendar Features
   ↓
Lag Features
   ↓
Rolling Features
   ↓
Leakage Prevention
   ↓
Prepared Dataset

Main activities

Load all CSV files

Convert Date to datetime

Check missing values

Check duplicates

Check HubID + Date uniqueness

Validate date ranges

Check negative and zero demand

Analyze trends

Analyze weekly seasonality

Analyze holidays and promotions

Merge hub metadata

Create calendar features

Create cyclical features

Create lag features

Create rolling statistics

Save the prepared dataset

🧹 Data Quality Checks

The following checks are performed before modeling:

Missing values

train.isna().sum()

Duplicate records

train.duplicated().sum()

Duplicate Hub-Date combinations

train.duplicated(["HubID", "Date"]).sum()

Date range

train["Date"].min()
train["Date"].max()

Hub coverage

train["HubID"].nunique()

Invalid target values

(train["OrderVolume"] < 0).sum()

📈 Exploratory Data Analysis

EDA focuses on understanding demand behavior.

Trend Analysis

Daily total orders are aggregated by date to identify long-term demand trends.

Seasonality Analysis

Demand is analyzed by:

Day of week

Month

Quarter

Holiday

School closure

Promotion

Hub operating status

Business Impact Analysis

Examples:

PromoActive → Promotion impact
IsOpen → Hub availability
RegionalHoliday → Holiday demand effect
SchoolClosureFlag → Local demand effect
Weekday → Weekly seasonality

⚙️ Feature Engineering

Calendar Features

Created features include:

year
month
day
day_of_year
week_of_year
quarter
is_weekend

Cyclical Features

Calendar variables are cyclical, so sine/cosine transformations are used.

df["dow_sin"] = np.sin(2 * np.pi * df["Weekday"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["Weekday"] / 7)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

This helps the model understand that:

Sunday → Monday
December → January

are adjacent points in a cycle.

🔄 Lag Features

Demand history is one of the strongest signals in forecasting.

The project creates:

lag_1
lag_7
lag_14
lag_21
lag_28
lag_35
lag_56

Example:

train["lag_7"] = (
    train.groupby("HubID")["OrderVolume"]
         .shift(7)
)

lag_7 captures weekly demand patterns.

📊 Rolling Features

Rolling statistics capture recent demand behavior.

Created features include:

rolling_mean_7
rolling_mean_14
rolling_mean_28
rolling_mean_56
rolling_std_7
rolling_std_28
rolling_min_28
rolling_max_28

Example:

train["rolling_mean_7"] = (
    train.groupby("HubID")["OrderVolume"]
         .transform(
             lambda x: x.shift(1).rolling(7).mean()
         )
)

Leakage Prevention

shift(1) is applied before rolling calculations.

This ensures that the current day's target is not used to calculate the features used to predict that same day.

2️⃣ Notebook 2 — Model Training & Evaluation

File: 02_model_training.ipynb

Workflow

Prepared Dataset
      ↓
Chronological Train/Validation Split
      ↓
Seasonal Naive Baseline
      ↓
LightGBM
      ↓
XGBoost
      ↓
Model Comparison
      ↓
RMSPE Evaluation
      ↓
Feature Importance
      ↓
SHAP Explainability
      ↓
Residual Analysis
      ↓
Final Model

🧪 Time-Based Validation

Because the model predicts future demand, random splitting is avoided.

Instead:

Historical Data
─────────────────────────────────────>

Training Period          Validation Period
██████████████████████   ███████████████

This simulates the real production scenario:

Past → Train
Future → Validate
Later Future → Test

This prevents temporal leakage and gives a more realistic estimate of forecasting performance.

📏 Evaluation Metrics

The primary competition metric is:

RMSPE — Root Mean Squared Percentage Error

[RMSPE =\sqrt{\frac{1}{n}\sum\left(\frac{y_i-\hat{y_i}}{y_i}\right)^2}]

Additional metrics:

MAE — Mean Absolute Error

RMSE — Root Mean Squared Error

WAPE — Weighted Absolute Percentage Error

RMSPE is used as the primary model selection metric.

🥇 Baseline Model

A seasonal naive baseline is created using previous-week demand:

Forecast(t) = Demand(t - 7)

This provides a simple benchmark.

A machine learning model should demonstrate improvement over this baseline.

🤖 Machine Learning Models

LightGBM

LightGBM is used because it:

Handles nonlinear relationships

Captures feature interactions

Works efficiently with tabular data

Handles large datasets efficiently

Performs well with lag and calendar features

XGBoost

XGBoost is also trained as a competing gradient boosting model.

The models are compared using the same chronological validation period.

🔍 Model Explainability

Feature Importance

Feature importance is used to identify influential demand drivers.

Potentially important forecasting signals include:

lag_7
lag_1
rolling_mean_7
rolling_mean_28
PromoActive
IsOpen
Weekday

The actual importance is determined from the trained model.

SHAP

SHAP is used to understand:

Global feature impact

Direction of feature impact

Individual prediction explanations

Residual Analysis

Residuals are analyzed using:

Residual = Actual - Predicted

This helps identify:

Under-forecasting

Over-forecasting

Large errors

Systematic errors

Difficult-to-forecast hubs

💾 Final Model

After comparing the models using validation RMSPE, the selected model is retrained using all available historical training data.

The model is saved as:

models/solari_demand_model.pkl

The feature list is saved as:

models/feature_list.json

3️⃣ Notebook 3 — Forecasting, Submission & Monitoring

File: 03_forecasting_submission_monitoring.ipynb

Workflow

Load Final Model
      ↓
Load Future Test Data
      ↓
Generate Future Features
      ↓
Recursive Forecasting
      ↓
Closed Hub Handling
      ↓
Prediction Validation
      ↓
Create Submission
      ↓
Monitoring

🔮 Recursive Future Forecasting

The future test set does not contain actual OrderVolume.

Therefore, future predictions are generated recursively.

Historical Actuals
       ↓
Forecast Day 1
       ↓
Add Prediction to History
       ↓
Forecast Day 2
       ↓
Add Prediction to History
       ↓
Forecast Day 3
       ↓
...

This allows future lag features to be generated when actual future demand is unavailable.

🏢 Closed Hub Handling

The dataset identifies closed hubs using:

IsOpen = 0

For a closed hub:

if row["IsOpen"] == 0:
    prediction = 0

This incorporates the business rule that a temporarily closed hub should not generate normal order volume.

✅ Prediction Validation

Before creating the final submission, predictions are checked for:

Correct number of rows

Missing predictions

Negative predictions

Correct Id

Correct submission structure

Closed hub behavior

📤 Submission

The final submission contains:

Id
OrderVolume

and is saved as:

outputs/submission.csv

A detailed forecast file is also generated:

outputs/detailed_forecast.csv

📊 Production Monitoring

Once actual future demand becomes available, the forecasting pipeline can monitor:

Forecast Accuracy

RMSPE

MAE

RMSE

WAPE

Data Quality

Missing values

Missing dates

Unexpected hubs

Unexpected categories

Data Drift

Monitor changes in the distributions of:

PromoActive
IsOpen
Weekday
OrderVolume

Forecast Drift

Monitor whether actual demand consistently becomes higher or lower than predicted demand.

🔁 Model Retraining Strategy

A production retraining workflow can be:

New Actual Data
      ↓
Data Validation
      ↓
Feature Engineering
      ↓
Time-Based Validation
      ↓
Model Retraining
      ↓
Model Evaluation
      ↓
Model Promotion
      ↓
Production Forecasting

📁 Repository Structure

solari-demand-forecasting/
│
├── data/
│   ├── orders_train.csv
│   ├── orders_test.csv
│   ├── hub_metadata.csv
│   └── sample_submission.csv
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_forecasting_submission_monitoring.ipynb
│
├── models/
│   ├── solari_demand_model.pkl
│   └── feature_list.json
│
├── outputs/
│   ├── submission.csv
│   └── detailed_forecast.csv
│
├── README.md
└── requirements.txt

Note: For a public GitHub repository, avoid committing competition datasets or other restricted files if the competition rules prohibit redistribution. Add them to .gitignore when necessary.

🛠️ Technology Stack

Category

Technology

Language

Python

Data Processing

Pandas, NumPy

Visualization

Matplotlib

Machine Learning

LightGBM, XGBoost

Explainability

SHAP

Model Persistence

Joblib

Data Format

CSV, Parquet

Validation

Time-Based Validation

Metrics

RMSPE, MAE, RMSE, WAPE

Version Control

Git, GitHub

🚀 How to Run

1. Clone the repository

git clone https://github.com/<your-username>/solari-demand-forecasting.git
cd solari-demand-forecasting

2. Install dependencies

pip install -r requirements.txt

3. Add the datasets

Place the permitted dataset files inside:

data/

4. Run Notebook 1

01_data_preparation.ipynb

This creates the prepared feature dataset.

5. Run Notebook 2

02_model_training.ipynb

This trains and evaluates the forecasting models and saves the final model.

6. Run Notebook 3

03_forecasting_submission_monitoring.ipynb

This generates future forecasts and:

outputs/submission.csv

🧠 Key ML Concepts Demonstrated

This project demonstrates practical implementation of:

Time-series forecasting

Regression

Data validation

Exploratory data analysis

Calendar feature engineering

Lag features

Rolling statistics

Seasonality

Leakage prevention

Temporal validation

Seasonal naive forecasting

LightGBM

XGBoost

RMSPE optimization

SHAP explainability

Residual analysis

Recursive forecasting

Model persistence

Production monitoring

Model retraining strategy

💼 Business Impact

The forecasting solution can help Solari make better operational decisions by providing hub-level demand estimates.

Forecasted Demand
       ↓
Inventory Planning
       +
Staffing Planning
       +
Fleet Allocation
       +
Hub Capacity Planning
       ↓
Better Operations
       ↓
Reduced Stock-outs & Overstock

⭐ Key Takeaways

The main technical lessons from this project are:

Time-series data should not be randomly split.

Lag features are powerful demand signals.

Rolling features must be calculated without using future/current target values.

The validation strategy should simulate the real forecasting scenario.

A simple seasonal baseline should be established before complex ML models.

RMSPE is the primary metric for this forecasting problem.

Recursive forecasting is required when future target values are unavailable.

Model monitoring is necessary after deployment.

👩‍💻 Author

Ayushi Jain

Data Science | Machine Learning | Time-Series Forecasting | Python | SQL | Snowflake | Databricks

📌 Project Summary

An end-to-end demand forecasting solution for Solari micro-fulfillment hubs, using time-series feature engineering, LightGBM/XGBoost, temporal validation, RMSPE-based evaluation, SHAP explainability, recursive forecasting, and production monitoring.
