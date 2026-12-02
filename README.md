# Ferry-Ticket-Demand-Forecasting-Predictive-
An end-to-end machine learning project that forecasts Toronto Island Ferry ticket sales and redemptions at 15-minute, 30-minute, 1-hour, and 2-hour intervals.
# ⛴️ Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

An end-to-end Machine Learning project that predicts short-term Toronto Island Ferry ticket sales and redemptions using time-series forecasting and predictive analytics.

The system forecasts demand for the next **15 minutes, 30 minutes, 1 hour, and 2 hours** and provides an interactive Streamlit dashboard to visualize predictions, analyze historical demand, and compare machine learning models.

## 📌 Project Overview

Ferry operators need to understand short-term passenger demand to make better operational decisions and manage resources efficiently.

This project uses historical ferry ticket sales and redemption data to develop machine learning models that forecast upcoming demand and support data-driven decision-making.

## 🎯 Project Objectives

- Analyze historical ferry ticket sales and redemption patterns.
- Forecast short-term ticket demand at multiple time horizons.
- Build and compare machine learning models.
- Evaluate forecasting performance using standard regression metrics.
- Estimate uncertainty ranges for predictions.
- Develop an interactive dashboard using Streamlit.

## 📊 Dataset Description

**Dataset:** Toronto Island Ferry Ticket Counts

The dataset contains time-based ferry ticket information.

| Column | Description |
|---|---|
| `_id` | Unique record identifier |
| `Timestamp` | End time of each 15-minute interval |
| `Sales Count` | Number of tickets sold |
| `Redemption Count` | Number of tickets redeemed |

## 🔍 Project Workflow

1. **Data Collection:** Obtain historical Toronto Island Ferry ticket data.
2. **Data Preprocessing:** Handle missing values, duplicates, timestamps, and data consistency.
3. **Exploratory Data Analysis:** Identify trends, patterns, and demand fluctuations.
4. **Feature Engineering:** Create lag features, rolling statistics, and time-based features.
5. **Model Development:** Train machine learning models for multiple forecast horizons.
6. **Model Evaluation:** Compare model performance using MAE, RMSE, and MAPE.
7. **Forecasting:** Generate short-term demand predictions and approximate uncertainty bands.
8. **Dashboard Development:** Build an interactive Streamlit dashboard.

## 🤖 Machine Learning Models

The project compares the following forecasting approaches:

- Naive Forecasting
- Moving Average
- Random Forest Regressor
- Gradient Boosting Regressor

Models are evaluated using a chronological train-test split to preserve time-series ordering.

## ⏱️ Forecasting Horizons

| Forecast Horizon | Prediction Steps |
|---|---:|
| 15 Minutes | 1 |
| 30 Minutes | 2 |
| 1 Hour | 4 |
| 2 Hours | 8 |

Each step represents a 15-minute interval.

## 📈 Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors.
- **MAPE (Mean Absolute Percentage Error):** Measures percentage-based prediction error where actual values are nonzero.

## 🖥️ Streamlit Dashboard

The dashboard provides:

- Historical ticket sales visualization.
- Historical ticket redemption visualization.
- Short-term demand predictions.
- Multiple forecast horizon selection.
- Machine learning model selection.
- Approximate prediction uncertainty bands.
- Model performance comparison.
- Interactive historical data analysis.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Machine learning |
| Joblib | Model serialization |
| Streamlit | Interactive dashboard |
| Google Colab | Model development and experimentation |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
ferry-ticket-demand-forecasting/
│
├── app.py
├── cleaned_ferry_data.csv
├── ferry_models.joblib
├── model_evaluation.csv
├── metadata.json
├── latest_forecasts.csv
│
├── Ferry_Ticket_Demand_Forecasting_Colab.ipynb
│
├── README.md
└── requirements.txt
```

*Note: Generated model files and datasets may be stored separately or excluded from GitHub if they are large.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/ferry-ticket-demand-forecasting.git
```

### 2. Navigate to the project directory

```bash
cd ferry-ticket-demand-forecasting
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
streamlit run app.py
```

### 5. Open the dashboard

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
streamlit
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
```

## 📌 Expected Outcomes

- Short-term ferry ticket sales and redemption forecasts.
- Comparison of different machine learning algorithms.
- Evaluation of forecasting accuracy across multiple horizons.
- Visualization of historical and predicted demand.
- Data-driven insights to support ferry operational planning.

## 🚀 Future Enhancements

- Integrate real-time ferry ticket data.
- Experiment with XGBoost and advanced time-series models.
- Improve uncertainty estimation and prediction intervals.
- Deploy the dashboard to Streamlit Community Cloud.
- Add automated model retraining and performance monitoring.

## 👨‍💻 Author

**Rohith**

B.Tech | Machine Learning & Data Analytics Project

## 📄 License

This project is intended for educational, research, and demonstration purposes. Check the original dataset's terms of use before redistributing the data.

---

⭐ If you find this project interesting, consider giving the repository a star!
