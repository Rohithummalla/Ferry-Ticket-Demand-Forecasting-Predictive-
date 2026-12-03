# ⛴️ Short-Term Ferry Ticket Demand Forecasting & Predictive Decision Support System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

<img width="1864" height="900" alt="Screenshot 2026-12-02 165757" src="https://github.com/user-attachments/assets/a7e3fc68-9f3b-4fec-8f86-e71302921c9a" />


An end-to-end machine learning project that forecasts **Toronto Island Ferry** ticket sales and redemptions for the next **15 minutes, 30 minutes, 1 hour and 2 hours**, delivered through an interactive Streamlit dashboard with uncertainty bands and built-in backtesting.

🔗 **Live demo: http/127.0.0.1:8511/

![Demand forecast on real ferry data](reports/figures/forecast_real_data.png)

---

## 📌 Problem Statement

Ferry operations to Toronto Island Park need anticipatory decisions, not just historical reports. Without short-term forecasts, responses to demand spikes are reactive, which raises the risk of congestion, delays and safety issues.

This project turns more than a decade of 15-minute ticket data into forward-looking intelligence that supports:

- Proactive ferry scheduling
- Staff readiness
- Crowd management
- Safety preparedness during sudden demand spikes

## 🎯 Objectives

| Primary | Secondary |
|---|---|
| Forecast short-term ticket sales and redemptions | Quantify prediction uncertainty |
| Predict demand for 15-minute to 2-hour windows | Support proactive operational planning |
| Compare baseline and machine-learning approaches | Demonstrate ML deployment via Streamlit |

## 📊 Dataset

**Source:** [City of Toronto Open Data: Toronto Island Ferry Ticket Counts](https://open.toronto.ca/dataset/toronto-island-ferry-ticket-counts/) (Toronto Parks, Forestry & Recreation)

| Column | Description |
|---|---|
| `_id` | Unique row identifier |
| `Timestamp` | End time of the 15-minute interval |
| `Sales Count` | Tickets sold in the interval |
| `Redemption Count` | Tickets redeemed in the interval |

> Check the dataset's open-data licence before redistributing the raw file.

## 🔬 Methodology

1. **Time-series preparation:** datetime index, chronological ordering, missing 15-minute intervals handled.
2. **Feature engineering:** lag features, rolling statistics, same-time-yesterday and last-week values, weekly demand profile, and calendar features (hour, day of week, month, weekend).
3. **Train/test strategy:** chronological split, with no random shuffling.
4. **Multi-horizon forecasting:** one direct model per horizon.

   | Horizon | Steps ahead (15 min each) |
   |---|---:|
   | 15 minutes | 1 |
   | 30 minutes | 2 |
   | 1 hour | 4 |
   | 2 hours | 8 |

5. **Evaluation:** MAE, RMSE and MAPE per model, per target and per horizon.
6. **Uncertainty:** 90% prediction intervals built from each model's out-of-sample errors over the previous 7 days.

## 🤖 Models

| Type | Model | Status |
|---|---|---|
| Baseline | Naïve forecast | ✅ |
| Baseline | Moving average (4 intervals) | ✅ |
| Linear | Ridge Regression (direct multi-horizon) | ✅ in dashboard |
| Machine learning | Random Forest Regressor | ✅ |
| Machine learning | Gradient Boosting Regressor | ✅ |
| Machine learning | XGBoost | 🔜 Planned |
| Time series | ARIMA / SARIMA | 🔜 Planned |
| Time series | Facebook Prophet | 🔜 Planned |

## 📈 Results

Test-set **MAE** (tickets per 15-minute interval; lower is better). Best model per column in **bold**. Full metrics including RMSE and MAPE are in [`reports/model_evaluation.csv`](reports/model_evaluation.csv).

**Redemption Count**

| Model | 15 min | 30 min | 1 hour | 2 hours |
|---|---:|---:|---:|---:|
| Naïve | 17.37 | 18.55 | 20.67 | 28.60 |
| Moving Average (4) | 15.87 | 17.71 | 21.66 | 30.60 |
| Random Forest | **14.59** | **14.93** | **15.66** | **17.55** |
| Gradient Boosting | 14.88 | 15.20 | 16.28 | 18.29 |

<img width="1538" height="482" alt="Screenshot 2026-12-03 123450" src="https://github.com/user-attachments/assets/9574b000-49c1-4eb5-9162-c44488a160e6" />


**Sales Count**

| Model | 15 min | 30 min | 1 hour | 2 hours |
|---|---:|---:|---:|---:|
| Naïve | 17.01 | 18.33 | 20.80 | 27.77 |
| Moving Average (4) | 16.00 | 17.67 | 21.29 | 29.08 |
| Random Forest | 14.50 | 14.87 | 15.71 | **17.04** |
| Gradient Boosting | **14.46** | **14.77** | **15.64** | 17.14 |

<img width="1561" height="476" alt="Screenshot 2026-12-03 123345" src="https://github.com/user-attachments/assets/b20d5437-31c9-4df6-a25b-fb0302b4bf64" />


**Key findings**

- Tree-based models beat the naïve baseline at every horizon, by roughly **15–19% at 15 minutes** and up to **~39% at 2 hours**.
- Baseline error grows quickly with horizon (naïve MAE rises from about 17 to 28), while Random Forest and Gradient Boosting degrade much more slowly (about 14.5 to 17.5). The longer the horizon, the more the learned models help.
- A 4-interval moving average is *worse* than naïve at 1 and 2 hours, so simple smoothing does not capture the daily demand cycle.
- Random Forest and Gradient Boosting are within about 0.3 MAE of each other almost everywhere. Neither is clearly better.
- RMSE is about 4× MAE, which means errors are dominated by a small number of large demand peaks. This is the main area to improve.

> **Note on MAPE:** ferry counts are close to zero overnight, which inflates MAPE (above 100% here). MAE, RMSE and WAPE are more reliable for this data, and the dashboard reports WAPE.

## 🖥️ Streamlit Dashboard

**Features**

- Data source: demo (synthetic) data, a CSV from `ferry_artifacts/`, or your own uploaded CSV
- Choose the timestamp and demand columns, and aggregate to 15 minutes by sum or mean
- Pick the forecast origin (date and time), horizon (15 min to 2 h) and model
- KPI cards: next 15-minute forecast, peak in horizon, total expected demand, 90% interval
- Three tabs: **Demand Forecast**, **Model Comparison**, **Predicted vs Actual**
- Trailing 72-hour backtest, scatter plot and error distribution

| Predicted vs actual (selected window) | Trailing 72 h backtest |
|---|---|
| ![Window](reports/figures/predicted_vs_actual_window.png) | ![Backtest](reports/figures/backtest_72h.png) |

![Scatter and error distribution](reports/figures/scatter_error_distribution.png)

> The Ridge Regression screenshots above use the dashboard's **synthetic demo data** to illustrate the interface. Their metrics are not results on the real ferry dataset; see the Results section for those.

## 🚀 Getting Started

```bash
git clone https://github.com/Rohithummalla/ferry-ticket-demand-forecasting.git
cd ferry-ticket-demand-forecasting

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. To retrain the models, run `Ferry_Ticket_Demand_Forecasting_Colab.ipynb` in Jupyter or Google Colab.

## 📁 Project Structure

```text
ferry-ticket-demand-forecasting/
├── app.py                                        # Streamlit dashboard
├── requirements.txt
├── README.md
├── Ferry_Ticket_Demand_Forecasting_Colab.ipynb   # EDA, features, training
├── ferry_artifacts/                              # Outputs used by the dashboard
│   ├── cleaned_ferry_data.csv
│   ├── ferry_models.joblib
│   ├── metadata.json
│   └── latest_forecasts.csv
└── reports/
    ├── model_evaluation.csv
    └── figures/                                  # Dashboard screenshots
```

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit · Google Colab · Git/GitHub

## 🗺️ Roadmap

- [ ] Add Ridge Regression to the offline evaluation table
- [ ] Add SARIMA and Prophet models
- [ ] Add XGBoost
- [ ] Rolling-origin (walk-forward) validation
- [ ] Operational KPIs: peak miss rate, error drift, band width, forecast lead time
- [ ] Add weather and holiday features to improve peak prediction
- [ ] Deploy to Streamlit Community Cloud
- [ ] Research paper and executive summary in `reports/`

## ⚠️ Limitations

- Forecasts use historical patterns only; weather, events and holidays are not yet features.
- Uncertainty bands are residual-based approximations, not formal prediction intervals.
- Large demand peaks are still under-predicted (RMSE is about 4× MAE).

## 👤 Author

**Rohith Hummalla**, B.Tech, Machine Learning & Data Analytics
[GitHub](https://github.com/Rohithummalla) · [LinkedIn](https://www.linkedin.com/in/rohithummalla) .email@rohithummalla@gmail.com

## 📄 License

MIT License for educational and demonstration use. The dataset remains subject to the City of Toronto Open Data licence.

## 🙏 Acknowledgements

City of Toronto Open Data (Parks, Forestry & Recreation) · Unified Mentor
