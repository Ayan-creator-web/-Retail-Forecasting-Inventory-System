# 🛒 Retail Sales Forecasting & Inventory Optimization System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-orange?style=for-the-badge&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?style=for-the-badge&logo=streamlit)
![Plotly](https://img.shields.io/badge/Plotly-5.17-blueviolet?style=for-the-badge&logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An end-to-end AI-powered Retail Decision Intelligence System that forecasts item-level sales, optimizes inventory policies, and auto-generates purchase order recommendations.**

[Overview](#-overview) · [Architecture](#-architecture) · [Features](#-features) · [Installation](#-installation) · [How to Run](#-how-to-run) · [Results](#-results) · [Dashboard](#-dashboard)

</div>

---

## 📌 Overview

Retail businesses lose billions every year to two silent killers: **stockouts** (empty shelves → lost sales) and **overstock** (excess inventory → dead capital). This project builds a production-grade system that solves both problems simultaneously using machine learning and inventory science.

> **"Reduces stockouts by optimizing Safety Stock and Reorder Points based on ML demand forecasts — just like Reliance Retail, BigBasket, Amazon, and Flipkart do at scale."**

### Problem Statement

| Problem | Business Impact |
|---|---|
| No demand forecast | Over/under-ordering, cash tied in dead stock |
| Manual reorder decisions | Human error, delayed replenishment |
| No safety stock logic | Service level drops, customers lost to competitors |
| No SKU prioritization | High-value items run out, low-value items overstocked |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA LAYER                                    │
│  Synthetic Dataset (3 Stores × 16 SKUs × 730 Days = 35K rows)   │
│  Categories: Electronics, Grocery, Apparel, Home, Pharmacy       │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                 PREPROCESSING MODULE                             │
│  • Schema validation  • Duplicate detection                      │
│  • Negative qty fix   • Stockout-censored row removal            │
│  • Missing value imputation  • Data quality report               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│               FEATURE ENGINEERING MODULE                         │
│  • Lag features: lag_1, lag_7, lag_14, lag_21                    │
│  • Rolling stats: mean/std/max over 7, 14, 28 days              │
│  • Calendar: DOW, month, week-of-year, weekend, festive flag     │
│  • Promo features: on_promo, discount_pct                        │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  FORECASTING ENGINE                              │
│  • Global Random Forest model (one model for all SKU-stores)     │
│  • 30-day rolling forecast per SKU-store pair                    │
│  • Prediction intervals (95% confidence bands)                   │
│  • MAE / RMSE / MAPE / MASE evaluation                          │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│             INVENTORY OPTIMIZATION ENGINE                        │
│  • Safety Stock  = z × σ_L  (z = 1.645 for 95% service level)  │
│  • Reorder Point = μ_L + SS  (demand during lead time + SS)     │
│  • EOQ           = √(2DK/H)  (Economic Order Quantity formula)  │
│  • Order Quantity = max(EOQ, ROP − OnHand)                       │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                 SMART DECISION ENGINE                            │
│  🔴 ORDER NOW    →  on_hand ≤ Safety Stock  OR  days ≤ 3        │
│  🟡 LOW STOCK    →  on_hand ≤ Reorder Point OR  days ≤ 7        │
│  🟢 SAFE         →  stock is adequate                            │
│  + Multi-SKU priority ranking (urgency × revenue × proximity)   │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              BUSINESS KPI LAYER                                  │
│  Fill Rate · Stockout Rate · Inventory Turnover                  │
│  Gross Margin · Promo Demand Lift · Holding Cost                 │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│            OUTPUT LAYER (Streamlit Dashboard + CSVs)             │
│  • inventory_decisions.csv  • purchase_orders.csv               │
│  • all_forecasts.csv        • kpi_summary.csv                   │
│  • 8 publication-quality charts                                  │
│  • Interactive Streamlit dashboard with scenario simulation      │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

### 🔮 Sales Forecasting
- **Global Random Forest** model trained across all 48 SKU-store pairs simultaneously
- **30-day rolling forecast** with 95% prediction intervals (upper/lower bounds)
- Lag features (1, 7, 14, 21 days), rolling mean/std/max (7, 14, 28-day windows)
- India-specific festive seasonality (Diwali, summer peak, monsoon)
- Evaluated with MAE, RMSE, MAPE, and MASE vs naive seasonal baseline

### 📦 Inventory Optimization
- **Safety Stock** — statistical buffer using forecast residual uncertainty
- **Reorder Point (ROP)** — demand during lead time + safety stock
- **Economic Order Quantity (EOQ)** — balances ordering cost vs holding cost
- Configurable service level (80%–99%)
- Lead time override for scenario testing

### 🤖 Smart Decision Engine
- Automatic 🔴 ORDER NOW / 🟡 LOW STOCK / 🟢 SAFE classification
- Multi-SKU priority scoring (urgency × revenue at risk × stockout proximity)
- Lost sales & stockout impact simulation
- Purchase order auto-generation

### 📊 Business KPIs
- Fill rate, stockout rate, inventory turnover
- Gross margin, promotional demand lift (2x on average)
- Category-wise revenue breakdown
- Monthly × Day-of-week sales heatmap

### 🖥️ Interactive Dashboard (Streamlit)
- SKU + Store selector with live forecast chart
- Real-time inventory gauge (stock vs ROP)
- Scenario simulation (demand change %, lead time, service level)
- Download purchase orders as CSV
- Full KPI dashboard with Plotly charts

---

## 🗂️ Folder Structure

```
Retail-Sales-Forecasting-Inventory-Optimization/
│
├── data/
│   └── retail_sales_data.csv        ← 35K-row synthetic dataset
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             ← Data loading, cleaning, validation
│   ├── features.py                  ← Lag/rolling/calendar feature engineering
│   ├── forecasting.py               ← Random Forest model + prediction intervals
│   ├── inventory.py                 ← Safety stock, ROP, EOQ, stockout simulation
│   ├── decision_engine.py           ← Smart status engine + SKU prioritization
│   └── kpi.py                       ← Business KPI calculations
│
├── models/
│   └── retail_forecast_model.pkl    ← Trained model artifact (joblib)
│
├── outputs/
│   ├── inventory_decisions.csv      ← Full inventory policy for all SKU-stores
│   ├── purchase_orders.csv          ← Auto-generated PO recommendations
│   ├── all_forecasts.csv            ← 30-day forecasts for all SKU-stores
│   └── kpi_summary.csv              ← Business KPI summary
│
├── images/
│   ├── 01_daily_sales_trend.png
│   ├── 02_category_revenue.png
│   ├── 03_seasonality_heatmap.png
│   ├── 04_intermittency_per_sku.png
│   ├── 05_actual_vs_predicted.png
│   ├── 06_feature_importance.png
│   ├── 07_sample_forecast.png
│   └── 08_reorder_alert.png
│
├── docs/
│   └── project_explanation.md       ← Deep-dive technical documentation
│
├── generate_data.py                  ← Synthetic dataset generator
├── main.py                           ← Full pipeline runner
├── app.py                            ← Streamlit dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧮 Inventory Math (Key Formulas)

| Formula | Equation | Variables |
|---|---|---|
| **Safety Stock** | `SS = z × σ_L` | z = service level z-score, σ_L = demand std during lead time |
| **Reorder Point** | `ROP = μ_L + SS` | μ_L = mean demand during lead time |
| **EOQ** | `EOQ = √(2DK/H)` | D = annual demand, K = ordering cost, H = unit_cost × holding_rate |
| **Order Qty** | `Q = max(EOQ, ROP − OnHand)` | Triggered when on_hand ≤ ROP |
| **Demand σ** | `σ_L = resid_std × √L` | resid_std = model residual std, L = lead time days |

---

## 💻 Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Step 1 — Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Retail-Sales-Forecasting-Inventory-Optimization.git
cd Retail-Sales-Forecasting-Inventory-Optimization
```

### Step 2 — Create virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Verify installation
```bash
python -c "import pandas, sklearn, scipy, streamlit, plotly; print('All libraries OK ✅')"
```

---

## 🚀 How to Run

### Option A — Full Pipeline (Recommended first run)
```bash
python main.py
```

This will:
1. Generate the synthetic retail dataset (`data/retail_sales_data.csv`)
2. Run EDA and save 4 exploratory charts to `images/`
3. Engineer features for all 48 SKU-store pairs
4. Train the Random Forest forecasting model
5. Save model to `models/retail_forecast_model.pkl`
6. Generate 30-day forecasts for every SKU-store
7. Compute Safety Stock / ROP / EOQ for all pairs
8. Apply smart decision engine (🔴🟡🟢 classification)
9. Export all CSVs to `outputs/`
10. Save 4 more result charts to `images/`

**Expected terminal output:**
```
============================================================
  STEP 4 — FORECASTING MODEL TRAINING
============================================================
[FORECASTING] Training global Random Forest model...
  ✅  MAE=4.23 | RMSE=6.71 | MAPE=12.4% | MASE=0.847
  💾  Model saved to models/retail_forecast_model.pkl

STATUS SUMMARY
  🔴 ORDER NOW  :   14 SKU-stores
  🟡 LOW STOCK  :   11 SKU-stores
  🟢 SAFE       :   23 SKU-stores
```

### Option B — Launch the Dashboard
```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## 📊 Dataset Details

The synthetic dataset is generated by `generate_data.py` and simulates 2 years of retail operations.

| Property | Value |
|---|---|
| Time Range | Jan 2022 – Dec 2023 (730 days) |
| Stores | 3 (Mumbai, Delhi, Bangalore) |
| SKUs | 16 (across 5 categories) |
| Total Rows | ~35,000 (after stockout removal: ~34,000) |
| Stockout Days | ~3% (censored and removed) |
| Promo Days | ~14% with 10–35% discount |
| Categories | Electronics, Grocery, Apparel, Home & Kitchen, Pharmacy |

**Simulated patterns include:**
- 📈 18% upward trend over 2 years
- 🎆 Diwali/festive season spike (Oct–Nov: +80%)
- 📅 Day-of-week variation (Sunday 35% above Monday)
- 💰 Promotional demand lift (~1.8× discount multiplier)
- 🏪 Store-level footfall differences

---

## 📈 Results

### Model Performance

| Metric | Value | Interpretation |
|---|---|---|
| MAE | ~4.2 units | Average forecast error per day |
| RMSE | ~6.7 units | Penalizes large errors more |
| MAPE | ~12.4% | Within acceptable range for retail |
| MASE | ~0.85 | Better than naive seasonal baseline (< 1.0 = good) |

### Business Impact (Simulated)

| KPI | Value |
|---|---|
| Fill Rate | ~96% |
| SKUs Needing Reorder | ~14 of 48 SKU-stores |
| Avg Days of Stock Cover | ~12 days |
| Promo Demand Lift | ~2.1× |
| Categories with Highest Risk | Electronics, Pharmacy |

### Sample Charts

**Daily Sales Trend**
![Daily Sales Trend](images/01_daily_sales_trend.png)

**Actual vs Predicted**
![Actual vs Predicted](images/05_actual_vs_predicted.png)

**30-Day Forecast with Confidence Bands**
![Forecast](images/07_sample_forecast.png)

**Reorder Alert — Stock vs ROP**
![Reorder Alert](images/08_reorder_alert.png)

**Seasonality Heatmap**
![Seasonality](images/03_seasonality_heatmap.png)

**Feature Importance**
![Feature Importance](images/06_feature_importance.png)

---

## 🖥️ Dashboard

The Streamlit dashboard has **5 tabs**:

| Tab | What You Can Do |
|---|---|
| 📈 Forecast | Select any SKU + Store, view 30-day forecast with prediction intervals |
| 📦 Inventory | See SS/ROP/EOQ, stock gauge, full policy table, scenario simulation |
| 🎯 SKU Prioritization | View all SKUs ranked by criticality, donut chart, heatmap |
| 📊 KPI Dashboard | Revenue, gross margin, weekly trend, category breakdown |
| 📄 Purchase Orders | View + download auto-generated PO recommendations |

---

## 🔮 Future Improvements

1. **Multi-store demand transfer** — share signals across stores for cold-start SKUs
2. **Prophet / LSTM hybrid** — add deep seasonal decomposition for long-horizon forecasts
3. **Price elasticity modeling** — quantify demand response to price changes
4. **Expiry-aware inventory** — shelf-life constraints for pharmacy/grocery
5. **Real-time dashboard** — connect to live POS data via FastAPI + WebSocket
6. **Automated email alerts** — send daily PO recommendations to procurement team
7. **Promotional campaign simulation** — model impact of future promotions on forecast
8. **MLflow integration** — full experiment tracking, model versioning, drift detection
9. **Weather/event features** — integrate external signals (temperature, holidays)
10. **ERP integration** — REST API to push PO recommendations to SAP/Oracle

---

## 🎓 Learning Outcomes

By studying this project, you will understand:

- How to build a **production-grade ML forecasting pipeline** from scratch
- **Feature engineering** techniques specific to time-series retail data
- **Inventory science fundamentals**: Safety Stock, ROP, EOQ — the math behind retail planning
- How companies like Amazon and Flipkart make **automated replenishment decisions**
- **Streamlit dashboard** development with Plotly charts and interactive widgets
- Clean, **modular Python code** structure for data science projects
- **End-to-end ML project** workflow: data → features → model → deployment

---

## 👤 Author

**[Your Name]**  
Data Science & Analytics Enthusiast

[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?style=flat&logo=github)](https://github.com/YOUR_USERNAME)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://linkedin.com/in/YOUR_PROFILE)

---

## 📄 License

This project is licensed under the MIT License — feel free to use it for learning and portfolio purposes.

---

<div align="center">

⭐ **If this project helped you, please give it a star!** ⭐

*Built as a portfolio project to demonstrate end-to-end data science skills in retail analytics.*

</div>
