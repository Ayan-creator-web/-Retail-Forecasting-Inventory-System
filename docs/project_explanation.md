# 📖 Technical Project Explanation
## Retail Sales Forecasting & Inventory Optimization System

---

## Simple Language Explanation

Imagine you manage a supermarket. Every day you face two nightmares:

**Nightmare 1 — Stockout:** A customer wants to buy rice, but the shelf is empty. They walk out. You just lost the sale — and maybe that customer forever. This is called a **stockout**.

**Nightmare 2 — Overstock:** You ordered 500 units of a product that only sold 50. The rest sit in your warehouse, taking up space, costing you storage fees, and possibly expiring. This is called **overstock**.

This project solves both nightmares. It looks at 2 years of past sales, predicts future demand, and tells you exactly what to order, when, and how much.

---

## Technical Language Explanation

This system is an **end-to-end retail decision intelligence pipeline** that combines:

1. **Demand forecasting** using a global Random Forest model trained on engineered time-series features
2. **Inventory optimization** using classical operations research formulas (Safety Stock, Reorder Point, EOQ)
3. **Decision automation** using a rule-based engine that classifies replenishment urgency
4. **Business analytics** using KPI computation and scenario simulation

The forecasting grain is **store × item × day** with a **30-day horizon**.

---

## Why This Matters to Businesses

| Company | How They Use It |
|---|---|
| Amazon | Automated replenishment at every fulfillment center, minimizing out-of-stock rates |
| BigBasket | 2-hour delivery promise requires knowing stock levels 24hrs ahead |
| D-Mart | Tight margin business — overstock or stockout directly hits profitability |
| Reliance Retail | 2,000+ stores need centralized demand planning |
| Pharmacy chains | Expiry dates add urgency — can't overstock medicines |

---

## Complete Workflow

```
Step 1: Historical Data
        ↓
        Collect: date, store_id, item_id, qty_sold, price, promo_flag, 
                 stock_on_hand, lead_time, stockout_flag

Step 2: Data Cleaning
        ↓
        Remove: duplicates, negative quantities, stockout-censored rows
        Fill:   missing promo/price values with 0

Step 3: Feature Engineering
        ↓
        Create: lag_1, lag_7, lag_14, lag_21 (recent demand signals)
                rollmean_7/14/28 (level)
                rollstd_7/14/28 (volatility)
                rollmax_7/14/28 (peak demand)
                dow, month, week_of_year (calendar)
                is_weekend, is_festive, is_month_start
                on_promo, discount_pct (promotional)

Step 4: Model Training (Global Random Forest)
        ↓
        X = feature matrix (34 columns)
        y = qty_sold
        Split by SKU-store group (no leakage across series)
        Train RF on 80%, evaluate on 20%
        Report: MAE, RMSE, MAPE, MASE

Step 5: Forecasting
        ↓
        For each SKU-store pair:
          → Rolling 30-day forecast
          → Compute residual std from in-sample errors
          → Generate prediction intervals: forecast ± 1.645 × resid_std

Step 6: Inventory Policy
        ↓
        For each SKU-store:
          μ_L    = sum(forecast[:L])          ← demand during lead time
          σ_L    = resid_std × √L             ← std of demand during lead time
          SS     = 1.645 × σ_L                ← safety stock (95% service level)
          ROP    = μ_L + SS                   ← reorder point
          EOQ    = √(2 × D × K / H)           ← economic order quantity
          Q      = max(EOQ, ROP - on_hand)    ← recommended order qty (if triggered)

Step 7: Decision Engine
        ↓
        If on_hand ≤ SS OR days_of_stock ≤ 3 → 🔴 ORDER NOW
        If on_hand ≤ ROP OR days_of_stock ≤ 7 → 🟡 LOW STOCK
        Else                                   → 🟢 SAFE

Step 8: Outputs
        ↓
        → inventory_decisions.csv  (all SKU-store policies)
        → purchase_orders.csv      (PO recommendations for order-trigger SKUs)
        → all_forecasts.csv        (30-day forecasts)
        → kpi_summary.csv          (business KPIs)
        → 8 charts in images/
        → Streamlit dashboard
```

---

## Inventory Math Deep Dive

### Safety Stock
**Formula:** `SS = z × σ_L`

- **z** = 1.645 for 95% service level (from standard normal distribution)
- **σ_L** = standard deviation of demand during lead time
- **σ_L estimation:** `resid_std × √L` where resid_std = standard deviation of model forecast errors

**Intuition:** If we hold exactly the expected demand as inventory, we'll run out 50% of the time (since demand is uncertain). Safety stock is the extra buffer that absorbs demand spikes. The z-score determines how much protection we want — 95% means we'll have enough stock in 95 out of 100 replenishment cycles.

### Reorder Point
**Formula:** `ROP = μ_L + SS`

- **μ_L** = expected total demand during lead time (sum of 7-day/L-day forecast)
- This is the stock level at which to place an order so it arrives just as safety stock begins to be consumed

### Economic Order Quantity
**Formula:** `EOQ = √(2 × D × K / H)`

- **D** = annual demand (units/year)
- **K** = fixed cost per order placed (₹) — includes purchase processing, shipping fixed cost
- **H** = annual holding cost per unit = unit_cost × holding_rate (default 20%)

**Intuition:** Orders too small → frequent ordering → high ordering cost. Orders too large → excess inventory → high holding cost. EOQ balances these two opposing costs at the minimum of their sum.

### Days of Stock
**Formula:** `days_of_stock = on_hand / avg_daily_demand`

Used as a human-readable way to express urgency: "This SKU has 3.2 days of stock left."

---

## Feature Importance Explanation

The top features the Random Forest uses (in order):

1. **lag_7** — Same day last week is the strongest predictor of today's demand
2. **rollmean_14** — 2-week rolling average captures the current demand level
3. **lag_1** — Yesterday's sales (momentum signal)
4. **month** — Seasonal patterns (Oct/Nov Diwali peak)
5. **rollmean_28** — Monthly trend level
6. **dow** — Day-of-week effect (weekend vs weekday)
7. **rollstd_14** — Volatility signal (high std → need more safety stock)
8. **lag_14** — 2-week ago demand
9. **discount_pct** — Promotional impact on demand
10. **is_festive** — Festive season indicator

---

## Data Schema Reference

| Column | Type | Description |
|---|---|---|
| date | datetime | Transaction date |
| store_id | str | Store identifier (S001, S002, S003) |
| item_id | str | Product SKU identifier |
| category | str | Product category |
| qty_sold | int | Units sold that day |
| price | float | Selling price (₹) |
| unit_cost | float | Cost price (₹) |
| on_promo | int | 1 = promotional day, 0 = regular |
| discount_pct | float | Discount percentage (0.0 to 0.35) |
| stock_on_hand | int | Current inventory level |
| stockout_flag | int | 1 = stockout occurred, demand censored |
| lead_time_days | int | Supplier lead time (days) |
| ordering_cost | float | Fixed cost per purchase order (₹) |
| holding_cost_rate | float | Annual holding cost as fraction (0.20) |

---

## Troubleshooting Guide

### Problem: `ModuleNotFoundError`
**Cause:** Virtual environment not activated or package not installed.
**Fix:** 
```bash
pip install -r requirements.txt
```

### Problem: `KeyError: 'store_id'` 
**Cause:** `groupby().apply()` in older pandas versions drops group keys.
**Fix:** Already handled in the code using manual group iteration.

### Problem: Model training is very slow
**Cause:** Too many trees or too large a dataset.
**Fix:** In `src/forecasting.py`, reduce `n_estimators` from 100 to 50 for quick testing:
```python
rf = RandomForestRegressor(n_estimators=50, max_depth=8, ...)
```

### Problem: `FileNotFoundError: data/retail_sales_data.csv`
**Cause:** `generate_data.py` hasn't been run yet.
**Fix:** 
```bash
python generate_data.py
```

### Problem: Streamlit app shows "Model not found"
**Cause:** `main.py` hasn't been run to train and save the model.
**Fix:**
```bash
python main.py
streamlit run app.py
```

### Problem: Git push rejected
**Cause:** Large `.pkl` model file exceeds GitHub's 100MB limit.
**Fix:** Add to `.gitignore` or use Git LFS:
```bash
echo "models/*.pkl" >> .gitignore
git rm --cached models/retail_forecast_model.pkl
git commit -m "fix: remove large model file from tracking"
```

### Problem: `date` column not parsed correctly
**Cause:** CSV date format mismatch.
**Fix:** 
```python
df = pd.read_csv('data/retail_sales_data.csv', parse_dates=['date'])
```

---

## Future Enhancement Roadmap

### Phase 2 — Model Improvements
- [ ] Add Prophet for additional seasonal decomposition
- [ ] Implement Croston/SBA for intermittent demand SKUs (P0 > 0.4)
- [ ] Add LightGBM as a faster alternative to Random Forest
- [ ] Calibrated prediction intervals using conformal prediction

### Phase 3 — Inventory Enhancements
- [ ] Variable lead time: add `σ_LT` to the safety stock formula
- [ ] (s, S) policy for more sophisticated replenishment
- [ ] Expiry-aware ordering for pharmacy/grocery with shelf life constraints
- [ ] Multi-echelon inventory (distribution center → store)

### Phase 4 — MLOps
- [ ] MLflow experiment tracking
- [ ] Population Stability Index for feature drift detection
- [ ] Automated monthly retraining pipeline
- [ ] Model performance alerts when MAPE degrades

### Phase 5 — Production
- [ ] FastAPI REST endpoint: POST /replenishment → returns SS/ROP/Q
- [ ] Real-time POS data connector
- [ ] Email/Slack alerts for ORDER NOW SKUs
- [ ] Integration with ERP systems (SAP/Oracle API)
