"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: src/inventory.py
  PURPOSE: Safety Stock, Reorder Point, EOQ calculations
=============================================================
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_inventory_policy(
    forecast_df:     pd.DataFrame,
    on_hand:         float,
    lead_time_days:  int,
    unit_cost:       float,
    ordering_cost:   float,
    holding_cost_rate: float = 0.20,
    service_level:   float  = 0.95,
    annual_demand:   float  = None,
) -> dict:
    """
    Compute full inventory policy parameters for one SKU-store.

    Parameters
    ----------
    forecast_df       : Output of forecasting.forecast_sku()
                        Must have columns: forecast, resid_std
    on_hand           : Current stock on hand (units)
    lead_time_days    : Supplier lead time (days)
    unit_cost         : Cost per unit (₹)
    ordering_cost     : Fixed cost per order placement (₹)
    holding_cost_rate : Annual holding cost as fraction of unit cost (e.g., 0.20 = 20%)
    service_level     : Target fill rate (e.g., 0.95 = 95%)
    annual_demand     : If None, estimated from forecast × 365/horizon

    Returns
    -------
    dict with: mu_L, sigma_L, safety_stock, ROP, EOQ, order_qty,
               holding_cost_per_unit, stockout_risk_pct, days_of_stock
    """

    # ── 1. Demand during lead time ─────────────────────────
    horizon = len(forecast_df)
    L       = min(lead_time_days, horizon)

    mu_L    = forecast_df['forecast'].iloc[:L].sum()          # expected demand during L days
    resid   = forecast_df['resid_std'].iloc[0]
    sigma_L = resid * np.sqrt(L)                              # demand std during lead time

    # ── 2. Safety Stock ────────────────────────────────────
    z  = norm.ppf(service_level)     # z-score for service level
    SS = z * sigma_L                 # Safety Stock = z × σ_L

    # ── 3. Reorder Point ──────────────────────────────────
    ROP = mu_L + SS

    # ── 4. Economic Order Quantity ─────────────────────────
    H = unit_cost * holding_cost_rate       # annual holding cost per unit
    D = annual_demand if annual_demand else \
        (forecast_df['forecast'].sum() * 365 / horizon)    # annualised demand

    if H > 0 and D > 0:
        EOQ = np.sqrt((2 * D * ordering_cost) / H)
    else:
        EOQ = mu_L

    # ── 5. Recommended order quantity ─────────────────────
    #    Order if on_hand <= ROP; quantity = max(EOQ, deficit to reach max stock)
    if on_hand <= ROP:
        order_qty = max(EOQ, ROP - on_hand + SS)
    else:
        order_qty = 0.0

    # ── 6. Derived metrics ─────────────────────────────────
    holding_cost_per_unit = H
    daily_demand_avg      = forecast_df['forecast'].mean()
    days_of_stock         = (on_hand / daily_demand_avg) if daily_demand_avg > 0 else 999
    stockout_risk_pct     = (1 - service_level) * 100

    return {
        # Core inventory parameters
        'mu_L':                 round(mu_L,  2),
        'sigma_L':              round(sigma_L, 2),
        'safety_stock':         round(SS,  2),
        'reorder_point':        round(ROP, 2),
        'eoq':                  round(EOQ, 2),
        'order_qty':            round(max(order_qty, 0), 2),
        # Derived metrics
        'on_hand':              round(on_hand, 2),
        'lead_time_days':       lead_time_days,
        'service_level_pct':    round(service_level * 100, 1),
        'holding_cost_per_unit':round(holding_cost_per_unit, 2),
        'daily_demand_avg':     round(daily_demand_avg, 2),
        'days_of_stock':        round(days_of_stock, 1),
        'stockout_risk_pct':    round(stockout_risk_pct, 1),
        'annual_demand_est':    round(D, 0),
        'ordering_cost':        ordering_cost,
    }


def run_inventory_for_all_skus(df: pd.DataFrame,
                                forecast_map: dict,
                                service_level: float = 0.95) -> pd.DataFrame:
    """
    Run inventory policy computation for every SKU-store pair.

    Parameters
    ----------
    df           : Clean retail dataframe
    forecast_map : Dict keyed by (store_id, item_id) → forecast_df
    service_level: Target service level

    Returns
    -------
    DataFrame with one row per SKU-store, all inventory metrics
    """
    results = []

    for (store_id, item_id), f_df in forecast_map.items():
        # Get latest row for this SKU-store
        sku_data = df[(df['store_id'] == store_id) & (df['item_id'] == item_id)]
        if sku_data.empty:
            continue

        last_row = sku_data.sort_values('date').iloc[-1]

        policy = compute_inventory_policy(
            forecast_df       = f_df,
            on_hand           = last_row['stock_on_hand'],
            lead_time_days    = int(last_row['lead_time_days']),
            unit_cost         = last_row['unit_cost'],
            ordering_cost     = last_row['ordering_cost'],
            holding_cost_rate = last_row['holding_cost_rate'],
            service_level     = service_level,
        )

        results.append({
            'store_id':         store_id,
            'item_id':          item_id,
            'category':         last_row['category'],
            **policy,
        })

    inv_df = pd.DataFrame(results)
    return inv_df


def simulate_stockout(sku_df: pd.DataFrame, forecast_df: pd.DataFrame) -> dict:
    """
    Simulate stockout scenario — what happens if no reorder is placed.
    Returns lost sales estimate and financial impact.
    """
    daily_demand = forecast_df['forecast'].values
    current_stock = sku_df.sort_values('date')['stock_on_hand'].iloc[-1]
    unit_cost     = sku_df['unit_cost'].iloc[-1]
    # Assume selling price = 1.45× unit cost
    price         = unit_cost * 1.45

    stock    = current_stock
    day_oos  = 0
    lost_qty = 0

    for demand in daily_demand:
        if stock <= 0:
            lost_qty += demand
            day_oos  += 1
        else:
            sold  = min(stock, demand)
            stock = max(stock - sold, 0)

    lost_revenue   = round(lost_qty * price, 2)
    lost_margin    = round(lost_qty * (price - unit_cost), 2)
    stockout_days  = day_oos

    return {
        'days_until_stockout': max(0, int(current_stock / max(forecast_df['forecast'].mean(), 0.01))),
        'stockout_days_in_horizon': stockout_days,
        'lost_sales_qty':           round(lost_qty, 0),
        'lost_revenue_inr':         lost_revenue,
        'lost_margin_inr':          lost_margin,
    }
