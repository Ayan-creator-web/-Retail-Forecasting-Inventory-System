"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: src/kpi.py
  PURPOSE: Business KPI calculations for the dashboard
=============================================================
"""

import pandas as pd
import numpy as np


def compute_kpis(df: pd.DataFrame, inv_df: pd.DataFrame) -> dict:
    """
    Compute business-level KPIs across all stores and SKUs.

    Parameters
    ----------
    df     : Clean retail transactions DataFrame
    inv_df : Inventory policy DataFrame (output of decision_engine)

    Returns
    -------
    dict with all KPIs (ready for dashboard display)
    """

    total_rows = len(df)

    # ── Revenue KPIs ───────────────────────────────────────
    df['revenue']    = df['qty_sold'] * df['price']
    df['cogs']       = df['qty_sold'] * df['unit_cost']
    df['gross_margin']= df['revenue'] - df['cogs']

    total_revenue    = df['revenue'].sum()
    total_units_sold = df['qty_sold'].sum()
    avg_order_value  = df.groupby(['date', 'store_id'])['revenue'].sum().mean()
    gross_margin_pct = (df['gross_margin'].sum() / total_revenue * 100) if total_revenue > 0 else 0

    # ── Stockout KPIs ──────────────────────────────────────
    # Approx: days where stock status = ORDER NOW / LOW STOCK
    if 'status' in inv_df.columns:
        n_critical = (inv_df['status'] == 'ORDER NOW').sum()
        n_warning  = (inv_df['status'] == 'LOW STOCK').sum()
        n_safe     = (inv_df['status'] == 'SAFE').sum()
        n_total    = len(inv_df)
    else:
        n_critical = n_warning = n_safe = n_total = 0

    stockout_rate_pct = (n_critical / n_total * 100) if n_total > 0 else 0

    # ── Inventory Efficiency ───────────────────────────────
    avg_days_of_stock = inv_df['days_of_stock'].mean() if 'days_of_stock' in inv_df.columns else 0

    # Inventory turnover ≈ COGS / Avg Inventory Value
    avg_inventory_value = (
        (inv_df['on_hand'] * inv_df.get('unit_cost', 0)).mean()
        if 'on_hand' in inv_df.columns else 1
    )
    annual_cogs = df['cogs'].sum() * (365 / df['date'].nunique()) if df['date'].nunique() > 0 else 0
    inv_turnover = (annual_cogs / avg_inventory_value) if avg_inventory_value > 0 else 0

    # Fill rate: share of demand fulfilled (proxy: 1 - zero-sales days not from promo)
    non_promo   = df[df['on_promo'] == 0]
    fill_rate   = (non_promo['qty_sold'] > 0).mean() * 100

    # ── Holding cost ───────────────────────────────────────
    total_holding_cost = (
        inv_df['on_hand'] * inv_df.get('unit_cost', 0) * 0.20
    ).sum() if 'on_hand' in inv_df.columns else 0

    # ── Promo effectiveness ────────────────────────────────
    promo_days   = df[df['on_promo'] == 1]
    non_promo_d  = df[df['on_promo'] == 0]
    promo_lift   = (
        promo_days['qty_sold'].mean() / non_promo_d['qty_sold'].mean()
        if non_promo_d['qty_sold'].mean() > 0 else 1.0
    )

    return {
        # Revenue
        'total_revenue_inr':     round(total_revenue,    0),
        'total_units_sold':      int(total_units_sold),
        'avg_daily_revenue_inr': round(total_revenue / max(df['date'].nunique(), 1), 0),
        'gross_margin_pct':      round(gross_margin_pct, 1),
        'avg_order_value_inr':   round(avg_order_value,  0),
        # Service
        'fill_rate_pct':         round(fill_rate,         1),
        'stockout_rate_pct':     round(stockout_rate_pct, 1),
        'skus_order_now':        int(n_critical),
        'skus_low_stock':        int(n_warning),
        'skus_safe':             int(n_safe),
        # Inventory efficiency
        'inventory_turnover':    round(inv_turnover,      2),
        'avg_days_of_stock':     round(avg_days_of_stock, 1),
        'total_holding_cost_inr':round(total_holding_cost,0),
        # Promo
        'promo_demand_lift_x':   round(promo_lift,        2),
    }


def compute_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Category-wise sales summary."""
    df['revenue'] = df['qty_sold'] * df['price']
    summary = (
        df.groupby('category')
          .agg(
              total_qty    = ('qty_sold',  'sum'),
              total_revenue= ('revenue',   'sum'),
              avg_daily_qty= ('qty_sold',  'mean'),
              promo_days   = ('on_promo',  'sum'),
          )
          .round(2)
          .reset_index()
    )
    summary['revenue_share_pct'] = (
        summary['total_revenue'] / summary['total_revenue'].sum() * 100
    ).round(1)
    return summary.sort_values('total_revenue', ascending=False)


def compute_weekly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily sales to weekly for trend chart."""
    weekly = (
        df.groupby(pd.Grouper(key='date', freq='W'))
          .agg(
              qty_sold = ('qty_sold',  'sum'),
              revenue  = ('qty_sold',  lambda x: (x * df.loc[x.index, 'price']).sum()),
          )
          .reset_index()
          .rename(columns={'date': 'week_start'})
    )
    return weekly


def compute_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Month-wise sales volume for seasonality chart."""
    df2 = df.copy()
    df2['year_month'] = df2['date'].dt.to_period('M').astype(str)
    monthly = (
        df2.groupby('year_month')
           .agg(total_qty=('qty_sold', 'sum'),
                total_revenue=('revenue' if 'revenue' in df2 else 'qty_sold', 'sum'))
           .reset_index()
    )
    return monthly
