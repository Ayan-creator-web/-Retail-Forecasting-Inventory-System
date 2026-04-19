"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: src/features.py
  PURPOSE: Feature engineering — lags, rolling stats, calendar
=============================================================
"""

import pandas as pd
import numpy as np


def make_features(sku_df: pd.DataFrame,
                  lags:    tuple = (1, 7, 14, 21),
                  windows: tuple = (7, 14, 28)) -> pd.DataFrame:
    """
    Create ML features for a single SKU-store time series.

    Features created:
      - lag_{n}        : qty_sold n periods ago  (captures recent trend)
      - rollmean_{w}   : rolling mean over w days (captures level)
      - rollstd_{w}    : rolling std over w days  (captures volatility)
      - rollmax_{w}    : rolling max over w days  (captures peak demand)
      - dow            : day of week (0=Mon … 6=Sun)
      - month          : calendar month (1–12)
      - week_of_year   : ISO week number
      - is_weekend     : 1 for Sat/Sun
      - is_month_start : 1 for first 3 days of month
      - on_promo       : promotional flag
      - discount_pct   : discount percentage
    """
    df = sku_df.copy().sort_values('date')

    # ── Lag features ──────────────────────────────────────
    for L in lags:
        df[f'lag_{L}'] = df['qty_sold'].shift(L)

    # ── Rolling statistics (shifted by 1 to avoid leakage) ─
    for W in windows:
        shifted = df['qty_sold'].shift(1)
        df[f'rollmean_{W}'] = shifted.rolling(W, min_periods=W // 2).mean()
        df[f'rollstd_{W}']  = shifted.rolling(W, min_periods=W // 2).std()
        df[f'rollmax_{W}']  = shifted.rolling(W, min_periods=W // 2).max()

    # ── Calendar features ─────────────────────────────────
    df['dow']           = df['date'].dt.dayofweek
    df['month']         = df['date'].dt.month
    df['week_of_year']  = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend']    = (df['date'].dt.dayofweek >= 5).astype(int)
    df['is_month_start'] = (df['date'].dt.day <= 3).astype(int)

    # ── Festival flag (simplified India calendar) ─────────
    df['is_festive'] = df['month'].isin([10, 11]).astype(int)

    # ── Drop rows with NaN from lag/rolling creation ──────
    df = df.dropna(subset=[f'lag_{max(lags)}'])

    return df.reset_index(drop=True)


def make_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to every SKU-store group."""
    print("[FEATURES] Engineering features for all SKU-store pairs...")

    # Apply per group; group_keys=False keeps store_id/item_id as regular columns
    parts = []
    for (store_id, item_id), grp in df.groupby(['store_id', 'item_id']):
        feat = make_features(grp.copy())
        # Ensure group keys are columns (they should be, but just in case)
        feat['store_id'] = store_id
        feat['item_id']  = item_id
        parts.append(feat)

    df_feat = pd.concat(parts, ignore_index=True)
    df_feat = df_feat.dropna().reset_index(drop=True)
    print(f"  ✅  Feature matrix: {df_feat.shape[0]:,} rows × {df_feat.shape[1]} columns")
    return df_feat


def get_feature_columns() -> list:
    """Return the ordered list of feature columns used for ML."""
    lag_cols     = [f'lag_{L}'       for L in (1, 7, 14, 21)]
    roll_means   = [f'rollmean_{W}'  for W in (7, 14, 28)]
    roll_stds    = [f'rollstd_{W}'   for W in (7, 14, 28)]
    roll_maxes   = [f'rollmax_{W}'   for W in (7, 14, 28)]
    calendar     = ['dow', 'month', 'week_of_year', 'is_weekend',
                    'is_month_start', 'is_festive']
    promo        = ['on_promo', 'discount_pct']
    return lag_cols + roll_means + roll_stds + roll_maxes + calendar + promo


def compute_intermittency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute P0 (zero-demand share) per SKU-store.
    SKUs with P0 > 0.4 are classified as 'intermittent'.
    """
    p0 = (
        df.groupby(['store_id', 'item_id'])['qty_sold']
          .apply(lambda s: (s == 0).mean())
          .reset_index()
          .rename(columns={'qty_sold': 'p_zero'})
    )
    p0['demand_type'] = p0['p_zero'].apply(
        lambda x: 'intermittent' if x > 0.40 else 'regular'
    )
    return p0
