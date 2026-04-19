"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: src/preprocessing.py
  PURPOSE: Data loading, cleaning, and validation
=============================================================
"""

import pandas as pd
import numpy as np
import os


def load_and_validate(filepath: str) -> pd.DataFrame:
    """
    Load the raw dataset and run data quality checks.
    Returns a clean DataFrame ready for feature engineering.
    """
    print("\n[PREPROCESSING] Loading dataset...")
    df = pd.read_csv(filepath, parse_dates=['date'])

    # ── 1. Schema validation ───────────────────────────────
    required_cols = {
        'date', 'store_id', 'item_id', 'category',
        'qty_sold', 'price', 'unit_cost',
        'on_promo', 'discount_pct', 'stock_on_hand',
        'stockout_flag', 'lead_time_days',
        'ordering_cost', 'holding_cost_rate'
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # ── 2. Duplicate detection ─────────────────────────────
    dup_count = df.duplicated(['store_id', 'item_id', 'date']).sum()
    if dup_count > 0:
        print(f"  ⚠️  Found {dup_count} duplicate rows — dropping them.")
        df = df.drop_duplicates(['store_id', 'item_id', 'date'])

    # ── 3. Negative qty fix ────────────────────────────────
    neg_qty = (df['qty_sold'] < 0).sum()
    if neg_qty > 0:
        print(f"  ⚠️  Found {neg_qty} negative qty_sold values — clipping to 0.")
        df['qty_sold'] = df['qty_sold'].clip(lower=0)

    # ── 4. Fill missing values ─────────────────────────────
    df['on_promo']      = df['on_promo'].fillna(0).astype(int)
    df['discount_pct']  = df['discount_pct'].fillna(0.0)
    df['stockout_flag'] = df['stockout_flag'].fillna(0).astype(int)
    df['qty_sold']      = df['qty_sold'].fillna(0)

    # ── 5. Remove stockout-censored rows ───────────────────
    #    (stockout days show 0 sales but true demand was > 0)
    before = len(df)
    df_clean = df[df['stockout_flag'] == 0].copy()
    removed  = before - len(df_clean)
    if removed > 0:
        print(f"  ✅  Removed {removed:,} stockout-censored rows ({removed/before*100:.1f}%)")

    # ── 6. Sort correctly ──────────────────────────────────
    df_clean = df_clean.sort_values(['store_id', 'item_id', 'date']).reset_index(drop=True)

    # ── 7. Summary report ─────────────────────────────────
    print(f"  ✅  Clean dataset: {len(df_clean):,} rows | "
          f"{df_clean['item_id'].nunique()} SKUs | "
          f"{df_clean['store_id'].nunique()} stores")

    return df_clean


def get_data_quality_report(df: pd.DataFrame) -> dict:
    """Return a dictionary of data quality metrics for the dashboard."""
    total = len(df)
    return {
        'total_rows':        total,
        'unique_skus':       df['item_id'].nunique(),
        'unique_stores':     df['store_id'].nunique(),
        'date_range':        f"{df['date'].min().date()} → {df['date'].max().date()}",
        'missing_qty_pct':   round(df['qty_sold'].isna().mean() * 100, 2),
        'zero_demand_pct':   round((df['qty_sold'] == 0).mean() * 100, 2),
        'promo_days_pct':    round(df['on_promo'].mean() * 100, 2),
        'categories':        sorted(df['category'].unique().tolist()),
    }


def get_sku_store_pairs(df: pd.DataFrame):
    """Return sorted list of (store_id, item_id) tuples."""
    return sorted(df[['store_id', 'item_id']].drop_duplicates().values.tolist())


def filter_sku(df: pd.DataFrame, store_id: str, item_id: str) -> pd.DataFrame:
    """Filter dataframe to a single SKU-store time series."""
    mask = (df['store_id'] == store_id) & (df['item_id'] == item_id)
    return df[mask].sort_values('date').reset_index(drop=True)
