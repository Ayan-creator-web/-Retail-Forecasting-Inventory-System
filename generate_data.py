"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: generate_data.py
  PURPOSE: Generate realistic synthetic retail sales dataset
=============================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

np.random.seed(42)

# ── Store & Item Configuration ─────────────────────────────
STORES = {
    'S001': {'name': 'Mumbai Central',  'city': 'Mumbai',    'footfall': 1.3},
    'S002': {'name': 'Delhi North',     'city': 'Delhi',     'footfall': 1.1},
    'S003': {'name': 'Bangalore Tech',  'city': 'Bangalore', 'footfall': 1.0},
}

ITEM_CATALOG = {
    # item_id : {category, base_demand, unit_cost, lead_time, ordering_cost}
    'ELEC_001': {'category': 'Electronics',    'base': 12,  'unit_cost': 8500,  'lead_time': 7,  'order_cost': 800},
    'ELEC_002': {'category': 'Electronics',    'base': 22,  'unit_cost': 3200,  'lead_time': 5,  'order_cost': 600},
    'ELEC_003': {'category': 'Electronics',    'base': 8,   'unit_cost': 14000, 'lead_time': 10, 'order_cost': 1000},
    'ELEC_004': {'category': 'Electronics',    'base': 30,  'unit_cost': 1800,  'lead_time': 3,  'order_cost': 400},
    'GROC_001': {'category': 'Grocery',        'base': 180, 'unit_cost': 45,    'lead_time': 2,  'order_cost': 200},
    'GROC_002': {'category': 'Grocery',        'base': 220, 'unit_cost': 28,    'lead_time': 1,  'order_cost': 150},
    'GROC_003': {'category': 'Grocery',        'base': 90,  'unit_cost': 110,   'lead_time': 2,  'order_cost': 250},
    'GROC_004': {'category': 'Grocery',        'base': 140, 'unit_cost': 75,    'lead_time': 2,  'order_cost': 200},
    'APRL_001': {'category': 'Apparel',        'base': 45,  'unit_cost': 750,   'lead_time': 5,  'order_cost': 500},
    'APRL_002': {'category': 'Apparel',        'base': 38,  'unit_cost': 1100,  'lead_time': 5,  'order_cost': 500},
    'APRL_003': {'category': 'Apparel',        'base': 25,  'unit_cost': 2200,  'lead_time': 7,  'order_cost': 600},
    'HOME_001': {'category': 'Home & Kitchen', 'base': 35,  'unit_cost': 480,   'lead_time': 4,  'order_cost': 400},
    'HOME_002': {'category': 'Home & Kitchen', 'base': 28,  'unit_cost': 920,   'lead_time': 4,  'order_cost': 450},
    'HOME_003': {'category': 'Home & Kitchen', 'base': 55,  'unit_cost': 320,   'lead_time': 3,  'order_cost': 350},
    'PHRM_001': {'category': 'Pharmacy',       'base': 95,  'unit_cost': 85,    'lead_time': 2,  'order_cost': 200},
    'PHRM_002': {'category': 'Pharmacy',       'base': 70,  'unit_cost': 140,   'lead_time': 2,  'order_cost': 250},
}

# Month-wise seasonality multipliers (India retail calendar)
MONTHLY_SEASONALITY = {
    1:  1.15,   # Jan – New Year clearance
    2:  0.90,   # Feb – slow month
    3:  0.95,   # Mar – year-end restocking
    4:  1.00,   # Apr – summer begins
    5:  1.10,   # May – summer peak
    6:  0.85,   # Jun – monsoon, slow
    7:  0.80,   # Jul – monsoon
    8:  0.90,   # Aug – Independence Day
    9:  1.10,   # Sep – festive prep
    10: 1.80,   # Oct – Diwali season ⭐
    11: 1.60,   # Nov – post-Diwali sales
    12: 1.30,   # Dec – year-end / Christmas
}

# Day-of-week multipliers
DOW_MULT = [0.80, 0.85, 0.95, 1.00, 1.15, 1.55, 1.35]  # Mon→Sun


def generate_retail_data(start='2022-01-01', end='2023-12-31', verbose=True):
    """Generate a complete 2-year synthetic retail dataset."""

    dates = pd.date_range(start, end, freq='D')
    records = []

    for store_id, store_info in STORES.items():
        for item_id, item_info in ITEM_CATALOG.items():

            base = item_info['base'] * store_info['footfall']

            for i, date in enumerate(dates):
                # Gradual upward trend (+18% over 2 years)
                trend_factor = 1.0 + (i / len(dates)) * 0.18

                # Seasonality
                month_factor = MONTHLY_SEASONALITY[date.month]
                dow_factor   = DOW_MULT[date.dayofweek]

                # Category-specific seasonality tweaks
                if item_info['category'] == 'Apparel' and date.month in [10, 11]:
                    month_factor *= 1.3   # extra Diwali boost for apparel
                if item_info['category'] == 'Electronics' and date.month in [10, 11]:
                    month_factor *= 1.5   # electronics sales spike

                # Promotion (random ~15% days; higher probability in Oct/Nov)
                promo_prob  = 0.25 if date.month in [10, 11] else 0.12
                on_promo    = int(np.random.random() < promo_prob)
                discount_pct = round(np.random.uniform(0.10, 0.35), 2) if on_promo else 0.0
                promo_lift  = 1 + discount_pct * 1.8 if on_promo else 1.0

                # Expected demand
                mu = base * trend_factor * month_factor * dow_factor * promo_lift

                # Add noise (Poisson distribution — realistic for retail)
                qty_sold = int(np.random.poisson(max(mu, 0.5)))

                # Stockout simulation (3% of days, higher for low-stock items)
                stockout_flag = int(np.random.random() < 0.03)
                if stockout_flag:
                    qty_sold = 0   # censored demand

                # Realistic stock-on-hand (random starting level)
                stock_on_hand = int(np.random.uniform(base * 1.5, base * 8))

                # Price (mark-up over unit cost)
                price = round(item_info['unit_cost'] * np.random.uniform(1.30, 1.60), 2)

                records.append({
                    'date':             date,
                    'store_id':         store_id,
                    'store_name':       store_info['name'],
                    'city':             store_info['city'],
                    'item_id':          item_id,
                    'category':         item_info['category'],
                    'qty_sold':         qty_sold,
                    'price':            price,
                    'unit_cost':        item_info['unit_cost'],
                    'on_promo':         on_promo,
                    'discount_pct':     discount_pct,
                    'stock_on_hand':    stock_on_hand,
                    'stockout_flag':    stockout_flag,
                    'lead_time_days':   item_info['lead_time'],
                    'ordering_cost':    item_info['order_cost'],
                    'holding_cost_rate':0.20,
                })

    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['store_id', 'item_id', 'date']).reset_index(drop=True)

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/retail_sales_data.csv', index=False)

    if verbose:
        print("=" * 60)
        print("  ✅  SYNTHETIC DATASET GENERATED SUCCESSFULLY")
        print("=" * 60)
        print(f"  Total rows  : {len(df):>12,}")
        print(f"  Stores      : {df['store_id'].nunique():>12}")
        print(f"  SKUs        : {df['item_id'].nunique():>12}")
        print(f"  Date range  : {df['date'].min().date()} → {df['date'].max().date()}")
        print(f"  Categories  : {', '.join(df['category'].unique())}")
        print(f"  Saved to    : data/retail_sales_data.csv")
        print("=" * 60)

    return df


if __name__ == '__main__':
    generate_retail_data()
