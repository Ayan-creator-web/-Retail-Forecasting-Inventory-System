"""
=============================================================
  RetailIQ — Demand Intelligence Platform
  FILE: main.py  [UPGRADED]
  PURPOSE: Orchestrated pipeline CLI with rich terminal output
  RUN   : python main.py [--fast] [--no-plots]
=============================================================
"""
import os, sys, time, argparse, warnings
warnings.filterwarnings('ignore')

import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import seaborn as sns

from generate_data       import generate_retail_data
from src.preprocessing   import load_and_validate, get_data_quality_report
from src.features        import make_all_features, compute_intermittency
from src.forecasting     import train_global_model, forecast_sku
from src.inventory       import run_inventory_for_all_skus, simulate_stockout
from src.decision_engine import add_decisions, prioritize_skus, generate_purchase_orders
from src.kpi             import compute_kpis, compute_category_summary

# ── Paths ──────────────────────────────────────────────────
DATA_PATH   = 'data/retail_sales_data.csv'
OUTPUTS_DIR = 'outputs'
IMAGES_DIR  = 'images'
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR,  exist_ok=True)

# ── Matplotlib dark theme ──────────────────────────────────
plt.rcParams.update({
    'figure.facecolor':  '#080C14',
    'axes.facecolor':    '#0D1929',
    'axes.edgecolor':    '#1A2F50',
    'axes.labelcolor':   '#7A90B0',
    'text.color':        '#C9D6E8',
    'xtick.color':       '#4A6A90',
    'ytick.color':       '#4A6A90',
    'grid.color':        '#0F1E35',
    'grid.alpha':        1.0,
    'figure.titlesize':  13,
    'axes.titlesize':    11,
    'axes.titlecolor':   '#C9D6E8',
    'font.family':       'DejaVu Sans',
})
BLUE  = '#38BDF8'; PURPLE= '#818CF8'; GREEN = '#10B981'
AMBER = '#F59E0B'; RED   = '#EF4444'; TEAL  = '#14B8A6'
CAT_COLORS = [BLUE, PURPLE, GREEN, AMBER, '#EC4899']

# ── CLI helpers ────────────────────────────────────────────
W = 62
def header(title: str):
    print(f"\n{'═'*W}")
    print(f"  {title}")
    print(f"{'═'*W}")

def step(msg: str): print(f"  ○ {msg}")
def ok(msg: str):   print(f"  ✅ {msg}")
def warn(msg: str): print(f"  ⚠️  {msg}")
def kv(k, v):       print(f"  {'·'+k:<28} {v}")

def progress_bar(n, total, width=30):
    filled = int(width * n / total)
    bar    = '█'*filled + '░'*(width-filled)
    pct    = 100*n/total
    print(f"  [{bar}] {pct:5.1f}%  ({n}/{total})", end='\r')


# ═══════════════════════════════════════════════════════════
def run_pipeline(fast=False, no_plots=False):

    t0 = time.time()

    # ── STEP 1 — DATA ──────────────────────────────────────
    header("STEP 1 · DATA GENERATION & VALIDATION")
    if not os.path.exists(DATA_PATH):
        step("Generating synthetic retail dataset...")
        generate_retail_data(verbose=False)
        ok("Dataset generated")
    else:
        step("Loading existing dataset...")

    df_raw  = load_and_validate(DATA_PATH)
    quality = get_data_quality_report(df_raw)
    ok(f"{quality['total_rows']:,} rows · {quality['unique_skus']} SKUs · "
       f"{quality['unique_stores']} stores · {quality['date_range']}")
    kv("Stockout rows removed", f"~{quality.get('missing_qty_pct',0):.1f}%")
    kv("Promo days",            f"{quality['promo_days_pct']:.1f}%")
    kv("Categories",            ", ".join(quality['categories']))

    # ── STEP 2 — EDA ───────────────────────────────────────
    if not no_plots:
        header("STEP 2 · EXPLORATORY DATA ANALYSIS")
        df_raw['revenue'] = df_raw['qty_sold'] * df_raw['price']
        _plot_eda(df_raw)

    # ── STEP 3 — FEATURES ──────────────────────────────────
    header("STEP 3 · FEATURE ENGINEERING")
    df_feat = make_all_features(df_raw)
    ok(f"Feature matrix: {df_feat.shape[0]:,} rows × {df_feat.shape[1]} columns")

    intermit = compute_intermittency(df_raw)
    n_inter  = (intermit['demand_type']=='intermittent').sum()
    ok(f"Intermittent SKUs (P0>0.4): {n_inter} / {len(intermit)}")

    # ── STEP 4 — TRAIN ─────────────────────────────────────
    header("STEP 4 · MULTI-MODEL TRAINING & AUTO-SELECTION")
    artifact = train_global_model(df_feat)

    if not no_plots:
        _plot_actuals_vs_pred(artifact)
        _plot_feature_importance(artifact)

    # ── STEP 5 — FORECAST ──────────────────────────────────
    header("STEP 5 · 30-DAY FORECASTING — ALL SKU-STORES")
    sku_pairs    = df_raw[['store_id','item_id']].drop_duplicates().values.tolist()
    forecast_map = {}
    n = len(sku_pairs)

    for i, (sid, iid) in enumerate(sku_pairs):
        progress_bar(i+1, n)
        sku_df = df_raw[(df_raw['store_id']==sid)&(df_raw['item_id']==iid)].copy()
        if len(sku_df) < 30: continue
        f_df = forecast_sku(sku_df, artifact, horizon=30)
        if f_df is not None and not f_df.empty:
            forecast_map[(sid,iid)] = f_df

    print()  # newline after progress bar
    ok(f"Forecasts generated for {len(forecast_map)} / {n} SKU-store pairs")

    if not no_plots and forecast_map:
        _plot_sample_forecast(df_raw, forecast_map)

    # ── STEP 6 — INVENTORY ─────────────────────────────────
    header("STEP 6 · INVENTORY OPTIMIZATION ENGINE")
    cost_map = df_raw.groupby('item_id')['unit_cost'].mean().to_dict()
    inv_df   = run_inventory_for_all_skus(df_raw, forecast_map, service_level=0.95)
    inv_df['unit_cost'] = inv_df['item_id'].map(cost_map)
    inv_df   = add_decisions(inv_df)
    inv_df   = prioritize_skus(inv_df, df_raw)

    n_now = (inv_df['status']=='ORDER NOW').sum()
    n_low = (inv_df['status']=='LOW STOCK').sum()
    n_saf = (inv_df['status']=='SAFE').sum()
    kv("🔴 ORDER NOW",  f"{n_now} SKU-stores")
    kv("🟡 LOW STOCK",  f"{n_low} SKU-stores")
    kv("🟢 SAFE",       f"{n_saf} SKU-stores")
    ok("Inventory policy computed with Safety Stock / ROP / EOQ")

    if not no_plots:
        _plot_reorder_alert(inv_df)

    # ── STEP 7 — STOCKOUT SIM ──────────────────────────────
    header("STEP 7 · STOCKOUT IMPACT SIMULATION")
    critical = inv_df[inv_df['status']=='ORDER NOW'].head(5)
    for _, row in critical.iterrows():
        key = (row['store_id'], row['item_id'])
        if key not in forecast_map: continue
        sku_df = df_raw[(df_raw['store_id']==row['store_id'])&
                        (df_raw['item_id']==row['item_id'])].copy()
        sim = simulate_stockout(sku_df, forecast_map[key])
        kv(f"{row['item_id']} @ {row['store_id']}",
           f"Lost ₹{sim['lost_revenue_inr']:,.0f} · {sim['lost_sales_qty']:.0f} units · "
           f"{sim['stockout_days_in_horizon']} OOS days")

    # ── STEP 8 — KPIS ──────────────────────────────────────
    header("STEP 8 · BUSINESS KPIs")
    kpis     = compute_kpis(df_raw, inv_df)
    cat_summ = compute_category_summary(df_raw)
    kv("Total Revenue",      f"₹{kpis['total_revenue_inr']/1e6:.2f}M")
    kv("Gross Margin",       f"{kpis['gross_margin_pct']:.1f}%")
    kv("Fill Rate",          f"{kpis['fill_rate_pct']:.1f}%")
    kv("Inventory Turnover", f"{kpis['inventory_turnover']:.2f}×")
    kv("Avg Days of Stock",  f"{kpis['avg_days_of_stock']:.1f} days")
    kv("Promo Demand Lift",  f"{kpis['promo_demand_lift_x']:.2f}×")

    # ── STEP 9 — EXPORT ────────────────────────────────────
    header("STEP 9 · EXPORTING OUTPUTS")

    inv_df.to_csv(f'{OUTPUTS_DIR}/inventory_decisions.csv', index=False)
    ok(f"inventory_decisions.csv ({len(inv_df)} rows)")

    po_df = generate_purchase_orders(inv_df)
    if not po_df.empty:
        po_df.to_csv(f'{OUTPUTS_DIR}/purchase_orders.csv', index=False)
        ok(f"purchase_orders.csv ({len(po_df)} rows · {po_df['recommended_order_qty'].sum():,.0f} units)")

    all_f = []
    for (sid,iid), fdf in forecast_map.items():
        fdf2 = fdf.copy(); fdf2['store_id']=sid; fdf2['item_id']=iid
        all_f.append(fdf2)
    pd.concat(all_f).to_csv(f'{OUTPUTS_DIR}/all_forecasts.csv', index=False)
    ok(f"all_forecasts.csv ({len(forecast_map)} SKU-store × 30-day horizon)")

    pd.DataFrame([kpis]).to_csv(f'{OUTPUTS_DIR}/kpi_summary.csv', index=False)
    ok("kpi_summary.csv")

    # ── DONE ───────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'═'*W}")
    print(f"  ✅  PIPELINE COMPLETE in {elapsed:.1f}s")
    print(f"{'═'*W}")
    print(f"  Outputs : ./{OUTPUTS_DIR}/")
    print(f"  Images  : ./{IMAGES_DIR}/")
    print(f"\n  Launch dashboard:  streamlit run app.py")
    print(f"{'═'*W}\n")


# ───────────────────────────────────────────────────────────
# PLOTTING HELPERS
# ───────────────────────────────────────────────────────────
def _plot_eda(df):
    # (a) Daily trend
    daily = df.groupby('date')['qty_sold'].sum().reset_index()
    fig, ax = plt.subplots(figsize=(14,4))
    fig.patch.set_facecolor('#080C14')
    ax.fill_between(daily['date'], daily['qty_sold'], alpha=0.15, color=BLUE)
    ax.plot(daily['date'], daily['qty_sold'], lw=1.3, color=BLUE)
    ax.set_title('Total Daily Sales Volume — All Stores & SKUs', pad=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.set_ylabel('Units Sold'); ax.grid(True, ls=':')
    plt.xticks(rotation=30); plt.tight_layout()
    plt.savefig(f'{IMAGES_DIR}/01_daily_sales_trend.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("01_daily_sales_trend.png")

    # (b) Category revenue
    cat_rev = df.groupby('category')['revenue'].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8,4)); fig.patch.set_facecolor('#080C14')
    bars = ax.barh(cat_rev.index, cat_rev.values, color=CAT_COLORS[:len(cat_rev)], height=0.6, edgecolor='#080C14')
    ax.set_title('Revenue by Category', pad=10); ax.set_xlabel('Revenue (₹)'); ax.grid(True, axis='x', ls=':')
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/02_category_revenue.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("02_category_revenue.png")

    # (c) Seasonality heatmap
    df2 = df.copy()
    df2['month'] = df2['date'].dt.month; df2['dow'] = df2['date'].dt.dayofweek
    pivot = df2.groupby(['month','dow'])['qty_sold'].mean().unstack()
    pivot.columns = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    pivot.index   = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    fig, ax = plt.subplots(figsize=(10,5)); fig.patch.set_facecolor('#080C14')
    sns.heatmap(pivot, cmap='Blues', ax=ax, linewidths=0.3,
                linecolor='#080C14', cbar_kws={'label':'Avg Units/Day'}, annot=False)
    ax.set_title('Monthly × DOW Demand Pattern', pad=10)
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/03_seasonality_heatmap.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("03_seasonality_heatmap.png")

    # (d) Intermittency
    inter = compute_intermittency(df).sort_values('p_zero', ascending=False)
    fig, ax = plt.subplots(figsize=(12,4)); fig.patch.set_facecolor('#080C14')
    colors = [RED if t=='intermittent' else BLUE for t in inter['demand_type']]
    ax.bar(range(len(inter)), inter['p_zero']*100, color=colors, edgecolor='#080C14', width=0.8)
    ax.axhline(40, color=AMBER, ls='--', lw=1, label='40% threshold')
    ax.set_title('Zero-Demand Share per SKU-Store', pad=10)
    ax.set_xlabel('SKU Index'); ax.set_ylabel('% Zero-Demand Days'); ax.legend()
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/04_intermittency.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("04_intermittency.png")

def _plot_actuals_vs_pred(artifact):
    act  = artifact['test_actuals'][:250]
    pred = artifact['test_preds'][:250]
    fig, ax = plt.subplots(figsize=(12,4)); fig.patch.set_facecolor('#080C14')
    ax.plot(act,  lw=1.3, color=BLUE,   label='Actual', alpha=0.9)
    ax.plot(pred, lw=1.3, color=PURPLE, label=f"Predicted ({artifact['model_name']})",
            ls='--', alpha=0.85)
    m = artifact['metrics']
    ax.set_title(f"Actual vs Predicted  |  MAE={m['MAE']}  MAPE={m['MAPE']}%  MASE={m['MASE']}", pad=10)
    ax.set_xlabel('Sample'); ax.set_ylabel('Units'); ax.legend(); ax.grid(True, ls=':')
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/05_actual_vs_predicted.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("05_actual_vs_predicted.png")

    # Model comparison bar
    comp = artifact.get('comparison', pd.DataFrame())
    if not comp.empty:
        non_naive = comp[comp['Model']!='Naive Seasonal'].copy()
        fig, axes = plt.subplots(1,2, figsize=(10,4)); fig.patch.set_facecolor('#080C14')
        for ax, metric in zip(axes, ['MAE','MAPE']):
            vals   = non_naive[metric].astype(float)
            colors = [GREEN if s else BLUE for s in non_naive['Selected']]
            bars   = ax.bar(non_naive['Model'], vals, color=colors, edgecolor='#080C14')
            ax.set_title(f'{metric} Comparison (lower=better)', pad=8)
            ax.set_ylabel(metric); ax.grid(True, axis='y', ls=':')
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01*vals.max(),
                        f'{v:.2f}', ha='center', va='bottom', fontsize=8, color='#7A90B0')
        plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/06_model_comparison.png', dpi=150, facecolor='#080C14')
        plt.close(); ok("06_model_comparison.png")

def _plot_feature_importance(artifact):
    from src.forecasting import get_feature_importance
    fi = get_feature_importance(artifact, top_n=12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8,5)); fig.patch.set_facecolor('#080C14')
    bars = ax.barh(fi['feature'], fi['importance'],
                   color=[PURPLE if i==len(fi)-1 else BLUE for i in range(len(fi))],
                   edgecolor='#080C14', height=0.7)
    ax.set_title('Top Feature Importances', pad=10); ax.set_xlabel('Importance'); ax.grid(True, axis='x', ls=':')
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/07_feature_importance.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("07_feature_importance.png")

def _plot_sample_forecast(df_raw, forecast_map):
    key     = list(forecast_map.keys())[0]
    f_df    = forecast_map[key]
    sku_df  = df_raw[(df_raw['store_id']==key[0])&(df_raw['item_id']==key[1])].tail(70)
    fig, ax = plt.subplots(figsize=(13,5)); fig.patch.set_facecolor('#080C14')
    ax.fill_between(sku_df['date'], sku_df['qty_sold'], alpha=0.1, color=BLUE)
    ax.plot(sku_df['date'], sku_df['qty_sold'], lw=1.5, color=BLUE, label='Historical')
    ax.plot(f_df['date'],   f_df['forecast'],   lw=2.2, color=PURPLE, ls='--', label='Forecast')
    ax.fill_between(f_df['date'], f_df['lower_bound'], f_df['upper_bound'],
                    alpha=0.15, color=PURPLE, label='95% PI')
    ax.axvline(sku_df['date'].max(), color='#1E3A5F', ls=':', lw=1)
    ax.set_title(f"30-Day Forecast — {key[1]} @ {key[0]}", pad=10)
    ax.set_xlabel(''); ax.set_ylabel('Units Sold'); ax.legend(); ax.grid(True, ls=':')
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/08_sample_forecast.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("08_sample_forecast.png")

def _plot_reorder_alert(inv_df):
    alert = inv_df[inv_df['status']=='ORDER NOW'].head(8)
    if alert.empty: return
    fig, ax = plt.subplots(figsize=(12,5)); fig.patch.set_facecolor('#080C14')
    x, w = np.arange(len(alert)), 0.35
    ax.bar(x-w/2, alert['on_hand'],       w, label='On Hand',      color=BLUE,  edgecolor='#080C14')
    ax.bar(x+w/2, alert['reorder_point'], w, label='Reorder Point', color=RED,   edgecolor='#080C14', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['item_id']}\n{r['store_id']}" for _,r in alert.iterrows()],
                        rotation=30, ha='right', fontsize=8)
    ax.set_title('🔴 Critical SKUs — Stock On Hand vs Reorder Point', pad=10)
    ax.set_ylabel('Units'); ax.legend(); ax.grid(True, axis='y', ls=':')
    plt.tight_layout(); plt.savefig(f'{IMAGES_DIR}/09_reorder_alerts.png', dpi=150, facecolor='#080C14')
    plt.close(); ok("09_reorder_alerts.png")


# ═══════════════════════════════════════════════════════════
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RetailIQ Pipeline')
    parser.add_argument('--fast',     action='store_true', help='Skip plots for speed')
    parser.add_argument('--no-plots', action='store_true', help='Skip all visualizations')
    args = parser.parse_args()

    print(f"\n{'═'*W}")
    print(f"  ⬡  RetailIQ — Demand Intelligence Platform")
    print(f"  Retail Sales Forecasting & Inventory Optimization")
    print(f"{'═'*W}")

    run_pipeline(fast=args.fast, no_plots=args.no_plots or args.fast)
