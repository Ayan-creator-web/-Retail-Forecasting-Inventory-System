"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: app.py  [COMPLETE REDESIGN — Dark Command Center]
  RUN : streamlit run app.py
=============================================================
"""
import streamlit as st, pandas as pd, numpy as np
import plotly.graph_objects as go, plotly.express as px
from plotly.subplots import make_subplots
import os, io, warnings
warnings.filterwarnings('ignore')

# ── Page config (MUST be first Streamlit call) ─────────────
st.set_page_config(
    page_title="RetailIQ — Demand Intelligence",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════
#  DESIGN SYSTEM  — Dark Command Center
# ═══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&family=Manrope:wght@300;400;500;600&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
    background-color: #080C14;
    color: #C9D6E8;
}
.stApp { background: #080C14; }
.main .block-container { padding: 1.5rem 2rem 3rem; max-width: 1600px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0C1220 !important;
    border-right: 1px solid #1A2640;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label {
    color: #7A90B0 !important; font-size:0.75rem; letter-spacing:0.1em; text-transform:uppercase;
}
[data-testid="stSidebar"] div[data-baseweb="select"] {
    background:#111D30 !important; border:1px solid #1E3050 !important; border-radius:6px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0C1220;
    border-bottom: 1px solid #1A2640;
    gap: 0;
    padding: 0 0.5rem;
}
.stTabs [data-baseweb="tab"] {
    color: #4A6080 !important;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.9rem 1.4rem;
    border-bottom: 2px solid transparent;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    color: #38BDF8 !important;
    border-bottom: 2px solid #38BDF8 !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: #080C14;
    padding: 1.5rem 0 0;
}

/* ── Metric cards ── */
div[data-testid="stMetric"] {
    background: #0D1929;
    border: 1px solid #1A2F50;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    position: relative;
    overflow: hidden;
}
div[data-testid="stMetric"]::before {
    content: '';
    position: absolute; top:0; left:0; right:0; height:2px;
    background: linear-gradient(90deg, #38BDF8, #818CF8);
}
div[data-testid="stMetric"] label {
    color: #4A6A90 !important; font-size:0.7rem !important;
    letter-spacing:0.12em; text-transform:uppercase; font-weight:600;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #E2EAF5 !important; font-family:'Syne',sans-serif; font-size:1.6rem !important; font-weight:700;
}
div[data-testid="stMetric"] [data-testid="stMetricDelta"] { font-size:0.75rem !important; }

/* ── Alert cards ── */
.alert-critical {
    background: linear-gradient(135deg,#1A0A0A,#200D0D);
    border:1px solid #7F1D1D; border-left:4px solid #EF4444;
    border-radius:10px; padding:1.2rem 1.5rem;
}
.alert-warning {
    background: linear-gradient(135deg,#1A1200,#201500);
    border:1px solid #78350F; border-left:4px solid #F59E0B;
    border-radius:10px; padding:1.2rem 1.5rem;
}
.alert-safe {
    background: linear-gradient(135deg,#061510,#0A1A12);
    border:1px solid #064E3B; border-left:4px solid #10B981;
    border-radius:10px; padding:1.2rem 1.5rem;
}
.alert-title { font-family:'Syne',sans-serif; font-size:1.4rem; font-weight:800; margin:0 0 0.3rem; }
.alert-action { color:#94A3B8; font-size:0.85rem; margin:0.4rem 0 0; }
.reason-chip {
    display:inline-block; background:#0D1929; border:1px solid #1E3A5F;
    border-radius:4px; padding:0.2rem 0.6rem; font-size:0.72rem;
    color:#7DB0D8; font-family:'JetBrains Mono',monospace; margin:0.15rem;
}
.confidence-badge {
    display:inline-block; padding:0.15rem 0.6rem; border-radius:20px;
    font-size:0.65rem; font-weight:700; letter-spacing:0.1em;
    font-family:'Syne',sans-serif;
}
.conf-high   { background:#0F2A1A; color:#34D399; border:1px solid #065F46; }
.conf-medium { background:#1C1500; color:#FCD34D; border:1px solid #92400E; }

/* ── Section headers ── */
.section-label {
    font-family:'JetBrains Mono',monospace; font-size:0.68rem;
    color:#38BDF8; letter-spacing:0.18em; text-transform:uppercase;
    margin-bottom:0.8rem; opacity:0.8;
}
.page-title {
    font-family:'Syne',sans-serif; font-weight:800; font-size:2rem;
    background:linear-gradient(135deg,#E2EAF5 0%,#38BDF8 60%,#818CF8 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    margin:0; line-height:1.1;
}
.page-subtitle { color:#4A6A90; font-size:0.85rem; margin-top:0.3rem; }

/* ── Upload zone ── */
.uploadedFile { background:#0D1929 !important; border:1px solid #1A3050 !important; }
[data-testid="stFileUploader"] {
    background:#0D1929; border:1px dashed #1E3A5F; border-radius:10px; padding:1rem;
}

/* ── Table ── */
.dataframe th {
    background:#0D1929 !important; color:#38BDF8 !important;
    font-family:'JetBrains Mono',monospace; font-size:0.72rem !important;
    letter-spacing:0.08em; text-transform:uppercase; border-bottom:1px solid #1A2F50 !important;
}
.dataframe td { color:#94A3B8 !important; font-size:0.8rem; border-bottom:1px solid #0F1E35 !important; }
.dataframe tr:hover td { background:#0D1929 !important; color:#C9D6E8 !important; }

/* ── Buttons ── */
.stButton>button {
    background:linear-gradient(135deg,#0EA5E9,#6366F1);
    color:white; border:none; border-radius:8px; font-family:'Syne',sans-serif;
    font-weight:700; font-size:0.8rem; letter-spacing:0.06em; text-transform:uppercase;
    padding:0.6rem 1.5rem; transition:all 0.2s; cursor:pointer;
}
.stButton>button:hover { opacity:0.88; transform:translateY(-1px); }

/* ── Divider ── */
hr { border-color:#1A2640 !important; margin:1.5rem 0; }

/* ── Model badge ── */
.model-badge {
    display:inline-flex; align-items:center; gap:0.4rem;
    background:#0D1929; border:1px solid #1E3A5F; border-radius:6px;
    padding:0.3rem 0.8rem; font-family:'JetBrains Mono',monospace;
    font-size:0.72rem; color:#38BDF8;
}
.model-dot { width:7px; height:7px; background:#10B981; border-radius:50%; }

/* ── Policy row ── */
.policy-row {
    display:flex; justify-content:space-between; align-items:center;
    padding:0.7rem 1rem; border-bottom:1px solid #0F1E35;
    font-size:0.83rem;
}
.policy-row:last-child { border-bottom:none; }
.policy-key { color:#7A90B0; font-family:'JetBrains Mono',monospace; font-size:0.75rem; }
.policy-val { color:#E2EAF5; font-weight:600; font-family:'Syne',sans-serif; }
.policy-desc { color:#3D5575; font-size:0.7rem; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:4px; }
::-webkit-scrollbar-track { background:#080C14; }
::-webkit-scrollbar-thumb { background:#1A3050; border-radius:4px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  PLOTLY THEME
# ═══════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(8,12,20,0.8)',
    font=dict(family='Manrope', color='#7A90B0', size=11),
    title_font=dict(family='Syne', color='#C9D6E8', size=13),
    legend=dict(bgcolor='rgba(13,25,41,0.9)', bordercolor='#1A2F50',
                borderwidth=1, font=dict(size=10, color='#7A90B0')),
    xaxis=dict(gridcolor='#0F1E35', zerolinecolor='#0F1E35',
               tickfont=dict(size=9), linecolor='#1A2F50'),
    yaxis=dict(gridcolor='#0F1E35', zerolinecolor='#0F1E35',
               tickfont=dict(size=9), linecolor='#1A2F50'),
    margin=dict(t=45, b=35, l=45, r=20),
)
COLORS = dict(
    blue='#38BDF8', purple='#818CF8', green='#10B981',
    amber='#F59E0B', red='#EF4444', teal='#14B8A6',
    pink='#EC4899', slate='#475569',
    order_now='#EF4444', low_stock='#F59E0B', safe='#10B981',
)
CAT_COLORS = ['#38BDF8','#818CF8','#10B981','#F59E0B','#EC4899']


def apply_theme(fig, height=360):
    fig.update_layout(**PLOTLY_LAYOUT, height=height)
    return fig


# ═══════════════════════════════════════════════════════════
#  DATA / MODEL LOADERS
# ═══════════════════════════════════════════════════════════
@st.cache_data
def load_data(uploaded=None):
    if uploaded is not None:
        df = pd.read_csv(uploaded, parse_dates=['date'])
    else:
        path = 'data/retail_sales_data.csv'
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path, parse_dates=['date'])
    df = df[df['stockout_flag'] == 0].copy() if 'stockout_flag' in df.columns else df
    df['revenue'] = df['qty_sold'] * df['price']
    return df

@st.cache_resource
def load_artifact():
    try:
        import joblib
        path = 'models/retail_forecast_model.pkl'
        return joblib.load(path) if os.path.exists(path) else None
    except: return None

@st.cache_data
def load_inv():
    p = 'outputs/inventory_decisions.csv'
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_po():
    p = 'outputs/purchase_orders.csv'
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


# ═══════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:1.5rem 0.5rem 1rem;">
      <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:1.35rem;
                  color:#E2EAF5;letter-spacing:-0.01em;">RetailIQ</div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;
                  color:#38BDF8;letter-spacing:0.15em;margin-top:0.15rem;">
        ⬡ DEMAND INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── CSV Upload ─────────────────────────────────────────
    st.markdown('<div class="section-label">📂 Data Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload your CSV", type=['csv'],
        help="Columns needed: date, store_id, item_id, qty_sold, price, unit_cost, on_promo, discount_pct, stock_on_hand, stockout_flag, lead_time_days, ordering_cost, holding_cost_rate"
    )

    df       = load_data(uploaded_file)
    artifact = load_artifact()
    inv_df   = load_inv()

    if df is None:
        st.error("No data found. Run `python main.py` first or upload a CSV.")
        st.stop()

    model_ready = artifact is not None
    data_source = "📤 Uploaded CSV" if uploaded_file else "📁 Default Dataset"
    st.caption(f"Source: {data_source}")

    st.divider()

    # ── SKU Selection ──────────────────────────────────────
    st.markdown('<div class="section-label">🎯 SKU Selection</div>', unsafe_allow_html=True)
    stores   = sorted(df['store_id'].unique())
    store_id = st.selectbox("Store", stores, key='store')
    items    = sorted(df[df['store_id']==store_id]['item_id'].unique())
    item_id  = st.selectbox("SKU / Product", items, key='item')
    category = df[(df['store_id']==store_id)&(df['item_id']==item_id)]['category'].iloc[0]

    st.markdown(f"""
    <div style="background:#0D1929;border:1px solid #1A2F50;border-radius:8px;
                padding:0.6rem 0.9rem;margin-top:0.5rem;">
      <div style="font-size:0.65rem;color:#4A6A90;letter-spacing:0.1em;text-transform:uppercase;">Category</div>
      <div style="color:#38BDF8;font-family:'Syne',sans-serif;font-weight:700;
                  font-size:0.9rem;margin-top:0.1rem;">{category}</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Scenario Controls ──────────────────────────────────
    st.markdown('<div class="section-label">⚙️ Scenario Engine</div>', unsafe_allow_html=True)
    service_pct   = st.slider("Service Level", 80, 99, 95, format="%d%%")
    demand_delta  = st.slider("Demand Shock (%)", -40, 60, 0, format="%+d%%")
    default_lt    = int(df[df['item_id']==item_id]['lead_time_days'].iloc[0])
    lead_time     = st.number_input("Lead Time (days)", 1, 30, default_lt)
    service_level = service_pct / 100

    st.divider()

    # ── Model status ───────────────────────────────────────
    if model_ready:
        m = artifact.get('metrics', {})
        mn = artifact.get('model_name', 'RF')
        st.markdown(f"""
        <div style="background:#071A0F;border:1px solid #064E3B;border-radius:8px;padding:0.8rem;">
          <div class="model-badge" style="margin-bottom:0.5rem;">
            <div class="model-dot"></div> {mn}
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.3rem;margin-top:0.5rem;">
            <div>
              <div style="font-size:0.6rem;color:#4A6A90;text-transform:uppercase;">MAE</div>
              <div style="font-family:'Syne',sans-serif;font-weight:700;color:#34D399;">{m.get('MAE','—')}</div>
            </div>
            <div>
              <div style="font-size:0.6rem;color:#4A6A90;text-transform:uppercase;">MAPE</div>
              <div style="font-family:'Syne',sans-serif;font-weight:700;color:#34D399;">{m.get('MAPE','—')}%</div>
            </div>
            <div>
              <div style="font-size:0.6rem;color:#4A6A90;text-transform:uppercase;">RMSE</div>
              <div style="font-family:'Syne',sans-serif;font-weight:700;color:#34D399;">{m.get('RMSE','—')}</div>
            </div>
            <div>
              <div style="font-size:0.6rem;color:#4A6A90;text-transform:uppercase;">MASE</div>
              <div style="font-family:'Syne',sans-serif;font-weight:700;color:#34D399;">{m.get('MASE','—')}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:#1A0A0A;border:1px solid #7F1D1D;border-radius:8px;
                    padding:0.7rem;font-size:0.78rem;color:#FCA5A5;">
          ⚠️ Model not trained.<br>Run <code>python main.py</code> first.
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════
hcol1, hcol2 = st.columns([3, 1])
with hcol1:
    st.markdown(f"""
    <div class="page-title">Retail Intelligence</div>
    <div class="page-subtitle">
      Store <strong style="color:#38BDF8">{store_id}</strong> ·
      SKU <strong style="color:#818CF8">{item_id}</strong> ·
      {category} ·
      <span style="color:#10B981">{"● Model Ready" if model_ready else "○ Model Offline"}</span>
    </div>
    """, unsafe_allow_html=True)
with hcol2:
    if not inv_df.empty and 'status' in inv_df.columns:
        n_now = (inv_df['status']=='ORDER NOW').sum()
        n_low = (inv_df['status']=='LOW STOCK').sum()
        st.markdown(f"""
        <div style="text-align:right;padding-top:0.3rem;">
          <span style="background:#1A0A0A;border:1px solid #7F1D1D;border-radius:4px;
                       padding:0.3rem 0.7rem;font-family:'JetBrains Mono',monospace;
                       font-size:0.75rem;color:#EF4444;">🔴 {n_now} CRITICAL</span>&nbsp;
          <span style="background:#1C1000;border:1px solid #78350F;border-radius:4px;
                       padding:0.3rem 0.7rem;font-family:'JetBrains Mono',monospace;
                       font-size:0.75rem;color:#F59E0B;">🟡 {n_low} WARNING</span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  TOP KPI ROW
# ═══════════════════════════════════════════════════════════
sku_df = df[(df['store_id']==store_id)&(df['item_id']==item_id)].sort_values('date').copy()
if demand_delta != 0:
    sku_df['qty_sold'] = (sku_df['qty_sold']*(1+demand_delta/100)).clip(lower=0)

total_rev   = sku_df['revenue'].sum()
avg_daily   = sku_df['qty_sold'].mean()
total_units = sku_df['qty_sold'].sum()
promo_lift  = (sku_df[sku_df['on_promo']==1]['qty_sold'].mean() /
               max(sku_df[sku_df['on_promo']==0]['qty_sold'].mean(), 0.01))
on_hand_now = sku_df['stock_on_hand'].iloc[-1]
unit_cost_v = sku_df['unit_cost'].iloc[-1]

k1,k2,k3,k4,k5 = st.columns(5)
k1.metric("Revenue (SKU)", f"₹{total_rev/1e5:.2f}L")
k2.metric("Avg Daily Demand", f"{avg_daily:.1f} units",
          delta=f"{demand_delta:+}% scenario" if demand_delta else None)
k3.metric("Stock On Hand", f"{on_hand_now:,} units")
k4.metric("Promo Lift", f"{promo_lift:.2f}×")
k5.metric("Unit Cost", f"₹{unit_cost_v:,.0f}")

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════
T1,T2,T3,T4,T5,T6 = st.tabs([
    "Forecast",
    "Inventory Policy",
    "Model Arena",
    "SKU Command",
    "KPI Intelligence",
    "Purchase Orders",
])


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 1 — FORECAST                                        ║
# ╚═══════════════════════════════════════════════════════════╝
with T1:
    if not model_ready:
        st.info("⚡ Run `python main.py` to train the model, then refresh this page.")
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=sku_df['date'], y=sku_df['qty_sold'],
                                       mode='lines', name='Historical',
                                       line=dict(color=COLORS['blue'],width=1.5)))
        apply_theme(fig_hist, 400)
        fig_hist.update_layout(title=f"Historical Sales — {item_id} @ {store_id}")
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        from src.forecasting import forecast_sku
        with st.spinner(""):
            f_df = forecast_sku(sku_df, artifact, horizon=30)

        if f_df is not None and not f_df.empty:
            hist_tail = sku_df.tail(90)
            fig = go.Figure()

            # Historical area
            fig.add_trace(go.Scatter(
                x=hist_tail['date'], y=hist_tail['qty_sold'],
                fill='tozeroy', fillcolor='rgba(56,189,248,0.06)',
                line=dict(color=COLORS['blue'],width=1.8),
                name='Historical Sales', mode='lines'
            ))

            # Prediction band (filled area trick)
            fig.add_trace(go.Scatter(
                x=list(f_df['date'])+list(f_df['date'][::-1]),
                y=list(f_df['upper_bound'])+list(f_df['lower_bound'][::-1]),
                fill='toself', fillcolor='rgba(129,140,248,0.12)',
                line=dict(color='rgba(0,0,0,0)'),
                name='95% Confidence', hoverinfo='skip'
            ))

            # Forecast line
            fig.add_trace(go.Scatter(
                x=f_df['date'], y=f_df['forecast'],
                mode='lines+markers',
                line=dict(color=COLORS['purple'],width=2.2,dash='dash'),
                marker=dict(size=4,color=COLORS['purple'],
                            symbol='circle',line=dict(color='#080C14',width=1)),
                name=f'Forecast ({artifact["model_name"]})'
            ))

            # Forecast start line — annotation split out to avoid Plotly Timestamp bug
            _forecast_x = sku_df['date'].max().strftime('%Y-%m-%d')
            fig.add_vline(x=_forecast_x,
                          line_dash='dot', line_color='#1E3A5F', line_width=1)
            fig.add_annotation(x=_forecast_x, y=1, yref='paper',
                               text="▶ Forecast", showarrow=False,
                               xanchor='left',
                               font=dict(color='#38BDF8', size=10))

            apply_theme(fig, 420)
            fig.update_layout(
                title=f"30-Day Demand Forecast — {item_id}",
                xaxis_title="", yaxis_title="Units / Day",
                hovermode='x unified',
                legend=dict(orientation='h', y=1.08, x=0),
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── Forecast summary row ────────────────────────
            total_f  = f_df['forecast'].sum()
            avg_f    = f_df['forecast'].mean()
            peak_f   = f_df['forecast'].max()
            peak_day = f_df.loc[f_df['forecast'].idxmax(),'date'].strftime('%d %b')

            fc1,fc2,fc3,fc4 = st.columns(4)
            fc1.metric("30-Day Forecast Total",  f"{total_f:,.0f} units")
            fc2.metric("Avg Daily (Forecast)",   f"{avg_f:.1f} units")
            fc3.metric("Forecast Peak",          f"{peak_f:.0f} units")
            fc4.metric("Peak Date",              peak_day)

            st.divider()

            # ── Forecast table ──────────────────────────────
            col_tbl, col_bar = st.columns([3,2])
            with col_tbl:
                st.markdown('<div class="section-label">📋 Daily Forecast Detail</div>', unsafe_allow_html=True)
                f_show = f_df[['date','forecast','lower_bound','upper_bound']].copy()
                f_show.columns = ['Date','Forecast','Lower (95%)','Upper (95%)']
                f_show['Date'] = f_show['Date'].dt.strftime('%a %d %b')
                st.dataframe(
                    f_show.style
                        .format({'Forecast':'{:.1f}','Lower (95%)':'{:.1f}','Upper (95%)':'{:.1f}'})
                        .background_gradient(subset=['Forecast'],cmap='Blues'),
                    use_container_width=True, height=320, hide_index=True
                )
            with col_bar:
                st.markdown('<div class="section-label">📊 Forecast Distribution</div>', unsafe_allow_html=True)
                fig_bar = go.Figure(go.Bar(
                    x=f_df['date'], y=f_df['forecast'],
                    marker=dict(
                        color=f_df['forecast'],
                        colorscale=[[0,'#1E3A5F'],[0.5,'#38BDF8'],[1,'#818CF8']],
                        showscale=False
                    ),
                    error_y=dict(
                        type='data', symmetric=False,
                        array=(f_df['upper_bound']-f_df['forecast']).values,
                        arrayminus=(f_df['forecast']-f_df['lower_bound']).values,
                        color='#1E3A5F', thickness=1
                    )
                ))
                apply_theme(fig_bar, 320)
                fig_bar.update_layout(yaxis_title='Units', showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("Not enough history for this SKU. Need at least 30 days.")


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 2 — INVENTORY POLICY                                ║
# ╚═══════════════════════════════════════════════════════════╝
with T2:
    last = sku_df.iloc[-1]

    c_inp1, c_inp2, c_inp3 = st.columns(3)
    with c_inp1:
        on_hand    = st.number_input("Stock On Hand (units)", 0, 500000, int(last['stock_on_hand']))
    with c_inp2:
        unit_cost  = st.number_input("Unit Cost (₹)", 1, 1000000, int(last['unit_cost']))
    with c_inp3:
        order_cost = st.number_input("Ordering Cost (₹)", 50, 50000, int(last['ordering_cost']))

    if not model_ready:
        st.warning("Model required for inventory policy. Run `python main.py`.")
    else:
        from src.forecasting import forecast_sku
        from src.inventory   import compute_inventory_policy
        from src.decision_engine import get_decision_status

        with st.spinner(""):
            f_df2 = forecast_sku(sku_df, artifact, horizon=30)
            if f_df2 is not None and not f_df2.empty:
                if demand_delta != 0:
                    f_df2['forecast'] = (f_df2['forecast']*(1+demand_delta/100)).clip(lower=0)

                policy   = compute_inventory_policy(
                    f_df2, on_hand, lead_time, unit_cost,
                    order_cost, 0.20, service_level
                )
                decision = get_decision_status(policy)

        status = decision['status']
        color_map  = {'ORDER NOW':COLORS['order_now'],'LOW STOCK':COLORS['amber'],'SAFE':COLORS['green']}
        class_map  = {'ORDER NOW':'alert-critical','LOW STOCK':'alert-warning','SAFE':'alert-safe'}
        bgcolor    = color_map.get(status, '#10B981')
        card_class = class_map.get(status, 'alert-safe')
        conf_cls   = 'conf-high' if decision['confidence']=='HIGH' else 'conf-medium'

        reasons_html = ''.join([f'<span class="reason-chip">{r}</span>' for r in decision['reasons']]) \
                       if decision['reasons'] else ''

        st.markdown(f"""
        <div class="{card_class}">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;">
            <div>
              <div class="alert-title" style="color:{bgcolor};">
                {decision['status_emoji']} {status}
              </div>
              <div class="alert-action">{decision['action']}</div>
            </div>
            <div style="text-align:right;">
              <span class="confidence-badge {conf_cls}">{decision['confidence']} CONFIDENCE</span>
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;
                          color:#4A6A90;margin-top:0.4rem;">SERVICE LEVEL: {service_pct}%</div>
            </div>
          </div>
          <div style="margin-top:0.8rem;padding-top:0.8rem;border-top:1px solid rgba(255,255,255,0.05);">
            <div style="font-size:0.65rem;color:#3D5575;margin-bottom:0.3rem;
                        text-transform:uppercase;letter-spacing:0.1em;">WHY THIS DECISION</div>
            <div style="font-size:0.8rem;color:#7A90B0;">{decision['rationale']}</div>
            <div style="margin-top:0.5rem;">{reasons_html}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Core inventory metrics ──────────────────────────
        im1,im2,im3,im4 = st.columns(4)
        im1.metric("Safety Stock", f"{policy['safety_stock']:.0f} units",
                   help="SS = z × σ_L | Buffer against forecast uncertainty")
        im2.metric("Reorder Point", f"{policy['reorder_point']:.0f} units",
                   help="ROP = μ_L + SS | Order when stock hits this level")
        im3.metric("EOQ", f"{policy['eoq']:.0f} units",
                   help="EOQ = √(2DK/H) | Cost-optimal order size")
        im4.metric("Order Qty", f"{policy['order_qty']:.0f} units",
                   delta="Place order" if policy['order_qty']>0 else "No order needed",
                   delta_color="inverse" if policy['order_qty']>0 else "off")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Gauge + policy table ────────────────────────────
        gc1, gc2 = st.columns([1,1])
        with gc1:
            st.markdown('<div class="section-label">📊 Stock Position Gauge</div>', unsafe_allow_html=True)
            max_val = max(on_hand, policy['reorder_point']) * 1.6

            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=on_hand,
                number=dict(font=dict(family='Syne',color='#E2EAF5',size=36),
                            suffix=" u"),
                title=dict(text="Current Stock vs Thresholds",
                           font=dict(family='Syne',color='#7A90B0',size=12)),
                gauge=dict(
                    axis=dict(range=[0, max_val],
                              tickcolor='#1A2F50', tickwidth=1,
                              tickfont=dict(color='#4A6A90',size=9)),
                    bar=dict(color=bgcolor, thickness=0.22),
                    bgcolor='#0C1220',
                    borderwidth=1, bordercolor='#1A2F50',
                    steps=[
                        dict(range=[0, policy['safety_stock']],    color='#1A0808'),
                        dict(range=[policy['safety_stock'], policy['reorder_point']], color='#1A1000'),
                        dict(range=[policy['reorder_point'], max_val], color='#071A0F'),
                    ],
                    threshold=dict(
                        line=dict(color='#EF4444',width=2),
                        thickness=0.85, value=policy['reorder_point']
                    )
                )
            ))
            fig_g.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                height=280, margin=dict(t=40,b=20,l=30,r=30),
                font=dict(family='Manrope',color='#7A90B0')
            )
            # Annotations for zones
            fig_g.add_annotation(x=0.15,y=0.18,text="CRITICAL",xref='paper',yref='paper',
                                  font=dict(color='#EF4444',size=8,family='JetBrains Mono'),
                                  showarrow=False)
            fig_g.add_annotation(x=0.42,y=0.12,text="WARNING",xref='paper',yref='paper',
                                  font=dict(color='#F59E0B',size=8,family='JetBrains Mono'),
                                  showarrow=False)
            fig_g.add_annotation(x=0.75,y=0.18,text="SAFE",xref='paper',yref='paper',
                                  font=dict(color='#10B981',size=8,family='JetBrains Mono'),
                                  showarrow=False)
            st.plotly_chart(fig_g, use_container_width=True)

        with gc2:
            st.markdown('<div class="section-label">📋 Full Policy Parameters</div>', unsafe_allow_html=True)
            params = [
                ("μ_L  Demand during lead time",  f"{policy['mu_L']:.1f} units",     f"Over {lead_time}-day lead time"),
                ("σ_L  Demand std dev",            f"{policy['sigma_L']:.1f} units",  "Uncertainty in lead time demand"),
                ("SS   Safety Stock",              f"{policy['safety_stock']:.0f} u", f"z={1.645:.2f} × σ_L"),
                ("ROP  Reorder Point",             f"{policy['reorder_point']:.0f} u","μ_L + SS"),
                ("EOQ  Economic Order Qty",        f"{policy['eoq']:.0f} units",      "√(2DK/H)"),
                ("Q    Recommended Order",         f"{policy['order_qty']:.0f} units","Place if on_hand ≤ ROP"),
                ("Days of Stock",                  f"{policy['days_of_stock']:.1f} d","on_hand ÷ avg_demand"),
                ("Annual Holding Cost/Unit",       f"₹{policy['holding_cost_per_unit']:.0f}","unit_cost × 20%"),
            ]
            rows_html = ''.join([f"""
            <div class="policy-row">
              <div>
                <div class="policy-key">{k}</div>
                <div class="policy-desc">{d}</div>
              </div>
              <div class="policy-val">{v}</div>
            </div>""" for k,v,d in params])
            st.markdown(f"""
            <div style="background:#0D1929;border:1px solid #1A2F50;border-radius:10px;overflow:hidden;">
              {rows_html}
            </div>""", unsafe_allow_html=True)

        # ── Cumulative forecast vs stock chart ──────────────
        st.divider()
        st.markdown('<div class="section-label">📉 Stock Depletion Simulation</div>', unsafe_allow_html=True)
        cum_demand = f_df2['forecast'].cumsum().values
        stock_sim  = on_hand - cum_demand
        fig_dep    = go.Figure()
        fig_dep.add_trace(go.Scatter(
            x=f_df2['date'], y=np.maximum(stock_sim,0),
            fill='tozeroy', fillcolor='rgba(16,185,129,0.07)',
            line=dict(color=COLORS['green'],width=2), name='Projected Stock',mode='lines'
        ))
        fig_dep.add_hline(y=policy['reorder_point'], line_dash='dot',
                           line_color=COLORS['amber'], line_width=1.5,
                           annotation_text=f"ROP={policy['reorder_point']:.0f}",
                           annotation_font=dict(color=COLORS['amber'],size=9),
                           annotation_position="right")
        fig_dep.add_hline(y=policy['safety_stock'], line_dash='dot',
                           line_color=COLORS['red'], line_width=1.5,
                           annotation_text=f"SS={policy['safety_stock']:.0f}",
                           annotation_font=dict(color=COLORS['red'],size=9),
                           annotation_position="right")
        apply_theme(fig_dep, 280)
        fig_dep.update_layout(yaxis_title='Units in Stock', xaxis_title='',
                               showlegend=False)
        st.plotly_chart(fig_dep, use_container_width=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 3 — MODEL ARENA                                     ║
# ╚═══════════════════════════════════════════════════════════╝
with T3:
    st.markdown('<div class="section-label">🏆 Model Comparison & Auto-Selection</div>', unsafe_allow_html=True)

    if not model_ready:
        st.info("Run `python main.py` to train and compare all models.")
    else:
        comp = artifact.get('comparison', pd.DataFrame())
        if not comp.empty:
            # ── Champion banner ─────────────────────────────
            best_row = comp[comp['Selected']==True].iloc[0]
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#071A0F,#0A2015);
                        border:1px solid #065F46;border-radius:12px;
                        padding:1.2rem 1.5rem;margin-bottom:1.5rem;">
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;
                          color:#34D399;letter-spacing:0.15em;margin-bottom:0.4rem;">
                ✦ AUTO-SELECTED CHAMPION MODEL</div>
              <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:1.6rem;
                          color:#E2EAF5;">{best_row['Model']}</div>
              <div style="display:flex;gap:2rem;margin-top:0.8rem;">
                {"".join([f'<div><div style="font-size:0.6rem;color:#4A6A90;text-transform:uppercase;">{k}</div><div style="font-family:Syne,sans-serif;font-weight:700;color:#34D399;font-size:1.1rem;">{best_row[k]}</div></div>' for k in ["MAE","RMSE","MAPE","MASE"]])}
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Comparison bar charts ───────────────────────
            col_mae, col_mape = st.columns(2)
            with col_mae:
                fig_mae = go.Figure(go.Bar(
                    x=comp['Model'], y=comp['MAE'].astype(float),
                    marker=dict(
                        color=['#10B981' if s else '#1E3A5F' for s in comp['Selected']],
                        line=dict(color='#080C14',width=1)
                    ),
                    text=comp['MAE'], textposition='outside',
                    textfont=dict(color='#7A90B0',size=10)
                ))
                apply_theme(fig_mae, 300)
                fig_mae.update_layout(title="MAE — Lower is Better",
                                       yaxis_title='Mean Absolute Error', showlegend=False)
                st.plotly_chart(fig_mae, use_container_width=True)

            with col_mape:
                fig_mape = go.Figure(go.Bar(
                    x=comp['Model'], y=comp['MAPE'].astype(float),
                    marker=dict(
                        color=['#10B981' if s else '#1E3A5F' for s in comp['Selected']],
                        line=dict(color='#080C14',width=1)
                    ),
                    text=[f"{v:.1f}%" for v in comp['MAPE'].astype(float)],
                    textposition='outside',
                    textfont=dict(color='#7A90B0',size=10)
                ))
                apply_theme(fig_mape, 300)
                fig_mape.update_layout(title="MAPE — Lower is Better (%)",
                                        yaxis_title='MAPE %', showlegend=False)
                st.plotly_chart(fig_mape, use_container_width=True)

            # ── Full table ──────────────────────────────────
            st.markdown('<div class="section-label">📋 Full Comparison Table</div>', unsafe_allow_html=True)
            show_comp = comp.copy()
            show_comp['Selected'] = show_comp['Selected'].map({True:'✅ Champion',False:'—'})
            st.dataframe(
                show_comp.style.map(
                    lambda v: 'color:#10B981;font-weight:700' if v=='✅ Champion' else '',
                    subset=['Selected']
                ),
                use_container_width=True, hide_index=True
            )

            # ── Feature importance ──────────────────────────
            st.divider()
            st.markdown('<div class="section-label">🔍 Feature Importance — What the Model Sees</div>',
                        unsafe_allow_html=True)
            from src.forecasting import get_feature_importance
            fi   = get_feature_importance(artifact, top_n=14)
            fig_fi = go.Figure(go.Bar(
                x=fi['importance'], y=fi['feature'],
                orientation='h',
                marker=dict(
                    color=fi['importance'],
                    colorscale=[[0,'#1A2F50'],[0.5,'#0EA5E9'],[1,'#818CF8']],
                    showscale=False, line=dict(color='#080C14',width=0.5)
                )
            ))
            apply_theme(fig_fi, 420)
            fig_fi.update_layout(title="Feature Importances (Top 14)",
                                  xaxis_title='Importance Score', yaxis_title='',
                                  yaxis=dict(autorange='reversed'))
            st.plotly_chart(fig_fi, use_container_width=True)

            # ── Actual vs Predicted ─────────────────────────
            if 'test_actuals' in artifact and 'test_preds' in artifact:
                st.divider()
                st.markdown('<div class="section-label">📈 Actual vs Predicted (Test Set)</div>',
                            unsafe_allow_html=True)
                act  = artifact['test_actuals'][:200]
                pred = artifact['test_preds'][:200]
                fig_avp = go.Figure()
                fig_avp.add_trace(go.Scatter(y=act,  mode='lines', name='Actual',
                                              line=dict(color=COLORS['blue'],width=1.4)))
                fig_avp.add_trace(go.Scatter(y=pred, mode='lines', name='Predicted',
                                              line=dict(color=COLORS['purple'],width=1.4,dash='dot')))
                apply_theme(fig_avp, 300)
                fig_avp.update_layout(title="Actual vs Predicted — Sample (200 points)",
                                       xaxis_title='Sample', yaxis_title='Units Sold')
                st.plotly_chart(fig_avp, use_container_width=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 4 — SKU COMMAND                                     ║
# ╚═══════════════════════════════════════════════════════════╝
with T4:
    st.markdown('<div class="section-label">🎯 Multi-SKU Prioritization Command Center</div>',
                unsafe_allow_html=True)

    if not inv_df.empty and 'status' in inv_df.columns:
        # ── Status distribution ─────────────────────────────
        sc1, sc2, sc3 = st.columns(3)
        n_now = int((inv_df['status']=='ORDER NOW').sum())
        n_low = int((inv_df['status']=='LOW STOCK').sum())
        n_saf = int((inv_df['status']=='SAFE').sum())
        sc1.metric("🔴 ORDER NOW",  n_now, delta="Urgent" if n_now>0 else None, delta_color="inverse")
        sc2.metric("🟡 LOW STOCK",  n_low)
        sc3.metric("🟢 SAFE",       n_saf)

        st.markdown("<br>", unsafe_allow_html=True)

        col_donut, col_barchart = st.columns([1,2])
        with col_donut:
            fig_d = go.Figure(go.Pie(
                labels=['ORDER NOW','LOW STOCK','SAFE'],
                values=[n_now,n_low,n_saf],
                hole=0.62,
                marker=dict(colors=[COLORS['red'],COLORS['amber'],COLORS['green']],
                            line=dict(color='#080C14',width=3)),
                textfont=dict(family='JetBrains Mono',size=9),
                hovertemplate='%{label}: %{value} SKUs<extra></extra>'
            ))
            fig_d.add_annotation(
                text=f"<b style='font-size:24px'>{n_now+n_low}</b><br>Need Action",
                x=0.5,y=0.5, showarrow=False,
                font=dict(family='Syne',color='#E2EAF5',size=13)
            )
            fig_d.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                height=300, margin=dict(t=20,b=20,l=0,r=0),
                legend=dict(font=dict(family='Manrope',color='#7A90B0',size=10),
                            bgcolor='rgba(0,0,0,0)')
            )
            st.plotly_chart(fig_d, use_container_width=True)

        with col_barchart:
            if 'priority_score' in inv_df.columns:
                top10 = inv_df[inv_df['status'].isin(['ORDER NOW','LOW STOCK'])]\
                              .sort_values('priority_score',ascending=False).head(10)
                if not top10.empty:
                    fig_p = go.Figure(go.Bar(
                        x=top10['priority_score'],
                        y=top10['item_id']+' @ '+top10['store_id'],
                        orientation='h',
                        marker=dict(
                            color=[COLORS['red'] if s=='ORDER NOW' else COLORS['amber']
                                   for s in top10['status']],
                            line=dict(color='#080C14',width=0.5)
                        ),
                        text=[f"  {v:.3f}" for v in top10['priority_score']],
                        textposition='inside', textfont=dict(color='#080C14',size=9)
                    ))
                    apply_theme(fig_p, 300)
                    fig_p.update_layout(title="Top 10 Critical SKUs by Priority Score",
                                         xaxis_title='Priority Score', yaxis_title='',
                                         yaxis=dict(autorange='reversed'), showlegend=False)
                    st.plotly_chart(fig_p, use_container_width=True)

        # ── Bubble scatter: Days of stock vs daily demand ───
        st.divider()
        st.markdown('<div class="section-label">📡 Risk Matrix — All SKU-Stores</div>',
                    unsafe_allow_html=True)
        if 'days_of_stock' in inv_df.columns and 'daily_demand_avg' in inv_df.columns:
            color_seq = [COLORS['red'] if s=='ORDER NOW' else
                         COLORS['amber'] if s=='LOW STOCK' else COLORS['green']
                         for s in inv_df['status']]
            fig_sc = go.Figure(go.Scatter(
                x=inv_df['days_of_stock'].clip(upper=60),
                y=inv_df['daily_demand_avg'],
                mode='markers',
                marker=dict(
                    size=12, color=color_seq,
                    line=dict(color='#080C14',width=1.5), opacity=0.85
                ),
                text=inv_df['item_id']+' | '+inv_df['store_id'],
                hovertemplate='%{text}<br>Days: %{x:.1f}<br>Demand: %{y:.1f}/day<extra></extra>'
            ))
            fig_sc.add_vline(x=7, line_dash='dot', line_color='#F59E0B', line_width=1)
            fig_sc.add_vline(x=3, line_dash='dot', line_color='#EF4444', line_width=1)
            apply_theme(fig_sc, 350)
            fig_sc.update_layout(title="Risk Matrix: Days of Stock vs Daily Demand",
                                  xaxis_title='Days of Stock', yaxis_title='Avg Daily Demand (units)')
            st.plotly_chart(fig_sc, use_container_width=True)

        # ── Full prioritized table ──────────────────────────
        st.divider()
        st.markdown('<div class="section-label">📋 Full SKU Priority Table</div>',
                    unsafe_allow_html=True)

        cols_show = ['priority_rank','store_id','item_id','category',
                     'status','on_hand','reorder_point','safety_stock',
                     'order_qty','days_of_stock']
        cols_show = [c for c in cols_show if c in inv_df.columns]

        def row_style(row):
            s = row.get('status','')
            if s=='ORDER NOW':  return ['background:#1A0808']*len(row)
            if s=='LOW STOCK':  return ['background:#1A1000']*len(row)
            return ['']*len(row)

        st.dataframe(
            inv_df[cols_show].head(50).style.apply(row_style, axis=1),
            use_container_width=True, height=420, hide_index=True
        )
    else:
        st.info("Run `python main.py` to generate inventory decisions, then refresh.")


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 5 — KPI INTELLIGENCE                                ║
# ╚═══════════════════════════════════════════════════════════╝
with T5:
    st.markdown('<div class="section-label">📊 Business KPI Intelligence</div>',
                unsafe_allow_html=True)

    df_k = df.copy()
    df_k['cogs']   = df_k['qty_sold'] * df_k['unit_cost']
    df_k['margin'] = df_k['revenue'] - df_k['cogs']

    total_rev   = df_k['revenue'].sum()
    total_units = df_k['qty_sold'].sum()
    gm_pct      = df_k['margin'].sum()/total_rev*100 if total_rev>0 else 0
    fill_rate   = (df_k[df_k['on_promo']==0]['qty_sold']>0).mean()*100
    avg_daily_r = total_rev/max(df_k['date'].nunique(),1)

    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Total Revenue",       f"₹{total_rev/1e6:.1f}M")
    k2.metric("Total Units Sold",    f"{total_units/1e6:.2f}M")
    k3.metric("Gross Margin",        f"{gm_pct:.1f}%")
    k4.metric("Fill Rate (Non-Promo)",f"{fill_rate:.1f}%")
    k5.metric("Avg Daily Revenue",   f"₹{avg_daily_r:,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Weekly revenue trend (area) ─────────────────────────
    col_w, col_c = st.columns([3,2])
    with col_w:
        weekly = df_k.groupby(pd.Grouper(key='date',freq='W'))[['revenue','qty_sold']].sum().reset_index()
        fig_w  = go.Figure()
        fig_w.add_trace(go.Scatter(
            x=weekly['date'], y=weekly['revenue'],
            fill='tozeroy', fillcolor='rgba(56,189,248,0.07)',
            line=dict(color=COLORS['blue'],width=2), name='Weekly Revenue'
        ))
        apply_theme(fig_w, 300)
        fig_w.update_layout(title="Weekly Revenue Trend", yaxis_title="₹ Revenue")
        st.plotly_chart(fig_w, use_container_width=True)

    with col_c:
        cat_rev = df_k.groupby('category')['revenue'].sum().reset_index()
        fig_pie = go.Figure(go.Pie(
            labels=cat_rev['category'], values=cat_rev['revenue'],
            hole=0.5, marker=dict(colors=CAT_COLORS,
                                   line=dict(color='#080C14',width=2)),
            textfont=dict(family='JetBrains Mono',size=9)
        ))
        fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                               height=300, margin=dict(t=20,b=20,l=0,r=0),
                               legend=dict(font=dict(color='#7A90B0',size=10),
                                           bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Month × DOW heatmap ─────────────────────────────────
    df_k['month_name'] = df_k['date'].dt.strftime('%b')
    df_k['dow_name']   = df_k['date'].dt.day_name().str[:3]
    m_order = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    d_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    heat    = (df_k.groupby(['month_name','dow_name'])['qty_sold']
               .mean().reset_index()
               .pivot(index='month_name',columns='dow_name',values='qty_sold')
               .reindex(m_order).reindex(columns=d_order))

    fig_h = go.Figure(go.Heatmap(
        z=heat.values, x=d_order, y=m_order,
        colorscale=[[0,'#0D1929'],[0.5,'#0369A1'],[1,'#38BDF8']],
        hoverongaps=False,
        hovertemplate='%{y} %{x}: %{z:.0f} units<extra></extra>',
        colorbar=dict(tickfont=dict(color='#7A90B0',size=9),
                      thickness=12, len=0.9)
    ))
    apply_theme(fig_h, 380)
    fig_h.update_layout(title="Avg Daily Units: Month × Day-of-Week",
                         xaxis_title='', yaxis_title='',
                         yaxis=dict(autorange='reversed',tickfont=dict(size=9)))
    st.plotly_chart(fig_h, use_container_width=True)

    # ── Store comparison ────────────────────────────────────
    st.divider()
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        store_r = df_k.groupby('store_id')['revenue'].sum().reset_index()
        fig_sr  = go.Figure(go.Bar(
            x=store_r['store_id'], y=store_r['revenue'],
            marker=dict(color=[COLORS['blue'],COLORS['purple'],COLORS['teal']],
                        line=dict(color='#080C14',width=1)),
            text=[f"₹{v/1e5:.1f}L" for v in store_r['revenue']],
            textposition='outside', textfont=dict(color='#7A90B0',size=10)
        ))
        apply_theme(fig_sr, 300)
        fig_sr.update_layout(title="Revenue by Store", yaxis_title='₹', showlegend=False)
        st.plotly_chart(fig_sr, use_container_width=True)

    with col_s2:
        # Promo vs non-promo demand comparison
        promo_avg    = df_k[df_k['on_promo']==1]['qty_sold'].mean()
        non_promo_avg= df_k[df_k['on_promo']==0]['qty_sold'].mean()
        fig_promo = go.Figure(go.Bar(
            x=['Non-Promo Days','Promo Days'],
            y=[non_promo_avg, promo_avg],
            marker=dict(color=[COLORS['slate'],COLORS['amber']],
                        line=dict(color='#080C14',width=1)),
            text=[f"{non_promo_avg:.1f}",f"{promo_avg:.1f}"],
            textposition='outside', textfont=dict(color='#7A90B0',size=11)
        ))
        apply_theme(fig_promo, 300)
        fig_promo.update_layout(title=f"Promo Lift: {promo_avg/max(non_promo_avg,0.01):.2f}×",
                                 yaxis_title='Avg Units/Day', showlegend=False)
        st.plotly_chart(fig_promo, use_container_width=True)


# ╔═══════════════════════════════════════════════════════════╗
# ║  TAB 6 — PURCHASE ORDERS                                 ║
# ╚═══════════════════════════════════════════════════════════╝
with T6:
    st.markdown('<div class="section-label">📄 Auto-Generated Purchase Orders</div>',
                unsafe_allow_html=True)

    po_df = load_po()

    if not po_df.empty:
        total_lines = len(po_df)
        total_qty   = po_df['recommended_order_qty'].sum() if 'recommended_order_qty' in po_df.columns else 0
        urgent_po   = po_df[po_df['status']=='ORDER NOW'] if 'status' in po_df.columns else pd.DataFrame()

        pm1,pm2,pm3 = st.columns(3)
        pm1.metric("Total PO Lines",        total_lines)
        pm2.metric("Total Units to Order",  f"{total_qty:,.0f}")
        pm3.metric("Urgent Orders (🔴)",     len(urgent_po))

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Category breakdown of orders ────────────────────
        if 'category' in po_df.columns and 'recommended_order_qty' in po_df.columns:
            cat_po = po_df.groupby('category')['recommended_order_qty'].sum().reset_index()
            fig_po = go.Figure(go.Bar(
                x=cat_po['category'], y=cat_po['recommended_order_qty'],
                marker=dict(color=CAT_COLORS[:len(cat_po)],
                            line=dict(color='#080C14',width=1)),
                text=cat_po['recommended_order_qty'].round(0).astype(int),
                textposition='outside', textfont=dict(color='#7A90B0',size=10)
            ))
            apply_theme(fig_po, 280)
            fig_po.update_layout(title="Order Quantities by Category",
                                  yaxis_title='Units to Order', showlegend=False)
            st.plotly_chart(fig_po, use_container_width=True)

        # ── PO Table ────────────────────────────────────────
        def po_row_style(row):
            s = row.get('status','')
            if s=='ORDER NOW': return ['background:#1A0808']*len(row)
            if s=='LOW STOCK': return ['background:#1A1000']*len(row)
            return ['']*len(row)

        st.dataframe(
            po_df.style.apply(po_row_style, axis=1),
            use_container_width=True, height=380, hide_index=True
        )

        # ── Download ─────────────────────────────────────────
        csv_bytes = po_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️  Download purchase_orders.csv",
            data=csv_bytes, file_name="purchase_orders.csv",
            mime="text/csv", use_container_width=False
        )
    else:
        st.info("No purchase orders found. Run `python main.py` first, then refresh.")
        st.markdown("""
        <div style="background:#0D1929;border:1px solid #1A2F50;border-radius:10px;
                    padding:1.2rem 1.5rem;margin-top:1rem;">
          <div style="font-family:'Syne',sans-serif;font-weight:700;color:#E2EAF5;
                      margin-bottom:0.5rem;">Expected Output Columns</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:0.75rem;color:#38BDF8;
                      line-height:2;">
            store_id · item_id · category · status · recommended_order_qty<br>
            rop · ss · on_hand · days_of_stock · lead_time_days
          </div>
        </div>""", unsafe_allow_html=True)

    # ── Scenario summary at bottom ───────────────────────────
    if demand_delta != 0 or lead_time != default_lt or service_pct != 95:
        st.divider()
        st.markdown(f"""
        <div style="background:#0D1929;border:1px solid #1A2F50;border-radius:8px;
                    padding:1rem 1.2rem;">
          <div style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;
                      color:#38BDF8;letter-spacing:0.15em;margin-bottom:0.5rem;">
            ⚙️ ACTIVE SCENARIO OVERRIDES</div>
          <div style="display:flex;gap:2rem;font-size:0.82rem;color:#94A3B8;">
            <span>Demand: <strong style="color:#F59E0B">{demand_delta:+}%</strong></span>
            <span>Lead Time: <strong style="color:#F59E0B">{lead_time} days</strong></span>
            <span>Service Level: <strong style="color:#F59E0B">{service_pct}%</strong></span>
          </div>
          <div style="margin-top:0.5rem;font-size:0.75rem;color:#3D5575;">
            → Go to <strong>Inventory Policy</strong> tab to see updated SS/ROP/EOQ for selected SKU.
          </div>
        </div>""", unsafe_allow_html=True)
