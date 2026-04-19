"""
=============================================================
  FILE: src/decision_engine.py  [UPGRADED]
  PURPOSE: Explainable AI decisions + SKU prioritization
=============================================================
"""
import pandas as pd, numpy as np
CRITICAL_DAYS=3; LOW_DAYS=7

def get_decision_status(policy: dict) -> dict:
    on_hand, ss  = policy['on_hand'], policy['safety_stock']
    rop, days    = policy['reorder_point'], policy['days_of_stock']
    order_qty    = policy['order_qty']
    daily_demand = policy.get('daily_demand_avg', 1)

    # Collect all active reasons (explainability)
    reasons = []
    if on_hand <= ss:
        reasons.append(f"Stock ({on_hand:.0f} units) is below safety stock ({ss:.0f} units)")
    if days <= CRITICAL_DAYS:
        reasons.append(f"Only {days:.1f} days of stock remaining")
    if on_hand <= rop and not reasons:
        reasons.append(f"Stock ({on_hand:.0f}) has crossed reorder point ({rop:.0f})")
    if days <= LOW_DAYS and not reasons:
        reasons.append(f"Stock covers {days:.1f} days — within reorder lead time")

    if on_hand <= ss or days <= CRITICAL_DAYS:
        status, emoji, color, urgency = 'ORDER NOW', '🔴', '#EF4444', 3
        action    = f"Place urgent order of {int(order_qty)} units immediately"
        rationale = "Critical: " + "; ".join(reasons) if reasons else "Stock critically low"
        confidence = "HIGH"
    elif on_hand <= rop or days <= LOW_DAYS:
        status, emoji, color, urgency = 'LOW STOCK', '🟡', '#F59E0B', 2
        action    = f"Schedule order of {int(order_qty)} units within 1–2 days"
        rationale = "Warning: " + "; ".join(reasons) if reasons else "Approaching reorder point"
        confidence = "MEDIUM"
    else:
        status, emoji, color, urgency = 'SAFE', '🟢', '#10B981', 1
        next_order = max(0, int(days - rop / max(daily_demand, 0.01)))
        action     = f"No action needed. Next review in ~{next_order} days"
        rationale  = f"Stock ({on_hand:.0f} units) is above reorder point ({rop:.0f}) with {days:.1f} days cover"
        confidence = "HIGH"

    return {
        'status': status, 'status_emoji': emoji, 'status_color': color,
        'urgency_score': urgency, 'action': action,
        'rationale': rationale, 'confidence': confidence,
        'reasons': reasons,
        'recommendation': f"{action}. {rationale}",
    }

def add_decisions(inv_df: pd.DataFrame) -> pd.DataFrame:
    records  = inv_df.to_dict(orient='records')
    dec_list = [get_decision_status(r) for r in records]
    dec_df   = pd.DataFrame(dec_list)
    return pd.concat([inv_df.reset_index(drop=True), dec_df], axis=1)

def prioritize_skus(inv_df: pd.DataFrame, df_raw: pd.DataFrame) -> pd.DataFrame:
    cost_map          = df_raw.groupby('item_id')['unit_cost'].mean()
    result            = inv_df.copy()
    result['unit_cost']       = result['item_id'].map(cost_map).fillna(0)
    result['revenue_at_risk'] = result['daily_demand_avg'] * result['unit_cost']
    result['proximity_score'] = 1 / result['days_of_stock'].clip(lower=0.1)
    max_rev  = result['revenue_at_risk'].max() or 1
    max_prox = result['proximity_score'].max()  or 1
    result['priority_score'] = (
        result['urgency_score']                        * 0.40 +
        (result['revenue_at_risk'] / max_rev)          * 0.35 +
        (result['proximity_score'] / max_prox)         * 0.25
    ).round(4)
    result = result.sort_values('priority_score', ascending=False).reset_index(drop=True)
    result['priority_rank'] = result.index + 1
    return result

def generate_purchase_orders(inv_df: pd.DataFrame) -> pd.DataFrame:
    po = inv_df[inv_df['order_qty'] > 0].copy()
    if po.empty: return po
    po['estimated_cost_inr'] = (po['order_qty'] * po.get('unit_cost', 0)).round(2)
    cols = ['store_id','item_id','category','status','order_qty','reorder_point',
            'safety_stock','on_hand','days_of_stock','lead_time_days']
    out = po[[c for c in cols if c in po.columns]].copy()
    out = out.rename(columns={'order_qty':'recommended_order_qty',
                              'reorder_point':'rop','safety_stock':'ss'})
    return out.reset_index(drop=True)
