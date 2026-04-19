"""
=============================================================
  Retail Sales Forecasting & Inventory Optimization System
  FILE: src/forecasting.py  [UPGRADED]
  PURPOSE: Multi-model comparison + auto-selection + intervals
=============================================================
"""
import pandas as pd, numpy as np, joblib, os, warnings
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.features import get_feature_columns, make_features

MODEL_PATH   = 'models/retail_forecast_model.pkl'
HORIZON_DAYS = 30
TEST_SIZE    = 0.20

def _build_models():
    return {
        'Random Forest':   RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=4, n_jobs=-1, random_state=42),
        'Gradient Boost':  GradientBoostingRegressor(n_estimators=120, max_depth=5, learning_rate=0.08, subsample=0.8, random_state=42),
        'Ridge Regression':Ridge(alpha=10.0),
    }

def train_global_model(df_feat: pd.DataFrame) -> dict:
    print("\n[FORECASTING] Training & comparing models...")
    feat_cols = [c for c in get_feature_columns() if c in df_feat.columns]
    X, y = df_feat[feat_cols], df_feat['qty_sold']
    groups = df_feat['store_id'].astype(str) + '_' + df_feat['item_id'].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=42)
    tr, te = next(gss.split(X, y, groups))
    X_train, X_test, y_train, y_test = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]

    naive_pred = np.maximum(X_test['lag_7'].values, 0)
    naive_mae  = mean_absolute_error(y_test, naive_pred)
    results, trained = {}, {}
    results['Naive Seasonal'] = {
        'MAE': round(naive_mae,3), 'RMSE': round(np.sqrt(mean_squared_error(y_test, naive_pred)),3),
        'MAPE': round(np.mean(np.abs((y_test-naive_pred)/(y_test+1e-5)))*100,2), 'MASE':1.0
    }

    for name, model in _build_models().items():
        model.fit(X_train, y_train)
        p   = np.maximum(model.predict(X_test), 0)
        mae = mean_absolute_error(y_test, p)
        results[name] = {
            'MAE':  round(mae,3),
            'RMSE': round(np.sqrt(mean_squared_error(y_test,p)),3),
            'MAPE': round(np.mean(np.abs((y_test-p)/(y_test+1e-5)))*100,2),
            'MASE': round(mae/naive_mae,4) if naive_mae>0 else np.nan,
        }
        trained[name] = model
        print(f"  {name:<20}: MAE={mae:.2f} MAPE={results[name]['MAPE']:.1f}% MASE={results[name]['MASE']:.3f}")

    best_name  = min((n for n in results if n!='Naive Seasonal'), key=lambda n:results[n]['MAE'])
    best_model = trained[best_name]
    best_preds = np.maximum(best_model.predict(X_test),0)
    print(f"\n  ✅  Best model: {best_name} (MAE={results[best_name]['MAE']})")

    comparison_df = pd.DataFrame(results).T.reset_index().rename(columns={'index':'Model'})
    comparison_df['Selected'] = comparison_df['Model']==best_name

    os.makedirs('models',exist_ok=True)
    artifact = {
        'model': best_model, 'model_name': best_name,
        'features': feat_cols, 'metrics': results[best_name],
        'comparison': comparison_df, 'all_models': trained,
        'test_actuals': y_test.values, 'test_preds': best_preds,
        'naive_mae': naive_mae,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"  💾  Saved to {MODEL_PATH}")
    return artifact

def load_model() -> dict:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run main.py first.")
    return joblib.load(MODEL_PATH)

def forecast_sku(sku_df: pd.DataFrame, artifact: dict, horizon: int=HORIZON_DAYS) -> pd.DataFrame:
    model, feat_cols = artifact['model'], artifact['features']
    last_date, tmp   = sku_df['date'].max(), sku_df.copy()
    forecasts        = []

    for d in range(1, horizon+1):
        tmp_feat = make_features(tmp.copy())
        if tmp_feat.empty: break
        row = tmp_feat.iloc[[-1]].copy()
        for c in feat_cols:
            if c not in row.columns: row[c]=0.0
        pred = float(np.maximum(model.predict(row[feat_cols])[0],0))
        forecasts.append(pred)
        future_date = last_date + pd.Timedelta(days=d)
        ext = tmp.iloc[[-1]].copy()
        ext['date'], ext['qty_sold'], ext['on_promo'], ext['discount_pct'] = future_date, pred, 0, 0.0
        tmp = pd.concat([tmp, ext], ignore_index=True)

    if not forecasts: return pd.DataFrame()
    in_feat = make_features(sku_df.copy())
    fc_cols = [c for c in feat_cols if c in in_feat.columns]
    in_pred = np.maximum(model.predict(in_feat[fc_cols]),0)
    resid_std = float(np.std(in_feat['qty_sold'].values - in_pred))
    future_dates = [last_date+pd.Timedelta(days=d) for d in range(1,len(forecasts)+1)]
    arr, z = np.array(forecasts), 1.645
    return pd.DataFrame({
        'date':future_dates,'forecast':arr.round(2),
        'lower_bound':np.maximum(arr-z*resid_std,0).round(2),
        'upper_bound':(arr+z*resid_std).round(2),'resid_std':resid_std,
    })

def get_feature_importance(artifact: dict, top_n: int=15) -> pd.DataFrame:
    model, feat = artifact['model'], artifact['features']
    if not hasattr(model,'feature_importances_'):
        return pd.DataFrame({'feature':feat,'importance':[0.0]*len(feat)})
    fi = pd.DataFrame({'feature':feat,'importance':model.feature_importances_})
    return fi.sort_values('importance',ascending=False).head(top_n).reset_index(drop=True)
