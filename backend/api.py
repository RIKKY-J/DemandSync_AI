"""Slim FastAPI backend powered by Kaggle Full-M5 GBDT models (LightGBM, XGBoost, CatBoost)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.inventory import (
    calculate_recommended_order_qty,
    calculate_safety_stock,
    classify_stock_status,
    compute_inventory_item,
    get_inventory_rows,
    update_inventory_row,
)
from backend.predict import (
    get_kaggle_bundle,
    get_sku_defaults,
    predict_7_days_live,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = REPO_ROOT / "data" / "m5_subset.csv"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload Kaggle boosters and 60-SKU 7-day ensemble cache on startup
    get_kaggle_bundle()
    _get_all_sku_7d_forecasts()
    yield


app = FastAPI(
    title="Retail Demand Intelligence API (Full-M5 GBDT Ensemble)",
    version="2.0.0",
    lifespan=lifespan,
    description=(
        "FastAPI server serving live predictions from Kaggle Full-M5 LightGBM, "
        "XGBoost, and CatBoost models with SQLite simulated inventory."
    ),
)

_extra_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        *_extra_origins,
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InventoryPatchRequest(BaseModel):
    current_stock: Optional[int] = Field(default=None, ge=0)
    lead_time_days: Optional[int] = Field(default=None, ge=1, le=60)


class PredictWhatIfRequest(BaseModel):
    item_id: str
    store_id: str = Field(default="CA_1")
    sell_price: float = Field(gt=0)
    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    snap: int = Field(ge=0, le=1)
    lead_time_days: int = Field(ge=1, le=60)
    current_stock: int = Field(ge=0)
    lag_7: Optional[float] = Field(default=None, ge=0)
    lag_14: Optional[float] = Field(default=None, ge=0)
    lag_28: Optional[float] = Field(default=None, ge=0)
    rolling_mean_7: Optional[float] = Field(default=None, ge=0)
    rolling_mean_28: Optional[float] = Field(default=None, ge=0)
    rolling_std_28: Optional[float] = Field(default=None, ge=0)


@lru_cache(maxsize=2)
def _load_sales_csv(mtime_ns: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _get_sales() -> pd.DataFrame:
    return _load_sales_csv(DATA_CSV.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _cached_sku_7d_forecasts(mtime_ns: int) -> dict[str, list[dict]]:
    bundle = get_kaggle_bundle()
    sales_df = _load_sales_csv(mtime_ns)
    fc_by_sku: dict[str, list[dict]] = {}
    for item_id, grp in sales_df.groupby("item_id"):
        fc_by_sku[str(item_id)] = predict_7_days_live(bundle, grp)
    return fc_by_sku


def _get_all_sku_7d_forecasts() -> dict[str, list[dict]]:
    return _cached_sku_7d_forecasts(DATA_CSV.stat().st_mtime_ns)


def _build_enriched_inventory() -> list[dict]:
    bundle = get_kaggle_bundle()
    ensemble_rmse = bundle.get_ensemble_rmse()
    fc_map = _get_all_sku_7d_forecasts()
    raw_rows = get_inventory_rows()

    enriched = []
    for row in raw_rows:
        sku_fc = [d["ensemble_pred"] for d in fc_map.get(row["item_id"], [])] or [1.0] * 7
        enriched.append(
            compute_inventory_item(
                item_id=row["item_id"],
                cat_id=row["cat_id"],
                current_stock=row["current_stock"],
                lead_time_days=row["lead_time_days"],
                updated_at=row["updated_at"],
                sku_rmse=ensemble_rmse,
                daily_forecasts=sku_fc,
            )
        )
    return enriched


@app.get("/api/overview")
def get_overview() -> dict:
    """Return KPIs, daily sales trend, and Full-M5 Kaggle Test Leaderboard."""
    sales_df = _get_sales()
    bundle = get_kaggle_bundle()
    inv_items = _build_enriched_inventory()

    low_stock = sum(1 for i in inv_items if i["status"] == "Low Stock (Reorder)")
    healthy = sum(1 for i in inv_items if i["status"] == "Healthy")
    overstock = sum(1 for i in inv_items if i["status"] == "Overstock")

    trend_df = sales_df.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    daily_trend = [
        {"date": pd.Timestamp(r.date).strftime("%Y-%m-%d"), "units_sold": int(r.sales)}
        for r in trend_df.itertuples(index=False)
    ]

    leaderboard = [
        {
            "model": row["Model"],
            "mae": float(row["MAE"]),
            "rmse": float(row["RMSE"]),
            "wmape_pct": float(row["WMAPE (%)"]),
        }
        for row in bundle.get_leaderboard()
    ]

    best_row = leaderboard[0] if leaderboard else None

    return {
        "dataset": bundle.metrics.get(
            "dataset", "Full M5 (All 10 Stores, 30,490 Series, 1,913 Days)"
        ),
        "kpis": {
            "total_units_sold": int(sales_df["sales"].sum()),
            "monitored_skus": len(inv_items),
            "low_stock_alerts": low_stock,
            "healthy_count": healthy,
            "overstock_count": overstock,
            "best_model": best_row["model"] if best_row else "Top-3 GBDT Ensemble",
            "best_model_rmse": best_row["rmse"] if best_row else bundle.get_ensemble_rmse(),
        },
        "daily_sales_trend": daily_trend,
        "model_comparison": leaderboard,
    }


@app.get("/api/forecast")
def get_forecast(item_id: Optional[str] = Query(default=None)) -> dict:
    """Run live 7-day Kaggle GBDT inference and return history + defaults for one SKU."""
    sales_df = _get_sales()
    bundle = get_kaggle_bundle()

    skus = (
        sales_df[["item_id", "cat_id", "dept_id", "store_id"]]
        .drop_duplicates()
        .sort_values("item_id")
        .to_dict(orient="records")
    )
    selected = item_id or skus[0]["item_id"]

    sku_df = sales_df[sales_df["item_id"] == selected].sort_values("date")
    if sku_df.empty:
        raise HTTPException(status_code=404, detail=f"SKU {selected} not found")

    history = [
        {
            "date": pd.Timestamp(r.date).strftime("%Y-%m-%d"),
            "actual_sales": int(r.sales),
        }
        for r in sku_df.tail(30).itertuples(index=False)
    ]

    forecast_7d = _get_all_sku_7d_forecasts().get(selected) or predict_7_days_live(
        bundle, sku_df
    )
    defaults = get_sku_defaults(sku_df)

    # Include current_stock & lead_time_days from SQLite if present
    inv_lookup = {r["item_id"]: r for r in get_inventory_rows()}
    inv_row = inv_lookup.get(selected, {})
    defaults["current_stock"] = int(inv_row.get("current_stock", 15))
    defaults["lead_time_days"] = int(inv_row.get("lead_time_days", 5))

    return {
        "item_id": selected,
        "dept_id": defaults["dept_id"],
        "cat_id": defaults["cat_id"],
        "store_id": defaults["store_id"],
        "ensemble_rmse": bundle.get_ensemble_rmse(),
        "available_items": skus,
        "history_30d": history,
        "forecast_7d": forecast_7d,
        "defaults": defaults,
    }


@app.post("/api/predict")
def predict_what_if(payload: PredictWhatIfRequest) -> dict:
    """Interactive What-If predictor using live Kaggle LightGBM, XGBoost, and CatBoost."""
    sales_df = _get_sales()
    bundle = get_kaggle_bundle()

    sku_df = sales_df[sales_df["item_id"] == payload.item_id].sort_values("date")
    if sku_df.empty:
        raise HTTPException(status_code=404, detail=f"SKU {payload.item_id} not found")

    defaults = get_sku_defaults(sku_df)
    codes = bundle.encode_row_ids(
        item_id=payload.item_id,
        dept_id=defaults["dept_id"],
        cat_id=defaults["cat_id"],
        store_id=payload.store_id,
    )

    feature_row = {
        **codes,
        "sell_price": float(payload.sell_price),
        "day_of_week": int(payload.day_of_week),
        "month": int(payload.month),
        "snap": int(payload.snap),
        "lag_7": float(payload.lag_7 if payload.lag_7 is not None else defaults["lag_7"]),
        "lag_14": float(payload.lag_14 if payload.lag_14 is not None else defaults["lag_14"]),
        "lag_28": float(payload.lag_28 if payload.lag_28 is not None else defaults["lag_28"]),
        "rolling_mean_7": float(
            payload.rolling_mean_7
            if payload.rolling_mean_7 is not None
            else defaults["rolling_mean_7"]
        ),
        "rolling_mean_28": float(
            payload.rolling_mean_28
            if payload.rolling_mean_28 is not None
            else defaults["rolling_mean_28"]
        ),
        "rolling_std_28": float(
            payload.rolling_std_28
            if payload.rolling_std_28 is not None
            else defaults["rolling_std_28"]
        ),
    }

    pred = bundle.predict_batch([feature_row])[0]
    ens_daily = pred["ensemble_pred"]
    ensemble_rmse = bundle.get_ensemble_rmse()

    forecast_lead_demand = round(ens_daily * payload.lead_time_days, 2)
    safety_stock = calculate_safety_stock(ensemble_rmse, payload.lead_time_days)
    reorder_point = round(forecast_lead_demand + safety_stock, 2)
    recommended_order_qty = calculate_recommended_order_qty(
        payload.current_stock, reorder_point
    )
    status = classify_stock_status(payload.current_stock, reorder_point)

    return {
        "item_id": payload.item_id,
        "store_id": payload.store_id,
        "lightgbm_pred": pred["lightgbm_pred"],
        "xgboost_pred": pred["xgboost_pred"],
        "catboost_pred": pred["catboost_pred"],
        "ensemble_daily_pred": ens_daily,
        "ensemble_rmse": ensemble_rmse,
        "forecast_lead_demand": forecast_lead_demand,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "recommended_order_qty": recommended_order_qty,
        "status": status,
    }


@app.get("/api/inventory")
def get_inventory() -> dict:
    """Return all 60 SKUs with Kaggle-Ensemble-powered Safety Stock, ROP, and Status."""
    items = _build_enriched_inventory()
    return {"items": items, "total": len(items)}


@app.patch("/api/inventory/{item_id}")
def patch_inventory(item_id: str, payload: InventoryPatchRequest) -> dict:
    """Update `current_stock` and/or `lead_time_days` in SQLite and recalculate."""
    updated_row = update_inventory_row(
        item_id=item_id,
        current_stock=payload.current_stock,
        lead_time_days=payload.lead_time_days,
    )
    if updated_row is None:
        raise HTTPException(status_code=404, detail=f"SKU {item_id} not found")

    bundle = get_kaggle_bundle()
    sku_fc = [
        d["ensemble_pred"]
        for d in _get_all_sku_7d_forecasts().get(item_id, [])
    ] or [1.0] * 7

    return compute_inventory_item(
        item_id=updated_row["item_id"],
        cat_id=updated_row["cat_id"],
        current_stock=updated_row["current_stock"],
        lead_time_days=updated_row["lead_time_days"],
        updated_at=updated_row["updated_at"],
        sku_rmse=bundle.get_ensemble_rmse(),
        daily_forecasts=sku_fc,
    )
