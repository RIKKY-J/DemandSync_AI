export interface LeaderboardRow {
  model: string;
  mae: number;
  rmse: number;
  wmape_pct: number;
}

export interface OverviewResponse {
  dataset: string;
  kpis: {
    total_units_sold: number;
    monitored_skus: number;
    low_stock_alerts: number;
    healthy_count: number;
    overstock_count: number;
    best_model: string;
    best_model_rmse: number;
  };
  daily_sales_trend: {
    date: string;
    units_sold: number;
  }[];
  model_comparison: LeaderboardRow[];
}

export interface SkuOption {
  item_id: string;
  cat_id: string;
  dept_id: string;
  store_id: string;
}

export interface ForecastDayPoint {
  forecast_date: string;
  lightgbm_pred: number;
  xgboost_pred: number;
  catboost_pred: number;
  ensemble_pred: number;
}

export interface SkuDefaults {
  item_id: string;
  dept_id: string;
  cat_id: string;
  store_id: string;
  state_id: string;
  sell_price: number;
  day_of_week: number;
  month: number;
  snap: number;
  lag_7: number;
  lag_14: number;
  lag_28: number;
  rolling_mean_7: number;
  rolling_mean_28: number;
  rolling_std_28: number;
  current_stock: number;
  lead_time_days: number;
}

export interface ForecastResponse {
  item_id: string;
  dept_id: string;
  cat_id: string;
  store_id: string;
  ensemble_rmse: number;
  available_items: SkuOption[];
  history_30d: {
    date: string;
    actual_sales: number;
  }[];
  forecast_7d: ForecastDayPoint[];
  defaults: SkuDefaults;
}

export interface PredictWhatIfRequest {
  item_id: string;
  store_id: string;
  sell_price: number;
  day_of_week: number;
  month: number;
  snap: number;
  lead_time_days: number;
  current_stock: number;
}

export interface PredictWhatIfResponse {
  item_id: string;
  store_id: string;
  lightgbm_pred: number;
  xgboost_pred: number;
  catboost_pred: number;
  ensemble_daily_pred: number;
  ensemble_rmse: number;
  forecast_lead_demand: number;
  safety_stock: number;
  reorder_point: number;
  recommended_order_qty: number;
  status: "Low Stock (Reorder)" | "Healthy" | "Overstock";
}

export interface InventoryItem {
  item_id: string;
  cat_id: string;
  current_stock: number;
  lead_time_days: number;
  safety_stock: number;
  reorder_point: number;
  recommended_order_qty: number;
  status: "Low Stock (Reorder)" | "Healthy" | "Overstock";
  updated_at: string;
}

export interface InventoryListResponse {
  items: InventoryItem[];
  total: number;
}
