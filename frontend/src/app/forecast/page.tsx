"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Play } from "lucide-react";
import { fetchForecast, postPredictWhatIf } from "@/lib/api";
import type { ForecastResponse, PredictWhatIfResponse } from "@/lib/types";
import {
  ForecastChart,
  type ForecastSeriesRow,
} from "@/components/charts/ForecastChart";
import { StatusBadge } from "@/components/inventory/StatusBadge";

const WEEKDAYS = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
];

export default function ForecastPage() {
  const [itemId, setItemId] = useState<string>("");
  const [data, setData] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Interactive What-If Simulator state
  const [sellPrice, setSellPrice] = useState<number>(3.98);
  const [dayOfWeek, setDayOfWeek] = useState<number>(0);
  const [month, setMonth] = useState<number>(4);
  const [snap, setSnap] = useState<number>(0);
  const [currentStock, setCurrentStock] = useState<number>(15);
  const [leadTimeDays, setLeadTimeDays] = useState<number>(5);
  const [simResult, setSimResult] = useState<PredictWhatIfResponse | null>(null);
  const [simLoading, setSimLoading] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchForecast(itemId || undefined)
      .then((res) => {
        if (!active) return;
        setData(res);
        if (!itemId) setItemId(res.item_id);
        setSellPrice(res.defaults.sell_price);
        setDayOfWeek(res.defaults.day_of_week);
        setMonth(res.defaults.month);
        setSnap(res.defaults.snap);
        setCurrentStock(res.defaults.current_stock);
        setLeadTimeDays(res.defaults.lead_time_days);
        setSimResult(null);
        setError(null);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load forecast");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [itemId]);

  const combined30Plus7 = useMemo<ForecastSeriesRow[]>(() => {
    if (!data) return [];
    return [
      ...data.history_30d.map((h) => ({ date: h.date, actual_sales: h.actual_sales })),
      ...data.forecast_7d.map((f) => ({
        date: f.forecast_date,
        ensemble_pred: f.ensemble_pred,
        lightgbm_pred: f.lightgbm_pred,
        xgboost_pred: f.xgboost_pred,
        catboost_pred: f.catboost_pred,
      })),
    ];
  }, [data]);

  async function handleRunWhatIf(e: React.FormEvent) {
    e.preventDefault();
    if (!data) return;
    setSimLoading(true);
    try {
      const res = await postPredictWhatIf({
        item_id: data.item_id,
        store_id: data.store_id,
        sell_price: Number(sellPrice),
        day_of_week: Number(dayOfWeek),
        month: Number(month),
        snap: Number(snap),
        lead_time_days: Number(leadTimeDays),
        current_stock: Number(currentStock),
      });
      setSimResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run live prediction");
    } finally {
      setSimLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Live 7-Day Demand Forecast & What-If Simulator
          </h2>
          <p className="text-sm text-slate-500">
            {data
              ? `${data.item_id} (${data.cat_id} · Store ${data.store_id}) · Kaggle Ensemble RMSE: ${data.ensemble_rmse.toFixed(4)}`
              : "Live inference powered by Kaggle Full-M5 LightGBM, XGBoost, and CatBoost."}
          </p>
        </div>

        <select
          value={data?.item_id ?? itemId}
          onChange={(e) => setItemId(e.target.value)}
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-800"
        >
          {(data?.available_items ?? []).map((sku) => (
            <option key={sku.item_id} value={sku.item_id}>
              {sku.item_id} ({sku.cat_id})
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          {error}
        </div>
      )}

      {loading && !data ? (
        <div className="p-8 text-sm text-slate-500">Running live Kaggle GBDT inference...</div>
      ) : (
        data && (
          <>
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="mb-1 text-sm font-semibold text-slate-900">
                30-Day Actual History + Live 7-Day Multi-Model Forecast ({data.item_id})
              </h3>
              <p className="mb-4 text-xs text-slate-500">
                Top-3 GBDT Ensemble alongside LightGBM, XGBoost, and CatBoost boosters
              </p>
              <ForecastChart data={combined30Plus7} />
            </div>

            {/* Live Demand & Reorder Simulator */}
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-4">
                <h3 className="text-sm font-semibold text-slate-900">
                  Live Demand & Reorder Simulator (POST /api/predict)
                </h3>
                <p className="text-xs text-slate-500">
                  Tweak price, calendar, or stock inputs to run live inference across all 3 Kaggle models
                </p>
              </div>

              <form onSubmit={handleRunWhatIf} className="space-y-4">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Selling Price ($)</span>
                    <input
                      type="number"
                      step="0.01"
                      min="0.10"
                      value={sellPrice}
                      onChange={(e) => setSellPrice(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    />
                  </label>

                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Day of Week</span>
                    <select
                      value={dayOfWeek}
                      onChange={(e) => setDayOfWeek(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    >
                      {WEEKDAYS.map((name, idx) => (
                        <option key={name} value={idx}>
                          {name}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Month</span>
                    <select
                      value={month}
                      onChange={(e) => setMonth(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    >
                      {Array.from({ length: 12 }, (_, i) => i + 1).map((m) => (
                        <option key={m} value={m}>
                          Month {m}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">SNAP Day</span>
                    <select
                      value={snap}
                      onChange={(e) => setSnap(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    >
                      <option value={0}>No</option>
                      <option value={1}>Yes</option>
                    </select>
                  </label>

                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Current Stock</span>
                    <input
                      type="number"
                      min={0}
                      value={currentStock}
                      onChange={(e) => setCurrentStock(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    />
                  </label>

                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Lead Time (Days)</span>
                    <input
                      type="number"
                      min={1}
                      max={60}
                      value={leadTimeDays}
                      onChange={(e) => setLeadTimeDays(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    />
                  </label>
                </div>

                <button
                  type="submit"
                  disabled={simLoading}
                  className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-blue-700 disabled:opacity-50"
                >
                  <Play className="h-4 w-4" />
                  {simLoading ? "Running..." : "Run Live Prediction"}
                </button>
              </form>

              {simResult && (
                <div className="mt-5 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 sm:grid-cols-4 lg:grid-cols-8">
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">LightGBM</div>
                    <div className="mt-1 text-base font-bold text-emerald-700">
                      {simResult.lightgbm_pred.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">XGBoost</div>
                    <div className="mt-1 text-base font-bold text-amber-700">
                      {simResult.xgboost_pred.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">CatBoost</div>
                    <div className="mt-1 text-base font-bold text-violet-700">
                      {simResult.catboost_pred.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-blue-200 bg-blue-50 p-3">
                    <div className="text-[11px] font-medium text-blue-700">Ensemble / Day</div>
                    <div className="mt-1 text-base font-bold text-blue-800">
                      {simResult.ensemble_daily_pred.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">Safety Stock</div>
                    <div className="mt-1 text-base font-bold text-slate-900">
                      {simResult.safety_stock.toFixed(1)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">Reorder Point</div>
                    <div className="mt-1 text-base font-bold text-slate-900">
                      {simResult.reorder_point.toFixed(1)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">Order Qty</div>
                    <div className="mt-1 text-base font-bold text-blue-700">
                      {simResult.recommended_order_qty}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="text-[11px] text-slate-500">Status</div>
                    <div className="mt-1">
                      <StatusBadge status={simResult.status} />
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* 7-Day Multi-Model Table */}
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="mb-3 text-sm font-semibold text-slate-900">
                7-Day Multi-Model Forecast Breakdown
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-4 font-medium">Forecast Date</th>
                      <th className="py-2 pr-4 text-right font-medium">LightGBM</th>
                      <th className="py-2 pr-4 text-right font-medium">XGBoost</th>
                      <th className="py-2 pr-4 text-right font-medium">CatBoost</th>
                      <th className="py-2 text-right font-medium">Top-3 Ensemble</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.forecast_7d.map((row) => (
                      <tr key={row.forecast_date} className="hover:bg-slate-50">
                        <td className="py-2.5 pr-4 font-medium text-slate-800">
                          {row.forecast_date}
                        </td>
                        <td className="py-2.5 pr-4 text-right text-emerald-700">
                          {row.lightgbm_pred.toFixed(2)}
                        </td>
                        <td className="py-2.5 pr-4 text-right text-amber-700">
                          {row.xgboost_pred.toFixed(2)}
                        </td>
                        <td className="py-2.5 pr-4 text-right text-violet-700">
                          {row.catboost_pred.toFixed(2)}
                        </td>
                        <td className="py-2.5 text-right font-bold text-blue-700">
                          {row.ensemble_pred.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )
      )}
    </div>
  );
}
