"use client";

import React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface ForecastSeriesRow {
  date: string;
  actual_sales?: number | null;
  ensemble_pred?: number | null;
  lightgbm_pred?: number | null;
  xgboost_pred?: number | null;
  catboost_pred?: number | null;
}

export function ForecastChart({ data }: { data: ForecastSeriesRow[] }) {
  return (
    <div className="h-80 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 11, fill: "#64748b" }}
            minTickGap={20}
          />
          <YAxis tick={{ fontSize: 11, fill: "#64748b" }} />
          <Tooltip
            contentStyle={{
              borderRadius: "8px",
              border: "1px solid #e2e8f0",
              fontSize: "12px",
            }}
          />
          <Legend wrapperStyle={{ fontSize: "12px" }} />
          <Line
            type="monotone"
            dataKey="actual_sales"
            name="Actual Sales"
            stroke="#0f172a"
            strokeWidth={2}
            dot={false}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="ensemble_pred"
            name="Top-3 GBDT Ensemble"
            stroke="#2563eb"
            strokeWidth={3}
            dot={{ r: 3 }}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="lightgbm_pred"
            name="LightGBM (Tweedie)"
            stroke="#10b981"
            strokeWidth={1.75}
            strokeDasharray="4 4"
            dot={false}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="xgboost_pred"
            name="XGBoost (Tweedie)"
            stroke="#f59e0b"
            strokeWidth={1.75}
            strokeDasharray="4 4"
            dot={false}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="catboost_pred"
            name="CatBoost"
            stroke="#8b5cf6"
            strokeWidth={1.75}
            strokeDasharray="4 4"
            dot={false}
            connectNulls={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
