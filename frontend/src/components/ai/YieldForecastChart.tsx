import React from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type YieldForecastChartProps = {
  data: Array<{
    month: string;
    predicted: number;
    lower: number;
    upper: number;
  }>;
  isLoading?: boolean;
};

export default function YieldForecastChart({
  data,
  isLoading = false,
}: YieldForecastChartProps) {
  if (isLoading) {
    return <div className="h-[360px] w-full animate-pulse rounded-[2rem] bg-zinc-100" />;
  }

  return (
    <div className="h-[360px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 16, right: 12, left: -20, bottom: 4 }}>
          <defs>
            <linearGradient id="yieldLine" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#14532d" stopOpacity={0.35} />
              <stop offset="95%" stopColor="#14532d" stopOpacity={0.02} />
            </linearGradient>
            <linearGradient id="yieldBand" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#14b8a6" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#14b8a6" stopOpacity={0.04} />
            </linearGradient>
          </defs>

          <CartesianGrid stroke="#e4e4e7" strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="month"
            axisLine={false}
            tickLine={false}
            tick={{ fill: "#71717a", fontSize: 12, fontWeight: 700 }}
          />
          <YAxis
            axisLine={false}
            tickLine={false}
            tick={{ fill: "#71717a", fontSize: 12, fontWeight: 700 }}
          />
          <Tooltip
            contentStyle={{
              borderRadius: "20px",
              border: "1px solid #d4d4d8",
              boxShadow: "0 20px 50px rgba(24,24,27,0.12)",
              padding: "14px 16px",
              background: "rgba(255,255,255,0.96)",
            }}
          />
          <Area
            type="monotone"
            dataKey="upper"
            stroke="transparent"
            fill="url(#yieldBand)"
            fillOpacity={1}
            activeDot={false}
          />
          <Area
            type="monotone"
            dataKey="lower"
            stroke="transparent"
            fill="#ffffff"
            fillOpacity={1}
            activeDot={false}
          />
          <Area
            type="monotone"
            dataKey="predicted"
            stroke="#14532d"
            strokeWidth={4}
            fill="url(#yieldLine)"
            fillOpacity={1}
            dot={{ r: 4, strokeWidth: 0, fill: "#14532d" }}
            activeDot={{ r: 6, fill: "#14532d" }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
