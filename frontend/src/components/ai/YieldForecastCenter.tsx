import React, { useState, useEffect } from "react";
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { LineChart, TrendingUp, Info, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function YieldForecastCenter() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.yieldForecast();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load yield forecast data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-500" />
      </div>
    );
  }

  const chartData = data.chartData || [];
  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20">
            <TrendingUp className="h-5 w-5 text-emerald-400" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white">Yield Forecast Center</h3>
            <p className="text-sm text-zinc-400">ML-driven production predictions with confidence bands.</p>
          </div>
        </div>
        <select className="rounded-lg border border-white/10 bg-black px-3 py-1 text-xs text-white">
          <option>Quarterly</option>
          <option>Monthly</option>
          <option>Weekly</option>
        </select>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1fr_300px]">
        <div className="h-[350px] w-full rounded-2xl border border-white/5 bg-white/5 p-4">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chartData} margin={{ top: 10, right: 0, left: -20, bottom: 0 }}>
              <defs>
                <linearGradient id="colorYield" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#34d399" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="month" stroke="rgba(255,255,255,0.2)" fontSize={12} tickLine={false} axisLine={false} />
              <YAxis stroke="rgba(255,255,255,0.2)" fontSize={12} tickLine={false} axisLine={false} />
              <Tooltip 
                contentStyle={{ backgroundColor: 'rgba(0,0,0,0.8)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '12px' }}
                itemStyle={{ color: '#fff' }}
              />
              <Area type="monotone" dataKey="best" stroke="none" fill="#34d399" fillOpacity={0.1} />
              <Area type="monotone" dataKey="worst" stroke="none" fill="#000" fillOpacity={0.2} />
              <Area type="monotone" dataKey="yield" stroke="#34d399" strokeWidth={3} fillOpacity={1} fill="url(#colorYield)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="space-y-4">
          <div className="rounded-2xl border border-white/10 bg-white/5 p-5">
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Expected Q3 Yield</p>
            <p className="mt-1 text-3xl font-bold text-white">{data.expectedYield} <span className="text-sm font-medium text-zinc-500">kg</span></p>
            <div className="mt-4 space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-emerald-400">Best Case</span>
                <span className="font-mono text-white">{data.bestCase}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Worst Case</span>
                <span className="font-mono text-zinc-400">{data.worstCase}</span>
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-white/10 bg-white/5 p-5">
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Revenue Impact</p>
            <p className="mt-1 text-2xl font-bold text-emerald-400">{data.revenueImpact}</p>
            <p className="mt-1 text-xs text-zinc-400">Expected based on dynamic pricing.</p>
          </div>

          <div className="flex items-start gap-3 rounded-2xl bg-blue-500/10 p-4 border border-blue-500/20 text-xs text-blue-200">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-400" />
            <p>{data.insight}</p>
          </div>
        </div>
      </div>
    </div>
  );
}
