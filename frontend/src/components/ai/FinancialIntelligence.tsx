import React, { useState, useEffect } from "react";
import { DollarSign, ArrowUpRight, ArrowDownRight, TrendingUp, Loader2 } from "lucide-react";
import { AreaChart, Area, XAxis, Tooltip, ResponsiveContainer } from "recharts";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function FinancialIntelligence() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.financials();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load financials data:", error);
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
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/20">
          <DollarSign className="h-5 w-5 text-emerald-400" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Financial Intelligence</h3>
          <p className="text-sm text-zinc-400">Revenue, profit, and cost forecasting.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_2fr]">
        <div className="space-y-4">
          <div className="rounded-2xl border border-white/5 bg-white/5 p-5">
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Expected Quarterly Rev</p>
            <p className="mt-1 text-3xl font-bold text-white">{data.expectedRev}</p>
            <p className="mt-2 flex items-center gap-1 text-xs text-emerald-400">
              <ArrowUpRight className="h-3 w-3" /> {data.revGrowth} vs Q2
            </p>
          </div>
          <div className="rounded-2xl border border-white/5 bg-white/5 p-5">
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Expected Profit</p>
            <p className="mt-1 text-3xl font-bold text-emerald-400">{data.expectedProfit}</p>
            <p className="mt-2 flex items-center gap-1 text-xs text-emerald-400">
              <ArrowUpRight className="h-3 w-3" /> {data.profitGrowth} vs Q2
            </p>
          </div>
          <div className="rounded-2xl border border-white/5 bg-white/5 p-5">
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Inventory Cost Risk</p>
            <p className={`mt-1 text-3xl font-bold ${data.costRisk === 'High' ? 'text-red-400' : 'text-emerald-400'}`}>{data.costRisk}</p>
            <p className={`mt-2 flex items-center gap-1 text-xs ${data.costRisk === 'High' ? 'text-red-400' : 'text-emerald-400'}`}>
              <ArrowDownRight className="h-3 w-3" /> {data.costRiskDesc}
            </p>
          </div>
        </div>

        <div className="rounded-2xl border border-white/5 bg-white/5 p-6">
          <div className="mb-4 flex items-center justify-between">
            <h4 className="text-xs font-bold uppercase tracking-widest text-zinc-500">Revenue vs Cost Forecast</h4>
            <div className="flex gap-4 text-xs">
              <span className="flex items-center gap-1 text-emerald-400"><div className="h-2 w-2 rounded-full bg-emerald-400" /> Revenue</span>
              <span className="flex items-center gap-1 text-red-400"><div className="h-2 w-2 rounded-full bg-red-400" /> Cost</span>
            </div>
          </div>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 10, right: 0, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorRev" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#34d399" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="colorCost" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f87171" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#f87171" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="month" stroke="rgba(255,255,255,0.2)" fontSize={10} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={{ backgroundColor: '#000', border: '1px solid #333' }} />
                <Area type="monotone" dataKey="rev" stroke="#34d399" fillOpacity={1} fill="url(#colorRev)" />
                <Area type="monotone" dataKey="cost" stroke="#f87171" fillOpacity={1} fill="url(#colorCost)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
