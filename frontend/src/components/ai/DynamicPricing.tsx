import React, { useState, useEffect } from "react";
import { Tag, TrendingUp, BarChart3, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function DynamicPricing() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.pricing();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load pricing data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-indigo-500" />
      </div>
    );
  }

  const products = data.products || [];

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-500/20">
            <Tag className="h-5 w-5 text-indigo-400" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white">Dynamic Pricing Engine</h3>
            <p className="text-sm text-zinc-400">Market demand & competitor-adjusted pricing.</p>
          </div>
        </div>
        <button className="flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-bold text-white hover:bg-indigo-500 transition">
          <TrendingUp className="h-4 w-4" /> Apply All Prices
        </button>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm text-zinc-300">
          <thead className="border-b border-white/10 text-[10px] uppercase tracking-widest text-zinc-500">
            <tr>
              <th className="pb-3 font-semibold">Product</th>
              <th className="pb-3 font-semibold">Predicted Demand</th>
              <th className="pb-3 font-semibold">Competitor Price</th>
              <th className="pb-3 font-semibold text-indigo-400">Recommended Price</th>
              <th className="pb-3 font-semibold text-emerald-400">Expected Profit Inc.</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5">
            {products.map((p: any) => (
              <tr key={p.name} className="transition-colors hover:bg-white/5">
                <td className="py-4 font-medium text-white">{p.name}</td>
                <td className="py-4">
                  <span className={`rounded-full px-2 py-1 text-[10px] font-bold uppercase tracking-wider ${p.demand === 'Surging' ? 'bg-indigo-500/20 text-indigo-400' : p.demand === 'High' ? 'bg-emerald-500/20 text-emerald-400' : 'bg-zinc-500/20 text-zinc-400'}`}>
                    {p.demand}
                  </span>
                </td>
                <td className="py-4 font-mono">{p.compPrice}</td>
                <td className="py-4 font-mono font-bold text-indigo-400">{p.recPrice}</td>
                <td className="py-4 font-mono font-medium text-emerald-400">{p.revImpact}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
