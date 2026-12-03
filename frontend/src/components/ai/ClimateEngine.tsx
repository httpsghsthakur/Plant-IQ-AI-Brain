import React, { useState, useEffect } from "react";
import { CloudRain, Wind, Sun, Thermometer, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function ClimateEngine() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.climate();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load climate data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-sky-500" />
      </div>
    );
  }

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/20">
          <CloudRain className="h-5 w-5 text-sky-400" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Climate Intelligence Engine</h3>
          <p className="text-sm text-zinc-400">Micro-climate predictions and plant stress analysis.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-white/5 bg-white/5 p-5 text-center">
          <Thermometer className="mx-auto mb-2 h-6 w-6 text-red-400" />
          <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Heat Stress Risk</p>
          <p className={`mt-1 text-2xl font-bold ${data.heatRisk === 'Critical' ? 'text-red-500' : 'text-white'}`}>{data.heatRisk}</p>
          <p className="mt-1 text-xs text-red-400">{data.heatDesc}</p>
        </div>
        <div className="rounded-2xl border border-white/5 bg-white/5 p-5 text-center">
          <Wind className="mx-auto mb-2 h-6 w-6 text-zinc-400" />
          <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Wind Damage Risk</p>
          <p className="mt-1 text-2xl font-bold text-white">{data.windRisk}</p>
          <p className="mt-1 text-xs text-zinc-400">{data.windDesc}</p>
        </div>
        <div className="rounded-2xl border border-white/5 bg-white/5 p-5 text-center">
          <CloudRain className="mx-auto mb-2 h-6 w-6 text-blue-400" />
          <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Rainfall Prob</p>
          <p className="mt-1 text-2xl font-bold text-white">{data.rainProb}</p>
          <p className="mt-1 text-xs text-zinc-400">{data.rainDesc}</p>
        </div>
        <div className="rounded-2xl border border-white/5 bg-[#171717] p-5 border-emerald-500/30">
          <Sun className="mx-auto mb-2 h-6 w-6 text-yellow-400" />
          <p className="text-[10px] font-bold uppercase tracking-widest text-emerald-500 text-center">Plant Comfort Index</p>
          <p className="mt-1 text-3xl font-bold text-white text-center">{data.comfortIndex}<span className="text-lg text-zinc-500">/100</span></p>
        </div>
      </div>

      <div className="mt-6 rounded-2xl border border-white/10 bg-white/5 p-5">
        <h4 className="mb-3 text-xs font-bold uppercase tracking-widest text-zinc-400">AI Recommendations</h4>
        <ul className="space-y-2 text-sm text-zinc-300">
          {data.recommendations?.map((rec: string, i: number) => (
            <li key={i} className="flex items-center gap-2">
              <div className="h-1.5 w-1.5 rounded-full bg-emerald-500" /> 
              {rec}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
