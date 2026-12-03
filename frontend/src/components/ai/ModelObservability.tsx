import React, { useState, useEffect } from "react";
import { Terminal, Database, Cpu, Target, Loader2 } from "lucide-react";
import { LineChart, Line, ResponsiveContainer, XAxis, Tooltip } from "recharts";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function ModelObservability() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.modelObservability();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load model observability:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-zinc-500" />
      </div>
    );
  }

  const driftData = data.driftData || [];
  const metrics = data.metrics || {};

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-zinc-800">
          <Terminal className="h-5 w-5 text-zinc-300" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Model Observability Center</h3>
          <p className="text-sm text-zinc-400">Industrial AI monitoring, metrics, and data drift.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_1fr]">
        <div className="grid grid-cols-2 gap-4">
          <div className="rounded-xl border border-white/5 bg-white/5 p-4 text-center">
            <Target className="mx-auto mb-2 h-5 w-5 text-emerald-400" />
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Global Accuracy</p>
            <p className="mt-1 text-2xl font-mono font-bold text-white">{metrics.accuracy}</p>
          </div>
          <div className="rounded-xl border border-white/5 bg-white/5 p-4 text-center">
            <Cpu className="mx-auto mb-2 h-5 w-5 text-blue-400" />
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Avg Inference</p>
            <p className="mt-1 text-2xl font-mono font-bold text-white">{metrics.avgInference}</p>
          </div>
          <div className="rounded-xl border border-white/5 bg-white/5 p-4 text-center">
            <Database className="mx-auto mb-2 h-5 w-5 text-purple-400" />
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Dataset Size</p>
            <p className="mt-1 text-2xl font-mono font-bold text-white">{metrics.datasetSize}</p>
          </div>
          <div className="rounded-xl border border-white/5 bg-white/5 p-4 text-center">
            <Terminal className="mx-auto mb-2 h-5 w-5 text-orange-400" />
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">F1 Score</p>
            <p className="mt-1 text-2xl font-mono font-bold text-white">{metrics.f1Score}</p>
          </div>
        </div>

        <div className="rounded-2xl border border-white/5 bg-white/5 p-5">
          <h4 className="mb-4 text-xs font-bold uppercase tracking-widest text-zinc-500">Prediction Data Drift (7d)</h4>
          <div className="h-[150px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={driftData}>
                <XAxis dataKey="day" stroke="rgba(255,255,255,0.2)" fontSize={10} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={{ backgroundColor: '#000', border: '1px solid #333' }} />
                <Line type="monotone" dataKey="drift" stroke="#a855f7" strokeWidth={3} dot={{ fill: '#a855f7' }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-3 text-xs text-zinc-400">{data.statusMessage}</p>
        </div>
      </div>
    </div>
  );
}
