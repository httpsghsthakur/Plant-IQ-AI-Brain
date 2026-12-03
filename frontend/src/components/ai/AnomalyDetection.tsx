import React, { useState, useEffect } from "react";
import { AlertOctagon, Activity, Droplets, Target, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function AnomalyDetection() {
  const [anomalies, setAnomalies] = useState<any[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.anomalies();
        if (mounted) {
          setAnomalies(response.data.anomalies || []);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load anomalies:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-red-500/20 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-red-500" />
      </div>
    );
  }

  return (
    <div className="rounded-[2.5rem] border border-red-500/20 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-red-500/20">
          <AlertOctagon className="h-5 w-5 text-red-500" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">AI Anomaly Detection Center</h3>
          <p className="text-sm text-red-400">Critical operational deviations detected across the network.</p>
        </div>
      </div>

      <div className="space-y-4">
        {anomalies.map((a, i) => (
          <div key={i} className="flex flex-col gap-4 rounded-2xl border border-white/5 bg-white/5 p-5 md:flex-row md:items-start md:justify-between">
            <div className="flex items-start gap-4">
              <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-red-500/10">
                {(a.type || "").toString().includes("Water") ? <Droplets className="h-4 w-4 text-red-400" /> : <Activity className="h-4 w-4 text-red-400" />}
              </div>
              <div>
                <h4 className="font-bold text-white">{a.type} <span className="text-zinc-500 text-sm font-normal ml-2">in {a.loc}</span></h4>
                <p className="mt-1 text-sm text-zinc-400"><strong className="text-zinc-300">Root Cause:</strong> {a.cause}</p>
                <div className="mt-3 flex flex-wrap gap-2">
                  <span className="rounded-full bg-red-500/10 px-3 py-1 text-[10px] font-bold uppercase tracking-widest text-red-400">Impact: {a.impact}</span>
                  <span className="rounded-full bg-white/5 px-3 py-1 text-[10px] font-bold uppercase tracking-widest text-zinc-400">Confidence: {a.conf}</span>
                </div>
              </div>
            </div>
            
            <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-4 md:max-w-xs">
              <p className="flex items-center gap-2 text-[10px] font-bold uppercase tracking-widest text-emerald-400">
                <Target className="h-3 w-3" /> Recommended Resolution
              </p>
              <p className="mt-2 text-sm font-medium text-emerald-100">{a.rec}</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
