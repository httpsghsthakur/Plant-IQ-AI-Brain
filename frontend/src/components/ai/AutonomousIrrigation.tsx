import React, { useState, useEffect } from "react";
import { Droplets, Settings2, ArrowDown, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function AutonomousIrrigation() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.irrigation();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load irrigation data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-blue-500" />
      </div>
    );
  }

  const zones = data.zones || [];

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-500/20">
            <Droplets className="h-5 w-5 text-blue-400" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white">Autonomous Irrigation</h3>
            <p className="text-sm text-zinc-400">AI-optimized water distribution plans.</p>
          </div>
        </div>
        <button className="flex items-center gap-2 rounded-lg bg-white/10 px-4 py-2 text-xs font-bold text-white hover:bg-white/20">
          <Settings2 className="h-4 w-4" />
          Auto-Apply Plan
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <div className="space-y-3">
          <p className="text-xs font-bold uppercase tracking-widest text-zinc-500">Zone-by-Zone Plan</p>
          {zones.map((zone: any) => (
            <div key={zone.name} className="flex items-center justify-between rounded-xl border border-white/5 bg-white/5 p-3">
              <span className="font-medium text-white">{zone.name}</span>
              <div className="flex items-center gap-4">
                <span className="font-mono text-sm text-zinc-400">{zone.current} → <span className="text-white">{zone.req}</span></span>
                <span className={`text-[10px] font-bold uppercase ${zone.status === 'Optimal' ? 'text-emerald-400' : zone.status === 'Deficit' ? 'text-amber-400' : 'text-red-400'}`}>{zone.status}</span>
              </div>
            </div>
          ))}
        </div>

        <div className="flex flex-col justify-center space-y-4 rounded-2xl border border-emerald-500/20 bg-emerald-500/5 p-6">
          <div>
            <p className="text-[10px] font-bold uppercase tracking-widest text-emerald-500">Estimated Water Savings</p>
            <div className="mt-1 flex items-end gap-2">
              <span className="text-4xl font-bold text-emerald-400">{data.estimatedSavings}</span>
              <span className="mb-1 font-medium text-emerald-500/80">Liters / Year</span>
            </div>
          </div>
          <div>
            <p className="text-[10px] font-bold uppercase tracking-widest text-zinc-500">Economic Impact</p>
            <p className="mt-1 text-xl font-bold text-white flex items-center gap-2">
              <ArrowDown className="h-4 w-4 text-emerald-400" /> {data.economicImpact} saved
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
