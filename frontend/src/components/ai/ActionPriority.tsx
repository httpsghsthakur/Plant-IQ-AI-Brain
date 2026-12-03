import React, { useState, useEffect } from "react";
import { CheckCircle, AlertCircle, Clock, Zap, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function ActionPriority() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.actionPriority();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load action priority data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-yellow-500" />
      </div>
    );
  }

  const actions = data.actions || [];

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-yellow-500/20">
          <Zap className="h-5 w-5 text-yellow-400" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Action Priority Center</h3>
          <p className="text-sm text-zinc-400">AI-generated tasks ranked by economic impact.</p>
        </div>
      </div>

      <div className="space-y-3">
        {actions.map((a: any, i: number) => (
          <div key={i} className="flex flex-col gap-4 rounded-xl border border-white/5 bg-white/5 p-4 transition-colors hover:bg-white/10 md:flex-row md:items-center md:justify-between">
            <div className="flex items-start gap-4">
              <div className={`mt-1 flex h-6 w-6 items-center justify-center rounded-full ${a.prio === 'Critical' ? 'bg-red-500/20 text-red-500' : a.prio === 'High' ? 'bg-orange-500/20 text-orange-500' : 'bg-yellow-500/20 text-yellow-500'}`}>
                <AlertCircle className="h-4 w-4" />
              </div>
              <div>
                <h4 className="font-bold text-white">{a.task} <span className="ml-2 text-xs font-normal text-zinc-500">in {a.loc}</span></h4>
                <p className="mt-1 text-sm text-zinc-400">Impact: <span className="text-zinc-200">{a.impact}</span></p>
                <div className="mt-2 flex items-center gap-3 text-xs">
                  <span className="flex items-center gap-1 text-zinc-500"><Clock className="h-3 w-3" /> {a.deadline}</span>
                  <span className="font-mono text-red-400">Cost: {a.cost}</span>
                  <span className="font-mono text-emerald-400">Benefit: {a.benefit}</span>
                </div>
              </div>
            </div>
            <button className="flex items-center justify-center gap-2 rounded-lg bg-emerald-500/10 px-4 py-2 text-sm font-bold text-emerald-400 transition hover:bg-emerald-500/20">
              <CheckCircle className="h-4 w-4" /> Execute Task
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
