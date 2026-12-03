import React, { useState, useEffect } from "react";
import { FileText, Download, TrendingUp, ShieldAlert, Lightbulb, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function ExecutiveInsights() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.executiveInsights();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load executive insights:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-white" />
      </div>
    );
  }

  const wins = data.wins || [];
  const activeRisks = data.activeRisks || [];
  const opportunities = data.opportunities || [];

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/10">
            <FileText className="h-5 w-5 text-white" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white">Executive Insights</h3>
            <p className="text-sm text-zinc-400">Generative AI operational summaries.</p>
          </div>
        </div>
        <div className="flex gap-2">
          <select className="rounded-lg border border-white/10 bg-black px-3 py-1 text-xs text-white">
            <option>Daily Summary</option>
            <option>Weekly Summary</option>
            <option>Monthly Summary</option>
          </select>
          <button className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/10 text-white hover:bg-white/20">
            <Download className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="space-y-4 text-sm leading-relaxed text-zinc-300">
        <p>
          <strong>Executive Brief (AI Generated):</strong> {data.brief}
        </p>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 mt-4">
          <div className="rounded-xl border border-white/5 bg-white/5 p-4">
            <div className="mb-2 flex items-center gap-2 text-emerald-400">
              <TrendingUp className="h-4 w-4" /> <span className="font-bold uppercase tracking-widest text-[10px]">Key Wins</span>
            </div>
            <ul className="list-disc pl-4 text-xs text-zinc-400 marker:text-emerald-500">
              {wins.map((win: string, i: number) => (
                <li key={i}>{win}</li>
              ))}
            </ul>
          </div>
          <div className="rounded-xl border border-white/5 bg-white/5 p-4">
            <div className="mb-2 flex items-center gap-2 text-red-400">
              <ShieldAlert className="h-4 w-4" /> <span className="font-bold uppercase tracking-widest text-[10px]">Active Risks</span>
            </div>
            <ul className="list-disc pl-4 text-xs text-zinc-400 marker:text-red-500">
              {activeRisks.map((risk: string, i: number) => (
                <li key={i}>{risk}</li>
              ))}
            </ul>
          </div>
          <div className="rounded-xl border border-white/5 bg-white/5 p-4">
            <div className="mb-2 flex items-center gap-2 text-blue-400">
              <Lightbulb className="h-4 w-4" /> <span className="font-bold uppercase tracking-widest text-[10px]">Opportunities</span>
            </div>
            <ul className="list-disc pl-4 text-xs text-zinc-400 marker:text-blue-500">
              {opportunities.map((opp: string, i: number) => (
                <li key={i}>{opp}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
