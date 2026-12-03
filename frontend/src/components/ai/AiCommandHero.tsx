import React, { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Activity, ShieldCheck, Zap, Brain, Server, Clock, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function AiCommandHero() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.commandHero();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load command hero data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="relative overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 flex items-center justify-center min-h-[300px]">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-500" />
      </div>
    );
  }

  const healthScore = data.healthScore || 0;
  const riskIndex = data.riskIndex || "Unknown";
  const aiConfidence = data.aiConfidence || "N/A";
  const engines = data.engines || [];

  const circumference = 2 * Math.PI * 60;
  const strokeOffset = circumference - (healthScore / 100) * circumference;

  return (
    <div className="relative overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 backdrop-blur-2xl shadow-2xl">
      <div className="absolute -left-20 -top-20 h-64 w-64 rounded-full bg-emerald-500/10 blur-[100px]" />
      <div className="absolute -right-20 -bottom-20 h-64 w-64 rounded-full bg-blue-500/10 blur-[100px]" />
      
      <div className="relative z-10 grid grid-cols-1 gap-8 lg:grid-cols-[1fr_2fr]">
        {/* Core Metrics */}
        <div className="space-y-6">
          <div className="flex items-center gap-4">
            <div className="rounded-full bg-white/10 p-3">
              <Brain className="h-6 w-6 text-emerald-400" />
            </div>
            <div>
              <h2 className="text-2xl font-bold tracking-tight text-white">PlantIQ Core</h2>
              <p className="text-sm text-zinc-400">System Status: <span className="text-emerald-400">Online</span></p>
            </div>
          </div>

          <div className="flex items-center justify-center p-4">
            <div className="relative flex h-40 w-40 items-center justify-center">
              <svg className="h-40 w-40 -rotate-90" viewBox="0 0 160 160">
                <circle cx="80" cy="80" r="60" stroke="rgba(255,255,255,0.05)" strokeWidth="8" fill="none" />
                <circle 
                  cx="80" cy="80" r="60" 
                  stroke="#34d399" 
                  strokeWidth="8" 
                  strokeLinecap="round" 
                  strokeDasharray={circumference} 
                  strokeDashoffset={strokeOffset} 
                  fill="none" 
                  className="transition-all duration-1000 ease-out"
                />
              </svg>
              <div className="absolute flex flex-col items-center justify-center">
                <span className="text-4xl font-bold text-white">{healthScore}</span>
                <span className="text-[10px] font-black uppercase tracking-widest text-zinc-400">Health Score</span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="rounded-2xl border border-white/5 bg-white/5 p-4">
              <p className="text-[10px] uppercase tracking-widest text-zinc-400">Risk Index</p>
              <p className={`mt-1 text-2xl font-bold ${riskIndex === 'Low' ? 'text-white' : riskIndex === 'High' || riskIndex === 'Critical' ? 'text-red-400' : 'text-amber-400'}`}>{riskIndex}</p>
            </div>
            <div className="rounded-2xl border border-white/5 bg-white/5 p-4">
              <p className="text-[10px] uppercase tracking-widest text-zinc-400">AI Confidence</p>
              <p className="mt-1 text-2xl font-bold text-emerald-400">{aiConfidence}</p>
            </div>
          </div>
        </div>

        {/* Engine Status Grid */}
        <div>
          <div className="mb-4 flex items-center justify-between">
            <h3 className="text-sm font-bold uppercase tracking-widest text-zinc-300">Active Neural Engines</h3>
            <div className="flex items-center gap-2 text-xs text-zinc-400">
              <Clock className="h-3 w-3" />
              Last Refresh: Just now
            </div>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {engines.map((engine: any, i: number) => (
              <motion.div 
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.1 }}
                key={engine.name} 
                className="group relative overflow-hidden rounded-2xl border border-white/10 bg-white/5 p-4 transition-colors hover:bg-white/10"
              >
                <div className="mb-3 flex items-center justify-between">
                  <span className="text-sm font-semibold text-zinc-200">{engine.name}</span>
                  <div className="h-2 w-2 rounded-full bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,0.8)]" />
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <p className="text-zinc-500">Accuracy</p>
                    <p className="font-mono font-medium text-emerald-400">{engine.accuracy}</p>
                  </div>
                  <div>
                    <p className="text-zinc-500">Latency</p>
                    <p className="font-mono font-medium text-zinc-300">{engine.latency}</p>
                  </div>
                  <div>
                    <p className="text-zinc-500">Version</p>
                    <p className="font-mono font-medium text-zinc-400">{engine.version}</p>
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
