import React, { useState, useEffect } from "react";
import { Users, TrendingUp, AlertTriangle, ShieldCheck, Loader2 } from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function WorkforceIntelligence() {
  const [data, setData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.workforce();
        if (mounted) {
          setData(response.data);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load workforce data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading || !data) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-orange-500" />
      </div>
    );
  }

  const chartData = data?.chartData || [];
  const workers = data?.workers || [];

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-orange-500/20">
          <Users className="h-5 w-5 text-orange-400" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Workforce Intelligence</h3>
          <p className="text-sm text-zinc-400">Burnout risks and labor allocation optimization.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-white/5 bg-white/5 p-4">
          <h4 className="mb-4 text-xs font-bold uppercase tracking-widest text-zinc-500">Performance vs Attendance</h4>
          <div className="h-[200px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <XAxis dataKey="name" stroke="rgba(255,255,255,0.2)" fontSize={10} tickLine={false} axisLine={false} />
                <Tooltip cursor={{ fill: 'rgba(255,255,255,0.05)' }} contentStyle={{ backgroundColor: '#000', border: '1px solid #333' }} />
                <Bar dataKey="attendance" fill="#f97316" radius={[4, 4, 0, 0]} />
                <Bar dataKey="productivity" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="space-y-3">
          <h4 className="text-xs font-bold uppercase tracking-widest text-zinc-500">Worker Risk Analysis</h4>
          {workers.map((w: any) => (
            <div key={w.name} className="flex items-center justify-between rounded-xl border border-white/5 bg-white/5 p-4">
              <div>
                <p className="font-bold text-white">{w.name}</p>
                <p className="text-[10px] uppercase text-zinc-500">{w.role}</p>
              </div>
              <div className="flex gap-4 text-xs">
                <div className="text-center">
                  <p className="text-zinc-500">Eff</p>
                  <p className="font-mono text-emerald-400">{w.eff}</p>
                </div>
                <div className="text-center">
                  <p className="text-zinc-500">Risk</p>
                  <p className={`font-mono ${w.risk === 'High' ? 'text-red-400' : 'text-emerald-400'}`}>{w.risk}</p>
                </div>
                <div className="text-center">
                  <p className="text-zinc-500">Trend</p>
                  <p className={`font-mono ${(w.trend || '').toString().startsWith('-') ? 'text-red-400' : 'text-emerald-400'}`}>{w.trend || '+0%'}</p>
                </div>
              </div>
            </div>
          ))}
          <div className="mt-4 rounded-xl border border-orange-500/20 bg-orange-500/10 p-3">
            <p className="text-xs font-medium text-orange-200">
              <AlertTriangle className="mr-2 inline h-4 w-4 text-orange-400" />
              {data.insight}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
