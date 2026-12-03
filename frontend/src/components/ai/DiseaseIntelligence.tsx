import React, { useState, useEffect } from "react";
import { Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer } from "recharts";
import { Activity, Skull, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function DiseaseIntelligence() {
  const [radarData, setRadarData] = useState<any[]>([]);
  const [diseases, setDiseases] = useState<any[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.diseaseIntelligence();
        if (mounted) {
          setRadarData(response.data.radarData || []);
          setDiseases(response.data.highRiskDiseases || []);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load disease intelligence:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-red-500" />
      </div>
    );
  }

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-red-500/20">
          <Activity className="h-5 w-5 text-red-500" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Disease Intelligence Center</h3>
          <p className="text-sm text-zinc-400">Pathogen probability radar and spread forecasting.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
        <div className="flex flex-col items-center justify-center rounded-2xl bg-white/5 p-4">
          <p className="mb-4 text-xs font-bold uppercase tracking-widest text-zinc-500">Pathogen Radar</p>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart cx="50%" cy="50%" outerRadius="70%" data={radarData}>
                <PolarGrid stroke="rgba(255,255,255,0.1)" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: 'rgba(255,255,255,0.5)', fontSize: 10 }} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} tick={false} axisLine={false} />
                <Radar name="Probability" dataKey="A" stroke="#ef4444" fill="#ef4444" fillOpacity={0.3} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="text-sm font-bold uppercase tracking-widest text-white">High-Risk Threats</h4>
            <select className="rounded-lg border border-white/10 bg-black px-3 py-1 text-xs text-white">
              <option>Next 7 Days</option>
              <option>Next 14 Days</option>
              <option>Next 30 Days</option>
            </select>
          </div>
          
          <div className="space-y-3">
            {diseases.map((disease, idx) => (
              <div key={`${disease.name}-${idx}`} className="rounded-xl border border-white/10 bg-white/5 p-4">
                <div className="flex items-center justify-between border-b border-white/10 pb-3">
                  <div className="flex items-center gap-2">
                    <Skull className="h-4 w-4 text-red-400" />
                    <span className="font-semibold text-white">{disease.name}</span>
                  </div>
                  <span className="font-mono text-lg font-bold text-red-500">{disease.prob}</span>
                </div>
                <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <span className="text-zinc-500">Econ Impact: </span>
                    <span className="font-medium text-red-400">{disease.impact}</span>
                  </div>
                  <div>
                    <span className="text-zinc-500">Action: </span>
                    <span className="font-medium text-white">{disease.action}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
