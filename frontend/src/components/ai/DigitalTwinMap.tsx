import React, { useState, useEffect } from "react";
import { Map, Zap, ThermometerSun, Droplets, Leaf, Loader2 } from "lucide-react";
import { cn } from "../../lib/utils";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function DigitalTwinMap() {
  const [zones, setZones] = useState<any[]>([]);
  const [activeZone, setActiveZone] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let mounted = true;
    const fetchData = async () => {
      try {
        const response = await aiBrainEndpoints.digitalTwin();
        if (mounted) {
          const fetchedZones = response.data.zones || [];
          setZones(fetchedZones);
          if (fetchedZones.length > 0) setActiveZone(fetchedZones[0]);
          setIsLoading(false);
        }
      } catch (error) {
        console.error("Failed to load digital twin data:", error);
        if (mounted) setIsLoading(false);
      }
    };
    fetchData();
    return () => { mounted = false; };
  }, []);

  if (isLoading) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-500" />
      </div>
    );
  }

  if (!activeZone) {
    return (
      <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 p-8 min-h-[400px] items-center justify-center text-zinc-400">
        No nursery zones found.
      </div>
    );
  }

  return (
    <div className="flex flex-col overflow-hidden rounded-[2.5rem] border border-white/10 bg-black/40 backdrop-blur-xl lg:flex-row">
      {/* Map visualization area */}
      <div className="relative flex min-h-[400px] flex-1 items-center justify-center border-b border-white/10 bg-[#0a0a0a] p-8 lg:border-b-0 lg:border-r">
        {/* Grid pattern background */}
        <div className="absolute inset-0 bg-[linear-gradient(to_right,#ffffff05_1px,transparent_1px),linear-gradient(to_bottom,#ffffff05_1px,transparent_1px)] bg-[size:40px_40px]" />
        
        <div className="relative grid grid-cols-2 gap-4 w-full max-w-md">
          {zones.map((zone) => (
            <button
              key={zone.id}
              onClick={() => setActiveZone(zone)}
              className={cn(
                "group relative aspect-square rounded-2xl border border-white/10 bg-white/5 transition-all hover:border-white/30",
                activeZone.id === zone.id && "ring-2 ring-white/50"
              )}
            >
              <div className={cn("absolute right-3 top-3 h-3 w-3 rounded-full shadow-[0_0_15px_rgba(0,0,0,0.5)]", zone.color)} />
              <div className="absolute bottom-4 left-4 text-left">
                <p className="font-mono text-xs font-bold text-white/50 group-hover:text-white/80">{zone.id}</p>
                <p className="text-sm font-semibold text-white">{zone.name}</p>
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Stats Panel */}
      <div className="w-full bg-white/5 p-8 lg:w-80">
        <div className="mb-6 flex items-center gap-3 text-white">
          <Map className="h-5 w-5 text-emerald-400" />
          <h3 className="font-semibold uppercase tracking-widest">Zone Details</h3>
        </div>

        <div className="space-y-6">
          <div>
            <h4 className="text-2xl font-bold text-white">{activeZone.name}</h4>
            <div className="mt-2 flex items-center gap-2">
              <span className={cn("h-2 w-2 rounded-full", activeZone.color)} />
              <span className="text-xs font-bold uppercase tracking-widest text-zinc-400">{activeZone.status}</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="rounded-xl bg-black/40 p-3">
              <Leaf className="mb-2 h-4 w-4 text-emerald-400" />
              <p className="text-xs text-zinc-500">Plant Count</p>
              <p className="font-mono text-lg font-medium text-white">{activeZone.plants}</p>
            </div>
            <div className="rounded-xl bg-black/40 p-3">
              <Zap className="mb-2 h-4 w-4 text-red-400" />
              <p className="text-xs text-zinc-500">Disease Prob</p>
              <p className="font-mono text-lg font-medium text-white">{activeZone.diseaseProb}</p>
            </div>
            <div className="rounded-xl bg-black/40 p-3">
              <ThermometerSun className="mb-2 h-4 w-4 text-amber-400" />
              <p className="text-xs text-zinc-500">Temperature</p>
              <p className="font-mono text-lg font-medium text-white">{activeZone.temp}</p>
            </div>
            <div className="rounded-xl bg-black/40 p-3">
              <Droplets className="mb-2 h-4 w-4 text-blue-400" />
              <p className="text-xs text-zinc-500">Moisture</p>
              <p className="font-mono text-lg font-medium text-white">{activeZone.moisture}</p>
            </div>
          </div>

          <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/10 p-4">
            <p className="text-xs text-emerald-500/80">Predicted Yield</p>
            <p className="text-2xl font-bold text-emerald-400">{activeZone.yield}</p>
          </div>
        </div>
      </div>
    </div>
  );
}
