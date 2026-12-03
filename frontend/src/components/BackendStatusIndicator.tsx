import React, { useState, useEffect } from "react";
import axios from "axios";
import { ServerCrash, X } from "lucide-react";

const PROD_URL = "https://plant-iq-ai-brain.onrender.com/api";
const LOCAL_URL = "http://localhost:8000/api";
const AI_BRAIN_BASE_URL = window.location.hostname === "localhost" ? LOCAL_URL : PROD_URL;

export default function BackendStatusIndicator() {
  const [isOffline, setIsOffline] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);

  useEffect(() => {
    const checkStatus = async () => {
      try {
        await axios.get(`${AI_BRAIN_BASE_URL}/health`, { timeout: 5000 });
        setIsOffline(false);
        setDismissed(false);
      } catch {
        setIsOffline(true);
      }
      setLastChecked(new Date());
    };

    checkStatus();
    const intervalId = setInterval(checkStatus, 60000);
    return () => clearInterval(intervalId);
  }, []);

  if (!isOffline || dismissed) return null;

  return (
    <div className="fixed bottom-6 left-6 z-50 flex items-center gap-3 rounded-xl border border-red-500/30 bg-zinc-950/90 px-4 py-2.5 text-xs font-medium text-red-200 shadow-2xl backdrop-blur-xl">
      <ServerCrash className="h-4 w-4 text-red-400 shrink-0" />
      <span>AI Brain offline</span>
      {lastChecked && (
        <span className="text-[11px] text-zinc-400">
          {lastChecked.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
        </span>
      )}
      <button
        onClick={() => setDismissed(true)}
        className="ml-1 rounded-md p-0.5 text-zinc-400 hover:bg-white/10 hover:text-white"
        aria-label="Dismiss status alert"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}
