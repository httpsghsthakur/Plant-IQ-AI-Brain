import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { ServerCrash, Server } from 'lucide-react';

const PROD_URL = "https://plant-iq-ai-brain.onrender.com/api";
const LOCAL_URL = "http://localhost:8000/api";
const AI_BRAIN_BASE_URL = window.location.hostname === "localhost" ? LOCAL_URL : PROD_URL;

export default function BackendStatusIndicator() {
  const [isOffline, setIsOffline] = useState(false);
  const [lastChecked, setLastChecked] = useState<Date | null>(null);

  useEffect(() => {
    const checkStatus = async () => {
      try {
        await axios.get(`${AI_BRAIN_BASE_URL}/health`, { timeout: 5000 });
        setIsOffline(false);
      } catch (error) {
        setIsOffline(true);
      }
      setLastChecked(new Date());
    };

    // Check immediately on mount
    checkStatus();

    // Check every 60 seconds
    const intervalId = setInterval(checkStatus, 60000);

    return () => clearInterval(intervalId);
  }, []);

  if (!isOffline) return null;

  return (
    <div className="fixed top-4 left-1/2 -translate-x-1/2 z-50 flex items-center gap-2 rounded-full bg-red-500/90 px-4 py-2 text-sm font-medium text-white shadow-lg backdrop-blur-sm animate-pulse">
      <ServerCrash className="h-4 w-4" />
      <span>AI Brain Backend Disconnected</span>
      {lastChecked && (
        <span className="text-xs text-red-100 ml-2">
          (Checked {lastChecked.toLocaleTimeString()})
        </span>
      )}
    </div>
  );
}
