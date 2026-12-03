import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Sparkles, ArrowRight, CornerDownLeft, Loader2 } from "lucide-react";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

const SUGGESTIONS = [
  "Why is productivity decreasing?",
  "Which zones need attention?",
  "Predict next month harvest.",
  "Show disease hotspots.",
];

export default function AiCopilotBar() {
  const [query, setQuery] = useState("");
  const [isTyping, setIsTyping] = useState(false);
  const [response, setResponse] = useState<{ text: string; evidence: string; confidence: string; action: string } | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    
    setIsTyping(true);
    setResponse(null);
    
    try {
      const res = await aiBrainEndpoints.chat(query);
      const data = res.data;
      
      let answerText = "I couldn't process that.";
      if (data?.response?.answer) {
        answerText = data.response.answer;
      } else if (typeof data?.response === "string") {
        answerText = data.response;
      }

      setResponse({
        text: answerText,
        evidence: data?.response?.evidence || "Analysis based on your nursery's live data.",
        confidence: data?.response?.confidence || "AI Generated",
        action: data?.response?.action || "Review the relevant dashboard module for details."
      });
    } catch (error) {
      console.error("Copilot error:", error);
      setResponse({
        text: "Sorry, I am having trouble connecting to the PlantIQ AI Brain.",
        evidence: "Connection Error",
        confidence: "0%",
        action: "Check server status"
      });
    } finally {
      setIsTyping(false);
    }
  };

  return (
    <div className="rounded-[2rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl">
      <div className="mb-4 flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-full bg-emerald-500/20 text-emerald-400">
          <Sparkles className="h-4 w-4" />
        </div>
        <h3 className="text-sm font-bold uppercase tracking-widest text-zinc-300">AI Operations Copilot</h3>
      </div>

      <form onSubmit={handleSubmit} className="relative">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask about operations, forecasts, or risks..."
          className="w-full rounded-2xl border border-white/10 bg-white/5 px-6 py-4 text-white placeholder-zinc-500 outline-none transition-all focus:border-emerald-500/50 focus:bg-white/10"
        />
        <button 
          type="submit" 
          disabled={!query.trim() || isTyping}
          className="absolute right-2 top-2 flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500 text-white transition-transform hover:scale-105 disabled:opacity-50"
        >
          {isTyping ? <Loader2 className="h-4 w-4 animate-spin" /> : <CornerDownLeft className="h-4 w-4" />}
        </button>
      </form>

      <div className="mt-4 flex flex-wrap gap-2">
        {SUGGESTIONS.map((suggestion) => (
          <button
            key={suggestion}
            onClick={() => setQuery(suggestion)}
            className="rounded-full border border-white/10 bg-white/5 px-4 py-1.5 text-xs text-zinc-400 transition-colors hover:bg-white/10 hover:text-zinc-200"
          >
            {suggestion}
          </button>
        ))}
      </div>

      <AnimatePresence>
        {response && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            className="mt-6 overflow-hidden rounded-2xl border border-emerald-500/20 bg-emerald-500/5 p-5"
          >
            <p className="text-sm leading-relaxed text-zinc-200">{response.text}</p>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-xl bg-black/40 p-3">
                <p className="text-[10px] uppercase tracking-widest text-zinc-500">Evidence</p>
                <p className="mt-1 text-xs text-zinc-300">{response.evidence}</p>
              </div>
              <div className="rounded-xl bg-black/40 p-3">
                <p className="text-[10px] uppercase tracking-widest text-zinc-500">Confidence</p>
                <p className="mt-1 text-lg font-bold text-emerald-400">{response.confidence}</p>
              </div>
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3">
                <p className="text-[10px] uppercase tracking-widest text-emerald-500">Recommended Action</p>
                <p className="mt-1 text-xs font-semibold text-emerald-300">{response.action}</p>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
