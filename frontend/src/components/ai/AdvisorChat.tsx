import React, { useState, useRef, useEffect } from "react";
import { MessageCircle, X, Send, Leaf, Loader2 } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import axios from "axios";
import { cn } from "../../lib/utils";

import { aiBrainEndpoints } from "../../services/aiBrainApi";

const AdvisorChat: React.FC = () => {
  const [isOpen, setIsOpen] = useState(false);
  const [messages, setMessages] = useState([
    { role: "ai", text: "Hello! I am your PlantIQ AI Advisor. How can I help you with your nursery today?" },
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const handleToggle = () => setIsOpen((prev) => !prev);
    window.addEventListener("toggle-advisor-chat", handleToggle);
    return () => window.removeEventListener("toggle-advisor-chat", handleToggle);
  }, []);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, isLoading]);

  // Auto-focus input when chat opens
  useEffect(() => {
    if (isOpen && inputRef.current) {
      setTimeout(() => inputRef.current?.focus(), 300);
    }
  }, [isOpen]);

  const handleSend = async () => {
    if (!input.trim() || isLoading) return;

    const userMessage = input.trim();
    setMessages((prev) => [...prev, { role: "user", text: userMessage }]);
    setInput("");
    setIsLoading(true);

    try {
      const response = await aiBrainEndpoints.chat(userMessage);

      // Handle the response format from our FastAPI chat service
      // response.data will have { status, query, nursery_id, response: { answer, context } }
      let aiText: string;
      const data = response.data;
      
      if (data?.response?.answer) {
        aiText = data.response.answer;
      } else if (typeof data?.response === "string") {
        aiText = data.response;
      } else {
        aiText = "I received your message but encountered an unexpected format. Please try again.";
      }

      setMessages((prev) => [...prev, { role: "ai", text: aiText }]);
    } catch (error: any) {
      console.error("AdvisorChat error:", error);
      const errorMsg =
        error?.message ||
        "I'm having trouble connecting to the AI Brain. Please make sure the backend is running.";
      setMessages((prev) => [
        ...prev,
        { role: "ai", text: `⚠️ ${errorMsg}` },
      ]);
    } finally {
      setIsLoading(false);
      // Re-focus input after sending
      setTimeout(() => inputRef.current?.focus(), 100);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="fixed bottom-8 right-8 z-[100]">
      <AnimatePresence>
        {!isOpen && (
          <motion.button
            initial={{ scale: 0.8, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            exit={{ scale: 0.8, opacity: 0 }}
            onClick={() => setIsOpen(true)}
            className="group flex items-center gap-3 rounded-full bg-zinc-950 p-4 font-bold text-white shadow-2xl transition-all hover:bg-zinc-900"
          >
            <div className="relative">
              <MessageCircle className="h-6 w-6" />
              <div className="absolute -right-1 -top-1 h-3 w-3 animate-ping rounded-full bg-emerald-500" />
              <div className="absolute -right-1 -top-1 h-3 w-3 rounded-full bg-emerald-500" />
            </div>
            <span className="max-w-0 overflow-hidden whitespace-nowrap text-sm transition-all duration-300 group-hover:max-w-xs group-hover:mr-2">
              Ask AI Advisor
            </span>
          </motion.button>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ y: 20, opacity: 0, scale: 0.95 }}
            animate={{ y: 0, opacity: 1, scale: 1 }}
            exit={{ y: 20, opacity: 0, scale: 0.95 }}
            className="flex h-[600px] w-[400px] flex-col overflow-hidden rounded-[2rem] border border-zinc-200 bg-white shadow-[0_32px_80px_rgba(0,0,0,0.15)]"
          >
            {/* Header */}
            <div className="relative bg-zinc-950 p-6 text-white shrink-0">
              <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_right,_rgba(16,185,129,0.2),_transparent_40%)]" />
              <div className="relative flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <div className="rounded-xl bg-emerald-500/10 p-2 text-emerald-400">
                    <Leaf className="h-5 w-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-black uppercase tracking-widest text-white">Expert Advisor</h3>
                    <div className="mt-1 flex items-center gap-1.5">
                      <div className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                      <span className="text-[10px] font-bold text-emerald-400">PLANTIQ AI LIVE</span>
                    </div>
                  </div>
                </div>
                <button
                  onClick={() => setIsOpen(false)}
                  className="rounded-full bg-white/10 p-2 text-white/70 transition-colors hover:bg-white/20 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Messages */}
            <div
              ref={scrollRef}
              className="flex-1 space-y-4 overflow-y-auto bg-zinc-50/50 p-6"
              style={{ minHeight: 0 }}
            >
              {messages.map((msg, idx) => (
                <motion.div
                  key={idx}
                  initial={{ opacity: 0, x: msg.role === "user" ? 10 : -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  className={cn("flex", msg.role === "user" ? "justify-end" : "justify-start")}
                >
                  <div
                    className={cn(
                      "max-w-[85%] rounded-[1.4rem] p-4 text-sm leading-relaxed shadow-sm",
                      msg.role === "user"
                        ? "rounded-tr-none bg-zinc-950 font-medium text-white shadow-zinc-950/20"
                        : "rounded-tl-none border border-zinc-200 bg-white text-zinc-800"
                    )}
                  >
                    {msg.text}
                  </div>
                </motion.div>
              ))}
              {isLoading && (
                <div className="flex justify-start">
                  <div className="flex items-center gap-2 rounded-[1.4rem] rounded-tl-none border border-zinc-200 bg-white p-4 shadow-sm">
                    <Loader2 className="h-4 w-4 animate-spin text-emerald-600" />
                    <span className="text-xs font-bold text-zinc-400">AI is thinking...</span>
                  </div>
                </div>
              )}
            </div>

            {/* Input */}
            <div className="border-t border-zinc-100 p-4 shrink-0 bg-white">
              <div className="relative flex items-center gap-2">
                <input
                  ref={inputRef}
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask your AI Advisor anything..."
                  autoComplete="off"
                  autoFocus
                  className="w-full rounded-2xl border border-zinc-200 bg-zinc-50 px-5 py-3.5 pr-14 text-sm font-medium text-zinc-900 placeholder:text-zinc-400 transition-all focus:border-emerald-500 focus:bg-white focus:outline-none focus:ring-4 focus:ring-emerald-500/10"
                />
                <button
                  onClick={handleSend}
                  disabled={!input.trim() || isLoading}
                  className="absolute right-2 rounded-xl bg-zinc-950 p-2 text-white transition-all hover:bg-zinc-800 disabled:opacity-30 disabled:cursor-not-allowed"
                >
                  <Send className="h-5 w-5" />
                </button>
              </div>
              <p className="mt-3 text-center text-[10px] font-bold uppercase tracking-widest text-zinc-400">
                Powered by PlantIQ AI Brain
              </p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default AdvisorChat;
