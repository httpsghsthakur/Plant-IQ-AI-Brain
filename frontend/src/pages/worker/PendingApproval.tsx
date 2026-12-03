import React, { useState } from "react";
import { UserProfile } from "../../types";
import { supabase } from "../../lib/supabase";
import { Clock, LogOut, ShieldAlert, RefreshCw, CheckCircle2, Building2, Edit2, X, Check } from "lucide-react";
import { motion } from "motion/react";
import { sanitizeNurseryId } from "../../lib/security";

export default function PendingApproval({ user }: { user: UserProfile }) {
  const [checking, setChecking] = useState(false);
  const [isEditingNursery, setIsEditingNursery] = useState(false);
  const [newNurseryId, setNewNurseryId] = useState(user.nurseryId || "");
  const [savingNursery, setSavingNursery] = useState(false);
  const [error, setError] = useState("");

  const handleLogout = async () => {
    await supabase.auth.signOut();
  };

  const checkStatus = async () => {
    setChecking(true);
    // This will trigger the auth state change or we can just reload
    window.location.reload();
  };

  const handleUpdateNurseryId = async () => {
    const sanitizedNurseryId = sanitizeNurseryId(newNurseryId);
    if (!sanitizedNurseryId) {
      setError("Enter a valid Nursery ID using 3-64 letters, numbers, dashes, or underscores.");
      return;
    }
    
    setSavingNursery(true);
    setError("");
    
    try {
      const { error } = await supabase
        .from('profiles')
        .update({ nursery_id: sanitizedNurseryId })
        .eq('id', user.uid);
        
      if (error) throw error;
      
      // Reload to reflect changes
      window.location.reload();
    } catch (err: any) {
      console.error('Error updating nursery ID:', err);
      setError(err.message || "Failed to update Nursery ID");
      setSavingNursery(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-stone-50 p-6">
      <motion.div 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="max-w-md w-full bg-white rounded-[3rem] shadow-2xl shadow-stone-200/50 p-10 text-center border border-stone-100 relative overflow-hidden"
      >
        {/* Decorative background element */}
        <div className="absolute top-0 left-0 w-full h-2 bg-amber-400" />
        
        <div className="w-24 h-24 bg-amber-50 rounded-[2rem] flex items-center justify-center mx-auto mb-8 shadow-inner">
          <Clock className="w-12 h-12 text-amber-500 animate-pulse" />
        </div>
        
        <h1 className="text-3xl font-bold text-stone-900 mb-4 tracking-tight">Approval Pending</h1>
        <p className="text-stone-500 mb-8 leading-relaxed">
          Hi <span className="font-bold text-stone-700">{user.fullName}</span>, your worker account is currently pending approval from the nursery administrator.
        </p>

        <div className="space-y-4 mb-10">
          {user.nurseryId ? (
            <div className="bg-emerald-50 rounded-[2rem] p-8 border border-emerald-100 shadow-sm relative overflow-hidden">
              <div className="absolute -right-4 -top-4 opacity-10">
                <Building2 className="w-32 h-32 text-emerald-600" />
              </div>
              <div className="relative z-10">
                <div className="flex items-center justify-center gap-2 mb-3">
                  <Building2 className="w-5 h-5 text-emerald-600" />
                  <p className="text-xs font-black text-emerald-700 uppercase tracking-[0.2em]">Requested Nursery ID</p>
                </div>
                
                {isEditingNursery ? (
                  <div className="mt-4 space-y-3">
                    <input
                      type="text"
                      value={newNurseryId}
                      onChange={(e) => setNewNurseryId(e.target.value)}
                      placeholder="Enter new Nursery ID"
                      className="w-full px-4 py-3 rounded-xl border border-emerald-200 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-200 outline-none text-center font-mono text-sm"
                    />
                    {error && <p className="text-xs text-red-500 font-medium">{error}</p>}
                    <div className="flex gap-2 justify-center">
                      <button
                        onClick={() => {
                          setIsEditingNursery(false);
                          setNewNurseryId(user.nurseryId || "");
                          setError("");
                        }}
                        className="p-2 bg-white text-stone-500 hover:bg-stone-100 rounded-lg transition-colors border border-stone-200"
                        title="Cancel"
                      >
                        <X className="w-4 h-4" />
                      </button>
                      <button
                        onClick={handleUpdateNurseryId}
                        disabled={savingNursery || !newNurseryId.trim() || newNurseryId === user.nurseryId}
                        className="p-2 bg-emerald-600 text-white hover:bg-emerald-700 rounded-lg transition-colors disabled:opacity-50 flex items-center gap-2"
                        title="Save"
                      >
                        {savingNursery ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Check className="w-4 h-4" />}
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="bg-white/60 py-3 px-4 rounded-xl border border-emerald-200/50 inline-flex items-center gap-3">
                      <p className="font-mono text-lg font-bold text-emerald-800 break-all select-all">{user.nurseryId}</p>
                      <button 
                        onClick={() => setIsEditingNursery(true)}
                        className="p-1.5 text-emerald-600 hover:bg-emerald-100 rounded-md transition-colors"
                        title="Edit Nursery ID"
                      >
                        <Edit2 className="w-4 h-4" />
                      </button>
                    </div>
                    <p className="text-xs text-emerald-700/80 mt-4 font-medium max-w-[250px] mx-auto">
                      You have requested to join this nursery. The administrator will review your request shortly.
                    </p>
                  </>
                )}
              </div>
            </div>
          ) : (
            <div className="bg-red-50 rounded-[2rem] p-8 border border-red-100 shadow-sm relative">
              <div className="flex items-center justify-center gap-2 mb-3">
                <ShieldAlert className="w-4 h-4 text-red-500" />
                <p className="text-[10px] font-black text-red-600 uppercase tracking-[0.2em]">Missing Information</p>
              </div>
              <p className="text-sm font-bold text-red-700 mb-4">No Nursery ID provided during signup.</p>
              
              <div className="space-y-3">
                <input
                  type="text"
                  value={newNurseryId}
                  onChange={(e) => setNewNurseryId(e.target.value)}
                  placeholder="Enter Nursery ID"
                  className="w-full px-4 py-3 rounded-xl border border-red-200 focus:border-red-500 focus:ring-2 focus:ring-red-200 outline-none text-center font-mono text-sm bg-white"
                />
                {error && <p className="text-xs text-red-500 font-medium">{error}</p>}
                <button
                  onClick={handleUpdateNurseryId}
                  disabled={savingNursery || !newNurseryId.trim()}
                  className="w-full py-3 bg-red-600 text-white hover:bg-red-700 rounded-xl transition-colors disabled:opacity-50 font-bold flex items-center justify-center gap-2"
                >
                  {savingNursery ? <RefreshCw className="w-4 h-4 animate-spin" /> : "Link Nursery"}
                </button>
              </div>
            </div>
          )}
          
          <div className="bg-stone-50 rounded-[2rem] p-6 flex items-start gap-4 text-left border border-stone-100">
            <div className="w-10 h-10 bg-white rounded-xl flex items-center justify-center shrink-0 shadow-sm">
              <ShieldAlert className="w-5 h-5 text-stone-400" />
            </div>
            <p className="text-xs text-stone-500 leading-relaxed">
              Once verified, you'll have access to the worker dashboard to scan plants, update growth records, and manage tasks.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3">
          <button
            onClick={checkStatus}
            disabled={checking}
            className="w-full flex items-center justify-center gap-3 py-4 px-6 bg-emerald-600 hover:bg-emerald-700 text-white rounded-2xl font-bold transition-all shadow-xl shadow-emerald-600/20 disabled:opacity-50"
          >
            <RefreshCw className={cn("w-5 h-5", checking && "animate-spin")} />
            {checking ? "Checking..." : "Check Approval Status"}
          </button>
          
          <button
            onClick={handleLogout}
            className="w-full flex items-center justify-center gap-3 py-4 px-6 bg-stone-100 hover:bg-stone-200 text-stone-600 rounded-2xl font-bold transition-all"
          >
            <LogOut className="w-5 h-5" />
            Sign Out
          </button>
        </div>
        
        <p className="mt-8 text-[10px] font-bold text-stone-400 uppercase tracking-widest">
          PlantIQ Smart Nursery System
        </p>
      </motion.div>
    </div>
  );
}

// Helper function for conditional classes
function cn(...classes: (string | boolean | undefined)[]) {
  return classes.filter(Boolean).join(" ");
}
