import React, { useState } from "react";
import { supabase } from "../lib/supabase";
import { Sprout, LogIn, ShieldCheck, Activity, Mail, Lock, UserPlus, ArrowRight, Github, Phone, FileText, User } from "lucide-react";
import { motion, AnimatePresence } from "motion/react";
import { cn } from "../lib/utils";
import { normalizeSelfSignupRole, sanitizeNurseryId, sanitizePhoneNumber, sanitizeText } from "../lib/security";

export default function Login() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [role, setRole] = useState<"nursery_owner" | "worker">("worker"); // Hardcode worker for standalone signup
  const [nurseryId, setNurseryId] = useState("");
  const [phone, setPhone] = useState("");
  const [emergencyContactName, setEmergencyContactName] = useState("");
  const [emergencyContactPhone, setEmergencyContactPhone] = useState("");
  const [idProofType, setIdProofType] = useState("Aadhar");
  const [idProofNumber, setIdProofNumber] = useState("");
  const [loginRole, setLoginRole] = useState<"nursery_owner" | "worker">("nursery_owner");

  const handleOAuthLogin = async (provider: 'google' | 'github') => {
    setLoading(true);
    setError("");
    try {
      const { error } = await supabase.auth.signInWithOAuth({
        provider,
        options: {
          redirectTo: window.location.origin
        }
      });
      if (error) throw error;
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleEmailAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      if (mode === "signup") {
        const sanitizedRole = normalizeSelfSignupRole(role);
        const sanitizedFullName = sanitizeText(fullName, 100);
        const sanitizedNurseryId = sanitizeNurseryId(nurseryId);
        const sanitizedPhone = sanitizePhoneNumber(phone);
        const sanitizedEmergencyContactName = sanitizeText(emergencyContactName, 100);
        const sanitizedEmergencyContactPhone = sanitizePhoneNumber(emergencyContactPhone);
        const sanitizedIdProofType = sanitizeText(idProofType, 40);
        const sanitizedIdProofNumber = sanitizeText(idProofNumber, 64);

        if (!sanitizedFullName) {
          throw new Error("Please enter a valid full name.");
        }

        if (!sanitizedPhone) {
          throw new Error("Please enter a valid phone number.");
        }

        if (password.length < 12) {
          throw new Error("Use a password with at least 12 characters.");
        }

        const { error } = await supabase.auth.signUp({
          email,
          password,
          options: {
            data: {
              full_name: sanitizedFullName,
              role: sanitizedRole,
              nursery_id: sanitizedNurseryId,
              phone: sanitizedPhone || null,
              emergency_contact_name: sanitizedEmergencyContactName || null,
              emergency_contact_phone: sanitizedEmergencyContactPhone || null,
              id_proof_type: sanitizedIdProofType || null,
              id_proof_number: sanitizedIdProofNumber || null,
            }
          }
        });
        if (error) throw error;
        alert("Check your email for the confirmation link!");
      } else {
        const { error } = await supabase.auth.signInWithPassword({
          email,
          password,
        });
        if (error) throw error;
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen overflow-x-hidden bg-stone-50 font-sans lg:flex lg:flex-row">
      {/* Left Side - Branding */}
      <div className="bg-emerald-900 px-4 py-5 sm:px-8 sm:py-10 lg:w-1/2 lg:p-12 flex flex-col lg:justify-between text-emerald-50 relative overflow-hidden">
        <div className="absolute top-0 right-0 w-[500px] h-[500px] bg-emerald-800 rounded-full -mr-64 -mt-64 opacity-20 blur-3xl"></div>
        <div className="absolute bottom-0 left-0 w-[500px] h-[500px] bg-emerald-500 rounded-full -ml-64 -mb-64 opacity-10 blur-3xl"></div>
        
        <div className="relative z-10 max-w-xl">
          <motion.div 
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            className="flex items-center gap-3 mb-5 sm:mb-10 lg:mb-16"
          >
            <div className="bg-emerald-500 p-2.5 sm:p-3 rounded-2xl shadow-xl shadow-emerald-950/20">
              <Sprout className="w-6 h-6 sm:w-8 sm:h-8 text-white" />
            </div>
            <span className="text-2xl sm:text-3xl font-bold tracking-tight">PlantIQ</span>
          </motion.div>
          
          <motion.h1 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="text-3xl sm:text-5xl lg:text-8xl font-bold leading-[1] lg:leading-[0.9] mb-3 sm:mb-6 lg:mb-10 tracking-tighter"
          >
            Smart <br />
            <span className="text-emerald-400 italic font-serif">Cultivation</span>
          </motion.h1>
          
          <motion.p 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.3 }}
            className="text-emerald-200/80 text-sm sm:text-xl max-w-md leading-relaxed font-light"
          >
            The next generation of nursery management. AI-powered traceability, real-time IoT monitoring, and automated workforce management.
          </motion.p>
        </div>

        <div className="relative z-10 hidden sm:flex flex-col gap-4 mt-8 sm:mt-12">
          <div className="flex items-center gap-4 bg-white/5 p-4 sm:p-5 rounded-3xl border border-white/10 backdrop-blur-md">
            <div className="w-10 h-10 rounded-full bg-emerald-500/20 flex items-center justify-center">
              <ShieldCheck className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <p className="text-sm font-semibold text-white">Verified Traceability</p>
              <p className="text-xs text-emerald-300/70">Blockchain-ready seed to harvest tracking.</p>
            </div>
          </div>
          <div className="flex items-center gap-4 bg-white/5 p-4 sm:p-5 rounded-3xl border border-white/10 backdrop-blur-md">
            <div className="w-10 h-10 rounded-full bg-emerald-500/20 flex items-center justify-center">
              <Activity className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <p className="text-sm font-semibold text-white">Real-time Monitoring</p>
              <p className="text-xs text-emerald-300/70">IoT sensors tracking moisture, pH, and health.</p>
            </div>
          </div>
        </div>
      </div>

      {/* Right Side - Auth Form */}
      <div className="lg:w-1/2 flex items-start lg:items-center justify-center px-4 py-5 sm:px-6 sm:py-8 lg:p-24 bg-white text-stone-900 relative">
        <motion.div 
          layout
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="w-full max-w-md rounded-[2rem] lg:rounded-none bg-white lg:bg-transparent lg:shadow-none p-5 sm:p-6 lg:p-0 shadow-xl shadow-stone-200/40 border border-stone-100 lg:border-0"
        >
          <div className="mb-6 flex justify-center lg:justify-end">
            <button 
              onClick={() => setMode(mode === "login" ? "signup" : "login")}
              className="w-full sm:w-auto text-sm font-bold text-emerald-600 hover:text-emerald-700 transition-colors flex items-center justify-center gap-2 group text-center"
            >
              {mode === "login" ? "Are you a nursery worker?" : "Already have an account?"}
              <span className="bg-emerald-50 px-3 py-1 rounded-full group-hover:bg-emerald-100 transition-colors whitespace-nowrap">
                {mode === "login" ? "Apply Now" : "Sign In"}
              </span>
            </button>
          </div>

          <div className="mb-8 sm:mb-12">
            <h2 className="text-3xl sm:text-4xl font-bold text-stone-900 mb-3 tracking-tight">
              {mode === "login" ? (loginRole === "worker" ? "Worker Login" : "Owner Login") : "Worker Application"}
            </h2>
            <p className="text-stone-500 text-base sm:text-lg">
              {mode === "login" 
                ? (loginRole === "worker" ? "Sign in to your worker dashboard" : "Sign in to your nursery dashboard") 
                : "Submit your details to join a nursery"}
            </p>
          </div>

          {mode === "login" && (
            <div className="mb-8 p-1 bg-stone-100 rounded-2xl flex flex-col sm:flex-row gap-1">
              <button
                onClick={() => setLoginRole("nursery_owner")}
                className={cn(
                  "flex-1 py-3 px-3 rounded-xl font-bold text-sm transition-all text-center",
                  loginRole === "nursery_owner" ? "bg-white text-emerald-600 shadow-sm" : "text-stone-500 hover:text-stone-700"
                )}
              >
                Nursery Owner
              </button>
              <button
                onClick={() => setLoginRole("worker")}
                className={cn(
                  "flex-1 py-3 px-3 rounded-xl font-bold text-sm transition-all text-center",
                  loginRole === "worker" ? "bg-white text-emerald-600 shadow-sm" : "text-stone-500 hover:text-stone-700"
                )}
              >
                Nursery Worker
              </button>
            </div>
          )}

          <AnimatePresence mode="wait">
            {error && (
              <motion.div 
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="mb-8 p-4 bg-red-50 border border-red-100 text-red-600 rounded-2xl text-sm flex items-center gap-3"
              >
                <div className="w-1.5 h-1.5 bg-red-500 rounded-full shrink-0"></div>
                {error}
              </motion.div>
            )}
          </AnimatePresence>

          <form onSubmit={handleEmailAuth} className="space-y-5">
            {mode === "signup" && (
              <>
                <div className="space-y-2">
                  <label className="text-sm font-bold text-stone-700 ml-1">Full Name</label>
                  <div className="relative">
                    <User className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                    <input 
                      type="text"
                      required
                      placeholder="John Doe"
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                      className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 placeholder:text-stone-400 border-2 border-transparent focus:border-emerald-500 focus:bg-white rounded-2xl outline-none transition-all"
                    />
                  </div>
                </div>

                <div className="space-y-2">
                  <label className="text-sm font-bold text-stone-700 ml-1">Phone Number</label>
                  <div className="relative">
                    <Phone className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                    <input 
                      type="tel"
                      required
                      placeholder="+91 98765 43210"
                      value={phone}
                      onChange={(e) => setPhone(e.target.value)}
                      className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 placeholder:text-stone-400 border-2 border-transparent focus:border-emerald-500 focus:bg-white rounded-2xl outline-none transition-all"
                    />
                  </div>
                </div>

                <div className="space-y-2">
                  <label className="text-sm font-bold text-stone-700 ml-1">Applying As</label>
                  <div className="grid grid-cols-1">
                    <button
                      type="button"
                      className="py-3 px-4 rounded-xl font-bold text-sm transition-all border-2 text-center bg-emerald-50 border-emerald-500 text-emerald-700"
                    >
                      Nursery Worker
                    </button>
                    <p className="text-xs text-stone-400 mt-2 text-center">Nursery Owners register during the checkout process.</p>
                  </div>
                </div>

                    <div className="space-y-2">
                      <label className="text-sm font-bold text-stone-700 ml-1">Nursery ID (Optional)</label>
                      <div className="relative">
                        <Lock className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                        <input 
                          type="text"
                          placeholder="Enter Nursery ID to join"
                          value={nurseryId}
                          onChange={(e) => setNurseryId(e.target.value)}
                          className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 placeholder:text-stone-400 border-2 border-transparent focus:border-emerald-500 focus:bg-white rounded-2xl outline-none transition-all"
                        />
                      </div>
                    </div>
              </>
            )}

            <div className="space-y-2">
              <label className="text-sm font-bold text-stone-700 ml-1">Email Address</label>
              <div className="relative">
                <Mail className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                <input 
                  type="email"
                  required
                  placeholder="name@nursery.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 placeholder:text-stone-400 border-2 border-transparent focus:border-emerald-500 focus:bg-white rounded-2xl outline-none transition-all"
                />
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-2 ml-1">
                <label className="text-sm font-bold text-stone-700">Password</label>
                {mode === "login" && (
                  <button type="button" className="text-left sm:text-right text-xs font-bold text-emerald-600 hover:underline">Forgot Password?</button>
                )}
              </div>
              <div className="relative">
                <Lock className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                <input 
                  type="password"
                  required
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full pl-12 pr-4 py-4 bg-stone-50 text-stone-900 placeholder:text-stone-400 border-2 border-transparent focus:border-emerald-500 focus:bg-white rounded-2xl outline-none transition-all"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-3 py-4 px-6 bg-emerald-600 hover:bg-emerald-700 text-white rounded-2xl font-bold transition-all shadow-xl shadow-emerald-600/20 disabled:opacity-50 disabled:cursor-not-allowed group"
            >
              {loading ? (
                <div className="w-6 h-6 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
              ) : (
                <>
                  {mode === "login" ? <LogIn className="w-5 h-5" /> : <UserPlus className="w-5 h-5" />}
                  {mode === "login" ? "Sign In" : "Create Account"}
                  <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </>
              )}
            </button>
          </form>

          <div className="my-8 sm:my-10 flex items-center gap-3 sm:gap-4 text-stone-300">
            <div className="flex-1 h-px bg-stone-100"></div>
            <span className="text-[10px] sm:text-[11px] font-black uppercase tracking-[0.18em] sm:tracking-[0.2em] text-center">Or Continue With</span>
            <div className="flex-1 h-px bg-stone-100"></div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <button
              onClick={() => handleOAuthLogin('google')}
              className="flex items-center justify-center gap-3 py-4 px-5 bg-white border-2 border-stone-100 hover:border-stone-200 rounded-2xl font-bold text-stone-700 transition-all hover:bg-stone-50"
            >
              <svg className="w-5 h-5" viewBox="0 0 24 24">
                <path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" fill="#4285F4"/>
                <path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/>
                <path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l3.66-2.84z" fill="#FBBC05"/>
                <path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/>
              </svg>
              Google
            </button>
            <button
              onClick={() => handleOAuthLogin('github')}
              className="flex items-center justify-center gap-3 py-4 px-5 bg-white border-2 border-stone-100 hover:border-stone-200 rounded-2xl font-bold text-stone-700 transition-all hover:bg-stone-50"
            >
              <Github className="w-5 h-5" />
              GitHub
            </button>
          </div>
        </motion.div>
      </div>
    </div>
  );
}
