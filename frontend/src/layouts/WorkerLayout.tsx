import React, { useState } from "react";
import { UserProfile } from "../types";
import { supabase } from "../lib/supabase";
import { 
  Home, 
  Scan, 
  List, 
  Settings, 
  LogOut, 
  Bell, 
  Menu, 
  X,
  Sprout,
  User,
  Activity
} from "lucide-react";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";

// Pages
import WorkerDashboard from "../pages/worker/Dashboard";
import WorkerScan from "../pages/worker/ScanPlant";
import WorkerPlantList from "../pages/worker/PlantList";
import WorkerActivity from "../pages/worker/Activity";

export default function WorkerLayout({ user }: { user: UserProfile }) {
  const [activeTab, setActiveTab] = useState<"dashboard" | "scan" | "plants" | "activity">("dashboard");
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  const handleLogout = async () => {
    await supabase.auth.signOut();
  };

  const navItems = [
    { id: "dashboard", label: "Home", icon: Home },
    { id: "scan", label: "Scan Tag", icon: Scan },
    { id: "plants", label: "Plant List", icon: List },
    { id: "activity", label: "My Activity", icon: Activity },
  ];

  const renderContent = () => {
    switch (activeTab) {
      case "dashboard":
        return <WorkerDashboard user={user} onScan={() => setActiveTab("scan")} />;
      case "scan":
        return <WorkerScan user={user} />;
      case "plants":
        return <WorkerPlantList user={user} />;
      case "activity":
        return <WorkerActivity user={user} />;
      default:
        return <WorkerDashboard user={user} onScan={() => setActiveTab("scan")} />;
    }
  };

  return (
    <div className="min-h-screen bg-stone-50 font-sans flex flex-col">
      {/* Mobile Header */}
      <header className="bg-white border-b border-stone-100 px-6 py-4 flex items-center justify-between sticky top-0 z-40">
        <div className="flex items-center gap-3">
          <div className="bg-emerald-600 p-2 rounded-xl">
            <Sprout className="w-5 h-5 text-white" />
          </div>
          <div className="flex flex-col">
            <span className="font-black text-xl tracking-tighter text-stone-900 uppercase leading-none">PlantIQ</span>
            {user.nurseryId && (
              <span className="text-[8px] font-black text-emerald-600 uppercase tracking-widest mt-1">ID: {user.nurseryId.slice(0, 8)}</span>
            )}
          </div>
        </div>
        <div className="flex items-center gap-4">
          <button className="p-2 hover:bg-stone-50 rounded-xl relative">
            <Bell className="w-5 h-5 text-stone-400" />
            <span className="absolute top-2 right-2 w-2 h-2 bg-red-500 rounded-full border-2 border-white"></span>
          </button>
          <button 
            onClick={() => setIsSidebarOpen(true)}
            className="p-2 hover:bg-stone-50 rounded-xl"
          >
            <Menu className="w-6 h-6 text-stone-600" />
          </button>
        </div>
      </header>

      {/* Sidebar Overlay */}
      <AnimatePresence>
        {isSidebarOpen && (
          <>
            <motion.div 
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setIsSidebarOpen(false)}
              className="fixed inset-0 bg-stone-900/40 backdrop-blur-sm z-50"
            />
            <motion.aside 
              initial={{ x: "100%" }}
              animate={{ x: 0 }}
              exit={{ x: "100%" }}
              className="fixed top-0 right-0 bottom-0 w-80 bg-white z-[60] shadow-2xl flex flex-col p-8"
            >
              <div className="flex items-center justify-between mb-12">
                <div className="flex items-center gap-3">
                  <div className="w-12 h-12 rounded-2xl bg-emerald-50 flex items-center justify-center text-emerald-600">
                    <User className="w-6 h-6" />
                  </div>
                  <div>
                    <p className="font-bold text-stone-900 leading-none mb-1">{user.fullName}</p>
                    <p className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Verified Worker</p>
                  </div>
                </div>
                <button onClick={() => setIsSidebarOpen(false)} className="p-2 hover:bg-stone-50 rounded-xl">
                  <X className="w-6 h-6 text-stone-400" />
                </button>
              </div>

              <nav className="flex-1 space-y-2">
                {navItems.map((item) => (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveTab(item.id as any);
                      setIsSidebarOpen(false);
                    }}
                    className={cn(
                      "w-full flex items-center gap-4 px-6 py-4 rounded-2xl font-bold transition-all",
                      activeTab === item.id 
                        ? "bg-emerald-600 text-white shadow-lg shadow-emerald-600/20" 
                        : "text-stone-500 hover:bg-stone-50"
                    )}
                  >
                    <item.icon className="w-5 h-5" />
                    {item.label}
                  </button>
                ))}
              </nav>

              <div className="pt-8 border-t border-stone-100">
                <button 
                  onClick={handleLogout}
                  className="w-full flex items-center gap-4 px-6 py-4 rounded-2xl font-bold text-red-500 hover:bg-red-50 transition-all"
                >
                  <LogOut className="w-5 h-5" />
                  Sign Out
                </button>
              </div>
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto pb-24">
        {renderContent()}
      </main>

      {/* Bottom Navigation (Mobile) */}
      <nav className="fixed bottom-0 left-0 right-0 bg-white border-t border-stone-100 px-6 py-4 flex items-center justify-around z-40">
        {navItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id as any)}
            className={cn(
              "flex flex-col items-center gap-1 transition-all",
              activeTab === item.id ? "text-emerald-600" : "text-stone-400"
            )}
          >
            <item.icon className={cn("w-6 h-6", activeTab === item.id && "animate-bounce")} />
            <span className="text-[10px] font-bold uppercase tracking-widest">{item.label}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}
