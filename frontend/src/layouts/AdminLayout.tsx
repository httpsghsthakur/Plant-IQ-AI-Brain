import React, { useState, useEffect } from "react";
import { 
  ShieldCheck, 
  LayoutDashboard, 
  Building2, 
  CreditCard, 
  UserCog, 
  MonitorDot, 
  BarChart3, 
  FileText, 
  LifeBuoy, 
  History, 
  Settings,
  LogOut,
  Menu,
  X,
  Bell,
  Search,
  MessageSquare,
  Globe,
  Zap
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { UserProfile } from "../types";
import { cn } from "../lib/utils";
import Admin from "../pages/Admin";
import Profile from "../pages/Profile";
import Notifications from "../pages/Notifications";

export default function AdminLayout({ user }: { user: UserProfile }) {
  const [activeTab, setActiveTab] = useState("overview");
  const [isSidebarOpen, setIsSidebarOpen] = useState(window.innerWidth > 1024);
  const [isMobile, setIsMobile] = useState(window.innerWidth < 1024);

  useEffect(() => {
    const handleResize = () => {
      const mobile = window.innerWidth < 1024;
      setIsMobile(mobile);
      if (!mobile) setIsSidebarOpen(true);
      else setIsSidebarOpen(false);
    };

    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const logout = async () => {
    await supabase.auth.signOut();
  };

  const navItems = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "nurseries", label: "Nurseries", icon: Building2 },
    { id: "subscriptions", label: "Billing", icon: CreditCard },
    { id: "users", label: "Users", icon: UserCog },
    { id: "system", label: "System", icon: MonitorDot },
    { id: "analytics", label: "Analytics", icon: BarChart3 },
    { id: "content", label: "Content", icon: FileText },
    { id: "inquiries", label: "Contact Inquiries", icon: MessageSquare },
    { id: "support", label: "Support", icon: LifeBuoy },
    { id: "logs", label: "Logs", icon: History },
    { id: "settings", label: "Settings", icon: Settings },
  ];

  return (
    <div className="flex h-screen bg-zinc-950 text-zinc-100 overflow-hidden relative font-sans">
      {/* Mobile Sidebar Overlay */}
      {isMobile && isSidebarOpen && (
        <div 
          className="fixed inset-0 bg-black/60 backdrop-blur-sm z-40 transition-opacity"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside className={cn(
        "bg-zinc-950 text-zinc-300 transition-all duration-300 flex flex-col z-50 border-r border-zinc-800/50",
        isMobile 
          ? cn("fixed inset-y-0 left-0 shadow-2xl", isSidebarOpen ? "translate-x-0 w-72" : "-translate-x-full w-72")
          : cn("relative", isSidebarOpen ? "w-64" : "w-20")
      )}>
        <div className="p-6 flex items-center justify-between border-b border-zinc-800/50">
          <div className="flex items-center gap-3">
            <div className="bg-primary-600 p-2 rounded-xl shadow-lg shadow-primary-900/20">
              <ShieldCheck className="w-6 h-6 text-white" />
            </div>
            {(isSidebarOpen || isMobile) && (
              <div className="flex flex-col">
                <span className="font-bold text-lg tracking-tight text-white leading-none font-serif italic">PlantIQ</span>
                <span className="text-[10px] font-bold text-primary-500 uppercase tracking-widest mt-1.5">{window.location.hostname}</span>
                {user.nurseryId && (
                  <span className="text-[8px] font-black text-primary-400 uppercase tracking-[0.2em] mt-2 bg-primary-900/20 px-2 py-0.5 rounded-full border border-primary-800/50 truncate max-w-[140px]">
                    ID: {user.nurseryId}
                  </span>
                )}
              </div>
            )}
          </div>
          {isMobile && (
            <button onClick={() => setIsSidebarOpen(false)} className="p-2 hover:bg-zinc-800 rounded-xl transition-colors">
              <X className="w-5 h-5" />
            </button>
          )}
        </div>

        <nav className="flex-1 p-4 flex flex-col gap-1 overflow-y-auto custom-scrollbar">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => {
                setActiveTab(item.id);
                if (isMobile) setIsSidebarOpen(false);
              }}
              className={cn(
                "flex items-center gap-3 p-3 rounded-xl transition-all group shrink-0 relative",
                activeTab === item.id 
                  ? "bg-primary-600 text-white shadow-lg shadow-primary-900/20" 
                  : "hover:bg-zinc-800/50 text-zinc-400 hover:text-white"
              )}
            >
              <item.icon className={cn(
                "w-5 h-5 shrink-0 transition-transform group-hover:scale-110",
                activeTab === item.id ? "text-white" : "text-zinc-500 group-hover:text-primary-400"
              )} />
              {(isSidebarOpen || isMobile) && <span className="font-medium whitespace-nowrap text-sm">{item.label}</span>}
              {activeTab === item.id && !isSidebarOpen && !isMobile && (
                <div className="absolute left-0 w-1 h-6 bg-white rounded-r-full" />
              )}
            </button>
          ))}
          
          <div className="mt-4 pt-4 border-t border-zinc-800/50">
            <button
              onClick={() => setActiveTab("profile")}
              className={cn(
                "flex items-center gap-3 p-3 rounded-xl transition-all group shrink-0 w-full relative",
                activeTab === "profile" 
                  ? "bg-primary-600 text-white shadow-lg shadow-primary-900/20" 
                  : "hover:bg-zinc-800/50 text-zinc-400 hover:text-white"
              )}
            >
              <UserCog className={cn(
                "w-5 h-5 shrink-0 transition-transform group-hover:scale-110",
                activeTab === "profile" ? "text-white" : "text-zinc-500 group-hover:text-primary-400"
              )} />
              {(isSidebarOpen || isMobile) && <span className="font-medium whitespace-nowrap text-sm">My Profile</span>}
            </button>
          </div>
        </nav>

        <div className="p-4 border-t border-zinc-800/50 bg-zinc-900/30">
          <button 
            onClick={() => logout()}
            className="flex items-center gap-3 p-3 w-full rounded-xl hover:bg-red-500/10 text-zinc-500 hover:text-red-400 transition-all group"
          >
            <LogOut className="w-5 h-5 shrink-0 group-hover:rotate-12 transition-transform" />
            {(isSidebarOpen || isMobile) && <span className="font-medium text-sm">Logout</span>}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col overflow-hidden w-full">
        {/* Header */}
        <header className="h-20 bg-zinc-900/80 backdrop-blur-md border-b border-zinc-800/50 px-4 md:px-8 flex items-center justify-between shrink-0 z-30">
          <div className="flex items-center gap-4">
            <button 
              onClick={() => setIsSidebarOpen(!isSidebarOpen)}
              className="p-2.5 hover:bg-zinc-800 rounded-xl text-zinc-400 transition-colors"
            >
              {isSidebarOpen && !isMobile ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
            <div className="flex flex-col">
              <h1 className="text-lg md:text-xl font-bold text-white capitalize truncate max-w-[150px] md:max-w-none font-serif">
                {activeTab.replace("-", " ")}
              </h1>
              <div className="flex items-center gap-2 text-[10px] font-bold text-zinc-500 uppercase tracking-widest">
                <Globe className="w-3 h-3 text-primary-500" />
                Global Infrastructure
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3 md:gap-6">
            <div className="relative hidden lg:block">
              <Search className="w-4 h-4 absolute left-4 top-1/2 -translate-y-1/2 text-zinc-500" />
              <input 
                type="text" 
                placeholder="Search platform..." 
                className="pl-11 pr-4 py-2.5 bg-zinc-800 border-none rounded-2xl text-sm w-48 xl:w-72 focus:ring-2 focus:ring-primary-500 transition-all text-zinc-200 placeholder:text-zinc-500"
              />
            </div>
            
            <div className="flex items-center gap-1 md:gap-2">
              <button 
                onClick={() => setActiveTab("notifications")}
                className="p-2.5 hover:bg-zinc-800 rounded-xl text-zinc-400 relative transition-colors"
              >
                <Bell className="w-5 h-5" />
                <span className="absolute top-2.5 right-2.5 w-2 h-2 bg-primary-500 rounded-full border-2 border-zinc-900"></span>
              </button>
              <div className="h-8 w-[1px] bg-zinc-800 mx-2 hidden sm:block" />
              <div className="flex items-center gap-3 px-4 py-2 bg-zinc-800/50 rounded-2xl border border-zinc-700/50 backdrop-blur-sm">
                <Zap className="w-4 h-4 text-amber-500 animate-pulse" />
                <span className="text-[10px] font-bold text-zinc-300 uppercase tracking-wider">System: Healthy</span>
              </div>
            </div>

            <button 
              onClick={() => setActiveTab("profile")}
              className="flex items-center gap-3 pl-3 md:pl-6 border-l border-zinc-800 hover:bg-zinc-800/50 p-1 md:p-2 rounded-2xl transition-all group"
            >
              <div className="text-right hidden sm:block">
                <p className="text-sm font-bold text-white leading-none group-hover:text-primary-500 transition-colors truncate max-w-[120px]">{user.fullName}</p>
                <p className="text-[10px] text-primary-500 mt-1.5 uppercase tracking-wider font-black">Super Admin</p>
              </div>
              <div className="w-9 h-9 md:w-11 md:h-11 rounded-2xl bg-primary-600 flex items-center justify-center text-white font-black border-2 border-primary-500/20 group-hover:border-primary-500 transition-all shrink-0 shadow-lg shadow-primary-900/20 overflow-hidden">
                {user.avatarUrl ? (
                  <img src={user.avatarUrl} alt="" className="w-full h-full object-cover" />
                ) : (
                  user.fullName?.charAt(0) || "U"
                )}
              </div>
            </button>
          </div>
        </header>

        {/* Page Content */}
        <div className="flex-1 overflow-y-auto p-4 md:p-8 bg-zinc-950 custom-scrollbar">
          <div className="max-w-7xl mx-auto">
            {activeTab === "profile" && <Profile user={user} />}
            {activeTab === "notifications" && <Notifications user={user} />}
            {activeTab !== "profile" && activeTab !== "notifications" && (
              <Admin user={user} initialTab={activeTab as any} />
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
