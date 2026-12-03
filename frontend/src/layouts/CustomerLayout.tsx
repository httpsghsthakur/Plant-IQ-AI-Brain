import React, { useState, useEffect } from "react";
import { 
  LayoutDashboard, 
  Sprout, 
  Users, 
  Activity, 
  Thermometer, 
  Settings, 
  LogOut, 
  Menu, 
  X,
  Bell,
  Search,
  MessageSquare,
  Package,
  Layers,
  Truck,
  UserCircle,
  CalendarCheck,
  ClipboardList,
  Wallet,
  CreditCard,
  ShoppingBag,
  Receipt,
  BarChart3,
  Building2,
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { UserProfile } from "../types";
import { cn } from "../lib/utils";

// Pages
import Dashboard from "../pages/Dashboard";
import Plants from "../pages/Plants";
import Workers from "../pages/Workers";
import IoT from "../pages/IoT";
import AIAnalysis from "../pages/AIAnalysis";
import Orders from "../pages/Orders";
import NurserySettings from "../pages/NurserySettings";
import Zones from "../pages/Zones";
import Suppliers from "../pages/Suppliers";
import Customers from "../pages/Customers";
import Tasks from "../pages/Tasks";
import Inventory from "../pages/Inventory";
import Reports from "../pages/Reports";
import Billing from "../pages/Billing";
import Invoices from "../pages/Invoices";
import Notifications from "../pages/Notifications";
import Profile from "../pages/Profile";

export default function CustomerLayout({ user }: { user: UserProfile }) {
  const [activeTab, setActiveTab] = useState("dashboard");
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

  useEffect(() => {
    const handleNavigate = (e: any) => {
      if (e.detail) setActiveTab(e.detail);
    };
    window.addEventListener('navigate-to-tab', handleNavigate);
    return () => window.removeEventListener('navigate-to-tab', handleNavigate);
  }, []);

  const logout = async () => {
    await supabase.auth.signOut();
  };

  const [pendingCount, setPendingCount] = useState(0);
  const [alertCount, setAlertCount] = useState(0);

  useEffect(() => {
    if (!user.nurseryId) return;
    const fetchPending = async () => {
      const { count } = await supabase
        .from('profiles')
        .select('*', { count: 'exact', head: true })
        .eq('role', 'worker')
        .eq('is_verified', false)
        .eq('nursery_id', user.nurseryId);
      setPendingCount(count || 0);
    };
    fetchPending();
    
    const sub = supabase
      .channel('pending-workers-count')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'profiles' }, fetchPending)
      .subscribe();
    
    return () => { 
      supabase.removeChannel(sub); 
    };
  }, [user.nurseryId]);

  useEffect(() => {
    if (!user.nurseryId) return;
    const fetchAlerts = async () => {
      const { count } = await supabase
        .from('sensor_alerts')
        .select('*', { count: 'exact', head: true })
        .eq('acknowledged', false)
        .eq('nursery_id', user.nurseryId);
      setAlertCount(count || 0);
    };
    fetchAlerts();
    
    const sub = supabase
      .channel('active-alerts-count')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'sensor_alerts' }, fetchAlerts)
      .subscribe();
    
    return () => { 
      supabase.removeChannel(sub); 
    };
  }, [user.nurseryId]);

  const navItems = [
    { id: "dashboard", label: "Dashboard", icon: LayoutDashboard, roles: ["nursery_owner", "manager"] },
    { id: "plants", label: "Plants", icon: Sprout, roles: ["nursery_owner", "manager", "worker"] },
    { id: "zones", label: "Zones", icon: Layers, roles: ["nursery_owner", "manager"] },
    { id: "inventory", label: "Inventory", icon: Package, roles: ["nursery_owner", "manager"] },
    { id: "workers", label: "Workers", icon: Users, roles: ["nursery_owner", "manager"], badge: pendingCount > 0 ? pendingCount : undefined },
    { id: "attendance", label: "Attendance", icon: CalendarCheck, roles: ["nursery_owner", "manager", "worker"] },
    { id: "tasks", label: "Tasks", icon: ClipboardList, roles: ["nursery_owner", "manager", "worker"] },
    { id: "payroll", label: "Payroll", icon: Wallet, roles: ["nursery_owner", "manager"] },
    { id: "iot", label: "IoT Sensors", icon: Thermometer, roles: ["nursery_owner", "manager"], badge: alertCount > 0 ? alertCount : undefined },
    { id: "ai", label: "AI Analytics", icon: Activity, roles: ["nursery_owner", "manager", "worker"] },
    { id: "orders", label: "Orders", icon: ShoppingBag, roles: ["nursery_owner", "manager", "buyer"] },
    { id: "invoices", label: "Invoices", icon: Receipt, roles: ["nursery_owner", "manager", "buyer"] },
    { id: "customers", label: "Customers", icon: UserCircle, roles: ["nursery_owner", "manager"] },
    { id: "suppliers", label: "Suppliers", icon: Truck, roles: ["nursery_owner", "manager"] },
    { id: "reports", label: "Reports", icon: BarChart3, roles: ["nursery_owner", "manager"] },
    { id: "billing", label: "Billing", icon: CreditCard, roles: ["nursery_owner", "manager"] },
    { id: "notifications", label: "Notifications", icon: Bell, roles: ["nursery_owner", "manager", "worker"] },
    { id: "profile", label: "My Profile", icon: UserCircle, roles: ["nursery_owner", "manager", "worker", "buyer", "support"] },
    { id: "settings", label: "Nursery Settings", icon: Settings, roles: ["nursery_owner", "manager"] },
  ];

  const filteredNav = navItems.filter(item => item.roles.includes(user.role));

  return (
    <div className="flex h-screen bg-[#050505] text-zinc-100 overflow-hidden relative font-sans">
      {/* Mobile Sidebar Overlay */}
      {isMobile && isSidebarOpen && (
        <div 
          className="fixed inset-0 bg-black/70 backdrop-blur-sm z-40 transition-opacity"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside className={cn(
        "bg-zinc-950 text-zinc-50 transition-all duration-300 flex flex-col z-50",
        isMobile 
          ? cn("fixed inset-y-0 left-0 shadow-2xl", isSidebarOpen ? "translate-x-0 w-72" : "-translate-x-full w-72")
          : cn("relative", isSidebarOpen ? "w-64" : "w-20")
      )}>
        <div className="p-6 flex items-center justify-between border-b border-zinc-800/50">
          <div className="flex items-center gap-3">
            <div className="bg-primary-600 p-2 rounded-xl shadow-lg shadow-primary-600/20">
              <Sprout className="w-6 h-6 text-white" />
            </div>
            {(isSidebarOpen || isMobile) && (
              <div className="flex flex-col">
                <span className="font-bold text-xl tracking-tight font-serif italic leading-none">PlantIQ</span>
                <span className="text-[10px] font-bold text-primary-600 uppercase tracking-widest mt-1">{window.location.hostname}</span>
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
          {filteredNav.map((item) => (
            <button
              key={item.id}
              onClick={() => {
                setActiveTab(item.id);
                if (isMobile) setIsSidebarOpen(false);
              }}
              className={cn(
                "flex items-center gap-3 p-3 rounded-xl transition-all group shrink-0 relative",
                activeTab === item.id 
                  ? "bg-primary-600 text-white shadow-lg shadow-primary-600/20" 
                  : "hover:bg-zinc-800/50 text-zinc-400 hover:text-white"
              )}
            >
              <item.icon className={cn(
                "w-5 h-5 shrink-0 transition-transform group-hover:scale-110",
                activeTab === item.id ? "text-white" : "text-zinc-500 group-hover:text-primary-400"
              )} />
              {(isSidebarOpen || isMobile) && (
                <span className="font-medium whitespace-nowrap text-sm">{item.label}</span>
              )}
              {item.badge && (
                <span className={cn(
                  "absolute bg-red-500 text-white text-[10px] font-bold rounded-full flex items-center justify-center border-2 border-zinc-950 group-hover:border-zinc-800",
                  isSidebarOpen || isMobile ? "right-4 w-5 h-5" : "right-1 top-1 w-4 h-4"
                )}>
                  {item.badge}
                </span>
              )}
              {activeTab === item.id && !isSidebarOpen && !isMobile && (
                <div className="absolute left-0 w-1 h-6 bg-white rounded-r-full" />
              )}
            </button>
          ))}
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
              <p className="text-[10px] text-zinc-500 font-medium uppercase tracking-widest hidden sm:block">
                Nursery Management System
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 md:gap-6">
            <div className="relative hidden lg:block">
              <Search className="w-4 h-4 absolute left-4 top-1/2 -translate-y-1/2 text-zinc-500" />
              <input
                type="text" 
                placeholder="Search anything..." 
                className="pl-11 pr-4 py-2.5 bg-zinc-800 border border-zinc-700/50 rounded-2xl text-sm w-48 xl:w-72 focus:ring-2 focus:ring-primary-500/30 transition-all text-zinc-200 placeholder:text-zinc-500"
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
              <button className="p-2.5 hover:bg-zinc-800 rounded-xl text-zinc-400 hidden sm:block transition-colors">
                <MessageSquare className="w-5 h-5" />
              </button>
            </div>

            <button 
              onClick={() => setActiveTab("profile")}
              className="flex items-center gap-3 pl-3 md:pl-6 border-l border-zinc-800 hover:bg-zinc-800/50 p-1 md:p-2 rounded-2xl transition-all group"
            >
              <div className="text-right hidden sm:block">
                <p className="text-sm font-bold text-white leading-none group-hover:text-primary-400 transition-colors truncate max-w-[120px]">{user.fullName}</p>
                <p className="text-[10px] text-primary-500 mt-1.5 uppercase tracking-wider font-bold">{user.role.replace("_", " ")}</p>
              </div>
              <div className="w-9 h-9 md:w-11 md:h-11 rounded-2xl bg-primary-600 flex items-center justify-center text-white font-bold border-2 border-primary-500/20 group-hover:border-primary-500 transition-all shrink-0 shadow-lg shadow-primary-900/20 overflow-hidden">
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
        <div className="flex-1 overflow-y-auto p-4 md:p-8 bg-[#050505] custom-scrollbar">
          <div className="max-w-7xl mx-auto">
            {!user.nurseryId && activeTab !== "settings" && activeTab !== "profile" && (
              <div className="mb-8 p-6 bg-amber-500/5 border border-amber-500/20 rounded-3xl flex items-center gap-4 animate-in fade-in slide-in-from-top-4 duration-500">
                <div className="w-12 h-12 bg-amber-500/10 rounded-2xl flex items-center justify-center text-amber-400 shrink-0 border border-amber-500/20">
                  <Building2 className="w-6 h-6" />
                </div>
                <div className="flex-1">
                  <h3 className="font-bold text-white">Nursery Required</h3>
                  <p className="text-sm text-zinc-400">You need to create or join a nursery to start managing plants, zones, and workers.</p>
                </div>
                <button 
                  onClick={() => setActiveTab("settings")}
                  className="px-6 py-2.5 bg-amber-500 text-black rounded-xl font-bold hover:bg-amber-400 transition-all shadow-lg shadow-amber-500/20 text-sm"
                >
                  Setup Nursery
                </button>
              </div>
            )}
            {activeTab === "dashboard" && <Dashboard user={user} setActiveTab={setActiveTab} />}
            {activeTab === "plants" && <Plants user={user} />}
            {activeTab === "zones" && <Zones user={user} />}
            {activeTab === "inventory" && <Inventory user={user} />}
            {activeTab === "workers" && <Workers user={user} initialTab="list" />}
            {activeTab === "attendance" && <Workers user={user} initialTab="attendance" />}
            {activeTab === "tasks" && <Tasks user={user} />}
            {activeTab === "payroll" && <Workers user={user} initialTab="payroll" />}
            {activeTab === "iot" && <IoT user={user} />}
            {activeTab === "ai" && <AIAnalysis user={user} />}
            {activeTab === "orders" && <Orders user={user} />}
            {activeTab === "invoices" && <Invoices user={user} />}
            {activeTab === "customers" && <Customers user={user} />}
            {activeTab === "suppliers" && <Suppliers user={user} />}
            {activeTab === "reports" && <Reports user={user} />}
            {activeTab === "billing" && <Billing user={user} />}
            {activeTab === "notifications" && <Notifications user={user} />}
            {activeTab === "profile" && <Profile user={user} />}
            {activeTab === "settings" && <NurserySettings user={user} />}
          </div>
        </div>
      </main>
    </div>
  );
}
