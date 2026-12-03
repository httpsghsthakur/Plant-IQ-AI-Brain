import React, { useState, useEffect, useMemo } from "react";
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
  Command,
  ArrowRight,
  PanelLeftClose,
  PanelLeftOpen,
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

type NavItem = {
  id: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  roles: string[];
  section: "Overview" | "Operations" | "Intelligence" | "Commerce" | "Workspace";
  badge?: number;
};

export default function CustomerLayout({ user }: { user: UserProfile }) {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [isSidebarOpen, setIsSidebarOpen] = useState(window.innerWidth > 1024);
  const [isMobile, setIsMobile] = useState(window.innerWidth < 1024);
  const [commandOpen, setCommandOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState("");

  useEffect(() => {
    const handleResize = () => {
      const mobile = window.innerWidth < 1024;
      setIsMobile(mobile);
      if (!mobile) setIsSidebarOpen(true);
      else setIsSidebarOpen(false);
    };

    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        setCommandOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  useEffect(() => {
    const handleNavigate = (e: any) => {
      if (e.detail) setActiveTab(e.detail);
    };
    window.addEventListener("navigate-to-tab", handleNavigate);
    return () => window.removeEventListener("navigate-to-tab", handleNavigate);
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
        .from("profiles")
        .select("*", { count: "exact", head: true })
        .eq("role", "worker")
        .eq("is_verified", false)
        .eq("nursery_id", user.nurseryId);
      setPendingCount(count || 0);
    };
    fetchPending();

    const sub = supabase
      .channel("pending-workers-count")
      .on("postgres_changes", { event: "*", schema: "public", table: "profiles" }, fetchPending)
      .subscribe();

    return () => {
      supabase.removeChannel(sub);
    };
  }, [user.nurseryId]);

  useEffect(() => {
    if (!user.nurseryId) return;
    const fetchAlerts = async () => {
      const { count } = await supabase
        .from("sensor_alerts")
        .select("*", { count: "exact", head: true })
        .eq("acknowledged", false)
        .eq("nursery_id", user.nurseryId);
      setAlertCount(count || 0);
    };
    fetchAlerts();

    const sub = supabase
      .channel("active-alerts-count")
      .on("postgres_changes", { event: "*", schema: "public", table: "sensor_alerts" }, fetchAlerts)
      .subscribe();

    return () => {
      supabase.removeChannel(sub);
    };
  }, [user.nurseryId]);

  const navItems: NavItem[] = useMemo(
    () => [
      { id: "dashboard", label: "Dashboard", icon: LayoutDashboard, roles: ["nursery_owner", "manager"], section: "Overview" },
      { id: "ai", label: "AI Analytics", icon: Activity, roles: ["nursery_owner", "manager", "worker"], section: "Intelligence" },
      { id: "iot", label: "IoT Sensors", icon: Thermometer, roles: ["nursery_owner", "manager"], badge: alertCount > 0 ? alertCount : undefined, section: "Intelligence" },
      { id: "reports", label: "Reports", icon: BarChart3, roles: ["nursery_owner", "manager"], section: "Intelligence" },
      { id: "plants", label: "Plants", icon: Sprout, roles: ["nursery_owner", "manager", "worker"], section: "Operations" },
      { id: "zones", label: "Zones", icon: Layers, roles: ["nursery_owner", "manager"], section: "Operations" },
      { id: "inventory", label: "Inventory", icon: Package, roles: ["nursery_owner", "manager"], section: "Operations" },
      { id: "tasks", label: "Tasks", icon: ClipboardList, roles: ["nursery_owner", "manager", "worker"], section: "Operations" },
      { id: "workers", label: "Workers", icon: Users, roles: ["nursery_owner", "manager"], badge: pendingCount > 0 ? pendingCount : undefined, section: "Operations" },
      { id: "attendance", label: "Attendance", icon: CalendarCheck, roles: ["nursery_owner", "manager", "worker"], section: "Operations" },
      { id: "payroll", label: "Payroll", icon: Wallet, roles: ["nursery_owner", "manager"], section: "Operations" },
      { id: "orders", label: "Orders", icon: ShoppingBag, roles: ["nursery_owner", "manager", "buyer"], section: "Commerce" },
      { id: "invoices", label: "Invoices", icon: Receipt, roles: ["nursery_owner", "manager", "buyer"], section: "Commerce" },
      { id: "customers", label: "Customers", icon: UserCircle, roles: ["nursery_owner", "manager"], section: "Commerce" },
      { id: "suppliers", label: "Suppliers", icon: Truck, roles: ["nursery_owner", "manager"], section: "Commerce" },
      { id: "billing", label: "Billing", icon: CreditCard, roles: ["nursery_owner", "manager"], section: "Workspace" },
      { id: "notifications", label: "Notifications", icon: Bell, roles: ["nursery_owner", "manager", "worker"], section: "Workspace" },
      { id: "profile", label: "My Profile", icon: UserCircle, roles: ["nursery_owner", "manager", "worker", "buyer", "support"], section: "Workspace" },
      { id: "settings", label: "Nursery Settings", icon: Settings, roles: ["nursery_owner", "manager"], section: "Workspace" },
    ],
    [alertCount, pendingCount]
  );

  const filteredNav = useMemo(
    () => navItems.filter((item) => item.roles.includes(user.role)),
    [navItems, user.role]
  );

  const sections: NavItem["section"][] = ["Overview", "Intelligence", "Operations", "Commerce", "Workspace"];

  const commandResults = useMemo(() => {
    const q = commandQuery.trim().toLowerCase();
    if (!q) return filteredNav;
    return filteredNav.filter(
      (item) => item.label.toLowerCase().includes(q) || item.section.toLowerCase().includes(q)
    );
  }, [commandQuery, filteredNav]);

  const activeNavItem = filteredNav.find((item) => item.id === activeTab);

  return (
    <div className="flex h-screen bg-[#09090b] text-zinc-100 overflow-hidden relative font-sans">
      {/* Mobile Sidebar Overlay */}
      {isMobile && isSidebarOpen && (
        <div
          className="fixed inset-0 bg-black/70 backdrop-blur-sm z-40 transition-opacity"
          onClick={() => setIsSidebarOpen(false)}
        />
      )}

      {/* Command Palette Modal (Cmd/Ctrl + K) */}
      {commandOpen && (
        <div
          className="fixed inset-0 z-[120] bg-black/70 backdrop-blur-sm flex items-start justify-center pt-24 px-4"
          onClick={() => setCommandOpen(false)}
        >
          <div
            className="w-full max-w-lg bg-zinc-900 border border-white/10 rounded-2xl shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-3 px-4 py-3.5 border-b border-white/[0.07]">
              <Search className="w-4 h-4 text-zinc-400 shrink-0" />
              <input
                type="text"
                autoFocus
                value={commandQuery}
                onChange={(e) => setCommandQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && commandResults[0]) {
                    setActiveTab(commandResults[0].id);
                    setCommandOpen(false);
                    setCommandQuery("");
                  }
                }}
                placeholder="Jump to module, page, or tool..."
                className="w-full bg-transparent text-sm text-white placeholder:text-zinc-500 focus:outline-none"
              />
              <kbd className="text-[10px] font-mono text-zinc-400 bg-zinc-800 px-1.5 py-0.5 rounded border border-white/10">
                ESC
              </kbd>
            </div>
            <div className="max-h-72 overflow-y-auto p-2 space-y-0.5 custom-scrollbar">
              {commandResults.length === 0 ? (
                <p className="text-xs text-zinc-500 text-center py-8">No matching workspace modules.</p>
              ) : (
                commandResults.map((item) => (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveTab(item.id);
                      setCommandOpen(false);
                      setCommandQuery("");
                    }}
                    className={cn(
                      "w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-left text-sm transition-colors",
                      activeTab === item.id
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "text-zinc-300 hover:bg-white/5 hover:text-white"
                    )}
                  >
                    <span className="flex items-center gap-3">
                      <item.icon className="w-4 h-4 text-zinc-400" />
                      <span className="font-medium">{item.label}</span>
                    </span>
                    <span className="flex items-center gap-2 text-[11px] text-zinc-500">
                      <span>{item.section}</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {/* Sidebar */}
      <aside
        className={cn(
          "bg-[#0c0c0f] text-zinc-50 transition-all duration-200 flex flex-col z-50 border-r border-white/[0.06]",
          isMobile
            ? cn("fixed inset-y-0 left-0 shadow-2xl", isSidebarOpen ? "translate-x-0 w-72" : "-translate-x-full w-72")
            : cn("relative", isSidebarOpen ? "w-64" : "w-[72px]")
        )}
      >
        <div className="h-16 px-4 flex items-center justify-between border-b border-white/[0.06] shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 bg-emerald-600 rounded-xl flex items-center justify-center shadow-lg shadow-emerald-950/50 shrink-0">
              <Sprout className="w-5 h-5 text-white" />
            </div>
            {(isSidebarOpen || isMobile) && (
              <div className="flex flex-col min-w-0">
                <span className="font-bold text-base tracking-tight text-white leading-none">PlantIQ</span>
                <span className="text-[11px] font-medium text-emerald-400 mt-1 truncate">
                  {user.nurseryId ? `Nursery • ${user.nurseryId.slice(0, 8)}` : "Nursery OS"}
                </span>
              </div>
            )}
          </div>
          {isMobile && (
            <button onClick={() => setIsSidebarOpen(false)} className="p-1.5 hover:bg-zinc-800 rounded-lg transition-colors">
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        <nav className="flex-1 px-3 py-4 space-y-5 overflow-y-auto custom-scrollbar">
          {sections.map((section) => {
            const sectionItems = filteredNav.filter((item) => item.section === section);
            if (sectionItems.length === 0) return null;
            return (
              <div key={section} className="space-y-1">
                {(isSidebarOpen || isMobile) && (
                  <p className="px-3 text-[10px] font-semibold uppercase tracking-[0.14em] text-zinc-500 mb-1.5">
                    {section}
                  </p>
                )}
                {sectionItems.map((item) => {
                  const isActive = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => {
                        setActiveTab(item.id);
                        if (isMobile) setIsSidebarOpen(false);
                      }}
                      title={!isSidebarOpen && !isMobile ? item.label : undefined}
                      className={cn(
                        "w-full flex items-center gap-3 px-3 py-2 rounded-xl transition-all group relative text-sm",
                        isActive
                          ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/25 shadow-sm"
                          : "text-zinc-400 hover:bg-white/[0.04] hover:text-zinc-100 border border-transparent"
                      )}
                    >
                      <item.icon
                        className={cn(
                          "w-4 h-4 shrink-0 transition-colors",
                          isActive ? "text-emerald-400" : "text-zinc-500 group-hover:text-zinc-200"
                        )}
                      />
                      {(isSidebarOpen || isMobile) && (
                        <span className="font-medium whitespace-nowrap truncate">{item.label}</span>
                      )}
                      {item.badge && (
                        <span
                          className={cn(
                            "bg-red-500 text-white text-[10px] font-bold rounded-full flex items-center justify-center",
                            isSidebarOpen || isMobile ? "ml-auto min-w-[20px] h-5 px-1.5" : "absolute right-1.5 top-1.5 w-4 h-4"
                          )}
                        >
                          {item.badge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            );
          })}
        </nav>

        <div className="p-3 border-t border-white/[0.06] bg-zinc-950/60">
          <button
            onClick={() => logout()}
            className="flex items-center gap-3 px-3 py-2 w-full rounded-xl hover:bg-red-500/10 text-zinc-400 hover:text-red-400 transition-all text-sm"
          >
            <LogOut className="w-4 h-4 shrink-0" />
            {(isSidebarOpen || isMobile) && <span className="font-medium">Sign out</span>}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col overflow-hidden w-full">
        {/* Header */}
        <header className="h-16 bg-[#0c0c0f]/85 backdrop-blur-xl border-b border-white/[0.06] px-4 md:px-6 flex items-center justify-between shrink-0 z-30">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setIsSidebarOpen(!isSidebarOpen)}
              className="p-2 hover:bg-white/[0.06] rounded-lg text-zinc-400 hover:text-white transition-colors"
              aria-label="Toggle sidebar"
            >
              {isMobile ? (
                <Menu className="w-5 h-5" />
              ) : isSidebarOpen ? (
                <PanelLeftClose className="w-4 h-4" />
              ) : (
                <PanelLeftOpen className="w-4 h-4" />
              )}
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-zinc-500 hidden sm:inline">
                {activeNavItem?.section || "Workspace"}
              </span>
              <span className="text-zinc-700 hidden sm:inline">/</span>
              <h1 className="font-semibold text-white capitalize truncate">
                {activeNavItem?.label || activeTab.replace("-", " ")}
              </h1>
            </div>
          </div>

          <div className="flex items-center gap-2 md:gap-3">
            <button
              onClick={() => setCommandOpen(true)}
              className="hidden md:flex items-center justify-between gap-6 px-3 py-1.5 bg-zinc-900 border border-white/[0.08] hover:border-white/15 rounded-xl text-xs text-zinc-400 hover:text-zinc-200 transition-all min-w-[220px]"
            >
              <span className="flex items-center gap-2">
                <Search className="w-3.5 h-3.5 text-zinc-500" />
                <span>Quick jump...</span>
              </span>
              <kbd className="inline-flex items-center gap-0.5 text-[10px] font-mono bg-zinc-800 px-1.5 py-0.5 rounded border border-white/10 text-zinc-400">
                <Command className="w-2.5 h-2.5" />K
              </kbd>
            </button>

            <button
              onClick={() => setActiveTab("notifications")}
              className="p-2 hover:bg-white/[0.06] rounded-lg text-zinc-400 hover:text-white relative transition-colors"
              aria-label="Notifications"
            >
              <Bell className="w-4 h-4" />
              {alertCount > 0 && (
                <span className="absolute top-1.5 right-1.5 w-2 h-2 bg-emerald-500 rounded-full ring-2 ring-[#0c0c0f]" />
              )}
            </button>

            <button
              onClick={() => window.dispatchEvent(new CustomEvent("toggle-advisor-chat"))}
              className="p-2 hover:bg-white/[0.06] rounded-lg text-zinc-400 hover:text-emerald-400 hidden sm:flex transition-colors"
              aria-label="Open PlantIQ Advisor"
              title="Open PlantIQ Advisor"
            >
              <MessageSquare className="w-4 h-4" />
            </button>

            <button
              onClick={() => setActiveTab("profile")}
              className="flex items-center gap-2.5 pl-2.5 ml-1 border-l border-white/[0.07] hover:bg-white/[0.04] py-1 px-2 rounded-xl transition-all group"
            >
              <div className="text-right hidden sm:block">
                <p className="text-xs font-semibold text-white leading-none group-hover:text-emerald-400 transition-colors truncate max-w-[120px]">
                  {user.fullName}
                </p>
                <p className="text-[10px] text-zinc-500 mt-1 capitalize">
                  {user.role.replace("_", " ")}
                </p>
              </div>
              <div className="w-8 h-8 rounded-lg bg-emerald-600/90 flex items-center justify-center text-white text-xs font-bold border border-emerald-400/20 shrink-0 overflow-hidden">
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
        <div className="flex-1 overflow-y-auto p-4 md:p-6 lg:p-8 bg-[#09090b] custom-scrollbar">
          <div className="max-w-7xl mx-auto">
            {!user.nurseryId && activeTab !== "settings" && activeTab !== "profile" && (
              <div className="mb-6 p-5 bg-amber-500/10 border border-amber-500/25 rounded-2xl flex flex-wrap items-center gap-4">
                <div className="w-10 h-10 bg-amber-500/15 rounded-xl flex items-center justify-center text-amber-400 shrink-0 border border-amber-500/20">
                  <Building2 className="w-5 h-5" />
                </div>
                <div className="flex-1 min-w-[200px]">
                  <h3 className="font-semibold text-white text-sm">Nursery Setup Required</h3>
                  <p className="text-xs text-zinc-400 mt-0.5">
                    Create or link a nursery workspace to unlock plant tracking, IoT telemetry, and AI diagnostics.
                  </p>
                </div>
                <button
                  onClick={() => setActiveTab("settings")}
                  className="px-4 py-2 bg-amber-500 text-black rounded-xl font-semibold hover:bg-amber-400 transition-all text-xs"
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
