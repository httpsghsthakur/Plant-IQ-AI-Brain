import React, { Suspense, lazy, useState, useEffect } from "react";
import { 
  TrendingUp, 
  TrendingDown, 
  Sprout, 
  Users, 
  Package, 
  AlertCircle,
  ChevronRight,
  ArrowUpRight,
  Calendar,
  Clock,
  CheckCircle2,
  Activity,
  X,
  Sparkles,
  MessageSquare,
  Zap,
  Shield,
  BarChart3
} from "lucide-react";
import { 
  AreaChart, 
  Area, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  BarChart,
  Bar,
  Cell
} from "recharts";
import { UserProfile, Order, Worker, Plant, AIAnalysis } from "../types";
import { cn, formatDate } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { supabase } from "../lib/supabase";
import NurseryActionFeed from "../components/tracking/NurseryActionFeed";
import { aiBrainEndpoints } from "../services/aiBrainApi";

const WeatherForecast = lazy(() => import("../components/dashboard/WeatherForecast"));

const fallbackChartData = [
  { name: "Jan", revenue: 4000, plants: 2400 },
  { name: "Feb", revenue: 3000, plants: 1398 },
  { name: "Mar", revenue: 2000, plants: 9800 },
  { name: "Apr", revenue: 2780, plants: 3908 },
  { name: "May", revenue: 1890, plants: 4800 },
  { name: "Jun", revenue: 2390, plants: 3800 },
  { name: "Jul", revenue: 3490, plants: 4300 },
];

export default function Dashboard({ user, setActiveTab }: { user: UserProfile, setActiveTab?: (tab: string) => void }) {
  const [stats, setStats] = useState({
    totalPlants: 0,
    activeWorkers: 0,
    totalRevenue: 0,
    pendingOrders: 0,
    pendingWorkers: 0
  });
  const [recentActivities, setRecentActivities] = useState<any[]>([]);
  const [recentPlants, setRecentPlants] = useState<Plant[]>([]);
  const [revenueData, setRevenueData] = useState<any[]>([]);
  const [plantDistribution, setPlantDistribution] = useState<any[]>([]);
  const [aiInsights, setAiInsights] = useState<AIAnalysis[]>([]);
  const [activeAlerts, setActiveAlerts] = useState<any[]>([]);
  const [wellnessScore, setWellnessScore] = useState<number | null>(null);
  const [urgentCareCount, setUrgentCareCount] = useState(0);
  const [loading, setLoading] = useState(true);
  const [toast, setToast] = useState<{ show: boolean; message: string; type: "success" | "error" }>({
    show: false,
    message: "",
    type: "success",
  });

  const showToast = (message: string, type: "success" | "error" = "success") => {
    setToast({ show: true, message, type });
    setTimeout(() => setToast({ show: false, message: "", type: "success" }), 3000);
  };

  useEffect(() => {
    const isSuperAdmin = user.role === "super_admin";
    if (!user.nurseryId && !isSuperAdmin) {
      setLoading(false);
      return;
    }

    const fetchData = async () => {
      try {
        // Fetch Plants Count
        let plantsQuery = supabase.from('plants').select('*', { count: 'exact', head: true });
        if (!isSuperAdmin) {
          plantsQuery = plantsQuery.eq('nursery_id', user.nurseryId);
        }
        const { count: plantsCount } = await plantsQuery;

        // Fetch Workers Count
        let workersQuery = supabase.from('workers').select('*', { count: 'exact', head: true }).eq('status', 'active');
        if (!isSuperAdmin) {
          workersQuery = workersQuery.eq('nursery_id', user.nurseryId);
        }
        const { count: workersCount } = await workersQuery;

        // Fetch Pending Workers Count
        let pendingWorkersQuery = supabase.from('profiles').select('*', { count: 'exact', head: true }).eq('role', 'worker').eq('is_verified', false);
        if (!isSuperAdmin) {
          pendingWorkersQuery = pendingWorkersQuery.eq('nursery_id', user.nurseryId);
        }
        const { count: pendingWorkersCount } = await pendingWorkersQuery;

        // Fetch Plants for Distribution
        let distributionQuery = supabase.from('plants').select('variety_name, variety_id');
        if (!isSuperAdmin) {
          distributionQuery = distributionQuery.eq('nursery_id', user.nurseryId);
        }
        const { data: plantsData } = await distributionQuery;

        if (plantsData) {
          const counts: Record<string, number> = {};
          plantsData.forEach(p => {
            const name = p.variety_name || "Unknown Variety";
            counts[name] = (counts[name] || 0) + 1;
          });

          const distribution = Object.entries(counts)
            .map(([name, count]) => ({ name, plants: count }))
            .sort((a, b) => b.plants - a.plants)
            .slice(0, 7);
          
          setPlantDistribution(distribution);
        }

        // Fetch Active Alerts
        let alertsQuery = supabase
          .from('sensor_alerts')
          .select('*, iot_sensors!inner(nursery_id, deviceId, locationDescription)')
          .eq('acknowledged', false)
          .order('created_at', { ascending: false })
          .limit(5);
        
        if (!isSuperAdmin && user.nurseryId) {
          alertsQuery = alertsQuery.eq('iot_sensors.nursery_id', user.nurseryId);
        }
        const { data: alertsData } = await alertsQuery;
        if (alertsData) {
          setActiveAlerts(alertsData.map(a => ({
            ...a,
            sensorName: a.iot_sensors?.locationDescription || a.iot_sensors?.deviceId || 'Unknown Sensor'
          })));
        }

        // Fetch Invoices for Revenue and Chart
        let invoicesQuery = supabase.from('invoices').select('*');
        if (!isSuperAdmin) {
          invoicesQuery = invoicesQuery.eq('nursery_id', user.nurseryId);
        }
        const { data: invoicesData } = await invoicesQuery;

        let totalRevenue = 0;
        const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        const currentYear = new Date().getFullYear();
        const monthlyRevenue = months.map(m => ({ name: m, revenue: 0 }));

        if (invoicesData) {
          invoicesData.forEach(inv => {
            if (inv.status === 'paid') {
              totalRevenue += inv.total_amount;
              const date = new Date(inv.created_at);
              if (date.getFullYear() === currentYear) {
                monthlyRevenue[date.getMonth()].revenue += inv.total_amount;
              }
            }
          });
          setRevenueData(monthlyRevenue.slice(0, new Date().getMonth() + 1));
        }

        // Fetch Orders for Recent Activities and Pending Stats
        let ordersQuery = supabase.from('orders').select('*');
        if (!isSuperAdmin) {
          ordersQuery = ordersQuery.eq('nursery_id', user.nurseryId);
        }
        const { data: ordersData } = await ordersQuery;

        if (ordersData) {
          const orders = ordersData.map(o => ({
            id: o.id,
            orderNumber: o.order_number,
            nurseryId: o.nursery_id,
            customerId: o.customer_id,
            buyerName: o.buyer_name,
            items: o.items,
            totalAmount: o.total_amount,
            status: o.status,
            paymentStatus: o.payment_status,
            createdAt: o.created_at
          })) as Order[];
          
          const pending = orders.filter(o => o.status === "pending").length;
          
          const recentOrders = orders
            .sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime())
            .slice(0, 4);

          setRecentActivities(recentOrders.map(o => ({
            id: o.id,
            type: "order",
            title: "New Order Received",
            desc: `Order from ${o.buyerName} for ₹${o.totalAmount.toLocaleString()}`,
            time: "Recently",
            status: o.status === "pending" ? "warning" : "success"
          })));

          // Fetch AI Insights
          const { data: insights } = await supabase
            .from('ai_analyses')
            .select('*')
            .order('created_at', { ascending: false })
            .limit(3);
          
          if (insights) {
            setAiInsights(insights.map(i => ({
              id: i.id,
              plantId: i.plant_id,
              healthStatus: i.health_status,
              detectedIssues: i.detected_issues,
              recommendations: i.recommendations,
              environmentalData: i.environmental_data,
              rawResponse: i.raw_response,
              performedBy: i.performed_by,
              createdAt: i.created_at
            })));
          }

          // Fetch Live AI Brain Dashboard Data
          try {
            const aiRes = await aiBrainEndpoints.dashboard();
            setWellnessScore(aiRes.data?.nursery_wellness_score ?? null);
            setUrgentCareCount(aiRes.data?.urgent_care_alerts?.length ?? 0);
          } catch (e) {
            console.warn("AI Brain data unavailable on dashboard", e);
          }

          setStats({
            totalPlants: plantsCount || 0,
            activeWorkers: workersCount || 0,
            totalRevenue: totalRevenue,
            pendingOrders: pending,
            pendingWorkers: pendingWorkersCount || 0
          });

          // Fetch Recent Plants
          let recentPlantsQuery = supabase
            .from('plants')
            .select(`
              *,
              varieties:plant_varieties (name),
              zones (name)
            `)
            .order('created_at', { ascending: false })
            .limit(5);

          if (!isSuperAdmin) {
            recentPlantsQuery = recentPlantsQuery.eq('nursery_id', user.nurseryId);
          }

          const { data: recentPlantsData } = await recentPlantsQuery;
          if (recentPlantsData) {
            setRecentPlants(recentPlantsData.map(p => ({
              id: p.id,
              nurseryId: p.nursery_id,
              plantCode: p.plant_code,
              varietyName: p.varieties?.name,
              health: p.current_health,
              stage: p.stage,
              zoneName: p.zones?.name,
              createdAt: p.created_at
            })));
          }
        }
      } catch (error) {
        console.error('Error fetching dashboard data:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();

    // Set up real-time subscriptions with precise filters for this nursery
    const plantsSubscription = supabase
      .channel('plants-changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'plants',
        filter: `nursery_id=eq.${user.nurseryId}`
      }, fetchData)
      .subscribe();

    const ordersSubscription = supabase
      .channel('orders-changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'orders',
        filter: `nursery_id=eq.${user.nurseryId}`
      }, fetchData)
      .subscribe();

    const invoicesSubscription = supabase
      .channel('invoices-changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'invoices',
        filter: `nursery_id=eq.${user.nurseryId}`
      }, fetchData)
      .subscribe();

    const alertsSubscription = supabase
      .channel('alerts-changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'sensor_alerts'
        // Filter for alerts would depend on iot_sensors relationship, 
        // triggering on all is safer but fetchData handles the specific nursery filter.
      }, fetchData)
      .subscribe();

    return () => {
      supabase.removeChannel(plantsSubscription);
      supabase.removeChannel(ordersSubscription);
      supabase.removeChannel(invoicesSubscription);
      supabase.removeChannel(alertsSubscription);
    };
  }, [user.nurseryId, user.role]);

  const statCards = [
    { label: "Total Plants", value: stats.totalPlants.toLocaleString(), change: "+12%", icon: Sprout, color: "emerald" },
    { label: "Active Workers", value: stats.activeWorkers.toString(), change: "+2", icon: Users, color: "blue" },
    { label: "Total Revenue", value: `₹${(stats.totalRevenue / 100000).toFixed(1)}L`, change: "+18%", icon: TrendingUp, color: "amber" },
    { label: "Pending Orders", value: stats.pendingOrders.toString(), change: "-4", icon: Package, color: "purple" },
  ];

  const colorMap: Record<string, { bg: string; text: string; glow: string; border: string }> = {
    emerald: { bg: "bg-emerald-500/10", text: "text-emerald-400", glow: "shadow-emerald-500/20", border: "border-emerald-500/20" },
    blue: { bg: "bg-blue-500/10", text: "text-blue-400", glow: "shadow-blue-500/20", border: "border-blue-500/20" },
    amber: { bg: "bg-amber-500/10", text: "text-amber-400", glow: "shadow-amber-500/20", border: "border-amber-500/20" },
    purple: { bg: "bg-purple-500/10", text: "text-purple-400", glow: "shadow-purple-500/20", border: "border-purple-500/20" },
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto font-sans">
      {/* Welcome Section */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
        <div>
          <h2 className="text-3xl md:text-4xl font-bold text-white font-serif">Welcome back, {user.fullName.split(" ")[0]}!</h2>
          <p className="text-zinc-500 mt-2 font-medium">Here's what's happening at your nursery today.</p>
        </div>
        <div className="flex flex-col sm:flex-row items-start sm:items-center gap-3">
          {user.nurseryId && (
            <div className="bg-primary-600/20 px-6 py-3 rounded-2xl border border-primary-500/30 flex flex-col gap-1 text-white glow-emerald">
              <span className="text-[10px] font-black uppercase tracking-[0.2em] text-primary-400 leading-none">Nursery ID</span>
              <span className="font-mono text-sm font-bold tracking-wider text-primary-300">{user.nurseryId}</span>
            </div>
          )}
          <div className="bg-white/5 px-6 py-3 rounded-2xl border border-white/10 flex items-center gap-3 text-sm font-bold text-zinc-400 backdrop-blur-xl">
            <Calendar className="w-4 h-4 text-primary-500" />
            {formatDate(new Date().toISOString())}
          </div>
        </div>
      </div>

      {/* Pending Approvals Alert */}
      {stats.pendingWorkers > 0 && (
        <motion.div 
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          className="bg-amber-500/5 border border-amber-500/20 p-6 rounded-[2.5rem] flex flex-col sm:flex-row items-center justify-between gap-4 glow-amber"
        >
          <div className="flex items-center gap-4 text-center sm:text-left">
            <div className="w-12 h-12 bg-amber-500/10 rounded-2xl flex items-center justify-center shrink-0 border border-amber-500/20">
              <Users className="w-6 h-6 text-amber-400" />
            </div>
            <div>
              <h4 className="text-lg font-bold text-white">{stats.pendingWorkers} Worker{stats.pendingWorkers > 1 ? 's' : ''} Awaiting Approval</h4>
              <p className="text-zinc-500 text-sm font-medium">Verify your new staff members to grant them access to the portal.</p>
            </div>
          </div>
          <button 
            onClick={() => setActiveTab ? setActiveTab('workers') : window.location.href = '/workers'}
            className="bg-amber-500 hover:bg-amber-400 text-black px-8 py-3 rounded-2xl font-bold text-sm shadow-lg shadow-amber-500/20 transition-all flex items-center gap-2 whitespace-nowrap"
          >
            Review Requests <ChevronRight className="w-4 h-4" />
          </button>
        </motion.div>
      )}

      {/* Active Sensor Alerts */}
      {activeAlerts.length > 0 && (
        <motion.div 
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          className="bg-red-500/5 border border-red-500/20 p-6 rounded-[2.5rem] flex flex-col sm:flex-row items-center justify-between gap-4 glow-red"
        >
          <div className="flex items-center gap-4 text-center sm:text-left">
            <div className="w-12 h-12 bg-red-500/10 rounded-2xl flex items-center justify-center shrink-0 border border-red-500/20">
              <AlertCircle className="w-6 h-6 text-red-400" />
            </div>
            <div>
              <h4 className="text-lg font-bold text-white">{activeAlerts.length} Active Sensor Alert{activeAlerts.length > 1 ? 's' : ''}</h4>
              <p className="text-zinc-500 text-sm font-medium">Critical environmental conditions detected in your nursery zones.</p>
            </div>
          </div>
          <button 
            onClick={() => setActiveTab ? setActiveTab('iot') : window.location.href = '/iot'}
            className="bg-red-500 hover:bg-red-400 text-white px-8 py-3 rounded-2xl font-bold text-sm shadow-lg shadow-red-500/20 transition-all flex items-center gap-2 whitespace-nowrap"
          >
            Monitor Sensors <ChevronRight className="w-4 h-4" />
          </button>
        </motion.div>
      )}

      {/* Live AI Wellness Banner */}
      {wellnessScore !== null && (
        <motion.div 
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="bg-black/40 border border-primary-500/30 p-6 rounded-[2.5rem] flex flex-col sm:flex-row items-center justify-between gap-4 shadow-2xl relative overflow-hidden backdrop-blur-xl"
        >
          <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_right,_rgba(16,185,129,0.12),_transparent_50%)]" />
          <div className="absolute inset-0 bg-[linear-gradient(to_right,#ffffff02_1px,transparent_1px),linear-gradient(to_bottom,#ffffff02_1px,transparent_1px)] bg-[size:32px_32px]" />
          <div className="flex items-center gap-4 text-center sm:text-left relative z-10">
            <div className="w-14 h-14 bg-primary-500/10 rounded-2xl flex items-center justify-center shrink-0 border border-primary-500/20 glow-emerald">
              <Sparkles className="w-7 h-7 text-primary-400" />
            </div>
            <div>
              <h4 className="text-lg font-bold text-white">Nursery Wellness: {Math.round(wellnessScore)}%</h4>
              <p className="text-zinc-500 text-sm font-medium">Your AI Advisor reports optimal conditions across all walnut zones.</p>
            </div>
          </div>
          <div className="flex items-center gap-3 relative z-10">
            {urgentCareCount > 0 && (
               <div className="px-4 py-1.5 bg-red-500/15 text-red-400 rounded-full text-xs font-black uppercase tracking-widest border border-red-500/30 animate-pulse">
                  {urgentCareCount} Urgent Tasks
               </div>
            )}
            <button 
              onClick={() => setActiveTab ? setActiveTab('ai') : window.location.href = '/ai'}
              className="bg-white/10 hover:bg-white/15 text-white px-8 py-3 rounded-2xl font-bold text-sm border border-white/10 backdrop-blur-md transition-all flex items-center gap-2"
            >
              Analyze Plan <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </motion.div>
      )}

      <Suspense
        fallback={
          <div className="bg-white/5 p-8 md:p-10 rounded-[3rem] border border-white/10 animate-pulse backdrop-blur-xl">
            <div className="h-6 w-48 bg-white/10 rounded-full mb-6" />
            <div className="grid grid-cols-1 xl:grid-cols-[1fr_2fr] gap-6">
              <div className="h-56 rounded-[2rem] bg-white/5" />
              <div className="h-56 rounded-[2rem] bg-white/5" />
            </div>
          </div>
        }
      >
        <WeatherForecast user={user} />
      </Suspense>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
        {statCards.map((stat, i) => {
          const colors = colorMap[stat.color] || colorMap.emerald;
          return (
            <motion.div 
              key={stat.label}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.1 }}
              className={cn(
                "relative overflow-hidden rounded-[2.5rem] border p-7 backdrop-blur-xl transition-all group hover:scale-[1.02]",
                "bg-white/[0.03]",
                colors.border
              )}
            >
              <div className={cn("absolute -top-8 -right-8 w-24 h-24 rounded-full blur-[60px] opacity-40 group-hover:opacity-70 transition-opacity", colors.bg)} />
              <div className="relative z-10">
                <div className="flex items-center justify-between mb-6">
                  <div className={cn("p-4 rounded-2xl border", colors.bg, colors.border)}>
                    <stat.icon className={cn("w-6 h-6", colors.text)} />
                  </div>
                  <div className={cn(
                    "flex items-center gap-1 text-[10px] font-black px-2.5 py-1 rounded-lg uppercase tracking-wider",
                    stat.change.startsWith("+") ? "text-emerald-400 bg-emerald-500/10" : "text-red-400 bg-red-500/10"
                  )}>
                    {stat.change.startsWith("+") ? <TrendingUp className="w-3 h-3" /> : <TrendingDown className="w-3 h-3" />}
                    {stat.change}
                  </div>
                </div>
                <p className="text-zinc-500 text-[10px] font-black uppercase tracking-[0.2em]">{stat.label}</p>
                <h3 className="text-3xl font-bold text-white mt-2 font-serif">{stat.value}</h3>
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        <div className="lg:col-span-2 bg-white/[0.03] p-8 md:p-10 rounded-[3rem] border border-white/10 backdrop-blur-xl card-shadow">
          <div className="flex items-center justify-between mb-10">
            <div>
              <h3 className="text-2xl font-bold text-white font-serif">Revenue Overview</h3>
              <p className="text-sm text-zinc-500 mt-1 font-medium">Monthly revenue trends for {new Date().getFullYear()}</p>
            </div>
            <button 
              onClick={() => showToast("Redirecting to reports...", "success")}
              className="text-primary-400 font-bold text-sm flex items-center gap-2 hover:translate-x-1 transition-transform"
            >
              View Report <ArrowUpRight className="w-4 h-4" />
            </button>
          </div>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={revenueData.length > 0 ? revenueData : fallbackChartData}>
                <defs>
                  <linearGradient id="colorRevenue" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.25}/>
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{fill: '#71717a', fontSize: 11, fontWeight: 600}} dy={15} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#71717a', fontSize: 11, fontWeight: 600}} />
                <Tooltip 
                  contentStyle={{borderRadius: '16px', border: '1px solid rgba(255,255,255,0.1)', boxShadow: '0 20px 50px rgba(0,0,0,0.5)', padding: '12px 16px', backgroundColor: 'rgba(0,0,0,0.85)', backdropFilter: 'blur(20px)'}}
                  itemStyle={{fontWeight: 700, fontSize: '12px', color: '#10b981'}}
                  labelStyle={{fontWeight: 800, color: '#ffffff', marginBottom: '4px'}}
                />
                <Area type="monotone" dataKey="revenue" stroke="#10b981" strokeWidth={3} fillOpacity={1} fill="url(#colorRevenue)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white/[0.03] p-8 md:p-10 rounded-[3rem] border border-white/10 backdrop-blur-xl card-shadow">
          <h3 className="text-2xl font-bold text-white mb-8 font-serif">Recent Activities</h3>
          <div className="space-y-8">
            {recentActivities.length > 0 ? recentActivities.map((activity) => (
              <div key={activity.id} className="flex gap-5 group cursor-pointer">
                <div className={cn(
                  "w-12 h-12 rounded-2xl flex items-center justify-center shrink-0 transition-all group-hover:scale-110 border",
                  activity.status === "success" ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" :
                  activity.status === "warning" ? "bg-amber-500/10 text-amber-400 border-amber-500/20" :
                  "bg-blue-500/10 text-blue-400 border-blue-500/20"
                )}>
                  {activity.type === "plant" && <Sprout className="w-6 h-6" />}
                  {activity.type === "worker" && <Users className="w-6 h-6" />}
                  {activity.type === "iot" && <AlertCircle className="w-6 h-6" />}
                  {activity.type === "order" && <Package className="w-6 h-6" />}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-sm font-bold text-white truncate group-hover:text-primary-400 transition-colors">{activity.title}</p>
                    <span className="text-[10px] font-black text-zinc-600 uppercase tracking-widest">{activity.time}</span>
                  </div>
                  <p className="text-xs text-zinc-500 line-clamp-2 mt-1.5 font-medium leading-relaxed">{activity.desc}</p>
                </div>
              </div>
            )) : (
              <div className="text-center py-16 text-zinc-600">
                <Clock className="w-16 h-16 mx-auto mb-6 opacity-20" />
                <p className="text-[10px] font-black uppercase tracking-[0.3em]">No recent activity</p>
              </div>
            )}
          </div>
          <button 
            onClick={() => showToast("Activity log feature coming soon", "success")}
            className="w-full mt-10 py-4 bg-white/5 hover:bg-white/10 text-zinc-400 font-bold text-xs rounded-2xl transition-all flex items-center justify-center gap-3 uppercase tracking-widest border border-white/5"
          >
            View All Activity
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {user.nurseryId ? (
        <NurseryActionFeed nurseryId={user.nurseryId} title="Owner Live Feed" />
      ) : null}

      {/* Bottom Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        <div className="bg-white/[0.03] p-8 md:p-10 rounded-[3rem] border border-white/10 backdrop-blur-xl card-shadow">
          <h3 className="text-2xl font-bold text-white mb-8 font-serif">Recent Plants</h3>
          <div className="space-y-6">
            {recentPlants.length > 0 ? recentPlants.map((plant) => (
              <div 
                key={plant.id} 
                onClick={() => setActiveTab?.('inventory')}
                className="flex items-center gap-4 p-4 rounded-2xl hover:bg-white/5 transition-all cursor-pointer group border border-transparent hover:border-white/10"
              >
                <div className={cn(
                  "w-12 h-12 rounded-xl flex items-center justify-center shrink-0 border",
                  plant.health === 'healthy' ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" : "bg-amber-500/10 text-amber-400 border-amber-500/20"
                )}>
                  <Sprout className="w-6 h-6" />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between">
                    <p className="font-bold text-white group-hover:text-primary-400 transition-colors truncate">{plant.plantCode}</p>
                    <span className="text-[10px] font-black uppercase tracking-widest text-zinc-500">
                      {plant.stage}
                    </span>
                  </div>
                  <p className="text-xs text-zinc-500 font-medium truncate">{plant.varietyName || "Suneel S1 Walnut"}</p>
                </div>
              </div>
            )) : (
              <div className="text-center py-12 text-zinc-600">
                <Sprout className="w-12 h-12 mx-auto mb-4 opacity-20" />
                <p className="text-[10px] font-black uppercase tracking-widest">No plants registered yet</p>
              </div>
            )}
          </div>
          <button 
            onClick={() => setActiveTab?.('inventory')}
            className="w-full mt-6 py-4 bg-white/5 hover:bg-white/10 text-zinc-400 font-bold text-xs rounded-2xl transition-all flex items-center justify-center gap-2 uppercase tracking-widest border border-white/5"
          >
            Manage Inventory <ChevronRight className="w-4 h-4" />
          </button>
        </div>

        <div className="bg-white/[0.03] p-8 md:p-10 rounded-[3rem] border border-white/10 backdrop-blur-xl card-shadow">
          <h3 className="text-2xl font-bold text-white mb-10 font-serif">Distribution</h3>
          <div className="h-[280px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={plantDistribution.length > 0 ? plantDistribution : fallbackChartData}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{fill: '#71717a', fontSize: 11, fontWeight: 600}} dy={15} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#71717a', fontSize: 11, fontWeight: 600}} />
                <Tooltip 
                  cursor={{fill: 'rgba(255,255,255,0.03)', radius: 12}}
                  contentStyle={{borderRadius: '16px', border: '1px solid rgba(255,255,255,0.1)', boxShadow: '0 20px 50px rgba(0,0,0,0.5)', padding: '12px 16px', backgroundColor: 'rgba(0,0,0,0.85)'}}
                  itemStyle={{color: '#10b981'}}
                />
                <Bar dataKey="plants" fill="#10b981" radius={[8, 8, 0, 0]} barSize={40}>
                  {(plantDistribution.length > 0 ? plantDistribution : fallbackChartData).map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={index % 2 === 0 ? '#059669' : '#10b981'} className="hover:opacity-80 transition-opacity" />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="relative overflow-hidden rounded-[3rem] border border-primary-500/20 bg-black/40 backdrop-blur-xl p-8 md:p-10 text-white shadow-2xl flex flex-col justify-between glow-emerald">
          <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_right,_rgba(16,185,129,0.1),_transparent_60%)]" />
          <div className="absolute inset-0 bg-[linear-gradient(to_right,#ffffff02_1px,transparent_1px),linear-gradient(to_bottom,#ffffff02_1px,transparent_1px)] bg-[size:24px_24px]" />
          <div className="relative z-10">
            <div className="flex items-center gap-3 mb-6">
              <div className="p-3 bg-primary-500/10 backdrop-blur-md rounded-2xl border border-primary-500/20">
                <Sparkles className="w-6 h-6 text-primary-400" />
              </div>
              <span className="text-[10px] font-black uppercase tracking-[0.3em] text-primary-400">AI Intelligence</span>
            </div>
            <h3 className="text-3xl font-bold mb-6 font-serif">Latest Insights</h3>
            
            <div className="space-y-4">
              {aiInsights.slice(0, 2).map((insight) => (
                <div key={insight.id} className="p-4 bg-white/5 backdrop-blur-sm rounded-2xl border border-white/10">
                  <p className="text-sm font-bold text-white mb-1 line-clamp-1">{insight.detectedIssues}</p>
                  <p className="text-xs text-zinc-500 line-clamp-1 italic">"{insight.recommendations}"</p>
                </div>
              ))}
            </div>
          </div>
          <button 
            onClick={() => setActiveTab?.('ai')}
            className="relative z-10 mt-8 bg-primary-600 text-white py-4 rounded-2xl font-bold shadow-xl shadow-primary-600/20 hover:bg-primary-500 transition-all flex items-center justify-center gap-3"
          >
            <MessageSquare className="w-5 h-5" />
            AI Reports
          </button>
        </div>
      </div>

      {/* Toast Notification */}
      <AnimatePresence>
        {toast.show && (
          <motion.div
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 50 }}
            className={cn(
              "fixed bottom-8 right-8 px-6 py-4 rounded-2xl shadow-2xl flex items-center gap-3 z-50 border backdrop-blur-xl",
              toast.type === "success" ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/30" : "bg-red-500/20 text-red-300 border-red-500/30"
            )}
          >
            {toast.type === "success" ? <CheckCircle2 className="w-5 h-5" /> : <X className="w-5 h-5" />}
            <span className="font-bold">{toast.message}</span>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
