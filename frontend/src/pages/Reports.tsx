import React, { useState, useEffect } from "react";
import { 
  BarChart3, 
  TrendingUp, 
  TrendingDown, 
  Calendar, 
  Download, 
  Filter, 
  PieChart, 
  Activity,
  ArrowUpRight,
  ArrowDownRight,
  ChevronDown
} from "lucide-react";
import { UserProfile, Order, Plant } from "../types";
import { cn } from "../lib/utils";
import { motion } from "motion/react";
import { supabase } from "../lib/supabase";
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  LineChart, 
  Line,
  AreaChart,
  Area,
  Cell,
  PieChart as RePieChart,
  Pie
} from "recharts";

const data = [
  { name: 'Jan', sales: 4000, plants: 2400 },
  { name: 'Feb', sales: 3000, plants: 1398 },
  { name: 'Mar', sales: 2000, plants: 9800 },
  { name: 'Apr', sales: 2780, plants: 3908 },
  { name: 'May', sales: 1890, plants: 4800 },
  { name: 'Jun', sales: 2390, plants: 3800 },
];

const pieData = [
  { name: 'Mango', value: 400 },
  { name: 'Guava', value: 300 },
  { name: 'Lemon', value: 300 },
  { name: 'Pomegranate', value: 200 },
];

const COLORS = ['#10b981', '#3b82f6', '#f59e0b', '#ef4444'];

export default function Reports({ user }: { user: UserProfile }) {
  const [timeRange, setTimeRange] = useState('7d');
  const [stats, setStats] = useState({
    revenue: 0,
    plantsSold: 0,
    avgOrderValue: 0,
    customerGrowth: 0
  });
  const [chartData, setChartData] = useState<any[]>([]);
  const [distributionData, setDistributionData] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!user.nurseryId) return;

    const fetchData = async () => {
      setLoading(true);
      try {
        // Fetch Invoices for revenue and sales stats
        let invoiceQuery = supabase
          .from('invoices')
          .select('*, items:invoice_items(*)')
          .eq('nursery_id', user.nurseryId)
          .neq('status', 'cancelled');

        // Apply time range filter
        const now = new Date();
        if (timeRange === '7d') {
          const date = new Date();
          date.setDate(date.getDate() - 7);
          invoiceQuery = invoiceQuery.gte('created_at', date.toISOString());
        } else if (timeRange === '30d') {
          const date = new Date();
          date.setDate(date.getDate() - 30);
          invoiceQuery = invoiceQuery.gte('created_at', date.toISOString());
        } else if (timeRange === '90d') {
          const date = new Date();
          date.setDate(date.getDate() - 90);
          invoiceQuery = invoiceQuery.gte('created_at', date.toISOString());
        } else if (timeRange === '1y') {
          const date = new Date();
          date.setFullYear(date.getFullYear() - 1);
          invoiceQuery = invoiceQuery.gte('created_at', date.toISOString());
        }

        const { data: invoices } = await invoiceQuery;

        if (invoices) {
          const totalRevenue = invoices.reduce((sum, inv) => sum + (inv.total_amount || 0), 0);
          const totalPlants = invoices.reduce((sum, inv) => {
            const itemQuantity = (inv.items as any[])?.reduce((s, item) => s + (item.quantity || 0), 0) || 0;
            return sum + itemQuantity;
          }, 0);
          const avgValue = invoices.length > 0 ? totalRevenue / invoices.length : 0;
          
          setStats(prev => ({
            ...prev,
            revenue: totalRevenue,
            plantsSold: totalPlants,
            avgOrderValue: avgValue
          }));

          // Group by month for chart
          const monthlyData: { [key: string]: number } = {};
          invoices.forEach(inv => {
            const date = inv.created_at ? new Date(inv.created_at) : new Date();
            const month = date.toLocaleString('default', { month: 'short' });
            monthlyData[month] = (monthlyData[month] || 0) + (inv.total_amount || 0);
          });
          
          const formattedChartData = Object.entries(monthlyData).map(([name, sales]) => ({
            name,
            sales
          }));
          setChartData(formattedChartData);

          // Distribution from sold items
          const varietyCounts: { [key: string]: number } = {};
          invoices.forEach(inv => {
            (inv.items as any[])?.forEach(item => {
              const varietyName = item.product_name || 'Unknown';
              varietyCounts[varietyName] = (varietyCounts[varietyName] || 0) + (item.quantity || 0);
            });
          });

          const formattedDistData = Object.entries(varietyCounts)
            .map(([name, value]) => ({ name, value }))
            .sort((a, b) => b.value - a.value)
            .slice(0, 4);
          setDistributionData(formattedDistData);
        }

        // Fetch Customers for growth
        let customerQuery = supabase
          .from('customers')
          .select('id, created_at')
          .eq('nursery_id', user.nurseryId);
        
        const { data: customers } = await customerQuery;
        
        if (customers) {
          setStats(prev => ({
            ...prev,
            customerGrowth: customers.length
          }));
        }

      } catch (error) {
        console.error('Error fetching reports data:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();

    // Real-time subscription
    const channel = supabase
      .channel('reports_changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'invoices',
        filter: `nursery_id=eq.${user.nurseryId}`
      }, () => {
        fetchData();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [user.nurseryId, timeRange]);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-emerald-600"></div>
      </div>
    );
  }

  const statCards = [
    { label: 'Revenue', value: `₹${stats.revenue.toLocaleString()}`, trend: '+12.5%', icon: TrendingUp, color: 'emerald' },
    { label: 'Plants Sold', value: stats.plantsSold.toLocaleString(), trend: '+8.2%', icon: BarChart3, color: 'blue' },
    { label: 'Avg Order Value', value: `₹${Math.round(stats.avgOrderValue).toLocaleString()}`, trend: '-2.4%', icon: Activity, color: 'amber' },
    { label: 'Total Customers', value: stats.customerGrowth.toLocaleString(), trend: '+4.1%', icon: TrendingUp, color: 'purple' },
  ];

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Analytics & Reports</h2>
          <p className="text-stone-500 mt-1">Deep dive into your nursery's performance and growth.</p>
        </div>
        <div className="flex items-center gap-4">
          <div className="flex bg-white p-1 rounded-2xl border border-stone-100 shadow-sm">
            {['7d', '30d', '90d', '1y'].map((range) => (
              <button
                key={range}
                onClick={() => setTimeRange(range)}
                className={cn(
                  "px-4 py-2 rounded-xl text-xs font-bold uppercase tracking-wider transition-all",
                  timeRange === range ? "bg-stone-900 text-white shadow-lg" : "text-stone-400 hover:text-stone-600"
                )}
              >
                {range}
              </button>
            ))}
          </div>
          <button className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2">
            <Download className="w-5 h-5" />
            Export PDF
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {statCards.map((stat, i) => (
          <motion.div
            key={i}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8"
          >
            <div className="flex items-center justify-between mb-4">
              <div className={cn(
                "w-12 h-12 rounded-2xl flex items-center justify-center",
                stat.color === 'emerald' ? "bg-emerald-50 text-emerald-600" :
                stat.color === 'blue' ? "bg-blue-50 text-blue-600" :
                stat.color === 'amber' ? "bg-amber-50 text-amber-600" :
                "bg-purple-50 text-purple-600"
              )}>
                <stat.icon className="w-6 h-6" />
              </div>
              <div className={cn(
                "flex items-center gap-1 text-xs font-bold",
                stat.trend.startsWith('+') ? "text-emerald-600" : "text-red-500"
              )}>
                {stat.trend.startsWith('+') ? <ArrowUpRight className="w-3 h-3" /> : <ArrowDownRight className="w-3 h-3" />}
                {stat.trend}
              </div>
            </div>
            <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">{stat.label}</span>
            <h3 className="text-2xl font-black text-stone-900 mt-1">{stat.value}</h3>
          </motion.div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-stone-900">Sales Performance</h3>
            <button className="text-xs font-bold text-stone-400 uppercase tracking-widest flex items-center gap-2">
              Monthly View <ChevronDown className="w-4 h-4" />
            </button>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData.length > 0 ? chartData : [{name: 'No Data', sales: 0}]}>
                <defs>
                  <linearGradient id="colorSales" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.1}/>
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f5f5f4" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{fill: '#a8a29e', fontSize: 12}} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#a8a29e', fontSize: 12}} />
                <Tooltip 
                  contentStyle={{borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)'}}
                />
                <Area type="monotone" dataKey="sales" stroke="#10b981" strokeWidth={3} fillOpacity={1} fill="url(#colorSales)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-stone-900">Variety Distribution</h3>
            <button className="text-xs font-bold text-stone-400 uppercase tracking-widest flex items-center gap-2">
              All Categories <ChevronDown className="w-4 h-4" />
            </button>
          </div>
          <div className="h-[300px] w-full flex items-center">
            <div className="flex-1 h-full">
              <ResponsiveContainer width="100%" height="100%">
                <RePieChart>
                  <Pie
                    data={distributionData.length > 0 ? distributionData : [{name: 'No Data', value: 1}]}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={100}
                    paddingAngle={5}
                    dataKey="value"
                  >
                    {distributionData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </RePieChart>
              </ResponsiveContainer>
            </div>
            <div className="w-48 space-y-4">
              {distributionData.map((item, i) => (
                <div key={i} className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <div className="w-3 h-3 rounded-full" style={{backgroundColor: COLORS[i]}} />
                    <span className="text-sm font-medium text-stone-600">{item.name}</span>
                  </div>
                  <span className="text-sm font-bold text-stone-900">
                    {Math.round(item.value / distributionData.reduce((s, d) => s + d.value, 0) * 100)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
