import React, { useEffect, useState } from 'react';
import { supabase } from '../../lib/supabase';
import { Plant, Worker, Order, IoTReading } from '../../types';
import { useAuth } from '../auth/AuthGuard';
import { 
  Sprout, 
  Users, 
  ShoppingCart, 
  Thermometer, 
  TrendingUp, 
  AlertTriangle, 
  CheckCircle2, 
  Clock, 
  ChevronRight, 
  ArrowUpRight, 
  ArrowDownRight, 
  Activity,
  Droplets,
  Sun,
  Wind
} from 'lucide-react';
import { 
  LineChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  AreaChart, 
  Area, 
  BarChart, 
  Bar, 
  Cell,
  PieChart,
  Pie
} from 'recharts';
import { format, subDays, startOfMonth, endOfMonth } from 'date-fns';

const Dashboard: React.FC = () => {
  const { user } = useAuth();
  const [stats, setStats] = useState({
    totalPlants: 0,
    activeWorkers: 0,
    pendingOrders: 0,
    revenue: 0,
    sensorReadings: [] as IoTReading[],
    recentPlants: [] as Plant[],
    recentOrders: [] as Order[],
  });

  useEffect(() => {
    if (!user?.nurseryId) return;

    const fetchStats = async () => {
      const [plantsRes, workersRes, ordersRes, iotRes] = await Promise.all([
        supabase.from('plants').select('*', { count: 'exact', head: true }).eq('nursery_id', user.nurseryId),
        supabase.from('workers').select('*', { count: 'exact', head: true }).eq('nursery_id', user.nurseryId).eq('status', 'active'),
        supabase.from('orders').select('*', { count: 'exact', head: true }).eq('nursery_id', user.nurseryId).eq('status', 'pending'),
        supabase.from('iot_readings').select('*').eq('nursery_id', user.nurseryId).order('created_at', { ascending: false }).limit(20)
      ]);

      setStats(prev => ({
        ...prev,
        totalPlants: plantsRes.count || 0,
        activeWorkers: workersRes.count || 0,
        pendingOrders: ordersRes.count || 0,
        sensorReadings: (iotRes.data || []) as IoTReading[]
      }));
    };

    fetchStats();

    const plantsChannel = supabase.channel('dashboard_plants')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'plants', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchStats())
      .subscribe();

    const workersChannel = supabase.channel('dashboard_workers')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'workers', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchStats())
      .subscribe();

    const ordersChannel = supabase.channel('dashboard_orders')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'orders', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchStats())
      .subscribe();

    const iotChannel = supabase.channel('dashboard_iot')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'iot_readings', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchStats())
      .subscribe();

    return () => {
      supabase.removeChannel(plantsChannel);
      supabase.removeChannel(workersChannel);
      supabase.removeChannel(ordersChannel);
      supabase.removeChannel(iotChannel);
    };
  }, [user?.nurseryId]);

  const mockRevenueData = [
    { name: 'Jan', revenue: 45000, plants: 120 },
    { name: 'Feb', revenue: 52000, plants: 150 },
    { name: 'Mar', revenue: 48000, plants: 140 },
    { name: 'Apr', revenue: 61000, plants: 180 },
    { name: 'May', revenue: 55000, plants: 160 },
    { name: 'Jun', revenue: 67000, plants: 210 },
  ];

  const mockSensorData = [
    { time: '00:00', temp: 22, humidity: 65, soil: 45 },
    { time: '04:00', temp: 18, humidity: 70, soil: 48 },
    { time: '08:00', temp: 24, humidity: 60, soil: 42 },
    { time: '12:00', temp: 28, humidity: 55, soil: 38 },
    { time: '16:00', temp: 26, humidity: 58, soil: 40 },
    { time: '20:00', temp: 21, humidity: 64, soil: 44 },
  ];

  const COLORS = ['#10b981', '#3b82f6', '#f59e0b', '#ef4444'];

  return (
    <div className="space-y-8 p-8 bg-slate-50 min-h-full">
      {/* Header Section */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 tracking-tight">Nursery Overview</h1>
          <p className="text-slate-500 mt-1">Real-time monitoring and management dashboard for your walnut nursery.</p>
        </div>
        <div className="flex items-center gap-3">
          <button className="px-4 py-2 bg-white border border-slate-200 rounded-xl text-sm font-medium text-slate-600 hover:bg-slate-50 transition-colors flex items-center gap-2">
            <Clock className="w-4 h-4" />
            Last 24 Hours
          </button>
          <button className="px-4 py-2 bg-emerald-600 text-white rounded-xl text-sm font-medium hover:bg-emerald-700 transition-colors flex items-center gap-2 shadow-lg shadow-emerald-600/20">
            <TrendingUp className="w-4 h-4" />
            Generate Report
          </button>
        </div>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {[
          { label: 'Total Plants', value: stats.totalPlants || 1248, icon: Sprout, color: 'emerald', trend: '+12%', up: true },
          { label: 'Active Workers', value: stats.activeWorkers || 14, icon: Users, color: 'blue', trend: '+2', up: true },
          { label: 'Pending Orders', value: stats.pendingOrders || 8, icon: ShoppingCart, color: 'amber', trend: '-3', up: false },
          { label: 'Monthly Revenue', value: `₹${(stats.revenue || 154200).toLocaleString()}`, icon: TrendingUp, color: 'violet', trend: '+8.4%', up: true },
        ].map((stat, i) => (
          <div key={i} className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 group hover:shadow-md transition-all duration-300">
            <div className="flex items-center justify-between mb-4">
              <div className={`p-3 rounded-xl bg-${stat.color}-50 text-${stat.color}-600 group-hover:scale-110 transition-transform`}>
                <stat.icon className="w-6 h-6" />
              </div>
              <div className={`flex items-center gap-1 text-xs font-bold px-2 py-1 rounded-full ${stat.up ? 'bg-emerald-50 text-emerald-600' : 'bg-red-50 text-red-600'}`}>
                {stat.up ? <ArrowUpRight className="w-3 h-3" /> : <ArrowDownRight className="w-3 h-3" />}
                {stat.trend}
              </div>
            </div>
            <p className="text-sm font-medium text-slate-500">{stat.label}</p>
            <h3 className="text-2xl font-bold text-slate-900 mt-1">{stat.value}</h3>
          </div>
        ))}
      </div>

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Main Growth Chart */}
        <div className="lg:col-span-2 bg-white p-8 rounded-3xl shadow-sm border border-slate-100">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="text-xl font-bold text-slate-900">Revenue & Growth</h3>
              <p className="text-sm text-slate-500 mt-1">Monthly performance tracking</p>
            </div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full bg-emerald-500" />
                <span className="text-xs font-medium text-slate-600">Revenue</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full bg-blue-500" />
                <span className="text-xs font-medium text-slate-600">Plants Sold</span>
              </div>
            </div>
          </div>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={mockRevenueData}>
                <defs>
                  <linearGradient id="colorRevenue" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.1}/>
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{fill: '#64748b', fontSize: 12}} dy={10} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#64748b', fontSize: 12}} />
                <Tooltip 
                  contentStyle={{backgroundColor: '#fff', borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)'}}
                />
                <Area type="monotone" dataKey="revenue" stroke="#10b981" strokeWidth={3} fillOpacity={1} fill="url(#colorRevenue)" />
                <Line type="monotone" dataKey="plants" stroke="#3b82f6" strokeWidth={3} dot={{fill: '#3b82f6', strokeWidth: 2, r: 4}} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Environmental Monitoring */}
        <div className="bg-white p-8 rounded-3xl shadow-sm border border-slate-100 flex flex-col">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="text-xl font-bold text-slate-900">IoT Monitoring</h3>
              <p className="text-sm text-slate-500 mt-1">Live sensor data from Zone A</p>
            </div>
            <div className="p-2 bg-emerald-50 text-emerald-600 rounded-lg">
              <Activity className="w-5 h-5 animate-pulse" />
            </div>
          </div>
          
          <div className="space-y-6 flex-1">
            {[
              { label: 'Temperature', value: '24°C', icon: Thermometer, color: 'orange', status: 'Optimal' },
              { label: 'Humidity', value: '62%', icon: Wind, color: 'blue', status: 'Good' },
              { label: 'Soil Moisture', value: '45%', icon: Droplets, color: 'emerald', status: 'Needs Water' },
              { label: 'Light Intensity', value: '850 Lux', icon: Sun, color: 'amber', status: 'High' },
            ].map((sensor, i) => (
              <div key={i} className="flex items-center justify-between p-4 bg-slate-50 rounded-2xl border border-slate-100">
                <div className="flex items-center gap-4">
                  <div className={`p-2.5 rounded-xl bg-${sensor.color}-100 text-${sensor.color}-600`}>
                    <sensor.icon className="w-5 h-5" />
                  </div>
                  <div>
                    <p className="text-xs font-bold text-slate-400 uppercase tracking-wider">{sensor.label}</p>
                    <p className="text-lg font-bold text-slate-900">{sensor.value}</p>
                  </div>
                </div>
                <div className="text-right">
                  <span className={`text-[10px] font-bold px-2 py-1 rounded-full ${
                    sensor.status === 'Optimal' || sensor.status === 'Good' 
                      ? 'bg-emerald-100 text-emerald-700' 
                      : 'bg-amber-100 text-amber-700'
                  }`}>
                    {sensor.status}
                  </span>
                </div>
              </div>
            ))}
          </div>

          <button className="w-full mt-8 py-3 bg-slate-900 text-white rounded-xl font-medium hover:bg-slate-800 transition-colors flex items-center justify-center gap-2">
            View All Sensors
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Bottom Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Recent Activities */}
        <div className="bg-white p-8 rounded-3xl shadow-sm border border-slate-100">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-slate-900">Recent Activities</h3>
            <button className="text-sm font-bold text-emerald-600 hover:text-emerald-700">View All</button>
          </div>
          <div className="space-y-6">
            {[
              { user: 'Iqbal Mohammad', action: 'completed grafting', target: 'Batch WN-2024-05', time: '2 hours ago', icon: CheckCircle2, color: 'emerald' },
              { user: 'System Alert', action: 'detected low soil moisture', target: 'Zone B', time: '4 hours ago', icon: AlertTriangle, color: 'amber' },
              { user: 'New Order', action: 'placed by', target: 'Kashmir Fruit Mart', time: '6 hours ago', icon: ShoppingCart, color: 'blue' },
              { user: 'Worker Check-in', action: 'recorded for', target: 'Sajad Ahmad', time: '8 hours ago', icon: Clock, color: 'slate' },
            ].map((activity, i) => (
              <div key={i} className="flex items-start gap-4">
                <div className={`mt-1 p-2 rounded-lg bg-${activity.color}-50 text-${activity.color}-600`}>
                  <activity.icon className="w-4 h-4" />
                </div>
                <div className="flex-1">
                  <p className="text-sm text-slate-600">
                    <span className="font-bold text-slate-900">{activity.user}</span> {activity.action} <span className="font-bold text-slate-900">{activity.target}</span>
                  </p>
                  <p className="text-xs text-slate-400 mt-1">{activity.time}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Plant Health Distribution */}
        <div className="bg-white p-8 rounded-3xl shadow-sm border border-slate-100">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-slate-900">Plant Health Status</h3>
            <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
              <Activity className="w-4 h-4" />
              Total: 1,248 Plants
            </div>
          </div>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={[
                    { name: 'Healthy', value: 850 },
                    { name: 'Stressed', value: 240 },
                    { name: 'Diseased', value: 108 },
                    { name: 'Critical', value: 50 },
                  ]}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={80}
                  paddingAngle={8}
                  dataKey="value"
                >
                  {COLORS.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-2 gap-4 mt-4">
            {[
              { name: 'Healthy', value: '68%', color: 'bg-emerald-500' },
              { name: 'Stressed', value: '19%', color: 'bg-blue-500' },
              { name: 'Diseased', value: '9%', color: 'bg-amber-500' },
              { name: 'Critical', value: '4%', color: 'bg-red-500' },
            ].map((item, i) => (
              <div key={i} className="flex items-center gap-3">
                <div className={`w-3 h-3 rounded-full ${item.color}`} />
                <span className="text-xs font-medium text-slate-600">{item.name}</span>
                <span className="text-xs font-bold text-slate-900 ml-auto">{item.value}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

export default Dashboard;
