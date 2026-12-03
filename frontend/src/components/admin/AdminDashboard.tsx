import React, { useEffect, useState } from 'react';
import { supabase } from '../../lib/supabase';
import { Nursery, UserProfile, Order } from '../../types';
import { useAuth } from '../auth/AuthGuard';
import { 
  Activity, 
  Users, 
  Building2, 
  CreditCard, 
  TrendingUp, 
  ShieldCheck, 
  AlertCircle, 
  Search, 
  Filter, 
  MoreVertical, 
  ChevronRight, 
  ArrowUpRight, 
  ArrowDownRight,
  Globe,
  Server,
  Database,
  Cpu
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
import { format, subDays } from 'date-fns';

const AdminDashboard: React.FC = () => {
  const { user } = useAuth();
  const [nurseries, setNurseries] = useState<Nursery[]>([]);
  const [users, setUsers] = useState<UserProfile[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (user?.role !== 'super_admin') return;

    const fetchData = async () => {
      const [nurseriesRes, usersRes] = await Promise.all([
        supabase.from('nurseries').select('*'),
        supabase.from('profiles').select('*')
      ]);

      if (nurseriesRes.data) setNurseries(nurseriesRes.data as Nursery[]);
      if (usersRes.data) setUsers(usersRes.data as UserProfile[]);
      setLoading(false);
    };

    fetchData();

    const nurseriesChannel = supabase.channel('admin_dashboard_nurseries')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'nurseries' }, () => fetchData())
      .subscribe();

    const usersChannel = supabase.channel('admin_dashboard_users')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'profiles' }, () => fetchData())
      .subscribe();

    return () => {
      supabase.removeChannel(nurseriesChannel);
      supabase.removeChannel(usersChannel);
    };
  }, [user?.role]);

  const mockRevenueData = [
    { name: 'Jan', mrr: 125000, newCustomers: 12 },
    { name: 'Feb', mrr: 142000, newCustomers: 15 },
    { name: 'Mar', mrr: 138000, newCustomers: 10 },
    { name: 'Apr', mrr: 161000, newCustomers: 18 },
    { name: 'May', mrr: 155000, newCustomers: 14 },
    { name: 'Jun', mrr: 187000, newCustomers: 22 },
  ];

  const COLORS = ['#10b981', '#3b82f6', '#f59e0b', '#ef4444'];

  return (
    <div className="p-8 space-y-8 bg-slate-900 min-h-full text-white">
      {/* Admin Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-emerald-400 font-bold text-xs uppercase tracking-widest mb-1">
            <ShieldCheck className="w-4 h-4" />
            Super Admin Portal
          </div>
          <h1 className="text-3xl font-bold tracking-tight">Platform Intelligence</h1>
          <p className="text-slate-400 mt-1">Global monitoring and management of the PlantIQ SaaS ecosystem.</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 px-4 py-2 bg-emerald-500/10 border border-emerald-500/20 rounded-xl text-emerald-400 text-sm font-bold">
            <div className="w-2 h-2 bg-emerald-500 rounded-full animate-pulse" />
            System Status: Healthy
          </div>
          <button className="px-6 py-3 bg-white text-slate-900 rounded-xl font-bold hover:bg-slate-100 transition-all shadow-lg shadow-white/10">
            Platform Settings
          </button>
        </div>
      </div>

      {/* Global Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {[
          { label: 'Total Revenue (MRR)', value: '₹1,87,000', icon: CreditCard, color: 'emerald', trend: '+14.2%', up: true },
          { label: 'Active Nurseries', value: nurseries.length || 42, icon: Building2, color: 'blue', trend: '+5', up: true },
          { label: 'Total Users', value: users.length || 156, icon: Users, color: 'amber', trend: '+12', up: true },
          { label: 'System Uptime', value: '99.98%', icon: Activity, color: 'violet', trend: 'Stable', up: true },
        ].map((stat, i) => (
          <div key={i} className="bg-slate-800/50 p-6 rounded-3xl border border-slate-700/50 backdrop-blur-sm group hover:bg-slate-800 transition-all">
            <div className="flex items-center justify-between mb-4">
              <div className={`p-3 rounded-2xl bg-${stat.color}-500/10 text-${stat.color}-400`}>
                <stat.icon className="w-6 h-6" />
              </div>
              <div className={`flex items-center gap-1 text-[10px] font-bold px-2 py-1 rounded-full ${stat.up ? 'bg-emerald-500/10 text-emerald-400' : 'bg-red-500/10 text-red-400'}`}>
                {stat.up ? <ArrowUpRight className="w-3 h-3" /> : <ArrowDownRight className="w-3 h-3" />}
                {stat.trend}
              </div>
            </div>
            <p className="text-xs font-bold text-slate-500 uppercase tracking-wider">{stat.label}</p>
            <h3 className="text-2xl font-bold text-white mt-1">{stat.value}</h3>
          </div>
        ))}
      </div>

      {/* Main Analytics Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        <div className="lg:col-span-2 bg-slate-800/50 p-8 rounded-3xl border border-slate-700/50 backdrop-blur-sm">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="text-xl font-bold text-white">Revenue Growth</h3>
              <p className="text-sm text-slate-400 mt-1">MRR trends across all subscription plans</p>
            </div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full bg-emerald-500" />
                <span className="text-xs font-medium text-slate-400">MRR</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full bg-blue-500" />
                <span className="text-xs font-medium text-slate-400">New Cust.</span>
              </div>
            </div>
          </div>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={mockRevenueData}>
                <defs>
                  <linearGradient id="colorMrr" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.2}/>
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#334155" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{fill: '#94a3b8', fontSize: 10}} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#94a3b8', fontSize: 10}} />
                <Tooltip 
                  contentStyle={{backgroundColor: '#1e293b', borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.5)'}}
                />
                <Area type="monotone" dataKey="mrr" stroke="#10b981" strokeWidth={3} fillOpacity={1} fill="url(#colorMrr)" />
                <Line type="monotone" dataKey="newCustomers" stroke="#3b82f6" strokeWidth={3} dot={{fill: '#3b82f6', strokeWidth: 2, r: 4}} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* System Health */}
        <div className="bg-slate-800/50 p-8 rounded-3xl border border-slate-700/50 backdrop-blur-sm">
          <h3 className="text-xl font-bold text-white mb-8">Infrastructure Health</h3>
          <div className="space-y-6">
            {[
              { label: 'API Gateway', value: '99.99%', icon: Globe, status: 'Healthy' },
              { label: 'Database Cluster', value: '1.2ms Latency', icon: Database, status: 'Optimal' },
              { label: 'Compute Nodes', value: '42% Load', icon: Cpu, status: 'Normal' },
              { label: 'Storage S3', value: '1.4 TB Used', icon: Server, status: 'Healthy' },
            ].map((item, i) => (
              <div key={i} className="flex items-center justify-between p-4 bg-slate-900/50 rounded-2xl border border-slate-700/50">
                <div className="flex items-center gap-4">
                  <div className="p-2.5 rounded-xl bg-slate-800 text-emerald-400">
                    <item.icon className="w-5 h-5" />
                  </div>
                  <div>
                    <p className="text-xs font-bold text-slate-500 uppercase tracking-wider">{item.label}</p>
                    <p className="text-sm font-bold text-white">{item.value}</p>
                  </div>
                </div>
                <div className="text-right">
                  <span className="text-[10px] font-bold px-2 py-1 rounded-full bg-emerald-500/10 text-emerald-400">
                    {item.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
          <div className="mt-8 p-4 bg-emerald-500/5 rounded-2xl border border-emerald-500/10">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-bold text-emerald-400">Monthly Uptime Target</span>
              <span className="text-xs font-bold text-emerald-400">99.9%</span>
            </div>
            <div className="h-2 bg-slate-700 rounded-full overflow-hidden">
              <div className="h-full bg-emerald-500 w-[99.98%]" />
            </div>
          </div>
        </div>
      </div>

      {/* Customer List Section */}
      <div className="bg-slate-800/50 rounded-3xl border border-slate-700/50 backdrop-blur-sm overflow-hidden">
        <div className="p-8 border-b border-slate-700/50 flex items-center justify-between">
          <div>
            <h3 className="text-xl font-bold text-white">Active Nurseries</h3>
            <p className="text-sm text-slate-400 mt-1">Manage platform customers and subscriptions</p>
          </div>
          <div className="flex gap-4">
            <div className="relative">
              <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
              <input
                type="text"
                placeholder="Search nurseries..."
                className="pl-10 pr-4 py-2 bg-slate-900/50 border border-slate-700/50 rounded-xl text-sm focus:outline-none focus:border-emerald-500 transition-all"
              />
            </div>
            <button className="p-2 bg-slate-900/50 border border-slate-700/50 rounded-xl text-slate-400 hover:text-white transition-colors">
              <Filter className="w-5 h-5" />
            </button>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-slate-900/30 border-b border-slate-700/50">
                <th className="px-8 py-4 text-xs font-bold text-slate-500 uppercase tracking-wider">Nursery</th>
                <th className="px-8 py-4 text-xs font-bold text-slate-500 uppercase tracking-wider">Owner</th>
                <th className="px-8 py-4 text-xs font-bold text-slate-500 uppercase tracking-wider">Plan</th>
                <th className="px-8 py-4 text-xs font-bold text-slate-500 uppercase tracking-wider">Revenue</th>
                <th className="px-8 py-4 text-xs font-bold text-slate-500 uppercase tracking-wider">Status</th>
                <th className="px-8 py-4 text-xs font-bold text-slate-500 uppercase tracking-wider">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-700/50">
              {[
                { name: 'Green Valley Walnut', owner: 'Mohammad Iqbal', plan: 'Enterprise', revenue: '₹45,000', status: 'Active' },
                { name: 'Kashmir Smart Nursery', owner: 'Sajad Ahmad', plan: 'Pro', revenue: '₹12,000', status: 'Active' },
                { name: 'Jammu Flora', owner: 'Anita Sharma', plan: 'Starter', revenue: '₹2,999', status: 'Active' },
                { name: 'Valley Roots', owner: 'Farooq Shah', plan: 'Pro', revenue: '₹12,000', status: 'Suspended' },
              ].map((nursery, i) => (
                <tr key={i} className="hover:bg-slate-700/30 transition-colors">
                  <td className="px-8 py-4">
                    <div className="flex items-center gap-3">
                      <div className="w-8 h-8 bg-emerald-500/10 text-emerald-400 rounded-lg flex items-center justify-center font-bold text-xs">
                        {nursery.name.charAt(0)}
                      </div>
                      <span className="text-sm font-bold text-white">{nursery.name}</span>
                    </div>
                  </td>
                  <td className="px-8 py-4 text-sm text-slate-400">{nursery.owner}</td>
                  <td className="px-8 py-4">
                    <span className={`px-2 py-0.5 rounded-md text-[10px] font-bold uppercase tracking-wider ${
                      nursery.plan === 'Enterprise' ? 'bg-violet-500/10 text-violet-400' :
                      nursery.plan === 'Pro' ? 'bg-blue-500/10 text-blue-400' :
                      'bg-emerald-500/10 text-emerald-400'
                    }`}>
                      {nursery.plan}
                    </span>
                  </td>
                  <td className="px-8 py-4 text-sm font-bold text-white">{nursery.revenue}</td>
                  <td className="px-8 py-4">
                    <div className="flex items-center gap-1.5">
                      <div className={`w-1.5 h-1.5 rounded-full ${nursery.status === 'Active' ? 'bg-emerald-500' : 'bg-red-500'}`} />
                      <span className="text-xs text-slate-400">{nursery.status}</span>
                    </div>
                  </td>
                  <td className="px-8 py-4">
                    <div className="flex items-center gap-2">
                      <button className="p-2 hover:bg-slate-700 text-slate-500 hover:text-white rounded-lg transition-colors">
                        <ChevronRight className="w-4 h-4" />
                      </button>
                      <button className="p-2 hover:bg-slate-700 text-slate-500 hover:text-white rounded-lg transition-colors">
                        <MoreVertical className="w-4 h-4" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

export default AdminDashboard;
