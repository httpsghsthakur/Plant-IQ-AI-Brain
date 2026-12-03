import React, { useEffect, useState } from 'react';
import { supabase } from '../../lib/supabase';
import { IoTReading, Zone } from '../../types';
import { useAuth } from '../auth/AuthGuard';
import { 
  Thermometer, 
  Droplets, 
  Sun, 
  Wind, 
  Activity, 
  AlertTriangle, 
  CheckCircle2, 
  Clock, 
  Settings, 
  RefreshCcw,
  Plus,
  Zap,
  Battery,
  Wifi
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
  Area 
} from 'recharts';
import { format, subHours } from 'date-fns';

const SensorDashboard: React.FC = () => {
  const { user } = useAuth();
  const [readings, setReadings] = useState<IoTReading[]>([]);
  const [zones, setZones] = useState<Zone[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeZone, setActiveZone] = useState<string>('all');

  useEffect(() => {
    if (!user?.nurseryId) return;

    const fetchData = async () => {
      const [readingsRes, zonesRes] = await Promise.all([
        supabase.from('iot_readings').select('*').eq('nursery_id', user.nurseryId).order('created_at', { ascending: false }).limit(100),
        supabase.from('zones').select('*').eq('nursery_id', user.nurseryId)
      ]);

      if (readingsRes.data) setReadings(readingsRes.data as IoTReading[]);
      if (zonesRes.data) setZones(zonesRes.data as Zone[]);
      setLoading(false);
    };

    fetchData();

    const readingsChannel = supabase.channel('sensor_dashboard_readings')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'iot_readings', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchData())
      .subscribe();

    const zonesChannel = supabase.channel('sensor_dashboard_zones')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'zones', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchData())
      .subscribe();

    return () => {
      supabase.removeChannel(readingsChannel);
      supabase.removeChannel(zonesChannel);
    };
  }, [user?.nurseryId]);

  const mockChartData = Array.from({ length: 24 }).map((_, i) => ({
    time: format(subHours(new Date(), 23 - i), 'HH:mm'),
    temp: 20 + Math.random() * 10,
    humidity: 50 + Math.random() * 30,
    soil: 30 + Math.random() * 40,
  }));

  const getLatestReading = (type: string) => {
    return readings
      .filter(r => r.type === type && (activeZone === 'all' || r.zoneId === activeZone))
      .sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime())[0];
  };

  const sensorStats = [
    { type: 'temperature', label: 'Temperature', icon: Thermometer, color: 'orange', unit: '°C', target: '22-28°C' },
    { type: 'humidity', label: 'Humidity', icon: Wind, color: 'blue', unit: '%', target: '60-70%' },
    { type: 'soil_moisture', label: 'Soil Moisture', icon: Droplets, color: 'emerald', unit: '%', target: '40-50%' },
    { type: 'light', label: 'Light Intensity', icon: Sun, color: 'amber', unit: 'Lux', target: '500-1000' },
  ];

  return (
    <div className="p-8 space-y-8 bg-slate-50 min-h-full">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 tracking-tight">IoT Sensor Network</h1>
          <p className="text-slate-500 mt-1">Real-time environmental monitoring and automated climate control.</p>
        </div>
        <div className="flex items-center gap-3">
          <button className="p-3 bg-white border border-slate-200 rounded-xl text-slate-600 hover:bg-slate-50 transition-colors">
            <Settings className="w-5 h-5" />
          </button>
          <button className="px-6 py-3 bg-emerald-600 text-white rounded-xl font-bold hover:bg-emerald-700 transition-all flex items-center gap-2 shadow-lg shadow-emerald-600/20">
            <Plus className="w-5 h-5" />
            Add Sensor
          </button>
        </div>
      </div>

      {/* Zone Selector */}
      <div className="flex gap-2 overflow-x-auto pb-2 scrollbar-hide">
        <button
          onClick={() => setActiveZone('all')}
          className={`px-6 py-2.5 rounded-full text-sm font-bold whitespace-nowrap transition-all ${
            activeZone === 'all' 
              ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/20' 
              : 'bg-white text-slate-600 border border-slate-200 hover:bg-slate-50'
          }`}
        >
          All Zones
        </button>
        {zones.map(zone => (
          <button
            key={zone.id}
            onClick={() => setActiveZone(zone.id)}
            className={`px-6 py-2.5 rounded-full text-sm font-bold whitespace-nowrap transition-all ${
              activeZone === zone.id 
                ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-600/20' 
                : 'bg-white text-slate-600 border border-slate-200 hover:bg-slate-50'
            }`}
          >
            {zone.name}
          </button>
        ))}
      </div>

      {/* Live Readings Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {sensorStats.map((stat, i) => {
          const latest = getLatestReading(stat.type);
          const value = latest?.value || (stat.type === 'temperature' ? 24.5 : stat.type === 'humidity' ? 62 : stat.type === 'soil_moisture' ? 45 : 850);
          
          return (
            <div key={i} className="bg-white p-6 rounded-3xl shadow-sm border border-slate-100 group hover:shadow-md transition-all">
              <div className="flex items-center justify-between mb-6">
                <div className={`p-3 rounded-2xl bg-${stat.color}-50 text-${stat.color}-600`}>
                  <stat.icon className="w-6 h-6" />
                </div>
                <div className="flex items-center gap-1.5 text-[10px] font-bold text-emerald-600 bg-emerald-50 px-2 py-1 rounded-full">
                  <Activity className="w-3 h-3 animate-pulse" />
                  LIVE
                </div>
              </div>
              <p className="text-xs font-bold text-slate-400 uppercase tracking-wider">{stat.label}</p>
              <div className="flex items-baseline gap-1 mt-1">
                <h3 className="text-3xl font-bold text-slate-900">{value}</h3>
                <span className="text-lg font-medium text-slate-400">{stat.unit}</span>
              </div>
              <div className="mt-4 pt-4 border-t border-slate-50 flex items-center justify-between">
                <span className="text-[10px] font-bold text-slate-400">TARGET: {stat.target}</span>
                <div className="flex items-center gap-1 text-[10px] font-bold text-emerald-600">
                  <CheckCircle2 className="w-3 h-3" />
                  OPTIMAL
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        <div className="lg:col-span-2 bg-white p-8 rounded-3xl shadow-sm border border-slate-100">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="text-xl font-bold text-slate-900">Environmental Trends</h3>
              <p className="text-sm text-slate-500 mt-1">Historical sensor data for the last 24 hours</p>
            </div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full bg-orange-500" />
                <span className="text-xs font-medium text-slate-600">Temp</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full bg-blue-500" />
                <span className="text-xs font-medium text-slate-600">Humidity</span>
              </div>
            </div>
          </div>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={mockChartData}>
                <defs>
                  <linearGradient id="colorTemp" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f97316" stopOpacity={0.1}/>
                    <stop offset="95%" stopColor="#f97316" stopOpacity={0}/>
                  </linearGradient>
                  <linearGradient id="colorHum" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.1}/>
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="time" axisLine={false} tickLine={false} tick={{fill: '#64748b', fontSize: 10}} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#64748b', fontSize: 10}} />
                <Tooltip 
                  contentStyle={{backgroundColor: '#fff', borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)'}}
                />
                <Area type="monotone" dataKey="temp" stroke="#f97316" strokeWidth={3} fillOpacity={1} fill="url(#colorTemp)" />
                <Area type="monotone" dataKey="humidity" stroke="#3b82f6" strokeWidth={3} fillOpacity={1} fill="url(#colorHum)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Device Status */}
        <div className="bg-white p-8 rounded-3xl shadow-sm border border-slate-100">
          <h3 className="text-xl font-bold text-slate-900 mb-8">Device Health</h3>
          <div className="space-y-6">
            {[
              { name: 'Gateway Hub 01', status: 'online', battery: 98, signal: 4 },
              { name: 'Sensor Node A-12', status: 'online', battery: 85, signal: 3 },
              { name: 'Sensor Node A-15', status: 'online', battery: 42, signal: 4 },
              { name: 'Sensor Node B-04', status: 'offline', battery: 0, signal: 0 },
              { name: 'Irrigation Controller', status: 'online', battery: 100, signal: 5 },
            ].map((device, i) => (
              <div key={i} className="flex items-center justify-between p-4 bg-slate-50 rounded-2xl border border-slate-100">
                <div className="flex items-center gap-4">
                  <div className={`p-2 rounded-lg ${device.status === 'online' ? 'bg-emerald-100 text-emerald-600' : 'bg-red-100 text-red-600'}`}>
                    <Zap className="w-4 h-4" />
                  </div>
                  <div>
                    <p className="text-sm font-bold text-slate-900">{device.name}</p>
                    <div className="flex items-center gap-2 mt-1">
                      <div className={`w-1.5 h-1.5 rounded-full ${device.status === 'online' ? 'bg-emerald-500' : 'bg-red-500'}`} />
                      <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider">{device.status}</span>
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-4">
                  <div className="flex flex-col items-end">
                    <div className="flex items-center gap-1 text-slate-400">
                      <Battery className={`w-4 h-4 ${device.battery < 20 ? 'text-red-500' : 'text-slate-400'}`} />
                      <span className="text-xs font-bold">{device.battery}%</span>
                    </div>
                    <div className="flex items-center gap-0.5 mt-1">
                      {[1, 2, 3, 4, 5].map(s => (
                        <div key={s} className={`w-1 h-2 rounded-full ${s <= device.signal ? 'bg-emerald-400' : 'bg-slate-200'}`} />
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
          <button className="w-full mt-8 py-3 border-2 border-slate-100 text-slate-600 rounded-xl font-bold hover:bg-slate-50 transition-all flex items-center justify-center gap-2">
            <RefreshCcw className="w-4 h-4" />
            Scan for Devices
          </button>
        </div>
      </div>
    </div>
  );
};

export default SensorDashboard;
