import React, { useState, useEffect } from "react";
import { UserProfile, Attendance } from "../../types";
import { supabase } from "../../lib/supabase";
import { 
  Scan, 
  Plus, 
  CheckCircle, 
  AlertCircle, 
  TrendingUp, 
  Clock,
  ArrowRight,
  ChevronRight,
  Sprout,
  CalendarDays,
  XCircle,
  TimerReset,
  Activity,
  Search
} from "lucide-react";
import { motion } from "motion/react";
import { cn } from "../../lib/utils";

export default function WorkerDashboard({ user, onScan }: { user: UserProfile; onScan: () => void }) {
  const [stats, setStats] = useState({
    totalPlants: 0,
    recentScans: 0,
    pendingTasks: 0,
    healthyRate: 0
  });
  const [recentActivities, setRecentActivities] = useState<any[]>([]);
  const [plantActions, setPlantActions] = useState<any[]>([]);
  const [assignedTasks, setAssignedTasks] = useState<any[]>([]);
  const [recentPlants, setRecentPlants] = useState<any[]>([]);
  const [attendanceRecords, setAttendanceRecords] = useState<Attendance[]>([]);
  const [todayAttendance, setTodayAttendance] = useState<Attendance | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!user.nurseryId) return;

    const fetchStats = async () => {
      // ... same logic as before ...
      try {
        const today = new Date().toISOString().split('T')[0];
        const monthStart = new Date();
        monthStart.setDate(1);
        const monthStartKey = monthStart.toISOString().split('T')[0];

        const { data: workerRow, error: workerError } = await supabase
          .from('workers')
          .select('id')
          .eq('user_id', user.uid)
          .eq('nursery_id', user.nurseryId)
          .maybeSingle();

        if (workerError) throw workerError;
        const workerId = workerRow?.id;

        const queries = [
          supabase.from('plants').select('id, current_health').eq('nursery_id', user.nurseryId),
          supabase.from('activity_logs')
            .select('*')
            .eq('user_id', user.uid)
            .order('created_at', { ascending: false })
            .limit(5),
          supabase.from('actions')
            .select('*, plants(plant_code, plant_varieties(name))')
            .eq('worker_id', user.uid)
            .order('timestamp', { ascending: false })
            .limit(5),
          supabase.from('plants')
            .select('*, varieties:plant_varieties(name)')
            .eq('nursery_id', user.nurseryId)
            .order('created_at', { ascending: false })
            .limit(5),
        ];

        if (workerId) {
          queries.push(
            supabase.from('tasks')
              .select('*')
              .eq('assigned_to', workerId)
              .neq('status', 'completed')
              .order('created_at', { ascending: false })
          );
          queries.push(
            supabase
              .from('attendance')
              .select('*')
              .eq('worker_id', workerId)
              .gte('date', monthStartKey)
              .order('date', { ascending: false })
              .limit(7)
          );
          queries.push(
            supabase
              .from('attendance')
              .select('*')
              .eq('worker_id', workerId)
              .eq('date', today)
              .maybeSingle()
          );
        }

        const [plantsRes, activitiesRes, plantActionsRes, recentPlantsRes, tasksRes, attendanceRes, todayAttendanceRes] = await Promise.all(queries as any);

        if (plantsRes.data) {
          const healthyCount = plantsRes.data.filter(p => p.current_health === 'healthy').length;
          setStats(prev => ({
            ...prev,
            totalPlants: plantsRes.data.length,
            pendingTasks: tasksRes?.data?.length || 0,
            healthyRate: plantsRes.data.length > 0 ? Math.round((healthyCount / plantsRes.data.length) * 100) : 0
          }));
        }

        if (tasksRes?.data) {
          setAssignedTasks(tasksRes.data);
        }

        if (activitiesRes.data) {
          setRecentActivities(activitiesRes.data);
        }

        if (plantActionsRes.data) {
          setPlantActions(plantActionsRes.data.map((a: any) => ({
            id: a.id,
            action: a.action_type,
            plantCode: a.plants?.plant_code,
            varietyName: a.plants?.plant_varieties?.name,
            timestamp: a.timestamp
          })));
        }

        if (recentPlantsRes.data) {
          setRecentPlants(recentPlantsRes.data.map((p: any) => ({
            id: p.id,
            plantCode: p.plant_code,
            varietyName: p.varieties?.name,
            health: p.current_health,
            stage: p.stage,
            createdAt: p.created_at
          })));
        }

        if (attendanceRes?.data) {
          setAttendanceRecords(attendanceRes.data.map((record: any) => ({
            id: record.id,
            workerId: record.worker_id,
            nurseryId: record.nursery_id,
            date: record.date,
            status: record.status,
            checkIn: record.check_in,
            checkOut: record.check_out,
            notes: record.notes,
            workHours: record.work_hours,
          })));
        } else {
          setAttendanceRecords([]);
        }

        if (todayAttendanceRes?.data) {
          const record = todayAttendanceRes.data;
          setTodayAttendance({
            id: record.id,
            workerId: record.worker_id,
            nurseryId: record.nursery_id,
            date: record.date,
            status: record.status,
            checkIn: record.check_in,
            checkOut: record.check_out,
            notes: record.notes,
            workHours: record.work_hours,
          });
        } else {
          setTodayAttendance(null);
        }
      } catch (error) {
        console.error('Error fetching worker stats:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchStats();

    // Real-time subscription for worker dashboard stats
    const plantsChannel = supabase
      .channel(`worker_plants_sync_${user.nurseryId}`)
      .on(
        'postgres_changes',
        { 
          event: '*', 
          schema: 'public', 
          table: 'plants',
          filter: `nursery_id=eq.${user.nurseryId}`
        },
        () => fetchStats() // Re-fetch stats when any plant is added or updated
      )
      .subscribe();

    const tasksChannel = supabase
      .channel(`worker_tasks_sync_${user.uid}`)
      .on(
        'postgres_changes',
        { event: '*', schema: 'public', table: 'tasks' },
        () => fetchStats()
      )
      .subscribe();

    return () => {
      supabase.removeChannel(plantsChannel);
      supabase.removeChannel(tasksChannel);
    };
  }, [user.nurseryId, user.uid]);

  const getAttendanceTone = (status?: Attendance["status"]) => {
    switch (status) {
      case "present":
        return "bg-emerald-50 text-emerald-700 border-emerald-100";
      case "half_day":
        return "bg-sky-50 text-sky-700 border-sky-100";
      case "leave":
        return "bg-amber-50 text-amber-700 border-amber-100";
      case "absent":
        return "bg-red-50 text-red-700 border-red-100";
      default:
        return "bg-stone-50 text-stone-600 border-stone-100";
    }
  };

  const formatTime = (value?: string) => {
    if (!value) return "Not recorded";
    return new Date(value).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };

  const handleCompleteTask = async (taskId: string) => {
    try {
      const { error } = await supabase
        .from('tasks')
        .update({ 
          status: 'completed',
          completed_at: new Date().toISOString()
        })
        .eq('id', taskId);
      
      if (error) throw error;
      setAssignedTasks(prev => prev.filter(t => t.id !== taskId));
      setStats(prev => ({
        ...prev,
        pendingTasks: Math.max(0, prev.pendingTasks - 1),
      }));
    } catch (err) {
      console.error('Error completing task:', err);
    }
  };

  const getActionIcon = (type: string) => {
    switch(type?.toLowerCase()) {
      case 'watering': return <Activity size={18} className="text-blue-500" />;
      case 'grafting': return <Sprout size={18} className="text-purple-500" />;
      case 'inspection': return <Search size={18} className="text-amber-500" />;
      default: return <CheckCircle size={18} className="text-stone-400" />;
    }
  };

  return (
    <div className="p-6 space-y-8 font-sans">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-stone-900 tracking-tight">Worker Dashboard</h1>
          <div className="flex items-center gap-2 mt-1">
            <p className="text-stone-500 font-medium">Welcome back, {user.fullName.split(' ')[0]}!</p>
            {user.nurseryId && (
              <span className="text-[10px] font-black text-emerald-600 bg-emerald-50 px-2 py-0.5 rounded-lg uppercase tracking-widest border border-emerald-100">
                ID: {user.nurseryId.slice(0, 8)}
              </span>
            )}
          </div>
        </div>
        <div className="w-12 h-12 rounded-2xl bg-emerald-50 flex items-center justify-center text-emerald-600 border border-emerald-100">
          <TrendingUp className="w-6 h-6" />
        </div>
      </header>

      {/* Quick Actions */}
      <div className="grid grid-cols-2 gap-4">
        <button 
          onClick={onScan}
          className="bg-emerald-600 p-6 rounded-[2.5rem] text-white shadow-xl shadow-emerald-600/20 flex flex-col items-center gap-4 active:scale-95 transition-all"
        >
          <div className="w-14 h-14 bg-white/20 rounded-2xl flex items-center justify-center backdrop-blur-md">
            <Scan className="w-8 h-8" />
          </div>
          <span className="font-bold text-sm uppercase tracking-widest">Scan Tag</span>
        </button>
        <button 
          onClick={onScan}
          className="bg-white p-6 rounded-[2.5rem] text-stone-900 border border-stone-100 shadow-xl shadow-stone-200/50 flex flex-col items-center gap-4 active:scale-95 transition-all"
        >
          <div className="w-14 h-14 bg-stone-50 rounded-2xl flex items-center justify-center">
            <Plus className="w-8 h-8 text-stone-400" />
          </div>
          <span className="font-bold text-sm uppercase tracking-widest">Add Plant</span>
        </button>
      </div>

      {/* Stats Overview */}
      <div className="grid grid-cols-2 gap-4">
        <div className="bg-white p-6 rounded-[2.5rem] border border-stone-100 shadow-sm">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 rounded-xl bg-blue-50 flex items-center justify-center text-blue-600">
              <Sprout className="w-5 h-5" />
            </div>
            <span className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Total Plants</span>
          </div>
          <h3 className="text-3xl font-black text-stone-900">{stats.totalPlants}</h3>
        </div>
        <div className="bg-white p-6 rounded-[2.5rem] border border-stone-100 shadow-sm">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 rounded-xl bg-emerald-50 flex items-center justify-center text-emerald-600">
              <CheckCircle className="w-5 h-5" />
            </div>
            <span className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Healthy Rate</span>
          </div>
          <h3 className="text-3xl font-black text-stone-900">{stats.healthyRate}%</h3>
        </div>
      </div>

      <div className="bg-white rounded-[2.5rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="p-8 border-b border-stone-50 flex items-center justify-between gap-4">
          <div>
            <h3 className="text-xl font-bold text-stone-900">My Attendance</h3>
            <p className="text-sm text-stone-500 mt-1">Read-only attendance summary for your worker account.</p>
          </div>
          <div className={cn("px-3 py-2 rounded-2xl border text-xs font-black uppercase tracking-widest", getAttendanceTone(todayAttendance?.status))}>
            {todayAttendance?.status ? todayAttendance.status.replace("_", " ") : "No record today"}
          </div>
        </div>

        <div className="p-6 grid grid-cols-1 md:grid-cols-3 gap-4 border-b border-stone-50">
          <div className="rounded-[2rem] border border-stone-100 bg-stone-50/70 p-5">
            <div className="flex items-center gap-3 mb-3">
              <div className="w-10 h-10 rounded-xl bg-emerald-50 flex items-center justify-center text-emerald-600">
                <CalendarDays className="w-5 h-5" />
              </div>
              <span className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Today</span>
            </div>
            <p className="text-lg font-bold text-stone-900">
              {todayAttendance ? new Date(todayAttendance.date).toLocaleDateString() : "No entry"}
            </p>
          </div>

          <div className="rounded-[2rem] border border-stone-100 bg-stone-50/70 p-5">
            <div className="flex items-center gap-3 mb-3">
              <div className="w-10 h-10 rounded-xl bg-blue-50 flex items-center justify-center text-blue-600">
                <Clock className="w-5 h-5" />
              </div>
              <span className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Check In</span>
            </div>
            <p className="text-lg font-bold text-stone-900">{formatTime(todayAttendance?.checkIn)}</p>
          </div>

          <div className="rounded-[2rem] border border-stone-100 bg-stone-50/70 p-5">
            <div className="flex items-center gap-3 mb-3">
              <div className="w-10 h-10 rounded-xl bg-amber-50 flex items-center justify-center text-amber-600">
                <TimerReset className="w-5 h-5" />
              </div>
              <span className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Check Out</span>
            </div>
            <p className="text-lg font-bold text-stone-900">{formatTime(todayAttendance?.checkOut)}</p>
          </div>
        </div>

        <div className="divide-y divide-stone-50">
          {attendanceRecords.length > 0 ? (
            attendanceRecords.map((record) => (
              <div key={record.id} className="p-6 flex items-center gap-4">
                <div className={cn(
                  "w-10 h-10 rounded-xl flex items-center justify-center border",
                  record.status === "present" || record.status === "half_day"
                    ? "bg-emerald-50 text-emerald-600 border-emerald-100"
                    : record.status === "leave"
                    ? "bg-amber-50 text-amber-600 border-amber-100"
                    : "bg-red-50 text-red-600 border-red-100"
                )}>
                  {record.status === "present" || record.status === "half_day" ? <CheckCircle className="w-5 h-5" /> : <XCircle className="w-5 h-5" />}
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <p className="font-bold text-stone-900 text-sm">{new Date(record.date).toLocaleDateString()}</p>
                    <span className={cn("px-2.5 py-1 rounded-full border text-[10px] font-black uppercase tracking-widest", getAttendanceTone(record.status))}>
                      {record.status.replace("_", " ")}
                    </span>
                  </div>
                  <p className="text-xs text-stone-500 mt-1">
                    In: {formatTime(record.checkIn)} | Out: {formatTime(record.checkOut)}
                  </p>
                  {record.notes ? <p className="text-xs text-stone-400 mt-1">{record.notes}</p> : null}
                </div>
                <ArrowRight className="w-4 h-4 text-stone-300" />
              </div>
            ))
          ) : (
            <div className="p-12 text-center">
              <p className="text-stone-400 font-medium">No attendance records found yet.</p>
            </div>
          )}
        </div>
      </div>

      {/* My Assigned Tasks */}
      <div className="bg-white rounded-[2.5rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="p-8 border-b border-stone-50 flex items-center justify-between">
          <div className="flex items-center gap-3">
             <div className="p-2 bg-amber-50 rounded-xl text-amber-600"><AlertCircle size={20} /></div>
             <h3 className="text-xl font-bold text-stone-900">My Pending Tasks</h3>
          </div>
          <span className="bg-stone-100 text-stone-500 px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest">
            {assignedTasks.length} Pending
          </span>
        </div>
        <div className="divide-y divide-stone-50">
          {assignedTasks.length > 0 ? (
            assignedTasks.map((task) => (
              <div key={task.id} className="p-6">
                <div className="flex items-start justify-between gap-4 mb-4">
                  <div className="flex-1">
                    <h4 className="font-bold text-stone-900 text-sm leading-tight">{task.title}</h4>
                    <p className="text-xs text-stone-500 mt-1 line-clamp-2">{task.description}</p>
                  </div>
                  <div className={cn(
                    "px-2.5 py-1 rounded-lg text-[10px] font-black uppercase tracking-widest shrink-0",
                    task.priority === 'high' ? "bg-red-50 text-red-600 border border-red-100" :
                    task.priority === 'medium' ? "bg-amber-50 text-amber-600 border border-amber-100" :
                    "bg-emerald-50 text-emerald-600 border border-emerald-100"
                  )}>
                    {task.priority}
                  </div>
                </div>
                
                <div className="flex items-center justify-between gap-4 pt-4 border-t border-stone-50">
                  <div className="flex items-center gap-2 text-stone-400">
                    <CalendarDays size={14} />
                    <span className="text-[10px] font-bold uppercase tracking-widest">
                      Due: {task.due_date ? new Date(task.due_date).toLocaleDateString() : 'No date'}
                    </span>
                  </div>
                  <button 
                    onClick={() => handleCompleteTask(task.id)}
                    className="px-4 py-2 bg-emerald-600 text-white rounded-xl text-[10px] font-black uppercase tracking-widest shadow-lg shadow-emerald-600/20 active:scale-95 transition-all flex items-center gap-2"
                  >
                    <CheckCircle size={14} /> Mark Done
                  </button>
                </div>
              </div>
            ))
          ) : (
            <div className="p-12 text-center">
              <div className="w-16 h-16 bg-stone-50 rounded-full flex items-center justify-center mx-auto mb-4 text-stone-300">
                 <CheckCircle size={32} />
              </div>
              <p className="text-stone-400 font-medium tracking-tight">All caught up! No tasks assigned.</p>
            </div>
          )}
        </div>
      </div>

      {/* Recently Registered Plants */}
      <div className="bg-white rounded-[2.5rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="p-8 border-b border-stone-50 flex items-center justify-between">
          <h3 className="text-xl font-bold text-stone-900">Recently Registered</h3>
          <div className="text-emerald-600 font-bold text-xs uppercase tracking-widest flex items-center gap-2">
            Inventory Sync <div className="w-1.5 h-1.5 bg-emerald-500 rounded-full animate-pulse" />
          </div>
        </div>
        <div className="divide-y divide-stone-50">
          {recentPlants.length > 0 ? (
            recentPlants.map((plant) => (
              <div key={plant.id} className="p-6 flex items-center gap-4 group">
                <div className={cn(
                  "w-10 h-10 rounded-xl flex items-center justify-center border",
                  plant.health === 'healthy' ? "bg-emerald-50 text-emerald-600 border-emerald-100" : "bg-amber-50 text-amber-600 border-amber-100"
                )}>
                  <Sprout className="w-5 h-5" />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between">
                    <p className="font-bold text-stone-900 text-sm group-hover:text-emerald-600 transition-colors uppercase tracking-tight">{plant.plantCode}</p>
                    <span className="text-[10px] font-black text-stone-400 uppercase tracking-widest">{plant.stage}</span>
                  </div>
                  <p className="text-xs text-stone-500 font-medium truncate">{plant.varietyName || "Walnut Sapling"}</p>
                </div>
                <ArrowRight className="w-4 h-4 text-stone-300" />
              </div>
            ))
          ) : (
            <div className="p-12 text-center text-stone-400 font-medium">
              No recent plant records found.
            </div>
          )}
        </div>
      </div>

      {/* My Plant Actions Feed */}
      <div className="bg-white rounded-[2.5rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="p-8 border-b border-stone-50 flex items-center justify-between">
          <h3 className="text-xl font-bold text-stone-900">My Plant Actions</h3>
          <button className="text-emerald-600 font-bold text-xs uppercase tracking-widest flex items-center gap-1">
             Action Feed <div className="w-1.5 h-1.5 bg-emerald-500 rounded-full" />
          </button>
        </div>
        <div className="divide-y divide-stone-50">
          {plantActions.length > 0 ? (
            plantActions.map((action) => (
              <div key={action.id} className="p-6 flex items-center gap-4">
                <div className="w-10 h-10 rounded-xl bg-stone-50 flex items-center justify-center text-stone-400">
                  {getActionIcon(action.action)}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="font-bold text-stone-900 text-sm capitalize">
                    {action.action.replace('_', ' ')}: <span className="text-emerald-600 font-black">{action.plantCode}</span>
                  </p>
                  <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mt-1">
                    {action.varietyName || "Nursery Asset"} • {new Date(action.timestamp).toLocaleString()}
                  </p>
                </div>
                <ArrowRight className="w-4 h-4 text-stone-300" />
              </div>
            ))
          ) : (
            <div className="p-12 text-center text-stone-400 font-medium">
              No plant actions registered yet today.
            </div>
          )}
        </div>
      </div>

      {/* Help Section */}
      <div className="bg-stone-900 rounded-[2.5rem] p-8 text-white relative overflow-hidden">
        <div className="absolute top-0 right-0 w-32 h-32 bg-emerald-500/20 rounded-full -mr-16 -mt-16 blur-2xl"></div>
        <h4 className="text-xl font-bold mb-2 relative z-10">Need Help?</h4>
        <p className="text-stone-400 text-sm mb-6 relative z-10 leading-relaxed">
          If you're having trouble with the RFID scanner or NFC tags, contact your supervisor.
        </p>
        <button className="bg-white text-stone-900 px-6 py-3 rounded-2xl font-bold text-sm relative z-10 active:scale-95 transition-all">
          Contact Support
        </button>
      </div>
    </div>
  );
}
