import React, { useState, useEffect } from "react";
import { supabase } from "../lib/supabase";
import { 
  AlertCircle, CheckCircle, Activity, Info, 
  MapPin, Calendar, Users, Leaf, ArrowLeft,
  Clock, Edit, PlusSquare, QrCode, Loader2, BarChart2, Search,
  ShieldCheck, TrendingUp, X, ChevronRight
} from "lucide-react";
import { UserProfile, Plant } from "../types";
import aiBrainApi from "../services/aiBrainApi";
import { format } from "date-fns";
import { motion } from "motion/react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

const formatDate = (dateStr: string) => {
  if (!dateStr) return "N/A";
  try {
    return format(new Date(dateStr), 'MMM dd, yyyy');
  } catch {
    return "Invalid Date";
  }
};

const getStatusColor = (status: string) => {
  switch(status?.toLowerCase()) {
    case 'healthy': return 'bg-emerald-100 text-emerald-800 border-emerald-200';
    case 'needs attention': return 'bg-amber-100 text-amber-800 border-amber-200';
    case 'diseased': return 'bg-red-100 text-red-800 border-red-200';
    case 'grafted': return 'bg-blue-100 text-blue-800 border-blue-200';
    default: return 'bg-stone-100 text-stone-800 border-stone-200';
  }
};

const getActionIcon = (type: string) => {
  switch(type?.toLowerCase()) {
    case 'watering': return <div className="p-2 bg-blue-100 rounded-full text-blue-600"><Activity size={16} /></div>;
    case 'grafting': return <div className="p-2 bg-purple-100 rounded-full text-purple-600"><Activity size={16} /></div>;
    case 'inspection': return <div className="p-2 bg-amber-100 rounded-full text-amber-600"><Search size={16} /></div>;
    default: return <div className="p-2 bg-stone-100 rounded-full text-stone-600"><CheckCircle size={16} /></div>;
  }
};

export default function PlantDetail({ plantId, user }: { plantId: string; user: UserProfile | null }) {
  const [plant, setPlant] = useState<any>(null);
  const [actions, setActions] = useState<any[]>([]);
  const [workers, setWorkers] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  
  // QR generation state
  const [qrData, setQrData] = useState<any>(null);
  const [generatingQr, setGeneratingQr] = useState(false);
  
  // Action state
  const [showActionMenu, setShowActionMenu] = useState(false);
  const [showStatusMenu, setShowStatusMenu] = useState(false);

  // Fetch initial data & setup realtime subscription
  useEffect(() => {
    if (!plantId) {
       setError("Invalid QR / Plant not found");
       setLoading(false);
       return;
    }
    
    fetchPlantData();
    
    // 9. REAL-TIME BEHAVIOR
    const channel = supabase.channel('plant-actions')
      .on(
        'postgres_changes',
        { event: '*', schema: 'public', table: 'actions', filter: `plant_id=eq.${plantId}` },
        (payload) => {
          console.log('Realtime update received!', payload);
          fetchPlantData(); // Refresh data silently
        }
      )
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [plantId]);

  const fetchPlantData = async () => {
    try {
      // 1. Fetch Plant & Joins
      const { data: plantData, error: plantError } = await supabase
        .from('plants')
        .select(`
          *,
          plant_varieties (name, category),
          zones (name)
        `)
        .or(`id.eq.${plantId},qr_code.eq.${plantId},plant_code.eq.${plantId}`)
        .maybeSingle();
        
      if (plantError) throw plantError;
      if (!plantData) throw new Error("Invalid QR / Plant not found");

      // Calculate Age
      const plantedDate = new Date(plantData.planted_date);
      const ageDays = Math.floor((new Date().getTime() - plantedDate.getTime()) / (1000 * 60 * 60 * 24));
      
      setPlant({ ...plantData, calculated_age: ageDays });
      const currentPlantId = plantData.id;

      // 5. Fetch Activity Timeline (Chronological)
      const { data: actionsData } = await supabase
        .from('actions')
        .select(`*, workers (full_name, role)`)
        .eq('plant_id', currentPlantId)
        .order('timestamp', { ascending: false });
        
      setActions(actionsData || []);

      // 3. Assigned Workers (Extract unique from actions context)
      const uniqueWorkers: any[] = [];
      const workerIds = new Set();
      (actionsData || []).forEach(a => {
        if (a.worker_id && !workerIds.has(a.worker_id)) {
          workerIds.add(a.worker_id);
          uniqueWorkers.push({
            id: a.worker_id,
            name: a.workers?.full_name || 'Worker_' + a.worker_id.substring(0,4),
            role: a.workers?.role || 'Caretaker',
            date: a.timestamp
          });
        }
      });
      setWorkers(uniqueWorkers);

    } catch (err: any) {
      console.error(err);
      setError(err.message || "Invalid QR / Plant not found");
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateQR = async () => {
    if (!plant?.id) return;
    setGeneratingQr(true);
    
    // Completely frontend-native QR Generation for static hosting
    setTimeout(() => {
      const plantUrl = `https://plantiq.ktwr.in/plant/${plant.id}`;
      setQrData({
         plant_url: plantUrl,
         qr_image_url: `https://api.qrserver.com/v1/create-qr-code/?size=300x300&margin=10&data=${encodeURIComponent(plantUrl)}`
      });
      setGeneratingQr(false);
    }, 600);
  };

  const handleAddAction = async (type: string) => {
    if (!plant?.id || !user?.uid) return;
    setSaving(true);
    try {
      const { error: actionError } = await supabase
        .from('actions')
        .insert([{
          plant_id: plant.id,
          worker_id: user.uid,
          action_type: type.toLowerCase(),
          timestamp: new Date().toISOString(),
          metadata: { notes: `Registered via QR system on ${new Date().toLocaleString()}` }
        }]);

      if (actionError) throw actionError;
      setShowActionMenu(false);
      // Data will refresh via real-time subscription
    } catch (err: any) {
      alert("Failed to save action: " + err.message);
    } finally {
      setSaving(false);
    }
  };

  const handleUpdateStatus = async (status: string) => {
    if (!plant?.id) return;
    setSaving(true);
    try {
      const { error: statusError } = await supabase
        .from('plants')
        .update({ current_health: status.toLowerCase() })
        .eq('id', plant.id);

      if (statusError) throw statusError;
      setPlant({ ...plant, current_health: status });
      setShowStatusMenu(false);
    } catch (err: any) {
      alert("Failed to update status: " + err.message);
    } finally {
      setSaving(false);
    }
  };

  const isWorker = user?.role === 'nursery_owner' || user?.role === 'manager' || user?.role === 'worker';

  // 10. ERROR STATES
  if (loading) {
    return (
      <div className="flex h-screen items-center justify-center bg-stone-50">
        <div className="animate-pulse flex flex-col items-center">
          <Loader2 className="h-12 w-12 text-emerald-500 mb-4 animate-spin" />
          <p className="text-stone-500 font-medium tracking-tight">Accessing Digital Passport...</p>
        </div>
      </div>
    );
  }

  if (error || !plant) {
    return (
      <div className="min-h-screen bg-stone-50 flex flex-col items-center justify-center p-6 text-center">
        <div className="bg-white p-12 rounded-[3rem] shadow-xl border border-stone-200 flex flex-col items-center max-w-sm">
          <AlertCircle className="h-20 w-20 text-red-500 mb-6" />
          <h2 className="text-3xl font-black text-stone-900 mb-2 font-serif leading-tight">Plant Not Found</h2>
          <p className="text-stone-500 mb-8 font-medium">This QR code or ID does not exist in our nursery record.</p>
          <button onClick={() => window.history.back()} className="w-full px-6 py-4 bg-stone-900 text-white rounded-2xl font-bold shadow-lg active:scale-95 transition-all">Go Back</button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-stone-50 pb-32 md:pb-12 font-sans overflow-x-hidden">
      {/* Dynamic Header */}
      <div className="bg-white/80 backdrop-blur-xl px-4 md:px-6 py-4 sticky top-0 z-[60] flex items-center justify-between border-b border-stone-200">
         <div className="flex items-center min-w-0">
           <button onClick={() => window.history.back()} className="p-2 -ml-2 rounded-full hover:bg-stone-100 transition-colors shrink-0">
              <ArrowLeft size={24} className="text-stone-700" />
           </button>
           <h1 className="font-bold text-base md:text-lg text-stone-900 truncate px-2 md:px-4">
              {plant.plant_code || "Plant Trace"}
           </h1>
         </div>
         
         {/* Only show management tools to workers */}
         {isWorker && (
           <button 
             onClick={handleGenerateQR} 
             disabled={generatingQr} 
             className="p-2.5 rounded-2xl bg-emerald-50 text-emerald-600 hover:bg-emerald-100 transition-all active:scale-90 shrink-0"
             title="Create Labels"
           >
              {generatingQr ? <Loader2 size={24} className="animate-spin" /> : <QrCode size={22} />}
           </button>
         )}
      </div>

      <div className="max-w-4xl mx-auto p-4 md:p-8 space-y-6 md:space-y-8">
        
        {/* Management Alert for Workers */}
        {isWorker && !qrData && (
          <div className="bg-stone-900 rounded-[2.5rem] p-6 text-white flex flex-col md:flex-row items-center justify-between gap-4 shadow-xl">
             <div className="flex items-center gap-4 text-center md:text-left">
                <div className="p-3 bg-white/10 rounded-2xl"><ShieldCheck size={24} className="text-emerald-400" /></div>
                <div>
                  <p className="text-xs font-black uppercase tracking-widest text-emerald-400">Management Mode</p>
                  <p className="text-sm font-medium opacity-80 mt-0.5">You are viewing this plant as an authorized team member.</p>
                </div>
             </div>
             <button onClick={handleGenerateQR} className="px-6 py-2.5 bg-white text-stone-900 rounded-xl font-bold text-sm whitespace-nowrap active:scale-95 transition-all">
                Print Passport
             </button>
          </div>
        )}

        {/* QR CODE GENERATOR PANEL */}
        {qrData && (
          <motion.section 
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="bg-emerald-600 rounded-[2.5rem] shadow-xl p-6 md:p-8 flex flex-col md:flex-row items-center justify-between overflow-hidden relative"
          >
            <div className="text-white z-10 text-center md:text-left mb-6 md:mb-0">
              <h3 className="font-black text-2xl md:text-3xl font-serif mb-2 leading-tight">Digital Passport</h3>
              <p className="text-emerald-100 text-sm md:text-base font-medium mb-6 opacity-90">Scan this code to load this secure plant profile from any device.</p>
              <div className="flex flex-wrap gap-3 justify-center md:justify-start">
                <a href={qrData.qr_image_url} download className="inline-flex items-center text-[10px] font-black uppercase tracking-widest bg-white text-emerald-600 px-6 py-3 rounded-2xl shadow-lg hover:bg-emerald-50 transition-all active:scale-95">
                  Download Image
                </a>
              </div>
            </div>
            <div className="bg-white p-3 rounded-[2rem] shadow-2xl z-10 shrink-0">
               <img src={qrData.qr_image_url} alt="QR Code" className="w-32 h-32 md:w-40 md:h-40 object-cover rounded-2xl" />
            </div>
          </motion.section>
        )}

        {/* 1. HEADER SECTION (TOP CARD) */}
        <section className="bg-white rounded-[3rem] shadow-sm border border-stone-100 p-8 md:p-12 relative overflow-hidden card-shadow">
          <div className="absolute -right-12 -top-12 opacity-[0.04] pointer-events-none text-emerald-900">
            <Leaf size={280} />
          </div>
          
          <div className="flex flex-col md:flex-row justify-between items-start md:items-center mb-8 relative z-10 gap-6">
            <div className="w-full md:w-auto">
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.25em] mb-3">System Identifier: {plant.plant_code || "N/A"}</p>
              <h2 className="text-3xl md:text-5xl font-black text-stone-900 font-serif leading-none mb-3">
                {plant.plant_varieties?.name || plant.variety_name || "Standard Variety"}
              </h2>
              <div className="flex items-center gap-2">
                <span className="px-3 py-1 bg-stone-100 text-stone-500 rounded-lg text-[10px] font-black uppercase tracking-widest border border-stone-200">
                  {plant.plant_varieties?.category || "Common"}
                </span>
                <span className="text-stone-400 font-bold text-sm">·</span>
                <p className="text-stone-500 font-bold text-sm">{plant.calculated_age} Days Old</p>
              </div>
            </div>
            {/* Status Badge */}
            <div className={cn(
              "px-6 py-3 font-black rounded-[1.5rem] border text-xs tracking-widest uppercase shadow-sm flex items-center gap-2 whitespace-nowrap",
              getStatusColor(plant.current_health)
            )}>
              <Activity size={16} />
              {plant.current_health || 'Healthy'}
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-3 gap-8 pt-10 border-t border-stone-50">
            <div className="flex flex-col">
              <span className="flex items-center text-[10px] font-black text-stone-400 uppercase tracking-widest mb-2"><MapPin size={14} className="mr-2 text-emerald-500" /> Location</span>
              <span className="font-bold text-stone-800 text-lg">{plant.zones?.name || "Zone Alpha"}</span>
            </div>
            <div className="flex flex-col">
              <span className="flex items-center text-[10px] font-black text-stone-400 uppercase tracking-widest mb-2"><Calendar size={14} className="mr-2 text-emerald-500" /> Planted On</span>
              <span className="font-bold text-stone-800 text-lg">{formatDate(plant.planted_date)}</span>
            </div>
            <div className="flex flex-col">
              <span className="flex items-center text-[10px] font-black text-stone-400 uppercase tracking-widest mb-2"><ShieldCheck size={14} className="mr-2 text-emerald-500" /> Electronic RFID/ID</span>
              <span className="font-mono font-bold text-stone-600 bg-stone-50 px-3 py-1 rounded-lg border border-stone-100 truncate shadow-sm">
                {plant.nfc_uid || (plant.qr_code ? plant.qr_code.substring(0, 16).toUpperCase() : "N/A")}
              </span>
            </div>
          </div>
        </section>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
            {/* 2. LIVE STATUS PANEL */}
            <section className="bg-white p-6 md:p-8 rounded-[2.5rem] shadow-sm border border-stone-100 card-shadow">
              <h3 className="font-bold text-xl text-stone-900 mb-8 flex items-center font-serif">
                <Activity className="mr-3 text-emerald-500 w-6 h-6" /> Vitality Monitor
              </h3>
              <div className="space-y-4">
                <div className="flex justify-between items-center bg-stone-50/50 p-5 rounded-2xl border border-stone-100">
                  <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Health State</span>
                  <span className="font-black text-stone-900 capitalize text-sm">{plant.current_health || 'Healthy'}</span>
                </div>
                <div className="flex justify-between items-center bg-stone-50/50 p-5 rounded-2xl border border-stone-100">
                  <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Growth Phase</span>
                  <span className="font-black text-emerald-600 capitalize bg-emerald-50 px-4 py-1.5 rounded-xl text-sm border border-emerald-100">
                    {plant.stage || 'Seedling'}
                  </span>
                </div>
                <div className="flex justify-between items-center bg-stone-50/50 p-5 rounded-2xl border border-stone-100">
                  <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Last Event</span>
                  <div className="text-right">
                    <p className="font-black text-stone-900 capitalize text-sm">{actions[0] ? actions[0].action_type : 'Initialize'}</p>
                    <p className="text-[10px] text-stone-400 font-bold uppercase tracking-widest mt-0.5">
                      {actions[0] ? new Date(actions[0].timestamp).toLocaleDateString() : 'N/A'}
                    </p>
                  </div>
                </div>
              </div>
            </section>

            {/* 3. PLANT ATTRIBUTES SECTION */}
            <section className="bg-white p-6 md:p-8 rounded-[2.5rem] shadow-sm border border-stone-100 card-shadow">
              <h3 className="font-bold text-xl text-stone-900 mb-8 flex items-center font-serif">
                <Info className="mr-3 text-emerald-500 w-6 h-6" /> Batch Anatomy
              </h3>
              <div className="grid grid-cols-2 gap-4">
                <div className="p-5 border border-stone-50 bg-stone-50/30 rounded-2xl">
                  <span className="text-[10px] uppercase font-black text-stone-400 tracking-widest">Category</span>
                  <p className="font-black text-stone-800 mt-2 text-sm">{plant.plant_varieties?.category || "Nursery"}</p>
                </div>
                <div className="p-5 border border-stone-50 bg-stone-50/30 rounded-2xl">
                  <span className="text-[10px] uppercase font-black text-stone-400 tracking-widest">Cultivar</span>
                  <p className="font-black text-stone-800 mt-2 text-sm truncate">{plant.plant_varieties?.name || plant.variety_name || "Common"}</p>
                </div>
                <div className="p-5 border border-stone-50 bg-stone-50/30 rounded-2xl">
                  <span className="text-[10px] uppercase font-black text-stone-400 tracking-widest">Growth Day</span>
                  <p className="font-black text-stone-800 mt-2 text-sm">{plant.calculated_age} Days</p>
                </div>
                <div className="p-5 border border-stone-50 bg-stone-50/30 rounded-2xl">
                  <span className="text-[10px] uppercase font-black text-stone-400 tracking-widest">Environment</span>
                  <p className="font-black text-stone-800 mt-2 text-sm capitalize">{plant.zones?.soil_type || "Nursery"}</p>
                </div>
              </div>
            </section>
        </div>

        {/* 4. ACTIVITY METRICS */}
        <section className="bg-stone-900 p-8 rounded-[3rem] shadow-2xl text-white relative overflow-hidden">
          <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/20 to-transparent pointer-events-none" />
          <div className="flex items-center gap-4 mb-8 relative z-10">
            <div className="bg-emerald-500 p-3 rounded-2xl text-white shadow-lg"><BarChart2 size={24} /></div>
            <div>
              <h3 className="font-bold text-xl font-serif leading-none">Activity Metrics</h3>
              <p className="text-stone-400 text-xs mt-1.5 font-bold uppercase tracking-widest">Nursery Cloud Sync</p>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-6 relative z-10">
             <div className="text-center md:text-left">
                <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] mb-3">Timeline Events</p>
                <p className="text-4xl font-black text-white">{actions?.length || 0}</p>
             </div>
             <div className="text-center md:text-left border-x border-white/5 px-4 md:px-8">
                <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] mb-3">7-Day Velocity</p>
                <div className="flex items-center justify-center md:justify-start gap-2">
                  <p className="text-4xl font-black text-emerald-400">
                    {actions.filter(a => (new Date().getTime() - new Date(a.timestamp).getTime()) < 604800000).length}
                  </p>
                  <TrendingUp size={16} className="text-emerald-400 mb-2" />
                </div>
             </div>
             <div className="text-center md:text-left">
                <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] mb-3">Vital Sign</p>
                <p className={cn(
                  "text-lg font-black mt-1 uppercase tracking-widest",
                  plant.current_health === 'diseased' ? "text-red-400" : 
                  plant.current_health === 'stressed' ? "text-amber-400" : "text-emerald-400"
                )}>
                  {plant.current_health === 'healthy' ? 'OPTIMAL' : 'MONITOR'}
                </p>
             </div>
          </div>
        </section>

        {/* 5. ASSIGNED RESOURCE TEAM */}
        <section className="bg-white p-8 md:p-10 rounded-[3rem] shadow-sm border border-stone-100 card-shadow">
          <h3 className="font-bold text-xl text-stone-900 mb-8 flex items-center font-serif leading-none">
            <Users className="mr-3 text-emerald-500 w-6 h-6" /> Assigned Resource Team
          </h3>
          {workers.length === 0 ? (
            <div className="bg-stone-50 rounded-[2rem] p-12 text-center border-2 border-dashed border-stone-100">
              <Users size={32} className="mx-auto text-stone-300 mb-4" />
              <p className="text-stone-400 font-bold uppercase tracking-widest text-xs">No personnel records yet</p>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {workers.map((worker) => (
                <div key={worker.id} className="flex items-center p-5 bg-stone-50/50 border border-stone-100 rounded-3xl group hover:border-emerald-200 hover:bg-white transition-all">
                  <div className="h-14 w-14 rounded-2xl bg-white text-emerald-800 font-black flex items-center justify-center text-lg shrink-0 border border-stone-100 shadow-sm mr-4 group-hover:scale-110 group-hover:bg-emerald-600 group-hover:text-white transition-all">
                     {worker.name.charAt(0)}
                  </div>
                  <div className="min-w-0">
                     <p className="font-black text-stone-900 text-base truncate">{worker.name}</p>
                     <p className="text-[10px] font-black text-emerald-600 uppercase tracking-[0.15em] mt-1">{worker.role || 'Caretaker'}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 6. ACTIVITY TIMELINE */}
        <section className="bg-white p-8 md:p-12 rounded-[3.5rem] shadow-sm border border-stone-100 card-shadow">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between mb-12 pb-8 border-b border-stone-50 gap-4">
            <h3 className="font-black text-2xl text-stone-900 flex items-center font-serif leading-none">
              <Clock className="mr-4 text-emerald-500 w-7 h-7" /> Lifecycle Feed
            </h3>
            <span className="text-[10px] font-black bg-stone-900 text-white px-5 py-2 rounded-full uppercase tracking-widest shadow-lg self-start">
              {actions.length} Historical Records
            </span>
          </div>
          
          {actions.length === 0 ? (
            <div className="text-center py-20">
               <AlertCircle className="w-16 h-16 text-stone-200 mx-auto mb-6" />
               <p className="font-black text-stone-900 text-xl leading-none">No lifecycle events</p>
               <p className="text-stone-400 font-medium mt-3">Personnel will log activities during inspection rounds.</p>
            </div>
          ) : (
            <div className="relative border-l-[3px] border-stone-100 ml-4 md:ml-8 pb-4 space-y-12">
              {actions.map((action, idx) => (
                <div key={action.id} className="relative pl-10 md:pl-14">
                  {/* Timeline Node */}
                  <div className="absolute -left-[23px] top-0 bg-white p-1 rounded-full border-2 border-stone-100 shadow-xl group-hover:scale-110 transition-transform">
                    {getActionIcon(action.action_type)}
                  </div>
                  
                  {/* Event Content */}
                  <div className="group">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
                      <div>
                        <h4 className="font-black text-stone-900 text-xl capitalize leading-none">{action.action_type}</h4>
                        <p className="text-[10px] font-black text-emerald-600 uppercase tracking-[0.2em] mt-2">
                           {action.workers?.full_name || 'Worker Record'}
                        </p>
                      </div>
                      <div className="text-left sm:text-right bg-stone-50 sm:bg-transparent p-3 sm:p-0 rounded-2xl border border-stone-100 sm:border-none">
                        <p className="font-black text-stone-900 text-sm">
                          {format(new Date(action.timestamp), 'MMM dd, yyyy')}
                        </p>
                        <p className="text-[10px] font-black text-stone-400 uppercase tracking-widest mt-1">
                          {format(new Date(action.timestamp), 'hh:mm a')}
                        </p>
                      </div>
                    </div>
                    
                    <div className="bg-stone-50/50 border border-stone-100 p-6 rounded-[2rem] hover:bg-white hover:border-emerald-200 hover:shadow-xl transition-all">
                      <p className="text-sm font-medium text-stone-600 leading-relaxed italic border-l-4 border-emerald-500 pl-6">
                        <span className="font-black not-italic block mb-2 text-[10px] text-stone-400 uppercase tracking-[0.2em]">Caretaker Notes</span>
                        {action.metadata?.notes || `The ${action.action_type} procedure was performed and verified successfully.`}
                      </p>
                    </div>
                  </div>
                </div>
              ))}
              
              {/* Origin Node */}
              <div className="relative pl-10 md:pl-14 pt-4">
                <div className="absolute -left-[23px] top-4 bg-emerald-600 p-2.5 rounded-full text-white shadow-xl">
                  <CheckCircle size={18} />
                </div>
                <div className="pt-2">
                   <h4 className="font-black text-stone-900 text-lg leading-none">Record Initialized</h4>
                   <p className="text-stone-400 text-xs font-bold uppercase tracking-widest mt-2">{formatDate(plant.planted_date)}</p>
                </div>
              </div>
            </div>
          )}
        </section>

      </div>

      {/* 8. DYNAMIC ACTION BAR (MANAGEMENT OR PUBLIC) */}
      <div className="fixed bottom-0 left-0 right-0 p-4 md:p-8 bg-white/80 backdrop-blur-2xl border-t border-stone-200 shadow-[0_-20px_60px_rgba(0,0,0,0.1)] z-[100] flex gap-3 md:gap-5 justify-center safe-bottom">
        {isWorker ? (
          <>
            <button 
              onClick={() => setShowStatusMenu(true)}
              className="flex-1 min-w-[130px] max-w-[180px] flex flex-col items-center justify-center bg-stone-900 text-white rounded-[2rem] py-4 md:py-6 shadow-xl hover:bg-black transition-all active:scale-95 border-b-4 border-stone-700"
            >
              <Edit size={22} className="mb-2 text-stone-400" />
              <span className="font-black text-xs uppercase tracking-widest">Update</span>
            </button>
            <button 
              onClick={() => setShowActionMenu(true)}
              className="flex-1 min-w-[130px] max-w-[180px] flex flex-col items-center justify-center bg-emerald-600 text-white rounded-[2rem] py-4 md:py-6 shadow-xl hover:bg-emerald-700 transition-all active:scale-95 border-b-4 border-emerald-800"
            >
              <PlusSquare size={22} className="mb-2 text-emerald-300" />
              <span className="font-black text-xs uppercase tracking-widest">Log Action</span>
            </button>
          </>
        ) : (
          <button 
            onClick={() => alert("Coming Soon!")}
            className="w-full max-w-lg bg-stone-900 text-white rounded-[2rem] py-5 md:py-6 shadow-2xl hover:bg-black transition-all active:scale-95 flex items-center justify-center gap-3 group border-b-4 border-stone-700 font-serif"
          >
            <PlusSquare size={24} className="text-emerald-400 group-hover:scale-110 transition-transform" />
            <span className="font-black text-lg md:text-xl uppercase tracking-widest">Buy This Plant Now</span>
          </button>
        )}
      </div>

      {/* Action Overlays for Workers */}
      {isWorker && showActionMenu && (
        <div className="fixed inset-0 bg-stone-950/80 backdrop-blur-md z-[200] flex items-end justify-center p-4" onClick={() => setShowActionMenu(false)}>
          <div className="bg-white w-full max-w-md rounded-[3rem] p-10 pb-16 space-y-4 animate-in slide-in-from-bottom duration-500" onClick={e => e.stopPropagation()}>
            <div className="flex justify-between items-center mb-6">
              <h3 className="text-2xl font-black text-stone-900 font-serif">Select Action</h3>
              <button onClick={() => setShowActionMenu(false)} className="p-2 bg-stone-50 rounded-full text-stone-400"><X size={20} /></button>
            </div>
            {['Watering', 'Inspection', 'Grafting', 'Fertilization'].map(action => (
              <button 
                key={action}
                disabled={saving}
                onClick={() => handleAddAction(action)}
                className="w-full py-5 text-left px-8 rounded-3xl bg-stone-50 hover:bg-emerald-600 hover:text-white font-black uppercase tracking-widest text-xs transition-all flex justify-between items-center shadow-sm group"
              >
                {action}
                {saving ? <Loader2 className="animate-spin h-5 w-5" /> : <ChevronRight size={18} className="group-hover:translate-x-1 transition-transform" />}
              </button>
            ))}
          </div>
        </div>
      )}

      {isWorker && showStatusMenu && (
        <div className="fixed inset-0 bg-stone-950/80 backdrop-blur-md z-[200] flex items-end justify-center p-4" onClick={() => setShowStatusMenu(false)}>
          <div className="bg-white w-full max-w-md rounded-[3rem] p-10 pb-16 space-y-4 animate-in slide-in-from-bottom duration-500" onClick={e => e.stopPropagation()}>
            <div className="flex justify-between items-center mb-6">
              <h3 className="text-2xl font-black text-stone-900 font-serif">Change Health</h3>
              <button onClick={() => setShowStatusMenu(false)} className="p-2 bg-stone-50 rounded-full text-stone-400"><X size={20} /></button>
            </div>
            {['Healthy', 'Needs Attention', 'Diseased', 'Grafted'].map(status => (
              <button 
                key={status}
                disabled={saving}
                onClick={() => handleUpdateStatus(status)}
                className="w-full py-5 text-left px-8 rounded-3xl bg-stone-100/50 hover:bg-stone-900 hover:text-white font-black uppercase tracking-widest text-xs transition-all flex justify-between items-center shadow-sm group"
              >
                <div className="flex items-center">
                  <div className={cn("w-3 h-3 rounded-full mr-4 shadow-sm", getStatusColor(status).split(' ')[0])} />
                  {status}
                </div>
                {saving ? <Loader2 className="animate-spin h-5 w-5" /> : <ChevronRight size={18} className="group-hover:translate-x-1 transition-transform" />}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
