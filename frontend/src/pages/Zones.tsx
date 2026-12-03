import React, { useState, useEffect } from "react";
import { 
  Plus, 
  Search, 
  MapPin, 
  Layers, 
  Thermometer, 
  Droplets, 
  X, 
  Save,
  MoreVertical,
  Trash2,
  Edit2,
  CheckCircle2
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { Zone, UserProfile } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";

export default function Zones({ user }: { user: UserProfile }) {
  const [zones, setZones] = useState<Zone[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ show: boolean; message: string; type: "success" | "error" }>({
    show: false,
    message: "",
    type: "success",
  });
  const [newZone, setNewZone] = useState<Partial<Zone>>({
    type: 'greenhouse',
    capacity: 1000,
    currentCount: 0
  });

  const showToast = (message: string, type: "success" | "error" = "success") => {
    setToast({ show: true, message, type });
    setTimeout(() => setToast({ show: false, message: "", type: "success" }), 3000);
  };

  const fetchZones = async () => {
    if (!user.nurseryId) return;

    const { data, error } = await supabase
      .from('zones')
      .select('*')
      .eq('nursery_id', user.nurseryId);
    
    if (error) {
      console.error("Error fetching zones:", error);
    } else {
      setZones(data.map(z => ({
        id: z.id,
        nurseryId: z.nursery_id,
        name: z.name,
        type: z.type,
        capacity: z.capacity,
        currentCount: z.current_count,
        description: z.description,
        createdAt: z.created_at
      })) as Zone[]);
    }
    setLoading(false);
  };

  useEffect(() => {
    if (!user.nurseryId) {
      setLoading(false);
      return;
    }

    fetchZones();

    const channel = supabase
      .channel('zones_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'zones', filter: `nursery_id=eq.${user.nurseryId}` }, () => {
        fetchZones();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [user.nurseryId]);

  const handleAddZone = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from('zones')
        .insert({
          name: newZone.name,
          type: newZone.type,
          capacity: newZone.capacity,
          current_count: newZone.currentCount,
          description: newZone.description,
          nursery_id: user.nurseryId
        });

      if (error) throw error;

      fetchZones();
      setShowAddModal(false);
      setNewZone({ type: 'greenhouse', capacity: 1000, currentCount: 0 });
      showToast("Zone created successfully");
    } catch (error) {
      console.error(error);
      showToast("Failed to create zone", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteZone = async (id: string) => {
    if (!window.confirm("Are you sure you want to delete this zone?")) return;
    
    try {
      const { error } = await supabase
        .from('zones')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
      showToast("Zone deleted successfully");
    } catch (error) {
      console.error(error);
      showToast("Failed to delete zone", "error");
    }
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Nursery Zones</h2>
          <p className="text-stone-500 mt-1">Manage physical divisions and growing environments.</p>
        </div>
        <button 
          onClick={() => setShowAddModal(true)}
          className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
        >
          <Plus className="w-5 h-5" />
          Create New Zone
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {zones.map((zone) => (
          <motion.div
            key={zone.id}
            layout
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8 hover:shadow-xl transition-all group relative"
          >
            <div className="flex items-start justify-between mb-6">
              <div className={cn(
                "w-14 h-14 rounded-2xl flex items-center justify-center",
                zone.type === 'greenhouse' ? "bg-emerald-50 text-emerald-600" :
                zone.type === 'polyhouse' ? "bg-blue-50 text-blue-600" :
                zone.type === 'shade_net' ? "bg-amber-50 text-amber-600" :
                "bg-stone-50 text-stone-600"
              )}>
                <Layers className="w-7 h-7" />
              </div>
              <button 
                onClick={() => handleDeleteZone(zone.id)}
                className="p-2 text-stone-300 hover:text-red-500 transition-colors opacity-0 group-hover:opacity-100"
              >
                <Trash2 className="w-5 h-5" />
              </button>
            </div>

            <h3 className="text-xl font-bold text-stone-900 mb-2">{zone.name}</h3>
            <p className="text-stone-500 text-sm mb-6 line-clamp-2">{zone.description || "No description provided."}</p>

            <div className="space-y-4">
              <div className="flex items-center justify-between text-sm">
                <span className="text-stone-400 font-medium">Capacity</span>
                <span className="text-stone-900 font-bold">{zone.currentCount} / {zone.capacity} Plants</span>
              </div>
              <div className="w-full h-2 bg-stone-100 rounded-full overflow-hidden">
                <div 
                  className="h-full bg-emerald-500 transition-all duration-500" 
                  style={{ width: `${Math.min((zone.currentCount / zone.capacity) * 100, 100)}%` }}
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 mt-8 pt-6 border-t border-stone-50">
              <div className="flex items-center gap-2 text-stone-500">
                <Thermometer className="w-4 h-4" />
                <span className="text-xs font-bold">24°C</span>
              </div>
              <div className="flex items-center gap-2 text-stone-500">
                <Droplets className="w-4 h-4" />
                <span className="text-xs font-bold">65%</span>
              </div>
            </div>
          </motion.div>
        ))}
      </div>

      <AnimatePresence>
        {showAddModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="bg-white rounded-[2.5rem] w-full max-w-lg shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-8 border-b border-stone-100 flex justify-between items-center bg-stone-50/50 shrink-0">
                <h3 className="text-xl font-bold text-stone-900">Create New Zone</h3>
                <button onClick={() => setShowAddModal(false)} className="p-2 hover:bg-stone-200 rounded-xl transition-colors">
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleAddZone} className="space-y-6">
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Zone Name</label>
                      <input 
                        type="text" 
                        required
                        placeholder="e.g. North Greenhouse A"
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        onChange={(e) => setNewZone({...newZone, name: e.target.value})}
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Zone Type</label>
                      <select 
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        onChange={(e) => setNewZone({...newZone, type: e.target.value as any})}
                      >
                        <option value="greenhouse">Greenhouse</option>
                        <option value="polyhouse">Polyhouse</option>
                        <option value="open_field">Open Field</option>
                        <option value="shade_net">Shade Net</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Capacity (Plants)</label>
                      <input 
                        type="number" 
                        required
                        defaultValue={1000}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        onChange={(e) => setNewZone({...newZone, capacity: parseInt(e.target.value)})}
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Description</label>
                      <textarea 
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        rows={3}
                        onChange={(e) => setNewZone({...newZone, description: e.target.value})}
                      />
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-4 pt-6 sticky bottom-0 bg-white pb-2 border-t border-stone-100 mt-6">
                    <button
                      type="button"
                      onClick={() => setShowAddModal(false)}
                      className="w-full sm:flex-1 px-6 py-3 bg-stone-100 text-stone-600 rounded-2xl font-bold hover:bg-stone-200 transition-all"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="w-full sm:flex-1 px-6 py-3 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg flex items-center justify-center gap-2 disabled:opacity-50"
                    >
                      {saving ? "Creating..." : "Create Zone"}
                    </button>
                  </div>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Toast Notification */}
      <AnimatePresence>
        {toast.show && (
          <motion.div
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 50 }}
            className={cn(
              "fixed bottom-8 right-8 px-6 py-4 rounded-2xl shadow-2xl flex items-center gap-3 z-50",
              toast.type === "success" ? "bg-emerald-600 text-white" : "bg-red-600 text-white"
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
