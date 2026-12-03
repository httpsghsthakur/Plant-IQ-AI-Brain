import React, { useState, useEffect } from "react";
import { 
  Building2, 
  MapPin, 
  Layers, 
  Plus, 
  Save, 
  Trash2, 
  AlertCircle,
  CheckCircle2,
  Info,
  ChevronRight,
  Settings,
  Image as ImageIcon,
  X,
  Copy,
  Users
} from "lucide-react";
import { UserProfile, Nursery, Zone } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { supabase } from "../lib/supabase";

export default function NurserySettings({ user }: { user: UserProfile }) {
  const [nursery, setNursery] = useState<Nursery | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [activeTab, setActiveTab] = useState<'profile' | 'zones'>('profile');
  const [copied, setCopied] = useState(false);

  const copyToClipboard = (text: string) => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };
  const [showZoneModal, setShowZoneModal] = useState(false);
  const [editingZone, setEditingZone] = useState<Partial<Zone> | null>(null);
  const [showCreateNurseryModal, setShowCreateNurseryModal] = useState(false);
  const [newNursery, setNewNursery] = useState<Partial<Nursery>>({
    name: "",
    type: "commercial",
    capacity: 1000,
    address: "",
    city: "",
    state: "",
    latitude: undefined,
    longitude: undefined,
  });

  const [pendingCount, setPendingCount] = useState(0);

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
      .channel('pending-workers-settings')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'profiles' }, fetchPending)
      .subscribe();
    
    return () => { supabase.removeChannel(sub); };
  }, [user.nurseryId]);

  const parseCoordinate = (value: string) => {
    if (!value.trim()) {
      return undefined;
    }

    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : undefined;
  };

  const fetchData = async () => {
    if (!user.nurseryId) return;
    try {
      // Fetch Nursery
      const { data: nurseryData } = await supabase
        .from('nurseries')
        .select('*')
        .eq('id', user.nurseryId)
        .single();
      if (nurseryData) {
        setNursery({
          id: nurseryData.id,
          name: nurseryData.name,
          ownerId: nurseryData.owner_id,
          description: nurseryData.description,
          type: nurseryData.type,
          address: nurseryData.address,
          city: nurseryData.city,
          state: nurseryData.state,
          pincode: nurseryData.pincode,
          latitude: nurseryData.latitude,
          longitude: nurseryData.longitude,
          capacity: nurseryData.capacity,
          isVerified: nurseryData.is_verified,
          createdAt: nurseryData.created_at,
          logoUrl: nurseryData.logo_url,
          coverPhotoUrl: nurseryData.cover_photo_url,
          registrationNumber: nurseryData.registration_number,
          licenseDocumentUrl: nurseryData.license_document_url,
          subscriptionId: nurseryData.subscription_id
        } as Nursery);
      }

      // Fetch Zones
      const { data: zonesData } = await supabase
        .from('zones')
        .select('*')
        .eq('nursery_id', user.nurseryId);
      if (zonesData) {
        setZones(zonesData.map(z => ({
          id: z.id,
          nurseryId: z.nursery_id,
          name: z.name,
          type: z.type,
          capacity: z.capacity,
          currentCount: z.current_count,
          description: z.description,
          createdAt: z.created_at,
          climateZone: z.climate_zone,
          soilType: z.soil_type
        })) as Zone[]);
      }

    } catch (error) {
      console.error('Error fetching nursery settings:', error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!user.nurseryId) {
      setLoading(false);
      return;
    }

    fetchData();

    // Real-time subscriptions
    const nurserySub = supabase
      .channel('nursery-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'nurseries', filter: `id=eq.${user.nurseryId}` }, fetchData)
      .subscribe();

    const zonesSub = supabase
      .channel('zones-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'zones', filter: `nursery_id=eq.${user.nurseryId}` }, fetchData)
      .subscribe();

    return () => {
      supabase.removeChannel(nurserySub);
      supabase.removeChannel(zonesSub);
    };
  }, [user.nurseryId]);

  const handleUpdateNursery = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!nursery || !user.nurseryId) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from('nurseries')
        .update({
          name: nursery.name,
          description: nursery.description,
          type: nursery.type,
          capacity: nursery.capacity,
          address: nursery.address,
          city: nursery.city,
          state: nursery.state,
          latitude: typeof nursery.latitude === 'number' && Number.isFinite(nursery.latitude) ? nursery.latitude : null,
          longitude: typeof nursery.longitude === 'number' && Number.isFinite(nursery.longitude) ? nursery.longitude : null,
          updated_at: new Date().toISOString()
        })
        .eq('id', user.nurseryId);
      
      if (error) throw error;
      showToast("Nursery profile updated successfully!", "success");
    } catch (error: any) {
      console.error('Error updating nursery:', error);
      showToast(error.message || "Failed to update nursery.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleSaveZone = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingZone || !user.nurseryId) return;

    setSaving(true);
    try {
      if (editingZone.id) {
        const { error } = await supabase
          .from('zones')
          .update({
            name: editingZone.name,
            type: editingZone.type,
            capacity: editingZone.capacity,
            description: editingZone.description,
            climate_zone: editingZone.climateZone || 'hot_dry',
            soil_type: editingZone.soilType || 'loamy',
            updated_at: new Date().toISOString()
          })
          .eq('id', editingZone.id);
        if (error) throw error;
        fetchData();
        showToast("Zone updated successfully!", "success");
      } else {
        const { error } = await supabase
          .from('zones')
          .insert([{
            name: editingZone.name,
            type: editingZone.type,
            capacity: editingZone.capacity,
            description: editingZone.description,
            climate_zone: editingZone.climateZone || 'hot_dry',
            soil_type: editingZone.soilType || 'loamy',
            nursery_id: user.nurseryId,
            created_at: new Date().toISOString(),
            current_count: 0
          }]);
        if (error) throw error;
        fetchData();
        showToast("Zone created successfully!", "success");
      }
      setShowZoneModal(false);
      setEditingZone(null);
    } catch (error: any) {
      console.error('Error saving zone:', error);
      showToast(error.message || "Failed to save zone.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteZone = async (id: string) => {
    if (!window.confirm("Are you sure you want to delete this zone? All associated plant data will lose its zone reference.")) return;
    try {
      const { error } = await supabase
        .from('zones')
        .delete()
        .eq('id', id);
      if (error) throw error;
      fetchData();
      showToast("Zone deleted successfully!", "success");
    } catch (error: any) {
      console.error('Error deleting zone:', error);
      showToast(error.message || "Failed to delete zone.", "error");
    }
  };

  const handleCreateNursery = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const { data, error } = await supabase
        .from('nurseries')
        .insert([{
          name: newNursery.name,
          type: newNursery.type,
          capacity: newNursery.capacity,
          address: newNursery.address,
          city: newNursery.city,
          state: newNursery.state,
          latitude: typeof newNursery.latitude === 'number' && Number.isFinite(newNursery.latitude) ? newNursery.latitude : null,
          longitude: typeof newNursery.longitude === 'number' && Number.isFinite(newNursery.longitude) ? newNursery.longitude : null,
          owner_id: user.uid,
          is_verified: false,
          created_at: new Date().toISOString()
        }])
        .select()
        .single();

      if (error) throw error;

      if (data) {
        // Update user profile with new nursery_id
        const { error: profileError } = await supabase
          .from('profiles')
          .update({ nursery_id: data.id })
          .eq('id', user.uid);
        
        if (profileError) throw profileError;
        
        showToast("Nursery created successfully!", "success");
        // Force reload or update local state if possible
        setTimeout(() => window.location.reload(), 1000);
      }
    } catch (error: any) {
      console.error('Error creating nursery:', error);
      showToast(error.message || "Failed to create nursery.", "error");
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-emerald-600"></div>
      </div>
    );
  }

  if (!user.nurseryId) {
    return (
      <div className="max-w-2xl mx-auto text-center py-20">
        <div className="bg-white p-12 rounded-[3rem] border border-stone-100 shadow-xl">
          <div className="w-20 h-20 bg-emerald-50 text-emerald-600 rounded-[2rem] flex items-center justify-center mx-auto mb-8">
            <Building2 className="w-10 h-10" />
          </div>
          <h2 className="text-3xl font-bold text-stone-900 font-serif italic">Welcome to PlantIQ</h2>
          <p className="text-stone-500 mt-4 text-lg leading-relaxed">Your account is not currently associated with a nursery. You can create a new nursery profile to start managing your walnut plantation.</p>
          
          <div className="mt-12 space-y-4">
            <button 
              onClick={() => setShowCreateNurseryModal(true)}
              className="w-full py-5 bg-emerald-600 text-white rounded-[2rem] font-bold text-lg shadow-xl shadow-emerald-600/20 hover:bg-emerald-700 transition-all flex items-center justify-center gap-3"
            >
              <Plus className="w-6 h-6" />
              Create New Nursery
            </button>
            <p className="text-stone-400 text-sm font-medium">Already have a nursery? Contact your administrator to be added.</p>
          </div>
        </div>

        {/* Create Nursery Modal */}
        <AnimatePresence>
          {showCreateNurseryModal && (
            <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/60 backdrop-blur-md text-left">
              <motion.div
                initial={{ opacity: 0, scale: 0.95, y: 20 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.95, y: 20 }}
                className="bg-white rounded-[3rem] w-full max-w-2xl shadow-2xl overflow-hidden border border-stone-100 flex flex-col max-h-[90vh]"
              >
                <div className="p-6 md:p-10 border-b border-stone-100 flex justify-between items-center bg-stone-50/50 shrink-0">
                  <div>
                    <h3 className="text-xl md:text-2xl font-bold text-stone-900 font-serif">Setup Your Nursery</h3>
                    <p className="text-xs md:text-sm text-stone-400 font-medium mt-1">Provide basic details to get started.</p>
                  </div>
                  <button 
                    onClick={() => setShowCreateNurseryModal(false)}
                    className="p-2 md:p-3 hover:bg-stone-200 rounded-2xl transition-all"
                  >
                    <X className="w-5 h-5 md:w-6 md:h-6 text-stone-400" />
                  </button>
                </div>
                
                <div className="overflow-y-auto p-6 md:p-10">
                  <form onSubmit={handleCreateNursery} className="space-y-8">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
                      <div className="col-span-1 md:col-span-2 space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">Nursery Name</label>
                        <input 
                          type="text" 
                          value={newNursery.name}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, name: e.target.value }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          placeholder="e.g. Green Valley Walnut Nursery"
                          required
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">Type</label>
                        <input 
                          type="text"
                          list="setup-nursery-types"
                          value={newNursery.type}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, type: e.target.value as any }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          placeholder="e.g. Commercial, Research"
                        />
                        <datalist id="setup-nursery-types">
                          <option value="commercial">Commercial</option>
                          <option value="research">Research</option>
                          <option value="government">Government</option>
                          <option value="private">Private</option>
                        </datalist>
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">Capacity (Plants)</label>
                        <input 
                          type="number" 
                          value={newNursery.capacity}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, capacity: parseInt(e.target.value) }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          required
                        />
                      </div>
                      <div className="col-span-1 md:col-span-2 space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">Address</label>
                        <input 
                          type="text" 
                          value={newNursery.address}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, address: e.target.value }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          placeholder="Street address"
                          required
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">City</label>
                        <input 
                          type="text" 
                          value={newNursery.city}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, city: e.target.value }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          required
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">State</label>
                        <input 
                          type="text" 
                          value={newNursery.state}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, state: e.target.value }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          required
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">Latitude</label>
                        <input 
                          type="number"
                          step="any"
                          value={newNursery.latitude ?? ""}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, latitude: parseCoordinate(e.target.value) }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          placeholder="e.g. 34.083656"
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-stone-400 uppercase tracking-[0.2em] ml-1">Longitude</label>
                        <input 
                          type="number"
                          step="any"
                          value={newNursery.longitude ?? ""}
                          onChange={(e) => setNewNursery(prev => ({ ...prev, longitude: parseCoordinate(e.target.value) }))}
                          className="w-full px-5 py-4 bg-stone-50 border border-stone-200 rounded-2xl font-medium focus:ring-2 focus:ring-emerald-500 transition-all"
                          placeholder="e.g. 74.797371"
                        />
                      </div>
                    </div>

                    <div className="flex flex-col sm:flex-row gap-4 pt-6 sticky bottom-0 bg-white pb-2 border-t border-stone-100 mt-6">
                      <button
                        type="button"
                        onClick={() => setShowCreateNurseryModal(false)}
                        className="w-full sm:flex-1 px-8 py-4 bg-stone-100 text-stone-600 rounded-2xl font-bold hover:bg-stone-200 transition-all uppercase tracking-widest text-xs"
                      >
                        Cancel
                      </button>
                      <button
                        type="submit"
                        disabled={saving}
                        className="w-full sm:flex-1 px-8 py-4 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-xl shadow-emerald-600/20 flex items-center justify-center gap-3 uppercase tracking-widest text-xs disabled:opacity-50"
                      >
                        {saving ? "Creating..." : (
                          <>
                            <Save className="w-5 h-5" />
                            Create Nursery
                          </>
                        )}
                      </button>
                    </div>
                  </form>
                </div>
              </motion.div>
            </div>
          )}
        </AnimatePresence>
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto space-y-8">
      {/* Toast Notification */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className={cn(
              "fixed top-6 right-6 z-[100] px-6 py-4 rounded-2xl shadow-2xl flex items-center gap-3 font-bold text-sm",
              toast.type === 'success' ? "bg-emerald-500 text-white" : "bg-red-500 text-white"
            )}
          >
            <Building2 className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <h2 className="text-3xl font-bold text-stone-900 flex items-center gap-3">
            <Settings className="w-8 h-8 text-emerald-600" />
            Nursery Management
          </h2>
          <p className="text-stone-500 mt-1">Configure your nursery profile and organizational structure.</p>
        </div>
      </div>

      {pendingCount > 0 && (
        <motion.div 
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="bg-amber-50 border border-amber-200 p-6 rounded-[2.5rem] flex flex-col sm:flex-row items-center justify-between gap-4 shadow-sm"
        >
          <div className="flex items-center gap-4 text-center sm:text-left">
            <div className="w-12 h-12 bg-amber-100 rounded-2xl flex items-center justify-center shrink-0">
              <Users className="w-6 h-6 text-amber-600" />
            </div>
            <div>
              <h4 className="text-lg font-bold text-amber-900">{pendingCount} Pending Worker Approval{pendingCount > 1 ? 's' : ''}</h4>
              <p className="text-amber-700/70 text-sm font-medium">New workers are waiting for your approval to join the nursery.</p>
            </div>
          </div>
          <button 
            onClick={() => {
              window.dispatchEvent(new CustomEvent('navigate-to-tab', { detail: 'workers' }));
            }}
            className="bg-amber-600 hover:bg-amber-700 text-white px-8 py-3 rounded-2xl font-bold text-sm shadow-lg shadow-amber-600/20 transition-all flex items-center gap-2 whitespace-nowrap"
          >
            Go to Workers Page <ChevronRight className="w-4 h-4" />
          </button>
        </motion.div>
      )}

      {/* Tabs */}
      <div className="flex gap-2 p-1 bg-stone-100 rounded-2xl w-fit">
        <button
          onClick={() => setActiveTab('profile')}
          className={cn(
            "px-6 py-2.5 rounded-xl text-sm font-bold transition-all",
            activeTab === 'profile' ? "bg-white text-emerald-600 shadow-sm" : "text-stone-500 hover:text-stone-700"
          )}
        >
          Nursery Profile
        </button>
        <button
          onClick={() => setActiveTab('zones')}
          className={cn(
            "px-6 py-2.5 rounded-xl text-sm font-bold transition-all",
            activeTab === 'zones' ? "bg-white text-emerald-600 shadow-sm" : "text-stone-500 hover:text-stone-700"
          )}
        >
          Zones & Blocks
        </button>
      </div>

      <AnimatePresence mode="wait">
        {activeTab === 'profile' ? (
          <motion.div
            key="profile"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="bg-white rounded-[2.5rem] border border-stone-100 shadow-xl overflow-hidden"
          >
            <form onSubmit={handleUpdateNursery} className="p-8 space-y-8">
              {/* Access & Onboarding Section */}
              <div className="bg-emerald-50/50 p-6 rounded-3xl border border-emerald-100 flex flex-col md:flex-row items-center justify-between gap-6">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 bg-emerald-100 text-emerald-600 rounded-2xl flex items-center justify-center shrink-0">
                    <Users className="w-6 h-6" />
                  </div>
                  <div>
                    <h4 className="text-sm font-bold text-stone-900">Worker Onboarding</h4>
                    <p className="text-xs text-stone-500 font-medium mt-0.5">Share this ID with your staff to let them join your nursery.</p>
                  </div>
                </div>
                
                <div className="flex items-center gap-2 bg-white p-2 pl-4 rounded-2xl border border-emerald-200 shadow-sm w-full md:w-auto">
                  <span className="font-mono text-sm font-bold text-emerald-700 tracking-wider uppercase">{nursery?.id}</span>
                  <button
                    type="button"
                    onClick={() => copyToClipboard(nursery?.id || "")}
                    className={cn(
                      "p-2 rounded-xl transition-all flex items-center gap-2 text-xs font-bold",
                      copied ? "bg-emerald-500 text-white" : "bg-emerald-50 text-emerald-600 hover:bg-emerald-100"
                    )}
                  >
                    {copied ? (
                      <>
                        <CheckCircle2 className="w-4 h-4" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-4 h-4" />
                        Copy ID
                      </>
                    )}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <div className="space-y-6">
                  <h3 className="text-lg font-bold text-stone-900 flex items-center gap-2">
                    <Info className="w-5 h-5 text-emerald-600" />
                    Basic Information
                  </h3>
                  
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Nursery ID (Read-only)</label>
                      <div className="flex items-center gap-2">
                        <input 
                          type="text" 
                          value={nursery?.id || ""}
                          readOnly
                          className="w-full px-4 py-3 bg-stone-100 border border-stone-200 rounded-xl font-mono text-sm text-stone-500 cursor-not-allowed"
                        />
                        <button
                          type="button"
                          onClick={() => copyToClipboard(nursery?.id || "")}
                          className="p-3 bg-stone-100 hover:bg-stone-200 rounded-xl text-stone-500 transition-all"
                          title="Copy ID"
                        >
                          <Copy className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Nursery Name</label>
                      <input 
                        type="text" 
                        value={nursery?.name || ""}
                        onChange={(e) => setNursery(prev => prev ? ({ ...prev, name: e.target.value }) : null)}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        required
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Description</label>
                      <textarea 
                        value={nursery?.description || ""}
                        onChange={(e) => setNursery(prev => prev ? ({ ...prev, description: e.target.value }) : null)}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500 h-24"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Type</label>
                        <input 
                          type="text"
                          list="nursery-types"
                          value={nursery?.type || ""}
                          onChange={(e) => setNursery(prev => prev ? ({ ...prev, type: e.target.value }) : null)}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="e.g. Commercial, Research"
                        />
                        <datalist id="nursery-types">
                          <option value="commercial">Commercial</option>
                          <option value="research">Research</option>
                          <option value="government">Government</option>
                          <option value="private">Private</option>
                        </datalist>
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Capacity (Plants)</label>
                        <input 
                          type="number" 
                          value={nursery?.capacity || 0}
                          onChange={(e) => setNursery(prev => prev ? ({ ...prev, capacity: parseInt(e.target.value) }) : null)}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        />
                      </div>
                    </div>
                  </div>
                </div>

                <div className="space-y-6">
                  <h3 className="text-lg font-bold text-stone-900 flex items-center gap-2">
                    <MapPin className="w-5 h-5 text-emerald-600" />
                    Location Details
                  </h3>
                  
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Address</label>
                      <input 
                        type="text" 
                        value={nursery?.address || ""}
                        onChange={(e) => setNursery(prev => prev ? ({ ...prev, address: e.target.value }) : null)}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">City</label>
                        <input 
                          type="text" 
                          value={nursery?.city || ""}
                          onChange={(e) => setNursery(prev => prev ? ({ ...prev, city: e.target.value }) : null)}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">State</label>
                        <input 
                          type="text" 
                          value={nursery?.state || ""}
                          onChange={(e) => setNursery(prev => prev ? ({ ...prev, state: e.target.value }) : null)}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        />
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Latitude</label>
                        <input 
                          type="number" 
                          step="any"
                          value={nursery?.latitude || ""}
                          onChange={(e) => setNursery(prev => prev ? ({ ...prev, latitude: parseCoordinate(e.target.value) }) : null)}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="e.g. 34.083656"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Longitude</label>
                        <input 
                          type="number" 
                          step="any"
                          value={nursery?.longitude || ""}
                          onChange={(e) => setNursery(prev => prev ? ({ ...prev, longitude: parseCoordinate(e.target.value) }) : null)}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="e.g. 74.797371"
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="pt-8 border-t border-stone-100 flex justify-end">
                <button
                  type="submit"
                  disabled={saving}
                  className="flex items-center gap-2 px-8 py-3 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all disabled:opacity-50 shadow-lg shadow-emerald-200"
                >
                  {saving ? "Saving..." : (
                    <>
                      <Save className="w-5 h-5" />
                      Save Changes
                    </>
                  )}
                </button>
              </div>
            </form>
          </motion.div>
        ) : (
          <motion.div
            key="zones"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="space-y-6"
          >
            <div className="flex justify-between items-center">
              <h3 className="text-xl font-bold text-stone-900">Nursery Zones</h3>
              <button
                onClick={() => {
                  setEditingZone({ type: 'greenhouse', capacity: 1000 });
                  setShowZoneModal(true);
                }}
                className="flex items-center gap-2 px-4 py-2 bg-emerald-600 text-white rounded-xl font-bold hover:bg-emerald-700 transition-all shadow-md"
              >
                <Plus className="w-5 h-5" />
                Add Zone
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {zones.map((zone) => (
                <div 
                  key={zone.id}
                  className="bg-white p-6 rounded-[2rem] border border-stone-100 shadow-sm hover:shadow-md transition-all group"
                >
                  <div className="flex items-start justify-between mb-4">
                    <div className="p-3 bg-emerald-50 text-emerald-600 rounded-2xl">
                      <Layers className="w-6 h-6" />
                    </div>
                    <div className="flex gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
                      <button 
                        onClick={() => {
                          setEditingZone(zone);
                          setShowZoneModal(true);
                        }}
                        className="p-2 hover:bg-stone-100 rounded-lg text-stone-400 hover:text-emerald-600"
                      >
                        <Settings className="w-4 h-4" />
                      </button>
                      <button 
                        onClick={() => handleDeleteZone(zone.id)}
                        className="p-2 hover:bg-red-50 rounded-lg text-stone-400 hover:text-red-600"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                  <h4 className="text-lg font-bold text-stone-900">{zone.name}</h4>
                  <p className="text-stone-500 text-sm mt-1 capitalize">{zone.type.replace('_', ' ')}</p>
                  
                  <div className="mt-6 space-y-3">
                    <div className="flex justify-between text-xs font-bold uppercase tracking-widest text-stone-400">
                      <span>Occupancy</span>
                      <span>{Math.round((zone.currentCount / zone.capacity) * 100)}%</span>
                    </div>
                    <div className="h-2 bg-stone-100 rounded-full overflow-hidden">
                      <div 
                        className="h-full bg-emerald-500 transition-all duration-500"
                        style={{ width: `${(zone.currentCount / zone.capacity) * 100}%` }}
                      />
                    </div>
                    <div className="flex justify-between text-sm font-medium text-stone-600">
                      <span>{zone.currentCount} Plants</span>
                      <span>Capacity: {zone.capacity}</span>
                    </div>
                  </div>
                </div>
              ))}
              {zones.length === 0 && (
                <div className="col-span-full bg-stone-50 border-2 border-dashed border-stone-200 rounded-[2rem] p-12 text-center">
                  <Layers className="w-12 h-12 text-stone-300 mx-auto mb-4" />
                  <p className="text-stone-500 font-medium">No zones defined yet. Create zones to organize your plants.</p>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Zone Modal */}
      <AnimatePresence>
        {showZoneModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="bg-white rounded-[2.5rem] w-full max-w-lg shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-8 border-b border-stone-100 flex justify-between items-center bg-stone-50/50 shrink-0">
                <h3 className="text-xl font-bold text-stone-900">
                  {editingZone?.id ? "Edit Zone" : "Add New Zone"}
                </h3>
                <button 
                  onClick={() => setShowZoneModal(false)}
                  className="p-2 hover:bg-stone-200 rounded-xl transition-colors"
                >
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleSaveZone} className="space-y-6">
                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Zone Name</label>
                    <input 
                      type="text" 
                      value={editingZone?.name || ""}
                      onChange={(e) => setEditingZone(prev => ({ ...prev!, name: e.target.value }))}
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      placeholder="e.g. Greenhouse A, Block 1"
                      required
                    />
                  </div>
                  
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 md:gap-6">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Type</label>
                      <input 
                        type="text"
                        list="zone-types"
                        value={editingZone?.type || ""}
                        onChange={(e) => setEditingZone(prev => ({ ...prev!, type: e.target.value as any }))}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        placeholder="e.g. Greenhouse, Open Field"
                      />
                      <datalist id="zone-types">
                        <option value="greenhouse">Greenhouse</option>
                        <option value="polyhouse">Polyhouse</option>
                        <option value="open_field">Open Field</option>
                        <option value="shade_net">Shade Net</option>
                      </datalist>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Capacity</label>
                      <input 
                        type="number" 
                        value={editingZone?.capacity || ""}
                        onChange={(e) => setEditingZone(prev => ({ ...prev!, capacity: parseInt(e.target.value) }))}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        required
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Description</label>
                    <textarea 
                      value={editingZone?.description || ""}
                      onChange={(e) => setEditingZone(prev => ({ ...prev!, description: e.target.value }))}
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500 h-24"
                      placeholder="Optional details about this zone..."
                    />
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 md:gap-6">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Climate Zone</label>
                      <select 
                        value={editingZone?.climateZone || "hot_dry"}
                        onChange={(e) => setEditingZone(prev => ({ ...prev!, climateZone: e.target.value as any }))}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      >
                        <option value="hot_dry">Hot & Dry</option>
                        <option value="hot_humid">Hot & Humid</option>
                        <option value="cold_dry">Cold & Dry</option>
                        <option value="cold_humid">Cold & Humid</option>
                        <option value="temperate">Temperate</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Soil Type</label>
                      <select 
                        value={editingZone?.soilType || "loamy"}
                        onChange={(e) => setEditingZone(prev => ({ ...prev!, soilType: e.target.value as any }))}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      >
                        <option value="sandy">Sandy</option>
                        <option value="clay">Clay</option>
                        <option value="loamy">Loamy</option>
                        <option value="silty">Silty</option>
                        <option value="peaty">Peaty</option>
                        <option value="chalky">Chalky</option>
                      </select>
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-4 pt-4 sticky bottom-0 bg-white pb-2">
                    <button
                      type="button"
                      onClick={() => setShowZoneModal(false)}
                      className="w-full sm:flex-1 px-6 py-3 bg-stone-100 text-stone-600 rounded-2xl font-bold hover:bg-stone-200 transition-all"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="w-full sm:flex-1 px-6 py-3 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg shadow-emerald-200 disabled:opacity-50"
                    >
                      {saving ? "Saving..." : "Save Zone"}
                    </button>
                  </div>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
