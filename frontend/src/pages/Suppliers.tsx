import React, { useState, useEffect } from "react";
import { 
  Plus, 
  Search, 
  Truck, 
  Phone, 
  Mail, 
  MapPin, 
  ExternalLink,
  MoreVertical,
  Trash2,
  Edit2,
  X,
  Save,
  Globe,
  Tag
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { Supplier, UserProfile } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";

export default function Suppliers({ user }: { user: UserProfile }) {
  const [suppliers, setSuppliers] = useState<Supplier[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [newSupplier, setNewSupplier] = useState<Partial<Supplier>>({
    supplierType: 'seeds',
    isActive: true
  });

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    if (!user.nurseryId) return;

    const fetchSuppliers = async () => {
      const { data, error } = await supabase
        .from('suppliers')
        .select('*')
        .eq('nursery_id', user.nurseryId);
      
      if (error) {
        console.error("Error fetching suppliers:", error);
      } else {
        setSuppliers((data || []).map(s => ({
          id: s.id,
          nurseryId: s.nursery_id,
          name: s.name,
          contactPerson: s.contact_person,
          phone: s.phone,
          email: s.email,
          address: s.address,
          supplierType: s.supplier_type,
          rating: s.rating,
          isActive: s.is_active
        })) as Supplier[]);
      }
      setLoading(false);
    };

    fetchSuppliers();

    const channel = supabase
      .channel('suppliers_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'suppliers', filter: `nursery_id=eq.${user.nurseryId}` }, () => {
        fetchSuppliers();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [user.nurseryId]);

  const handleAddSupplier = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from('suppliers')
        .insert({
          name: newSupplier.name,
          contact_person: newSupplier.contactPerson,
          supplier_type: newSupplier.supplierType,
          phone: newSupplier.phone,
          email: newSupplier.email,
          address: newSupplier.address,
          is_active: newSupplier.isActive,
          nursery_id: user.nurseryId
        });

      if (error) throw error;

      setShowAddModal(false);
      setNewSupplier({ supplierType: 'seeds', isActive: true });
      showToast("Supplier added successfully!", "success");
    } catch (error: any) {
      console.error(error);
      showToast(error.message || "Failed to add supplier.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteSupplier = async (id: string) => {
    if (!window.confirm("Are you sure you want to delete this supplier?")) return;
    
    try {
      const { error } = await supabase
        .from('suppliers')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
      showToast("Supplier deleted successfully!", "success");
    } catch (error: any) {
      console.error(error);
      showToast(error.message || "Failed to delete supplier.", "error");
    }
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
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
            <Truck className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Suppliers</h2>
          <p className="text-stone-500 mt-1">Manage your supply chain and vendor relationships.</p>
        </div>
        <button 
          onClick={() => setShowAddModal(true)}
          className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
        >
          <Plus className="w-5 h-5" />
          Add Supplier
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {suppliers.map((supplier) => (
          <motion.div
            key={supplier.id}
            layout
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8 hover:shadow-xl transition-all group relative overflow-hidden"
          >
            <div className="absolute top-0 right-0 p-6">
              <span className={cn(
                "px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider",
                supplier.isActive ? "bg-emerald-50 text-emerald-600" : "bg-stone-100 text-stone-500"
              )}>
                {supplier.isActive ? 'Active' : 'Inactive'}
              </span>
            </div>

            <div className="flex items-start gap-4 mb-6">
              <div className="w-16 h-16 rounded-2xl bg-stone-50 flex items-center justify-center text-stone-400">
                <Truck className="w-8 h-8" />
              </div>
              <div>
                <h3 className="text-xl font-bold text-stone-900">{supplier.name}</h3>
                <span className="text-xs font-bold text-emerald-600 uppercase tracking-widest">{supplier.supplierType}</span>
              </div>
            </div>

            <div className="space-y-4 mb-8">
              <div className="flex items-center gap-3 text-stone-500 text-sm">
                <Phone className="w-4 h-4" />
                <span>{supplier.contactPerson} · {supplier.phone}</span>
              </div>
              <div className="flex items-center gap-3 text-stone-500 text-sm">
                <Mail className="w-4 h-4" />
                <span>{supplier.email}</span>
              </div>
              <div className="flex items-center gap-3 text-stone-500 text-sm">
                <MapPin className="w-4 h-4" />
                <span className="line-clamp-1">{supplier.address}</span>
              </div>
            </div>

            <div className="flex gap-2 pt-6 border-t border-stone-50">
              <button className="flex-1 px-4 py-2 bg-stone-50 text-stone-600 rounded-xl text-sm font-bold hover:bg-stone-100 transition-all flex items-center justify-center gap-2">
                <Edit2 className="w-4 h-4" />
                Edit
              </button>
              <button 
                onClick={() => handleDeleteSupplier(supplier.id)}
                className="px-4 py-2 bg-red-50 text-red-600 rounded-xl text-sm font-bold hover:bg-red-100 transition-all"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
          </motion.div>
        ))}
      </div>

      <AnimatePresence>
        {showAddModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 20 }}
              className="bg-white rounded-[2.5rem] w-full max-w-2xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-8 border-b border-stone-100 flex justify-between items-center bg-stone-50/50 shrink-0">
                <h3 className="text-xl font-bold text-stone-900">Add New Supplier</h3>
                <button onClick={() => setShowAddModal(false)} className="p-2 hover:bg-stone-200 rounded-xl transition-colors">
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleAddSupplier} className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="col-span-1 md:col-span-2">
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Company Name</label>
                    <input 
                      type="text" 
                      required
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      onChange={(e) => setNewSupplier({...newSupplier, name: e.target.value})}
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Contact Person</label>
                    <input 
                      type="text" 
                      required
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      onChange={(e) => setNewSupplier({...newSupplier, contactPerson: e.target.value})}
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Supplier Type</label>
                    <select 
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      onChange={(e) => setNewSupplier({...newSupplier, supplierType: e.target.value as any})}
                    >
                      <option value="seeds">Seeds/Saplings</option>
                      <option value="plants">Plants</option>
                      <option value="fertilizers">Fertilizers</option>
                      <option value="equipment">Equipment</option>
                      <option value="other">Other</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Phone Number</label>
                    <input 
                      type="tel" 
                      required
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      onChange={(e) => setNewSupplier({...newSupplier, phone: e.target.value})}
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Email Address</label>
                    <input 
                      type="email" 
                      required
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      onChange={(e) => setNewSupplier({...newSupplier, email: e.target.value})}
                    />
                  </div>
                  <div className="col-span-1 md:col-span-2">
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Address</label>
                    <textarea 
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      rows={2}
                      onChange={(e) => setNewSupplier({...newSupplier, address: e.target.value})}
                    />
                  </div>

                  <div className="col-span-1 md:col-span-2 flex flex-col sm:flex-row gap-4 pt-6 sticky bottom-0 bg-white pb-2 border-t border-stone-100 mt-6">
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
                      {saving ? "Adding..." : "Add Supplier"}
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
