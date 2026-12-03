import React, { useState, useEffect } from "react";
import { 
  Plus, 
  Search, 
  User, 
  Phone, 
  Mail, 
  MapPin, 
  ShoppingBag,
  MoreVertical,
  Trash2,
  Edit2,
  X,
  Save,
  Star,
  History
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { Customer, UserProfile } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";

export default function Customers({ user }: { user: UserProfile }) {
  const [customers, setCustomers] = useState<Customer[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [newCustomer, setNewCustomer] = useState<Partial<Customer>>({
    fullName: '',
    email: '',
    phone: '',
    address: '',
    totalPurchases: 0,
    totalOrders: 0,
    loyaltyPoints: 0
  });

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  const fetchCustomers = async () => {
    if (!user.nurseryId) return;
    const { data, error } = await supabase
      .from('customers')
      .select('*')
      .eq('nursery_id', user.nurseryId);
    
    if (error) {
      console.error("Error fetching customers:", error);
    } else if (data) {
      setCustomers(data.map(c => ({
        id: c.id,
        nurseryId: c.nursery_id,
        userId: c.user_id,
        fullName: c.full_name,
        email: c.email,
        phone: c.phone,
        address: c.address,
        city: c.city,
        totalPurchases: c.total_purchases,
        totalOrders: c.total_orders,
        loyaltyPoints: c.loyalty_points,
        createdAt: c.created_at
      })) as Customer[]);
    }
    setLoading(false);
  };

  useEffect(() => {
    if (!user.nurseryId) {
      setLoading(false);
      return;
    }

    fetchCustomers();

    const channel = supabase
      .channel('customers_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'customers', filter: `nursery_id=eq.${user.nurseryId}` }, () => {
        fetchCustomers();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [user.nurseryId]);

  const handleAddCustomer = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from('customers')
        .insert({
          full_name: newCustomer.fullName,
          email: newCustomer.email,
          phone: newCustomer.phone,
          address: newCustomer.address,
          total_purchases: newCustomer.totalPurchases,
          total_orders: newCustomer.totalOrders,
          loyalty_points: newCustomer.loyaltyPoints,
          nursery_id: user.nurseryId
        });

      if (error) throw error;

      fetchCustomers();
      setShowAddModal(false);
      setNewCustomer({ fullName: '', email: '', phone: '', address: '', totalPurchases: 0, totalOrders: 0, loyaltyPoints: 0 });
      showToast("Customer added successfully!", "success");
    } catch (error: any) {
      console.error(error);
      showToast(error.message || "Failed to add customer.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteCustomer = async (id: string) => {
    try {
      const { error } = await supabase
        .from('customers')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
      fetchCustomers();
    } catch (error) {
      console.error(error);
    }
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto font-sans">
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
            <User className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Customers</h2>
          <p className="text-stone-500 mt-1">Manage your client base and sales history.</p>
        </div>
        <button 
          onClick={() => setShowAddModal(true)}
          className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
        >
          <Plus className="w-5 h-5" />
          Add Customer
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {customers.map((customer) => (
          <motion.div
            key={customer.id}
            layout
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8 hover:shadow-xl transition-all group relative"
          >
            <div className="flex items-start gap-4 mb-6">
              <div className="w-16 h-16 rounded-2xl bg-emerald-50 flex items-center justify-center text-emerald-600">
                <User className="w-8 h-8" />
              </div>
              <div>
                <h3 className="text-xl font-bold text-stone-900">{customer.fullName}</h3>
                <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Customer</span>
              </div>
            </div>

            <div className="space-y-4 mb-8">
              <div className="flex items-center gap-3 text-stone-500 text-sm">
                <Phone className="w-4 h-4" />
                <span>{customer.phone}</span>
              </div>
              <div className="flex items-center gap-3 text-stone-500 text-sm">
                <Mail className="w-4 h-4" />
                <span>{customer.email}</span>
              </div>
              <div className="flex items-center gap-3 text-stone-500 text-sm">
                <MapPin className="w-4 h-4" />
                <span className="line-clamp-1">{customer.address}</span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 p-4 bg-stone-50 rounded-2xl mb-6">
              <div>
                <span className="block text-[10px] font-bold text-stone-400 uppercase tracking-wider mb-1">Orders</span>
                <span className="text-lg font-bold text-stone-900">{customer.totalOrders}</span>
              </div>
              <div>
                <span className="block text-[10px] font-bold text-stone-400 uppercase tracking-wider mb-1">Total Spent</span>
                <span className="text-lg font-bold text-stone-900">₹{customer.totalPurchases.toLocaleString()}</span>
              </div>
            </div>

            <div className="flex gap-2 pt-6 border-t border-stone-50">
              <button className="flex-1 px-4 py-2 bg-stone-50 text-stone-600 rounded-xl text-sm font-bold hover:bg-stone-100 transition-all flex items-center justify-center gap-2">
                <History className="w-4 h-4" />
                History
              </button>
              <button 
                onClick={() => handleDeleteCustomer(customer.id)}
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
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="bg-white rounded-[2.5rem] w-full max-w-lg shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-8 border-b border-stone-100 flex justify-between items-center bg-stone-50/50 shrink-0">
                <h3 className="text-xl font-bold text-stone-900">Add New Customer</h3>
                <button onClick={() => setShowAddModal(false)} className="p-2 hover:bg-stone-200 rounded-xl transition-colors">
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleAddCustomer} className="space-y-6">
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Full Name</label>
                      <input 
                        type="text" 
                        required
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        onChange={(e) => setNewCustomer({...newCustomer, fullName: e.target.value})}
                      />
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Email</label>
                        <input 
                          type="email" 
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewCustomer({...newCustomer, email: e.target.value})}
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Phone</label>
                        <input 
                          type="tel" 
                          required
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewCustomer({...newCustomer, phone: e.target.value})}
                        />
                      </div>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Address</label>
                      <textarea 
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        rows={2}
                        onChange={(e) => setNewCustomer({...newCustomer, address: e.target.value})}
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
                      {saving ? "Adding..." : "Add Customer"}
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
