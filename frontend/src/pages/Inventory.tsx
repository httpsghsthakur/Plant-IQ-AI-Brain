import React, { useState, useEffect } from "react";
import { 
  Plus, 
  Search, 
  Package, 
  AlertTriangle, 
  TrendingDown, 
  History, 
  Filter,
  MoreVertical,
  Trash2,
  Edit2,
  X,
  Save,
  ArrowUpRight,
  ArrowDownRight,
  ShoppingCart
} from "lucide-react";
import { UserProfile } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { supabase } from "../lib/supabase";

interface InventoryItem {
  id: string;
  name: string;
  category: 'seeds' | 'fertilizers' | 'pesticides' | 'tools' | 'packaging';
  quantity: number;
  unit: string;
  minThreshold: number;
  lastUpdated: string;
  nurseryId: string;
}

export default function Inventory({ user }: { user: UserProfile }) {
  const [items, setItems] = useState<InventoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [newItem, setNewItem] = useState<Partial<InventoryItem>>({
    category: 'seeds',
    quantity: 0,
    minThreshold: 10
  });

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  const fetchData = async () => {
    if (!user.nurseryId) return;
    try {
      const { data, error } = await supabase
        .from('inventory')
        .select('*')
        .eq('nursery_id', user.nurseryId);
      
      if (error) throw error;
      if (data) {
        setItems(data.map(item => ({
          id: item.id,
          name: item.name,
          category: item.category,
          quantity: item.quantity,
          unit: item.unit,
          minThreshold: item.min_threshold,
          lastUpdated: item.last_updated,
          nurseryId: item.nursery_id
        })));
      }
    } catch (error) {
      console.error('Error fetching inventory:', error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!user.nurseryId) return;

    fetchData();

    // Real-time subscription
    const inventorySub = supabase
      .channel('inventory-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'inventory', filter: `nursery_id=eq.${user.nurseryId}` }, fetchData)
      .subscribe();

    return () => {
      supabase.removeChannel(inventorySub);
    };
  }, [user.nurseryId]);

  const handleAddItem = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) return;

    setSaving(true);
    try {
      const { error } = await supabase
        .from('inventory')
        .insert([{
          name: newItem.name,
          category: newItem.category,
          quantity: newItem.quantity,
          unit: newItem.unit,
          min_threshold: newItem.minThreshold,
          nursery_id: user.nurseryId,
          last_updated: new Date().toISOString()
        }]);
      
      if (error) throw error;

      fetchData();
      setShowAddModal(false);
      setNewItem({ category: 'seeds', quantity: 0, minThreshold: 10 });
      showToast("Item added to inventory!", "success");
    } catch (error: any) {
      console.error('Error adding inventory item:', error);
      showToast(error.message || "Failed to add item.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteItem = async (id: string) => {
    if (!window.confirm("Are you sure you want to delete this item?")) return;
    
    try {
      const { error } = await supabase
        .from('inventory')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
      fetchData();
      showToast("Item deleted successfully!", "success");
    } catch (error: any) {
      console.error('Error deleting inventory item:', error);
      showToast(error.message || "Failed to delete item.", "error");
    }
  };

  const lowStockItems = items.filter(item => item.quantity <= item.minThreshold);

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
            <Package className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Inventory</h2>
          <p className="text-stone-500 mt-1">Monitor and manage nursery supplies and equipment.</p>
        </div>
        <button 
          onClick={() => setShowAddModal(true)}
          className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
        >
          <Plus className="w-5 h-5" />
          Add Item
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-2xl bg-stone-50 flex items-center justify-center text-stone-400">
              <Package className="w-6 h-6" />
            </div>
            <div>
              <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Total Items</span>
              <h3 className="text-2xl font-black text-stone-900">{items.length}</h3>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-2xl bg-red-50 flex items-center justify-center text-red-600">
              <AlertTriangle className="w-6 h-6" />
            </div>
            <div>
              <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Low Stock</span>
              <h3 className="text-2xl font-black text-red-600">{lowStockItems.length}</h3>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-2xl bg-blue-50 flex items-center justify-center text-blue-600">
              <ShoppingCart className="w-6 h-6" />
            </div>
            <div>
              <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Orders Pending</span>
              <h3 className="text-2xl font-black text-stone-900">12</h3>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
          <div className="flex items-center gap-4 mb-4">
            <div className="w-12 h-12 rounded-2xl bg-emerald-50 flex items-center justify-center text-emerald-600">
              <TrendingDown className="w-6 h-6" />
            </div>
            <div>
              <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">Usage Rate</span>
              <h3 className="text-2xl font-black text-stone-900">85%</h3>
            </div>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="p-8 border-b border-stone-50 flex items-center justify-between">
          <h3 className="text-xl font-bold text-stone-900">Inventory List</h3>
          <div className="flex items-center gap-2">
            <button className="p-2 hover:bg-stone-50 rounded-xl transition-all">
              <Filter className="w-5 h-5 text-stone-400" />
            </button>
            <button className="p-2 hover:bg-stone-50 rounded-xl transition-all">
              <Search className="w-5 h-5 text-stone-400" />
            </button>
          </div>
        </div>

        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-stone-50/50">
                <th className="px-8 py-4 text-[10px] font-bold text-stone-400 uppercase tracking-widest">Item Name</th>
                <th className="px-8 py-4 text-[10px] font-bold text-stone-400 uppercase tracking-widest">Category</th>
                <th className="px-8 py-4 text-[10px] font-bold text-stone-400 uppercase tracking-widest">Quantity</th>
                <th className="px-8 py-4 text-[10px] font-bold text-stone-400 uppercase tracking-widest">Status</th>
                <th className="px-8 py-4 text-[10px] font-bold text-stone-400 uppercase tracking-widest">Last Updated</th>
                <th className="px-8 py-4 text-[10px] font-bold text-stone-400 uppercase tracking-widest">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-50">
              {items.map((item) => (
                <tr key={item.id} className="hover:bg-stone-50/30 transition-all group">
                  <td className="px-8 py-6">
                    <div className="flex items-center gap-3">
                      <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-400">
                        <Package className="w-5 h-5" />
                      </div>
                      <span className="font-bold text-stone-900">{item.name}</span>
                    </div>
                  </td>
                  <td className="px-8 py-6">
                    <span className="text-xs font-bold text-stone-400 uppercase tracking-widest">{item.category}</span>
                  </td>
                  <td className="px-8 py-6">
                    <span className="font-bold text-stone-900">{item.quantity} {item.unit}</span>
                  </td>
                  <td className="px-8 py-6">
                    <span className={cn(
                      "px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider",
                      item.quantity <= item.minThreshold ? "bg-red-50 text-red-600" : "bg-emerald-50 text-emerald-600"
                    )}>
                      {item.quantity <= item.minThreshold ? 'Low Stock' : 'In Stock'}
                    </span>
                  </td>
                  <td className="px-8 py-6 text-stone-400 text-sm">
                    {new Date(item.lastUpdated).toLocaleDateString()}
                  </td>
                  <td className="px-8 py-6">
                    <div className="flex items-center gap-2 opacity-0 group-hover:opacity-100 transition-all">
                      <button className="p-2 hover:bg-stone-100 rounded-xl transition-all">
                        <History className="w-4 h-4 text-stone-400" />
                      </button>
                      <button 
                        onClick={() => handleDeleteItem(item.id)}
                        className="p-2 hover:bg-red-50 rounded-xl transition-all"
                      >
                        <Trash2 className="w-4 h-4 text-red-400" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Mobile Card View */}
        <div className="md:hidden divide-y divide-stone-50">
          {items.map((item) => (
            <div key={item.id} className="p-6 space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-400">
                    <Package className="w-5 h-5" />
                  </div>
                  <div>
                    <h4 className="font-bold text-stone-900">{item.name}</h4>
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest">{item.category}</p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button 
                    onClick={() => handleDeleteItem(item.id)}
                    className="p-2 hover:bg-red-50 rounded-xl transition-all"
                  >
                    <Trash2 className="w-4 h-4 text-red-400" />
                  </button>
                </div>
              </div>
              
              <div className="grid grid-cols-2 gap-4">
                <div className="bg-stone-50 p-3 rounded-xl">
                  <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-1">Quantity</p>
                  <p className="font-bold text-stone-900">{item.quantity} {item.unit}</p>
                </div>
                <div className="bg-stone-50 p-3 rounded-xl">
                  <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-1">Status</p>
                  <span className={cn(
                    "px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider",
                    item.quantity <= item.minThreshold ? "bg-red-50 text-red-600" : "bg-emerald-50 text-emerald-600"
                  )}>
                    {item.quantity <= item.minThreshold ? 'Low Stock' : 'In Stock'}
                  </span>
                </div>
              </div>
              
              <div className="flex items-center justify-between text-[10px] text-stone-400 font-bold uppercase tracking-widest pt-2">
                <span>Last Updated</span>
                <span>{new Date(item.lastUpdated).toLocaleDateString()}</span>
              </div>
            </div>
          ))}
        </div>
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
                <h3 className="text-xl font-bold text-stone-900">Add Inventory Item</h3>
                <button onClick={() => setShowAddModal(false)} className="p-2 hover:bg-stone-200 rounded-xl transition-colors">
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleAddItem} className="space-y-6">
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Item Name</label>
                      <input 
                        type="text" 
                        required
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        onChange={(e) => setNewItem({...newItem, name: e.target.value})}
                      />
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Category</label>
                        <select 
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewItem({...newItem, category: e.target.value as any})}
                        >
                          <option value="seeds">Seeds</option>
                          <option value="fertilizers">Fertilizers</option>
                          <option value="pesticides">Pesticides</option>
                          <option value="tools">Tools</option>
                          <option value="packaging">Packaging</option>
                        </select>
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Unit</label>
                        <input 
                          type="text" 
                          required
                          placeholder="kg, liters, units"
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewItem({...newItem, unit: e.target.value})}
                        />
                      </div>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Current Quantity</label>
                        <input 
                          type="number" 
                          required
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewItem({...newItem, quantity: parseInt(e.target.value)})}
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Min Threshold</label>
                        <input 
                          type="number" 
                          required
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          onChange={(e) => setNewItem({...newItem, minThreshold: parseInt(e.target.value)})}
                        />
                      </div>
                    </div>
                  </div>

                  <div className="sticky bottom-0 pt-4 pb-2 bg-white border-t border-stone-100 flex gap-4 mt-6">
                    <button
                      type="button"
                      onClick={() => setShowAddModal(false)}
                      className="flex-1 px-6 py-3 bg-stone-100 text-stone-600 rounded-2xl font-bold hover:bg-stone-200 transition-all"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="flex-1 px-6 py-3 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg flex items-center justify-center gap-2"
                    >
                      {saving ? "Adding..." : "Add Item"}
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
