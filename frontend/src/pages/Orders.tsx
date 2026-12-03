import React, { useState, useEffect } from "react";
import { UserProfile, Order } from "../types";
import { cn, formatDate } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { supabase } from "../lib/supabase";
import { 
  Plus, 
  Package, 
  Clock, 
  CreditCard, 
  Search, 
  Filter, 
  CheckCircle2, 
  Truck, 
  Download, 
  X,
  MoreVertical,
  ChevronRight
} from "lucide-react";

export default function Orders({ user }: { user: UserProfile }) {
  const [activeTab, setActiveTab] = useState<"all" | "pending" | "delivered">("all");
  const [orders, setOrders] = useState<Order[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState("");
  const [showNewSaleModal, setShowNewSaleModal] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [newOrder, setNewOrder] = useState({
    buyerName: "",
    totalAmount: 0,
    itemsCount: 1,
    paymentStatus: "pending" as "pending" | "paid",
  });

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    if (!user.nurseryId) return;

    const fetchData = async () => {
      try {
        const { data, error } = await supabase
          .from('orders')
          .select('*')
          .eq('nursery_id', user.nurseryId)
          .order('created_at', { ascending: false });
        
        if (error) throw error;
        if (data) {
          setOrders(data.map(o => ({
            id: o.id,
            orderNumber: o.order_number,
            nurseryId: o.nursery_id,
            customerId: o.customer_id,
            buyerName: o.buyer_name,
            items: o.items,
            totalAmount: o.total_amount,
            status: o.status,
            paymentStatus: o.payment_status,
            paymentMethod: o.payment_method,
            razorpayOrderId: o.razorpay_order_id,
            razorpayPaymentId: o.razorpay_payment_id,
            shippingAddress: o.shipping_address,
            trackingNumber: o.tracking_number,
            createdAt: o.created_at
          })) as Order[]);
        }
      } catch (error) {
        console.error('Error fetching orders:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();

    // Real-time subscription
    const ordersSub = supabase
      .channel('orders-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'orders', filter: `nursery_id=eq.${user.nurseryId}` }, fetchData)
      .subscribe();

    return () => {
      supabase.removeChannel(ordersSub);
    };
  }, [user.nurseryId]);

  const handleNewSale = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) return;

    try {
      const { error } = await supabase
        .from('orders')
        .insert([{
          nursery_id: user.nurseryId,
          buyer_name: newOrder.buyerName,
          total_amount: Number(newOrder.totalAmount),
          items: Array(newOrder.itemsCount).fill({ varietyName: "General Plant", price: newOrder.totalAmount / newOrder.itemsCount }),
          status: "pending",
          payment_status: newOrder.paymentStatus,
          created_at: new Date().toISOString(),
        }]);
      
      if (error) throw error;

      setShowNewSaleModal(false);
      setNewOrder({ buyerName: "", totalAmount: 0, itemsCount: 1, paymentStatus: "pending" });
      showToast("Order created successfully!", "success");
    } catch (error: any) {
      console.error("Error creating order:", error);
      showToast(error.message || "Failed to create order.", "error");
    }
  };

  const updateOrderStatus = async (orderId: string, newStatus: string) => {
    try {
      const { error } = await supabase
        .from('orders')
        .update({ status: newStatus })
        .eq('id', orderId);
      
      if (error) throw error;
    } catch (error) {
      console.error("Error updating order status:", error);
    }
  };

  const filteredOrders = orders.filter(order => {
    const matchesTab = activeTab === "all" || order.status === activeTab;
    const matchesSearch = (order.buyerName?.toLowerCase() || "").includes(searchTerm.toLowerCase()) || 
                         (order.id?.toLowerCase() || "").includes(searchTerm.toLowerCase());
    return matchesTab && matchesSearch;
  });

  const stats = {
    total: orders.length,
    pending: orders.filter(o => o.status === "pending").length,
    revenue: orders.reduce((acc, o) => acc + (o.paymentStatus === "paid" ? o.totalAmount : 0), 0)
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
            <Package className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Orders & Sales</h2>
          <p className="text-stone-500 mt-1">Manage customer orders and track delivery status.</p>
        </div>
        <button 
          onClick={() => setShowNewSaleModal(true)}
          className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
        >
          <Plus className="w-5 h-5" />
          New Sale
        </button>
      </div>

      {/* Stats Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white p-8 rounded-[2.5rem] border border-stone-100 shadow-sm flex items-center gap-6">
          <div className="p-4 bg-emerald-50 text-emerald-600 rounded-2xl">
            <Package className="w-8 h-8" />
          </div>
          <div>
            <p className="text-stone-400 text-xs font-bold uppercase tracking-widest">Total Orders</p>
            <h3 className="text-3xl font-bold text-stone-900">{stats.total}</h3>
          </div>
        </div>
        <div className="bg-white p-8 rounded-[2.5rem] border border-stone-100 shadow-sm flex items-center gap-6">
          <div className="p-4 bg-amber-50 text-amber-600 rounded-2xl">
            <Clock className="w-8 h-8" />
          </div>
          <div>
            <p className="text-stone-400 text-xs font-bold uppercase tracking-widest">Pending</p>
            <h3 className="text-3xl font-bold text-stone-900">{stats.pending}</h3>
          </div>
        </div>
        <div className="bg-white p-8 rounded-[2.5rem] border border-stone-100 shadow-sm flex items-center gap-6">
          <div className="p-4 bg-blue-50 text-blue-600 rounded-2xl">
            <CreditCard className="w-8 h-8" />
          </div>
          <div>
            <p className="text-stone-400 text-xs font-bold uppercase tracking-widest">Revenue (Paid)</p>
            <h3 className="text-3xl font-bold text-stone-900">₹{(stats.revenue / 100000).toFixed(1)}L</h3>
          </div>
        </div>
      </div>

      {/* Orders Table */}
      <div className="bg-white rounded-[3rem] border border-stone-100 shadow-xl overflow-hidden">
        <div className="p-8 border-b border-stone-100 flex flex-col md:flex-row md:items-center justify-between gap-6 bg-stone-50/50">
          <div className="flex bg-white p-1 rounded-2xl border border-stone-200 shadow-sm">
            {["all", "pending", "delivered"].map((tab) => (
              <button
                key={tab}
                onClick={() => setActiveTab(tab as any)}
                className={cn(
                  "px-6 py-2 rounded-xl text-sm font-bold transition-all capitalize",
                  activeTab === tab ? "bg-stone-900 text-white shadow-lg shadow-stone-900/20" : "text-stone-500 hover:bg-stone-50"
                )}
              >
                {tab}
              </button>
            ))}
          </div>

          <div className="flex-1 md:max-w-md relative">
            <Search className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
            <input 
              type="text" 
              placeholder="Search by order ID or customer..." 
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-12 pr-4 py-3 bg-white border border-stone-200 rounded-2xl text-sm focus:ring-2 focus:ring-emerald-500 transition-all shadow-sm"
            />
          </div>
        </div>

        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left">
            <thead>
              <tr className="bg-stone-50/50 text-stone-400 text-[10px] font-bold uppercase tracking-[0.2em]">
                <th className="px-8 py-4">Order Details</th>
                <th className="px-8 py-4">Customer</th>
                <th className="px-8 py-4">Amount</th>
                <th className="px-8 py-4">Status</th>
                <th className="px-8 py-4">Payment</th>
                <th className="px-8 py-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-50">
              {loading ? (
                <tr>
                  <td colSpan={6} className="px-8 py-12 text-center text-stone-500">
                    <div className="flex items-center justify-center gap-2">
                      <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce" />
                      <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce [animation-delay:0.2s]" />
                      <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce [animation-delay:0.4s]" />
                    </div>
                    <p className="mt-2 font-bold uppercase tracking-widest text-[10px]">Loading orders...</p>
                  </td>
                </tr>
              ) : filteredOrders.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-8 py-12 text-center text-stone-500">
                    <Package className="w-12 h-12 mx-auto mb-4 opacity-20" />
                    <p className="font-bold uppercase tracking-widest text-[10px]">No orders found</p>
                  </td>
                </tr>
              ) : (
                filteredOrders.map((order) => (
                  <tr key={order.id} className="hover:bg-stone-50/30 transition-colors group">
                    <td className="px-8 py-6">
                      <div>
                        <p className="font-bold text-stone-900">#{order.id.slice(-6).toUpperCase()}</p>
                        <p className="text-xs text-stone-500">{formatDate(order.createdAt)} · {order.items?.length || 0} items</p>
                      </div>
                    </td>
                    <td className="px-8 py-6">
                      <p className="font-bold text-stone-800">{order.buyerName}</p>
                    </td>
                    <td className="px-8 py-6">
                      <p className="font-bold text-stone-900">₹{order.totalAmount.toLocaleString()}</p>
                    </td>
                    <td className="px-8 py-6">
                      <div className={cn(
                        "inline-flex items-center gap-2 px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest",
                        order.status === "delivered" ? "bg-emerald-50 text-emerald-600" :
                        order.status === "shipped" ? "bg-blue-50 text-blue-600" :
                        order.status === "cancelled" ? "bg-red-50 text-red-600" :
                        "bg-amber-50 text-amber-600"
                      )}>
                        {order.status === "delivered" ? <CheckCircle2 className="w-3 h-3" /> : 
                         order.status === "shipped" ? <Truck className="w-3 h-3" /> : <Clock className="w-3 h-3" />}
                        {order.status}
                      </div>
                    </td>
                    <td className="px-8 py-6">
                      <span className={cn(
                        "text-xs font-bold",
                        order.paymentStatus === "paid" ? "text-emerald-600" : "text-amber-600"
                      )}>
                        {order.paymentStatus === "paid" ? "Paid" : "Pending"}
                      </span>
                    </td>
                    <td className="px-8 py-6 text-right">
                      <div className="flex items-center justify-end gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
                        <select 
                          onChange={(e) => updateOrderStatus(order.id, e.target.value)}
                          value={order.status}
                          className="text-[10px] font-bold uppercase tracking-widest bg-stone-100 border-none rounded-lg px-2 py-1 focus:ring-0"
                        >
                          <option value="pending">Pending</option>
                          <option value="confirmed">Confirmed</option>
                          <option value="shipped">Shipped</option>
                          <option value="delivered">Delivered</option>
                          <option value="cancelled">Cancelled</option>
                        </select>
                        <button className="p-2 hover:bg-stone-100 rounded-xl text-stone-500 transition-all" title="Download Invoice">
                          <Download className="w-4 h-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Mobile Card View */}
        <div className="md:hidden divide-y divide-stone-100">
          {loading ? (
            <div className="p-8 text-center text-stone-500">
              <div className="flex items-center justify-center gap-2">
                <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce" />
                <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce [animation-delay:0.2s]" />
                <div className="w-2 h-2 bg-emerald-500 rounded-full animate-bounce [animation-delay:0.4s]" />
              </div>
              <p className="mt-2 font-bold uppercase tracking-widest text-[10px]">Loading orders...</p>
            </div>
          ) : filteredOrders.length === 0 ? (
            <div className="p-8 text-center text-stone-500">
              <Package className="w-12 h-12 mx-auto mb-4 opacity-20" />
              <p className="font-bold uppercase tracking-widest text-[10px]">No orders found</p>
            </div>
          ) : (
            filteredOrders.map((order) => (
              <div key={order.id} className="p-6 space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="font-bold text-stone-900">#{order.id.slice(-6).toUpperCase()}</p>
                    <p className="text-xs text-stone-500">{formatDate(order.createdAt)}</p>
                  </div>
                  <div className={cn(
                    "inline-flex items-center gap-2 px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest",
                    order.status === "delivered" ? "bg-emerald-50 text-emerald-600" :
                    order.status === "shipped" ? "bg-blue-50 text-blue-600" :
                    order.status === "cancelled" ? "bg-red-50 text-red-600" :
                    "bg-amber-50 text-amber-600"
                  )}>
                    {order.status}
                  </div>
                </div>

                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest">Customer</p>
                    <p className="font-bold text-stone-800">{order.buyerName}</p>
                  </div>
                  <div className="text-right">
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest">Amount</p>
                    <p className="font-bold text-stone-900">₹{order.totalAmount.toLocaleString()}</p>
                  </div>
                </div>

                <div className="flex items-center justify-between pt-4 border-t border-stone-50">
                  <div className="flex items-center gap-2">
                    <span className={cn(
                      "text-xs font-bold",
                      order.paymentStatus === "paid" ? "text-emerald-600" : "text-amber-600"
                    )}>
                      {order.paymentStatus === "paid" ? "Paid" : "Pending Payment"}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <select 
                      onChange={(e) => updateOrderStatus(order.id, e.target.value)}
                      value={order.status}
                      className="text-[10px] font-bold uppercase tracking-widest bg-stone-100 border-none rounded-lg px-2 py-1 focus:ring-0"
                    >
                      <option value="pending">Pending</option>
                      <option value="confirmed">Confirmed</option>
                      <option value="shipped">Shipped</option>
                      <option value="delivered">Delivered</option>
                      <option value="cancelled">Cancelled</option>
                    </select>
                    <button className="p-2 bg-stone-50 rounded-xl text-stone-500">
                      <Download className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </div>
            ))
          )}
        </div>
      </div>

      {/* New Sale Modal */}
      <AnimatePresence>
        {showNewSaleModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-white rounded-[2.5rem] shadow-2xl w-full max-w-lg overflow-hidden border border-stone-100 flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-8 border-b border-stone-100 flex items-center justify-between bg-stone-50/50 shrink-0">
                <div>
                  <h3 className="text-xl md:text-2xl font-bold text-stone-900">Record New Sale</h3>
                  <p className="text-stone-500 text-xs md:text-sm">Create a new order record for your nursery.</p>
                </div>
                <button 
                  onClick={() => setShowNewSaleModal(false)}
                  className="p-2 md:p-3 hover:bg-white rounded-2xl text-stone-400 hover:text-stone-600 transition-all shadow-sm"
                >
                  <X className="w-5 h-5 md:w-6 md:h-6" />
                </button>
              </div>

              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleNewSale} className="space-y-6">
                  <div className="space-y-2">
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400 ml-1">Customer Name</label>
                    <input
                      required
                      type="text"
                      value={newOrder.buyerName}
                      onChange={(e) => setNewOrder({ ...newOrder, buyerName: e.target.value })}
                      className="w-full px-6 py-4 bg-stone-50 border border-stone-100 rounded-2xl focus:ring-2 focus:ring-emerald-500 transition-all outline-none font-medium"
                      placeholder="Enter customer or business name"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                    <div className="space-y-2">
                      <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400 ml-1">Total Amount (₹)</label>
                      <input
                        required
                        type="number"
                        value={newOrder.totalAmount || ""}
                        onChange={(e) => setNewOrder({ ...newOrder, totalAmount: Number(e.target.value) })}
                        className="w-full px-6 py-4 bg-stone-50 border border-stone-100 rounded-2xl focus:ring-2 focus:ring-emerald-500 transition-all outline-none font-medium"
                        placeholder="0.00"
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400 ml-1">Item Count</label>
                      <input
                        required
                        type="number"
                        value={newOrder.itemsCount || ""}
                        onChange={(e) => setNewOrder({ ...newOrder, itemsCount: Number(e.target.value) })}
                        className="w-full px-6 py-4 bg-stone-50 border border-stone-100 rounded-2xl focus:ring-2 focus:ring-emerald-500 transition-all outline-none font-medium"
                        placeholder="1"
                      />
                    </div>
                  </div>

                  <div className="space-y-2">
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400 ml-1">Payment Status</label>
                    <div className="grid grid-cols-2 gap-4">
                      {["pending", "paid"].map((status) => (
                        <button
                          key={status}
                          type="button"
                          onClick={() => setNewOrder({ ...newOrder, paymentStatus: status as any })}
                          className={cn(
                            "py-4 rounded-2xl font-bold text-sm transition-all capitalize border",
                            newOrder.paymentStatus === status 
                              ? "bg-stone-900 text-white border-stone-900 shadow-lg shadow-stone-900/20" 
                              : "bg-white text-stone-500 border-stone-100 hover:bg-stone-50"
                          )}
                        >
                          {status}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="pt-6 sticky bottom-0 bg-white pb-2 border-t border-stone-100 mt-6">
                    <button
                      type="submit"
                      className="w-full py-4 bg-emerald-600 hover:bg-emerald-700 text-white rounded-2xl font-bold shadow-xl shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
                    >
                      <CheckCircle2 className="w-5 h-5" />
                      Complete Sale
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
