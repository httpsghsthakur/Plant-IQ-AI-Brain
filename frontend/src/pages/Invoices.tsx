import React, { useState, useEffect } from "react";
import { 
  Receipt, 
  Search, 
  Filter, 
  Download, 
  Plus, 
  FileText, 
  CheckCircle2, 
  Clock, 
  AlertCircle,
  MoreVertical,
  Eye,
  Send
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { UserProfile, Invoice } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { format } from "date-fns";
import { generateInvoicePDF } from "../lib/pdf";
import CreateInvoiceModal from "../components/CreateInvoiceModal";
import ViewInvoiceModal from "../components/ViewInvoiceModal";
import { openExternalUrl } from "../lib/security";

export default function Invoices({ user }: { user: UserProfile }) {
  const [invoices, setInvoices] = useState<Invoice[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState("");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [selectedInvoice, setSelectedInvoice] = useState<Invoice | null>(null);
  const [showViewModal, setShowViewModal] = useState(false);
  const [showActionMenu, setShowActionMenu] = useState<string | null>(null);

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    if (!user.nurseryId && user.role !== 'super_admin' && user.role !== 'buyer') return;

    const fetchInvoices = async () => {
      let query = supabase
        .from('invoices')
        .select('*, customers(full_name)')
        .order('created_at', { ascending: false });

      if (user.role === 'buyer') {
        query = query.eq('user_id', user.uid);
      } else if (user.role !== 'super_admin') {
        query = query.eq('nursery_id', user.nurseryId);
      }

      const { data, error } = await query;
      
      if (error) {
        console.error("Error fetching invoices:", error);
        showToast("Failed to load invoices", "error");
      } else {
        // Fetch profile names for invoices that have user_id but no customer_id
        const userIds = (data as any[])
          .filter(inv => inv.user_id && !inv.customers)
          .map(inv => inv.user_id);
        
        let profileMap: Record<string, string> = {};
        if (userIds.length > 0) {
          const { data: profiles } = await supabase
            .from('profiles')
            .select('id, full_name')
            .in('id', userIds);
          
          if (profiles) {
            profiles.forEach(p => {
              profileMap[p.id] = p.full_name;
            });
          }
        }

        // Map database fields to camelCase
        const mappedInvoices = (data as any[]).map(inv => ({
          id: inv.id,
          invoiceId: inv.invoice_id,
          nurseryId: inv.nursery_id,
          customerId: inv.customer_id,
          customerName: inv.customers?.full_name || profileMap[inv.user_id] || "Unknown Customer",
          userId: inv.user_id,
          orderId: inv.order_id,
          subtotal: inv.subtotal,
          gstAmount: inv.gst_amount,
          totalAmount: inv.total_amount,
          status: inv.status,
          paymentMethod: inv.payment_method,
          dueDate: inv.due_date,
          createdAt: inv.created_at,
          billingAddress: inv.billing_address,
          shippingAddress: inv.shipping_address,
          qrCode: inv.qr_code,
          pdfUrl: inv.pdf_url
        }));
        setInvoices(mappedInvoices as Invoice[]);
      }
      setLoading(false);
    };

    fetchInvoices();

    // Real-time subscription
    let channelFilter = '';
    if (user.role === 'buyer') {
      channelFilter = `user_id=eq.${user.uid}`;
    } else if (user.role !== 'super_admin') {
      channelFilter = `nursery_id=eq.${user.nurseryId}`;
    }

    const channel = supabase
      .channel('invoices_changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'invoices',
        filter: channelFilter ? channelFilter : undefined
      }, () => {
        fetchInvoices();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [user]);

  const filteredInvoices = invoices.filter(invoice => {
    const matchesSearch = invoice.invoiceId.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesStatus = statusFilter === 'all' || invoice.status === statusFilter;
    return matchesSearch && matchesStatus;
  });

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'paid': return 'bg-emerald-100 text-emerald-700';
      case 'sent': return 'bg-blue-100 text-blue-700';
      case 'generated': return 'bg-indigo-100 text-indigo-700';
      case 'draft': return 'bg-stone-100 text-stone-700';
      case 'overdue': return 'bg-red-100 text-red-700';
      case 'cancelled': return 'bg-stone-200 text-stone-500';
      default: return 'bg-stone-100 text-stone-700';
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'paid': return <CheckCircle2 className="w-4 h-4" />;
      case 'sent': return <Send className="w-4 h-4" />;
      case 'generated': return <FileText className="w-4 h-4" />;
      case 'draft': return <FileText className="w-4 h-4" />;
      case 'overdue': return <AlertCircle className="w-4 h-4" />;
      case 'cancelled': return <AlertCircle className="w-4 h-4" />;
      default: return <Clock className="w-4 h-4" />;
    }
  };

  const handleDownloadPDF = async (invoice: Invoice) => {
    try {
      showToast("Generating PDF...", "success");
      
      // Fetch items
      const { data: itemsData, error: itemsError } = await supabase
        .from('invoice_items')
        .select('*')
        .eq('invoice_id', invoice.id);
        
      if (itemsError) throw itemsError;

      // Fetch nursery
      const { data: nurseryData, error: nurseryError } = await supabase
        .from('nurseries')
        .select('*')
        .eq('id', invoice.nurseryId)
        .single();
        
      if (nurseryError) throw nurseryError;

      // Fetch customer
      let customerProfile: UserProfile | null = null;
      if (invoice.customerId && invoice.customerId !== "null") {
        const { data: customerData } = await supabase
          .from('customers')
          .select('*')
          .eq('id', invoice.customerId)
          .single();
        
        if (customerData) {
          customerProfile = {
            uid: customerData.user_id || customerData.id,
            email: customerData.email || "",
            fullName: customerData.full_name,
            role: 'buyer',
            nurseryId: customerData.nursery_id,
            createdAt: customerData.created_at
          };
        }
      } else if (invoice.userId && invoice.userId !== "null") {
        const { data: customerData } = await supabase
          .from('profiles')
          .select('*')
          .eq('id', invoice.userId)
          .single();
        
        if (customerData) {
          customerProfile = {
            uid: customerData.id,
            email: customerData.email,
            fullName: customerData.full_name,
            role: customerData.role,
            nurseryId: customerData.nursery_id,
            createdAt: customerData.created_at
          };
        }
      }
        
      if (!customerProfile) {
        // Fallback for manual invoices with no linked user/customer record
        customerProfile = {
          uid: invoice.userId || "guest",
          email: "",
          fullName: invoice.customerName || "Customer",
          role: 'buyer',
          createdAt: new Date().toISOString()
        };
      }

      // Map items
      const items = (itemsData || []).map(item => ({
        id: item.id,
        invoiceId: item.invoice_id,
        productId: item.product_id,
        productName: item.product_name,
        quantity: item.quantity,
        unitPrice: item.unit_price,
        taxRate: item.tax_rate,
        hsnCode: item.hsn_code,
        totalPrice: item.total_price
      }));

      // Map nursery
      const nursery = {
        id: nurseryData.id,
        name: nurseryData.name,
        ownerId: nurseryData.owner_id,
        address: nurseryData.address,
        city: nurseryData.city,
        state: nurseryData.state,
        pincode: nurseryData.pincode,
        phone: nurseryData.phone,
        email: nurseryData.email,
        type: nurseryData.type,
        capacity: nurseryData.capacity,
        isVerified: nurseryData.is_verified,
        createdAt: nurseryData.created_at,
        gstNumber: nurseryData.gst_number
      };

      // Map customer
      const customer = customerProfile;

      await generateInvoicePDF(invoice, items, nursery, customer);
      showToast("PDF downloaded successfully!", "success");
    } catch (err) {
      console.error("Error generating PDF:", err);
      showToast("Failed to generate PDF", "error");
    }
  };

  const handleUpdateStatus = async (id: string, status: string) => {
    try {
      const { error } = await supabase
        .from('invoices')
        .update({ status })
        .eq('id', id);
      
      if (error) throw error;
      showToast(`Invoice marked as ${status}`, "success");
      setShowActionMenu(null);
    } catch (err) {
      console.error("Error updating invoice status:", err);
      showToast("Failed to update status", "error");
    }
  };

  const handleViewInvoice = (invoice: Invoice) => {
    setSelectedInvoice(invoice);
    setShowViewModal(true);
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
            <Receipt className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Invoices</h2>
          <p className="text-stone-500 mt-1">Manage and track your invoices.</p>
        </div>
        {(user.role === 'nursery_owner' || user.role === 'super_admin') && (
          <button 
            onClick={() => setShowCreateModal(true)}
            className="bg-stone-900 text-white px-6 py-3 rounded-2xl font-bold hover:bg-stone-800 transition-all flex items-center gap-2"
          >
            <Plus className="w-5 h-5" />
            Create Invoice
          </button>
        )}
      </div>

      {/* Filters */}
      <div className="flex flex-col sm:flex-row gap-4">
        <div className="relative flex-1">
          <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-stone-400" />
          <input
            type="text"
            placeholder="Search by Invoice ID..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-12 pr-4 py-3 bg-white border border-stone-200 rounded-2xl focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 transition-all"
          />
        </div>
        <div className="flex gap-2 overflow-x-auto pb-2 sm:pb-0 scrollbar-hide">
          {['all', 'draft', 'generated', 'sent', 'paid', 'overdue', 'cancelled'].map((status) => (
            <button
              key={status}
              onClick={() => setStatusFilter(status)}
              className={cn(
                "px-4 py-3 rounded-2xl font-bold text-sm whitespace-nowrap transition-all",
                statusFilter === status
                  ? "bg-stone-900 text-white"
                  : "bg-white text-stone-600 border border-stone-200 hover:border-stone-300"
              )}
            >
              {status.charAt(0).toUpperCase() + status.slice(1)}
            </button>
          ))}
        </div>
      </div>

      {/* Invoices List */}
      <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-stone-100">
                <th className="p-6 text-xs font-bold text-stone-400 uppercase tracking-widest">Invoice ID</th>
                <th className="p-6 text-xs font-bold text-stone-400 uppercase tracking-widest">Customer</th>
                <th className="p-6 text-xs font-bold text-stone-400 uppercase tracking-widest">Date</th>
                <th className="p-6 text-xs font-bold text-stone-400 uppercase tracking-widest">Amount</th>
                <th className="p-6 text-xs font-bold text-stone-400 uppercase tracking-widest">Status</th>
                <th className="p-6 text-xs font-bold text-stone-400 uppercase tracking-widest text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-50">
              {loading ? (
                <tr>
                  <td colSpan={5} className="p-12 text-center">
                    <div className="w-8 h-8 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin mx-auto"></div>
                  </td>
                </tr>
              ) : filteredInvoices.length > 0 ? (
                filteredInvoices.map((invoice) => (
                  <tr key={invoice.id} className="hover:bg-stone-50/50 transition-all group">
                    <td className="p-6">
                      <div className="flex items-center gap-3">
                        <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-500">
                          <Receipt className="w-5 h-5" />
                        </div>
                        <div>
                          <p className="font-bold text-stone-900">{invoice.invoiceId}</p>
                          {invoice.orderId && <p className="text-xs text-stone-400 font-medium">Order: {invoice.orderId}</p>}
                        </div>
                      </div>
                    </td>
                    <td className="p-6">
                      <p className="font-bold text-stone-900">{invoice.customerName}</p>
                      {invoice.customerId && <p className="text-xs text-stone-400 font-medium">ID: {invoice.customerId.slice(0, 8)}...</p>}
                    </td>
                    <td className="p-6">
                      <p className="font-bold text-stone-900">{format(new Date(invoice.createdAt), 'MMM d, yyyy')}</p>
                      {invoice.dueDate && <p className="text-xs text-stone-400 font-medium">Due: {format(new Date(invoice.dueDate), 'MMM d, yyyy')}</p>}
                    </td>
                    <td className="p-6">
                      <p className="font-bold text-stone-900">₹{invoice.totalAmount.toLocaleString()}</p>
                      <p className="text-xs text-stone-400 font-medium">GST: ₹{invoice.gstAmount.toLocaleString()}</p>
                    </td>
                    <td className="p-6">
                      <span className={cn(
                        "inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider",
                        getStatusColor(invoice.status)
                      )}>
                        {getStatusIcon(invoice.status)}
                        {invoice.status}
                      </span>
                    </td>
                    <td className="p-6 text-right">
                      <div className="flex items-center justify-end gap-2 opacity-0 group-hover:opacity-100 transition-opacity relative">
                        <button 
                          onClick={() => handleViewInvoice(invoice)}
                          className="p-2 hover:bg-stone-200 rounded-xl transition-all text-stone-600"
                          title="View"
                        >
                          <Eye className="w-5 h-5" />
                        </button>
                        {invoice.pdfUrl ? (
                          <button 
                            onClick={() => openExternalUrl(invoice.pdfUrl)}
                            className="p-2 hover:bg-stone-200 rounded-xl transition-all text-stone-600"
                            title="Download PDF"
                          >
                            <Download className="w-5 h-5" />
                          </button>
                        ) : (
                          <button 
                            onClick={() => handleDownloadPDF(invoice)}
                            className="p-2 hover:bg-stone-200 rounded-xl transition-all text-stone-600"
                            title="Generate PDF"
                          >
                            <Download className="w-5 h-5" />
                          </button>
                        )}
                        <div className="relative">
                          <button 
                            onClick={() => setShowActionMenu(showActionMenu === invoice.id ? null : invoice.id)}
                            className="p-2 hover:bg-stone-200 rounded-xl transition-all text-stone-600"
                          >
                            <MoreVertical className="w-5 h-5" />
                          </button>
                          
                          <AnimatePresence>
                            {showActionMenu === invoice.id && (
                              <motion.div
                                initial={{ opacity: 0, scale: 0.95, y: 10 }}
                                animate={{ opacity: 1, scale: 1, y: 0 }}
                                exit={{ opacity: 0, scale: 0.95, y: 10 }}
                                className="absolute right-0 bottom-full mb-2 w-48 bg-white rounded-2xl shadow-2xl border border-stone-100 py-2 z-50"
                              >
                                {invoice.status !== 'paid' && (
                                  <button
                                    onClick={() => handleUpdateStatus(invoice.id, 'paid')}
                                    className="w-full px-4 py-2 text-left text-sm font-bold text-emerald-600 hover:bg-emerald-50 flex items-center gap-2"
                                  >
                                    <CheckCircle2 className="w-4 h-4" />
                                    Mark as Paid
                                  </button>
                                )}
                                {invoice.status !== 'sent' && invoice.status !== 'paid' && (
                                  <button
                                    onClick={() => handleUpdateStatus(invoice.id, 'sent')}
                                    className="w-full px-4 py-2 text-left text-sm font-bold text-blue-600 hover:bg-blue-50 flex items-center gap-2"
                                  >
                                    <Send className="w-4 h-4" />
                                    Mark as Sent
                                  </button>
                                )}
                                {invoice.status !== 'cancelled' && (
                                  <button
                                    onClick={() => handleUpdateStatus(invoice.id, 'cancelled')}
                                    className="w-full px-4 py-2 text-left text-sm font-bold text-red-600 hover:bg-red-50 flex items-center gap-2"
                                  >
                                    <AlertCircle className="w-4 h-4" />
                                    Cancel Invoice
                                  </button>
                                )}
                              </motion.div>
                            )}
                          </AnimatePresence>
                        </div>
                      </div>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={5} className="p-12 text-center">
                    <div className="w-16 h-16 rounded-full bg-stone-50 flex items-center justify-center text-stone-300 mx-auto mb-4">
                      <Receipt className="w-8 h-8" />
                    </div>
                    <p className="text-stone-400 font-medium">No invoices found.</p>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
      {/* Create Invoice Modal */}
      <AnimatePresence>
        {showCreateModal && (
          <CreateInvoiceModal
            user={user}
            onClose={() => setShowCreateModal(false)}
            onSuccess={() => setShowCreateModal(false)}
            showToast={showToast}
          />
        )}
      </AnimatePresence>

      {/* View Invoice Modal */}
      <AnimatePresence>
        {showViewModal && selectedInvoice && (
          <ViewInvoiceModal
            invoice={selectedInvoice}
            onClose={() => setShowViewModal(false)}
            showToast={showToast}
          />
        )}
      </AnimatePresence>
    </div>
  );
}
