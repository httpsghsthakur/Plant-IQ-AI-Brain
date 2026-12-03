import React, { useState, useEffect } from "react";
import { 
  CreditCard, 
  CheckCircle2, 
  XCircle, 
  Clock, 
  Download, 
  Plus, 
  Shield, 
  Zap, 
  Star,
  ArrowRight,
  History,
  Receipt,
  AlertCircle
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { UserProfile, Subscription, SubscriptionPlan, Invoice } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { format } from "date-fns";
import { generateInvoicePDF } from "../lib/pdf";

export default function Billing({ user }: { user: UserProfile }) {
  const [subscription, setSubscription] = useState<Subscription | null>(null);
  const [plans, setPlans] = useState<SubscriptionPlan[]>([]);
  const [invoices, setInvoices] = useState<Invoice[]>([]);
  const [loading, setLoading] = useState(true);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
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
        
      const customer = customerProfile || {
        uid: invoice.userId || "guest",
        email: "",
        fullName: invoice.customerName || "Customer",
        role: "buyer",
        nurseryId: "",
        createdAt: ""
      };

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

      await generateInvoicePDF(invoice, items, nursery, customer);
      showToast("PDF downloaded successfully!", "success");
    } catch (err) {
      console.error("Error generating PDF:", err);
      showToast("Failed to generate PDF", "error");
    }
  };

  useEffect(() => {
    if (!user.nurseryId) return;

    // Fetch active subscription
    const fetchSubscription = async () => {
      const { data, error } = await supabase
        .from('subscriptions')
        .select('*')
        .eq('nursery_id', user.nurseryId)
        .eq('status', 'active')
        .limit(1)
        .maybeSingle();
      
      if (error) {
        console.error("Error fetching subscription:", error);
      } else {
        setSubscription(data as Subscription);
      }
    };

    // Fetch plans
    const fetchPlans = async () => {
      const { data, error } = await supabase
        .from('subscription_plans')
        .select('*')
        .eq('status', 'active');
      
      if (error) {
        console.error("Error fetching plans:", error);
      } else {
        setPlans(data as SubscriptionPlan[]);
      }
    };

    // Fetch invoices
    const fetchInvoices = async () => {
      const { data, error } = await supabase
        .from('invoices')
        .select('*, customers(full_name)')
        .eq('nursery_id', user.nurseryId)
        .order('created_at', { ascending: false });
      
      if (error) {
        console.error("Error fetching invoices:", error);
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

    fetchSubscription();
    fetchPlans();
    fetchInvoices();

    // Real-time subscriptions
    const subChannel = supabase
      .channel('billing_subscription_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'subscriptions', filter: `nursery_id=eq.${user.nurseryId}` }, () => {
        fetchSubscription();
      })
      .subscribe();

    const plansChannel = supabase
      .channel('billing_plans_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'subscription_plans' }, () => {
        fetchPlans();
      })
      .subscribe();

    const invoicesChannel = supabase
      .channel('billing_invoices_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'invoices', filter: `nursery_id=eq.${user.nurseryId}` }, () => {
        fetchInvoices();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(subChannel);
      supabase.removeChannel(plansChannel);
      supabase.removeChannel(invoicesChannel);
    };
  }, [user.nurseryId]);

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
            <CreditCard className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">Billing & Subscription</h2>
          <p className="text-stone-500 mt-1">Manage your plan, payment methods, and billing history.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          {/* Current Plan */}
          <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8 relative overflow-hidden">
            <div className="absolute top-0 right-0 p-8">
              <Zap className="w-24 h-24 text-emerald-50 opacity-50" />
            </div>
            <div className="relative z-10">
              <div className="flex items-center gap-3 mb-6">
                <span className="px-3 py-1 bg-emerald-50 text-emerald-600 rounded-full text-[10px] font-bold uppercase tracking-wider">
                  Active Plan
                </span>
                <span className="text-stone-400 text-sm font-medium">Renews on {subscription?.currentPeriodEnd ? format(new Date(subscription.currentPeriodEnd), 'PPP') : 'N/A'}</span>
              </div>
              <h3 className="text-3xl font-black text-stone-900 mb-2">
                {plans.find(p => p.id === subscription?.planId)?.name || "Pro Plan"}
              </h3>
              <p className="text-stone-500 mb-8 max-w-md">
                You're currently on the Pro plan. Enjoy unlimited plant tracking, advanced AI analysis, and full IoT integration.
              </p>
              <div className="flex items-center gap-4">
                <button 
                  onClick={() => showToast("Upgrade feature coming soon!", "success")}
                  className="bg-stone-900 text-white px-6 py-3 rounded-2xl font-bold hover:bg-stone-800 transition-all flex items-center gap-2"
                >
                  Upgrade Plan
                  <ArrowRight className="w-4 h-4" />
                </button>
                <button 
                  onClick={() => showToast("Please contact support to cancel.", "error")}
                  className="text-stone-400 hover:text-stone-600 px-6 py-3 rounded-2xl font-bold transition-all"
                >
                  Cancel Subscription
                </button>
              </div>
            </div>
          </div>

          {/* Invoices */}
          <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm overflow-hidden">
            <div className="p-8 border-b border-stone-50 flex items-center justify-between">
              <div className="flex items-center gap-3">
                <Receipt className="w-5 h-5 text-stone-400" />
                <h3 className="text-xl font-bold text-stone-900">Billing History</h3>
              </div>
              <button className="text-xs font-bold text-emerald-600 uppercase tracking-widest hover:text-emerald-700 transition-all">
                Download All
              </button>
            </div>
            <div className="divide-y divide-stone-50">
              {invoices.length > 0 ? invoices.map((invoice) => (
                <div key={invoice.id} className="p-6 flex items-center justify-between hover:bg-stone-50/50 transition-all">
                  <div className="flex items-center gap-4">
                    <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-400">
                      <Download className="w-5 h-5" />
                    </div>
                    <div>
                      <p className="font-bold text-stone-900">Invoice #{invoice.invoiceId}</p>
                      <p className="text-xs text-stone-400 font-medium">{invoice.dueDate ? format(new Date(invoice.dueDate), 'PPP') : 'N/A'}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-8">
                    <div className="text-right">
                      <p className="font-bold text-stone-900">₹{invoice.totalAmount.toLocaleString()}</p>
                      <span className={cn(
                        "text-[10px] font-bold uppercase tracking-wider",
                        invoice.status === 'paid' ? "text-emerald-600" : "text-amber-600"
                      )}>
                        {invoice.status}
                      </span>
                    </div>
                    <button 
                      onClick={() => handleDownloadPDF(invoice)}
                      className="p-2 hover:bg-stone-100 rounded-xl transition-all"
                    >
                      <Download className="w-5 h-5 text-stone-400" />
                    </button>
                  </div>
                </div>
              )) : (
                <div className="p-12 text-center">
                  <div className="w-16 h-16 rounded-full bg-stone-50 flex items-center justify-center text-stone-300 mx-auto mb-4">
                    <History className="w-8 h-8" />
                  </div>
                  <p className="text-stone-400 font-medium">No billing history found.</p>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="space-y-6">
          {/* Payment Method */}
          <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-8">
            <h3 className="text-lg font-bold text-stone-900 mb-6">Payment Method</h3>
            <div className="p-6 rounded-2xl bg-stone-900 text-white relative overflow-hidden mb-6">
              <div className="absolute top-0 right-0 p-4">
                <CreditCard className="w-12 h-12 opacity-20" />
              </div>
              <div className="relative z-10">
                <p className="text-stone-400 text-[10px] font-bold uppercase tracking-widest mb-4">Primary Card</p>
                <p className="text-lg font-mono mb-6">•••• •••• •••• 4242</p>
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold">EXPIRES 12/26</span>
                  <span className="text-xs font-bold uppercase tracking-widest">VISA</span>
                </div>
              </div>
            </div>
            <button 
              onClick={() => showToast("Card management coming soon!", "success")}
              className="w-full py-3 border-2 border-dashed border-stone-200 rounded-2xl text-stone-400 text-sm font-bold hover:border-emerald-500 hover:text-emerald-600 transition-all flex items-center justify-center gap-2"
            >
              <Plus className="w-4 h-4" />
              Add New Card
            </button>
          </div>

          {/* Support */}
          <div className="bg-emerald-600 rounded-[2rem] p-8 text-white">
            <div className="w-12 h-12 rounded-2xl bg-white/20 flex items-center justify-center mb-6">
              <Shield className="w-6 h-6" />
            </div>
            <h3 className="text-xl font-bold mb-2">Need help?</h3>
            <p className="text-emerald-100 text-sm mb-6">
              Our support team is available 24/7 to help you with any billing or technical issues.
            </p>
            <button 
              onClick={() => showToast("Support ticket system coming soon!", "success")}
              className="w-full py-3 bg-white text-emerald-600 rounded-2xl font-bold hover:bg-emerald-50 transition-all"
            >
              Contact Support
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
