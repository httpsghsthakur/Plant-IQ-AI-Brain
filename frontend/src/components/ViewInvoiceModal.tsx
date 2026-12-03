import React, { useState, useEffect } from "react";
import { X, Download, Printer, CheckCircle2, AlertCircle, Receipt } from "lucide-react";
import { motion } from "motion/react";
import { supabase } from "../lib/supabase";
import { Invoice, InvoiceItem, Nursery, UserProfile, Customer } from "../types";
import { format } from "date-fns";
import { generateInvoicePDF } from "../lib/pdf";
import { cn } from "../lib/utils";

interface ViewInvoiceModalProps {
  invoice: Invoice;
  onClose: () => void;
  showToast: (msg: string, type: 'success' | 'error') => void;
}

export default function ViewInvoiceModal({ invoice, onClose, showToast }: ViewInvoiceModalProps) {
  const [items, setItems] = useState<InvoiceItem[]>([]);
  const [nursery, setNursery] = useState<Nursery | null>(null);
  const [customer, setCustomer] = useState<UserProfile | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchData = async () => {
      try {
        // Fetch items
        const { data: itemsData } = await supabase
          .from('invoice_items')
          .select('*')
          .eq('invoice_id', invoice.id);
        
        // Fetch nursery
        const { data: nurseryData } = await supabase
          .from('nurseries')
          .select('*')
          .eq('id', invoice.nurseryId)
          .single();
          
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
          customerProfile = {
            uid: invoice.userId || "guest",
            email: "",
            fullName: invoice.customerName || "Customer",
            role: "buyer",
            nurseryId: "",
            createdAt: ""
          };
        }

        if (itemsData) {
          setItems(itemsData.map(item => ({
            id: item.id,
            invoiceId: item.invoice_id,
            productId: item.product_id,
            productName: item.product_name,
            quantity: item.quantity,
            unitPrice: item.unit_price,
            taxRate: item.tax_rate,
            hsnCode: item.hsn_code,
            totalPrice: item.total_price
          })));
        }

        if (nurseryData) {
          setNursery({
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
          });
        }

        setCustomer(customerProfile);
      } catch (err) {
        console.error("Error fetching invoice details:", err);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, [invoice]);

  const handleDownload = async () => {
    if (!nursery || !customer) return;
    try {
      showToast("Generating PDF...", "success");
      await generateInvoicePDF(invoice, items, nursery, customer);
      showToast("PDF downloaded!", "success");
    } catch (err) {
      showToast("Failed to generate PDF", "error");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/50 backdrop-blur-sm">
      <motion.div
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ opacity: 0, scale: 0.95 }}
        className="bg-white rounded-[2rem] shadow-2xl w-full max-w-4xl max-h-[90vh] flex flex-col overflow-hidden"
      >
        <div className="p-6 border-b border-stone-100 flex items-center justify-between bg-stone-50/50">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-emerald-100 flex items-center justify-center text-emerald-600">
              <Receipt className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-xl font-bold text-stone-900">{invoice.invoiceId}</h2>
              <p className="text-xs text-stone-500 font-medium uppercase tracking-wider">Invoice Details</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={handleDownload}
              className="p-2 text-stone-400 hover:text-stone-600 hover:bg-stone-100 rounded-xl transition-all"
              title="Download PDF"
            >
              <Download className="w-5 h-5" />
            </button>
            <button
              onClick={() => window.print()}
              className="p-2 text-stone-400 hover:text-stone-600 hover:bg-stone-100 rounded-xl transition-all"
              title="Print"
            >
              <Printer className="w-5 h-5" />
            </button>
            <button
              onClick={onClose}
              className="p-2 text-stone-400 hover:text-stone-600 hover:bg-stone-100 rounded-xl transition-all"
            >
              <X className="w-6 h-6" />
            </button>
          </div>
        </div>

        <div className="p-8 overflow-y-auto flex-1">
          {loading ? (
            <div className="flex items-center justify-center py-20">
              <div className="w-10 h-10 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin"></div>
            </div>
          ) : (
            <div className="space-y-8">
              {/* Header Info */}
              <div className="flex justify-between items-start">
                <div className="space-y-1">
                  <p className="text-sm font-bold text-stone-400 uppercase tracking-widest">From</p>
                  <p className="text-lg font-bold text-stone-900">{nursery?.name}</p>
                  <p className="text-sm text-stone-500 whitespace-pre-line">{nursery?.address}</p>
                  <p className="text-sm text-stone-500">{nursery?.phone}</p>
                </div>
                <div className="text-right space-y-1">
                  <p className="text-sm font-bold text-stone-400 uppercase tracking-widest">To</p>
                  <p className="text-lg font-bold text-stone-900">{customer?.fullName}</p>
                  <p className="text-sm text-stone-500 whitespace-pre-line">{invoice.billingAddress}</p>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 p-6 bg-stone-50 rounded-2xl border border-stone-100">
                <div>
                  <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-1">Date</p>
                  <p className="font-bold text-stone-900">{format(new Date(invoice.createdAt), 'MMM d, yyyy')}</p>
                </div>
                <div>
                  <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-1">Due Date</p>
                  <p className="font-bold text-stone-900">{invoice.dueDate ? format(new Date(invoice.dueDate), 'MMM d, yyyy') : '-'}</p>
                </div>
                <div>
                  <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-1">Status</p>
                  <span className={cn(
                    "inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider",
                    invoice.status === 'paid' ? "bg-emerald-100 text-emerald-700" : "bg-stone-200 text-stone-600"
                  )}>
                    {invoice.status}
                  </span>
                </div>
                <div>
                  <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-1">Payment</p>
                  <p className="font-bold text-stone-900 capitalize">{invoice.paymentMethod?.replace('_', ' ')}</p>
                </div>
              </div>

              {/* Items Table */}
              <div className="border border-stone-100 rounded-2xl overflow-hidden">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="bg-stone-50 border-b border-stone-100">
                      <th className="p-4 text-xs font-bold text-stone-400 uppercase tracking-widest">Description</th>
                      <th className="p-4 text-xs font-bold text-stone-400 uppercase tracking-widest text-center">Qty</th>
                      <th className="p-4 text-xs font-bold text-stone-400 uppercase tracking-widest text-right">Price</th>
                      <th className="p-4 text-xs font-bold text-stone-400 uppercase tracking-widest text-right">Tax</th>
                      <th className="p-4 text-xs font-bold text-stone-400 uppercase tracking-widest text-right">Total</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-stone-50">
                    {items.map((item) => (
                      <tr key={item.id}>
                        <td className="p-4">
                          <p className="font-bold text-stone-900">{item.productName}</p>
                          {item.hsnCode && <p className="text-[10px] text-stone-400 font-medium">HSN: {item.hsnCode}</p>}
                        </td>
                        <td className="p-4 text-center font-medium text-stone-600">{item.quantity}</td>
                        <td className="p-4 text-right font-medium text-stone-600">₹{item.unitPrice.toLocaleString()}</td>
                        <td className="p-4 text-right font-medium text-stone-600">{item.taxRate}%</td>
                        <td className="p-4 text-right font-bold text-stone-900">₹{item.totalPrice.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Summary */}
              <div className="flex justify-end">
                <div className="w-full max-w-xs space-y-3">
                  <div className="flex justify-between text-sm">
                    <span className="text-stone-500 font-medium">Subtotal</span>
                    <span className="text-stone-900 font-bold">₹{invoice.subtotal.toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between text-sm">
                    <span className="text-stone-500 font-medium">GST</span>
                    <span className="text-stone-900 font-bold">₹{invoice.gstAmount.toLocaleString()}</span>
                  </div>
                  <div className="pt-3 border-t border-stone-100 flex justify-between items-center">
                    <span className="text-stone-900 font-bold">Total Amount</span>
                    <span className="text-2xl font-bold text-emerald-600">₹{invoice.totalAmount.toLocaleString()}</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="p-6 border-t border-stone-100 bg-stone-50/50 flex justify-end gap-4">
          <button
            onClick={onClose}
            className="px-6 py-3 rounded-xl font-bold text-stone-600 hover:bg-stone-200 transition-all"
          >
            Close
          </button>
          {invoice.status !== 'paid' && (
            <button
              onClick={() => showToast("Payment processing coming soon!", "success")}
              className="px-6 py-3 bg-emerald-500 text-white rounded-xl font-bold hover:bg-emerald-600 transition-all shadow-lg shadow-emerald-500/20 flex items-center gap-2"
            >
              <CheckCircle2 className="w-5 h-5" />
              Pay Now
            </button>
          )}
        </div>
      </motion.div>
    </div>
  );
}
