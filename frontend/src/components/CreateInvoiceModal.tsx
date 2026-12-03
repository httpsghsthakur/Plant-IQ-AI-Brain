import React, { useState, useEffect } from "react";
import { X, Plus, Trash2, Save } from "lucide-react";
import { motion } from "motion/react";
import { supabase } from "../lib/supabase";
import { UserProfile, Customer } from "../types";
import { createInvoice } from "../lib/invoice";

interface CreateInvoiceModalProps {
  user: UserProfile;
  onClose: () => void;
  onSuccess: () => void;
  showToast: (msg: string, type: 'success' | 'error') => void;
}

export default function CreateInvoiceModal({ user, onClose, onSuccess, showToast }: CreateInvoiceModalProps) {
  const [loading, setLoading] = useState(false);
  const [customers, setCustomers] = useState<Customer[]>([]);
  
  const [formData, setFormData] = useState({
    customerId: "",
    billingAddress: "",
    shippingAddress: "",
    customerState: "",
    paymentMethod: "bank_transfer",
  });

  const [items, setItems] = useState([{ productName: "", quantity: 1, unitPrice: 0, taxRate: 18, hsnCode: "" }]);

  useEffect(() => {
    const fetchCustomers = async () => {
      if (!user.nurseryId) return;
      const { data, error } = await supabase
        .from('customers')
        .select('*')
        .eq('nursery_id', user.nurseryId);
      
      if (!error && data) {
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
    };
    fetchCustomers();
  }, [user.nurseryId]);

  const handleCustomerChange = (customerId: string) => {
    const selectedCustomer = customers.find(c => c.id === customerId);
    if (selectedCustomer) {
      setFormData({
        ...formData,
        customerId,
        billingAddress: selectedCustomer.address || "",
        shippingAddress: selectedCustomer.address || "",
        customerState: selectedCustomer.city || "" // Fallback to city if state not in customer model
      });
    } else {
      setFormData({ ...formData, customerId });
    }
  };

  const handleAddItem = () => {
    setItems([...items, { productName: "", quantity: 1, unitPrice: 0, taxRate: 18, hsnCode: "" }]);
  };

  const handleRemoveItem = (index: number) => {
    setItems(items.filter((_, i) => i !== index));
  };

  const handleItemChange = (index: number, field: string, value: string | number) => {
    const newItems = [...items];
    let finalValue = value;
    
    // Handle numeric fields to avoid NaN
    if (field === 'quantity') {
      finalValue = parseInt(value as string) || 0;
    } else if (field === 'unitPrice' || field === 'taxRate') {
      finalValue = parseFloat(value as string) || 0;
    }
    
    newItems[index] = { ...newItems[index], [field]: finalValue };
    setItems(newItems as any);
  };

  const subtotal = items.reduce((sum, item) => sum + (item.quantity * item.unitPrice), 0);
  const gstAmount = items.reduce((sum, item) => sum + (item.quantity * item.unitPrice * item.taxRate / 100), 0);
  const total = subtotal + gstAmount;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) {
      showToast("Nursery ID is required", "error");
      return;
    }

    if (!formData.customerId) {
      showToast("Please select a customer", "error");
      return;
    }

    if (items.length === 0 || items.some(i => !i.productName || i.quantity <= 0 || i.unitPrice <= 0)) {
      showToast("Please add valid items with quantity and price greater than zero", "error");
      return;
    }

    setLoading(true);
    try {
      const selectedCustomer = customers.find(c => c.id === formData.customerId);
      const invoice = await createInvoice(
        user.nurseryId,
        formData.customerId || undefined,
        selectedCustomer?.userId || undefined,
        undefined, // no order ID for manual invoice
        items.map(i => ({
          productId: "manual", // placeholder
          productName: i.productName,
          quantity: i.quantity,
          unitPrice: i.unitPrice,
          taxRate: i.taxRate,
          hsnCode: i.hsnCode,
          totalPrice: i.quantity * i.unitPrice * (1 + i.taxRate / 100)
        })),
        `${formData.billingAddress}\nState: ${formData.customerState}`,
        formData.shippingAddress,
        formData.paymentMethod
      );

      if (invoice) {
        showToast("Invoice created successfully", "success");
        onSuccess();
      } else {
        throw new Error("Failed to create invoice");
      }
    } catch (error: any) {
      console.error("Error creating invoice:", error);
      const message = error?.message || "Failed to create invoice";
      showToast(message, "error");
    } finally {
      setLoading(false);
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
          <h2 className="text-2xl font-bold text-stone-900">Create Invoice</h2>
          <button
            onClick={onClose}
            className="p-2 text-stone-400 hover:text-stone-600 hover:bg-stone-100 rounded-xl transition-all"
          >
            <X className="w-6 h-6" />
          </button>
        </div>

        <div className="p-6 overflow-y-auto flex-1">
          <form id="create-invoice-form" onSubmit={handleSubmit} className="space-y-8">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div>
                <label className="block text-sm font-bold text-stone-700 mb-2">Customer</label>
                <select
                  required
                  value={formData.customerId}
                  onChange={(e) => handleCustomerChange(e.target.value)}
                  className="w-full px-4 py-3 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                >
                  <option value="">Select a customer</option>
                  {customers.map(c => (
                    <option key={c.id} value={c.id}>{c.fullName} ({c.phone || c.email || 'No contact'})</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-sm font-bold text-stone-700 mb-2">Customer State</label>
                <input
                  type="text"
                  required
                  value={formData.customerState}
                  onChange={(e) => setFormData({ ...formData, customerState: e.target.value })}
                  className="w-full px-4 py-3 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                  placeholder="e.g. Maharashtra"
                />
              </div>
              <div>
                <label className="block text-sm font-bold text-stone-700 mb-2">Payment Method</label>
                <select
                  required
                  value={formData.paymentMethod}
                  onChange={(e) => setFormData({ ...formData, paymentMethod: e.target.value })}
                  className="w-full px-4 py-3 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                >
                  <option value="bank_transfer">Bank Transfer</option>
                  <option value="credit_card">Credit Card</option>
                  <option value="upi">UPI</option>
                  <option value="cash">Cash</option>
                </select>
              </div>
              <div>
                <label className="block text-sm font-bold text-stone-700 mb-2">Billing Address</label>
                <textarea
                  required
                  value={formData.billingAddress}
                  onChange={(e) => setFormData({ ...formData, billingAddress: e.target.value })}
                  className="w-full px-4 py-3 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 h-24 resize-none"
                  placeholder="Enter billing address..."
                />
              </div>
              <div>
                <label className="block text-sm font-bold text-stone-700 mb-2">Shipping Address</label>
                <textarea
                  required
                  value={formData.shippingAddress}
                  onChange={(e) => setFormData({ ...formData, shippingAddress: e.target.value })}
                  className="w-full px-4 py-3 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 h-24 resize-none"
                  placeholder="Enter shipping address..."
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-bold text-stone-900">Items</h3>
                <button
                  type="button"
                  onClick={handleAddItem}
                  className="flex items-center gap-2 text-sm font-bold text-emerald-600 hover:text-emerald-700"
                >
                  <Plus className="w-4 h-4" />
                  Add Item
                </button>
              </div>
              
              <div className="space-y-4">
                {items.map((item, index) => (
                  <div key={index} className="flex flex-col sm:flex-row gap-4 items-start sm:items-center p-4 bg-stone-50 rounded-2xl border border-stone-100">
                    <div className="flex-1 w-full">
                      <label className="block text-xs font-bold text-stone-500 mb-1 uppercase tracking-wider">Description</label>
                      <input
                        type="text"
                        required
                        value={item.productName}
                        onChange={(e) => handleItemChange(index, 'productName', e.target.value)}
                        className="w-full px-4 py-2 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                        placeholder="Item name"
                      />
                    </div>
                    <div className="w-full sm:w-24">
                      <label className="block text-xs font-bold text-stone-500 mb-1 uppercase tracking-wider">HSN/SAC</label>
                      <input
                        type="text"
                        value={item.hsnCode}
                        onChange={(e) => handleItemChange(index, 'hsnCode', e.target.value)}
                        className="w-full px-4 py-2 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                        placeholder="Code"
                      />
                    </div>
                    <div className="w-full sm:w-24">
                      <label className="block text-xs font-bold text-stone-500 mb-1 uppercase tracking-wider">Qty</label>
                      <input
                        type="number"
                        required
                        min="1"
                        value={item.quantity || ''}
                        onChange={(e) => handleItemChange(index, 'quantity', e.target.value)}
                        className="w-full px-4 py-2 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                      />
                    </div>
                    <div className="w-full sm:w-32">
                      <label className="block text-xs font-bold text-stone-500 mb-1 uppercase tracking-wider">Price (₹)</label>
                      <input
                        type="number"
                        required
                        min="0"
                        step="0.01"
                        value={item.unitPrice || ''}
                        onChange={(e) => handleItemChange(index, 'unitPrice', e.target.value)}
                        className="w-full px-4 py-2 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                      />
                    </div>
                    <div className="w-full sm:w-24">
                      <label className="block text-xs font-bold text-stone-500 mb-1 uppercase tracking-wider">Tax (%)</label>
                      <select
                        value={item.taxRate}
                        onChange={(e) => handleItemChange(index, 'taxRate', parseFloat(e.target.value))}
                        className="w-full px-4 py-2 rounded-xl border border-stone-200 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500"
                      >
                        <option value="0">0%</option>
                        <option value="5">5%</option>
                        <option value="12">12%</option>
                        <option value="18">18%</option>
                        <option value="28">28%</option>
                      </select>
                    </div>
                    <div className="pt-5">
                      <button
                        type="button"
                        onClick={() => handleRemoveItem(index)}
                        disabled={items.length === 1}
                        className="p-2 text-red-400 hover:text-red-600 hover:bg-red-50 rounded-xl transition-all disabled:opacity-50"
                      >
                        <Trash2 className="w-5 h-5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              <div className="mt-8 p-6 bg-stone-50 rounded-[2rem] border border-stone-100">
                <div className="space-y-2">
                  <div className="flex justify-between text-stone-600">
                    <span>Subtotal</span>
                    <span className="font-bold">₹{subtotal.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span>
                  </div>
                  <div className="flex justify-between text-stone-600">
                    <span>GST Amount</span>
                    <span className="font-bold">₹{gstAmount.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span>
                  </div>
                  <div className="pt-4 border-t border-stone-200 flex justify-between text-stone-900 text-xl font-bold">
                    <span>Total Amount</span>
                    <span className="text-emerald-600">₹{total.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span>
                  </div>
                </div>
              </div>
            </div>
          </form>
        </div>

        <div className="p-6 border-t border-stone-100 bg-stone-50/50 flex justify-end gap-4">
          <button
            type="button"
            onClick={onClose}
            className="px-6 py-3 rounded-xl font-bold text-stone-600 hover:bg-stone-200 transition-all"
          >
            Cancel
          </button>
          <button
            type="submit"
            form="create-invoice-form"
            disabled={loading}
            className="px-6 py-3 bg-emerald-500 text-white rounded-xl font-bold hover:bg-emerald-600 transition-all disabled:opacity-50 flex items-center gap-2"
          >
            {loading ? (
              <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin" />
            ) : (
              <>
                <Save className="w-5 h-5" />
                Create Invoice
              </>
            )}
          </button>
        </div>
      </motion.div>
    </div>
  );
}
