import { supabase } from './supabase';
import { Invoice, InvoiceItem } from '../types';

export const generateInvoiceId = async (nurseryId: string): Promise<string> => {
  const year = new Date().getFullYear();
  
  // Get nursery code (first 3 letters of nursery name or ID)
  const { data: nursery } = await supabase
    .from('nurseries')
    .select('name')
    .eq('id', nurseryId)
    .single();
    
  const nurseryCode = nursery?.name 
    ? nursery.name.substring(0, 3).toUpperCase() 
    : nurseryId.substring(0, 3).toUpperCase();
  
  const nurserySuffix = nurseryId.substring(0, 4).toUpperCase();

  // Get count of invoices for this nursery this year to auto-increment
  const startOfYear = new Date(year, 0, 1).toISOString();
  const endOfYear = new Date(year, 11, 31, 23, 59, 59).toISOString();

  const { count } = await supabase
    .from('invoices')
    .select('*', { count: 'exact', head: true })
    .eq('nursery_id', nurseryId)
    .gte('created_at', startOfYear)
    .lte('created_at', endOfYear);

  const increment = ((count || 0) + 1).toString().padStart(5, '0');
  
  return `INV-${year}-${nurseryCode}${nurserySuffix}-${increment}`;
};

export const createInvoice = async (
  nurseryId: string,
  customerId: string | undefined,
  userId: string | undefined,
  orderId: string | undefined,
  items: Omit<InvoiceItem, 'id' | 'invoiceId'>[],
  billingAddress: string,
  shippingAddress: string,
  paymentMethod: string
): Promise<Invoice | null> => {
  try {
    const invoiceId = await generateInvoiceId(nurseryId);
    
    // Calculate totals
    let subtotal = 0;
    let gstAmount = 0;
    
    items.forEach(item => {
      subtotal += item.quantity * item.unitPrice;
      gstAmount += (item.quantity * item.unitPrice * item.taxRate) / 100;
    });
    
    const totalAmount = subtotal + gstAmount;

    // Create invoice record
    const { data: invoiceData, error: invoiceError } = await supabase
      .from('invoices')
      .insert({
        invoice_id: invoiceId,
        nursery_id: nurseryId,
        customer_id: customerId || null,
        user_id: userId || null,
        order_id: orderId || null,
        subtotal,
        gst_amount: gstAmount,
        total_amount: totalAmount,
        // Add these for backward compatibility with the original schema
        amount: totalAmount,
        tax: gstAmount,
        total: totalAmount,
        status: 'generated',
        payment_method: paymentMethod,
        due_date: new Date(Date.now() + 7 * 24 * 60 * 60 * 1000).toISOString(), // 7 days from now
        billing_address: billingAddress,
        shipping_address: shippingAddress
      })
      .select()
      .single();

    if (invoiceError) {
      console.error("Supabase Invoice Error:", invoiceError);
      throw invoiceError;
    }

    // Create invoice items
    const invoiceItems = items.map(item => ({
      invoice_id: invoiceData.id,
      product_id: item.productId,
      product_name: item.productName,
      quantity: item.quantity,
      unit_price: item.unitPrice,
      tax_rate: item.taxRate,
      hsn_code: item.hsnCode,
      total_price: item.quantity * item.unitPrice * (1 + item.taxRate / 100)
    }));

    const { error: itemsError } = await supabase
      .from('invoice_items')
      .insert(invoiceItems);

    if (itemsError) {
      console.error("Supabase Invoice Items Error:", itemsError);
      throw itemsError;
    }

    return {
      id: invoiceData.id,
      invoiceId: invoiceData.invoice_id,
      nurseryId: invoiceData.nursery_id,
      customerId: invoiceData.customer_id,
      userId: invoiceData.user_id,
      orderId: invoiceData.order_id,
      subtotal: invoiceData.subtotal,
      gstAmount: invoiceData.gst_amount,
      totalAmount: invoiceData.total_amount,
      status: invoiceData.status,
      paymentMethod: invoiceData.payment_method,
      dueDate: invoiceData.due_date,
      createdAt: invoiceData.created_at,
      billingAddress: invoiceData.billing_address,
      shippingAddress: invoiceData.shipping_address,
      qrCode: invoiceData.qr_code,
      pdfUrl: invoiceData.pdf_url
    };
  } catch (error) {
    console.error("Detailed Error creating invoice:", error);
    throw error;
  }
};
