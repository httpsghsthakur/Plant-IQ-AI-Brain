import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import { Invoice, InvoiceItem, Nursery, UserProfile } from '../types';
import { formatDate } from './utils';
import QRCode from 'qrcode';

export const generateInvoicePDF = async (
  invoice: Invoice,
  items: InvoiceItem[],
  nursery: Nursery,
  customer: UserProfile
) => {
  const doc = new jsPDF();
  
  // Colors
  const primaryColor = [16, 185, 129]; // Emerald-600
  const secondaryColor = [31, 41, 55]; // Stone-800
  const accentColor = [245, 158, 11]; // Amber-500
  const textColor = [68, 64, 60]; // Stone-600
  const lightGray = [249, 250, 251]; // Stone-50

  // Fonts
  doc.setFont("helvetica");

  // Header Background
  doc.setFillColor(lightGray[0], lightGray[1], lightGray[2]);
  doc.rect(0, 0, 210, 60, 'F');

  // Nursery Logo/Name
  doc.setFontSize(24);
  doc.setFont("helvetica", "bold");
  doc.setTextColor(primaryColor[0], primaryColor[1], primaryColor[2]);
  doc.text(nursery.name.toUpperCase(), 14, 25);
  
  doc.setFontSize(10);
  doc.setFont("helvetica", "normal");
  doc.setTextColor(textColor[0], textColor[1], textColor[2]);
  doc.text(nursery.type.toUpperCase() + " NURSERY", 14, 32);

  // Invoice Label
  doc.setFontSize(32);
  doc.setFont("helvetica", "bold");
  doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  doc.text("INVOICE", 196, 30, { align: "right" });

  // Nursery Info (Right aligned)
  doc.setFontSize(9);
  doc.setFont("helvetica", "normal");
  doc.setTextColor(textColor[0], textColor[1], textColor[2]);
  let nurseryY = 38;
  if (nursery.address) {
    const splitAddr = doc.splitTextToSize(nursery.address, 70);
    doc.text(splitAddr, 196, nurseryY, { align: "right" });
    nurseryY += (splitAddr.length * 4);
  }
  doc.text(`${nursery.city}, ${nursery.state} - ${nursery.pincode}`, 196, nurseryY, { align: "right" });
  nurseryY += 5;
  if (nursery.phone) doc.text(`Phone: ${nursery.phone}`, 196, nurseryY, { align: "right" });
  nurseryY += 4;
  if (nursery.email) doc.text(`Email: ${nursery.email}`, 196, nurseryY, { align: "right" });
  nurseryY += 4;
  if (nursery.gstNumber) {
    doc.setFont("helvetica", "bold");
    doc.text(`GSTIN: ${nursery.gstNumber}`, 196, nurseryY, { align: "right" });
  }

  // Horizontal Line
  doc.setDrawColor(231, 229, 228); // Stone-200
  doc.line(14, 65, 196, 65);

  // Invoice Details
  doc.setFontSize(10);
  doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  
  doc.setFont("helvetica", "bold");
  doc.text("INVOICE TO:", 14, 75);
  doc.setFont("helvetica", "normal");
  doc.text(customer.fullName || "Customer", 14, 82);
  if (invoice.billingAddress) {
    const splitBilling = doc.splitTextToSize(invoice.billingAddress, 80);
    doc.text(splitBilling, 14, 87);
  }

  // Invoice Meta
  const metaX = 140;
  doc.setFont("helvetica", "bold");
  doc.text("INVOICE NO:", metaX, 75);
  doc.setFont("helvetica", "normal");
  doc.text(invoice.invoiceId, 196, 75, { align: "right" });

  doc.setFont("helvetica", "bold");
  doc.text("DATE:", metaX, 82);
  doc.setFont("helvetica", "normal");
  doc.text(formatDate(invoice.createdAt), 196, 82, { align: "right" });

  if (invoice.dueDate) {
    doc.setFont("helvetica", "bold");
    doc.text("DUE DATE:", metaX, 89);
    doc.setFont("helvetica", "normal");
    doc.text(formatDate(invoice.dueDate), 196, 89, { align: "right" });
  }

  doc.setFont("helvetica", "bold");
  doc.text("STATUS:", metaX, 96);
  const statusColor = invoice.status === 'paid' ? [16, 185, 129] : [239, 68, 68];
  doc.setTextColor(statusColor[0], statusColor[1], statusColor[2]);
  doc.text(invoice.status.toUpperCase(), 196, 96, { align: "right" });
  doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);

  // Tax Logic
  const customerStateMatch = invoice.billingAddress?.match(/State:\s*(.+)/i);
  const customerState = customerStateMatch ? customerStateMatch[1].trim().toLowerCase() : '';
  const nurseryState = nursery.state?.toLowerCase() || '';
  const isIntraState = customerState === nurseryState;

  // Table
  const tableData = items.map((item, index) => {
    let taxBreakdown = '';
    if (isIntraState) {
      taxBreakdown = `CGST: ${item.taxRate/2}%\nSGST: ${item.taxRate/2}%`;
    } else {
      taxBreakdown = `IGST: ${item.taxRate}%`;
    }

    return [
      (index + 1).toString(),
      item.productName || item.productId,
      item.hsnCode || '-',
      item.quantity.toString(),
      `Rs. ${item.unitPrice.toLocaleString()}`,
      taxBreakdown,
      `Rs. ${item.totalPrice.toLocaleString()}`
    ];
  });

  autoTable(doc, {
    startY: 110,
    head: [['#', 'Item Description', 'HSN/SAC', 'Qty', 'Unit Price', 'Tax', 'Total']],
    body: tableData,
    theme: 'grid',
    headStyles: { 
      fillColor: primaryColor as any, 
      textColor: [255, 255, 255],
      fontStyle: 'bold',
      halign: 'center'
    },
    styles: { 
      font: 'helvetica', 
      fontSize: 9,
      cellPadding: 4
    },
    columnStyles: {
      0: { halign: 'center', cellWidth: 10 },
      1: { cellWidth: 'auto' },
      2: { halign: 'center', cellWidth: 25 },
      3: { halign: 'center', cellWidth: 15 },
      4: { halign: 'right', cellWidth: 30 },
      5: { halign: 'center', cellWidth: 25 },
      6: { halign: 'right', cellWidth: 30 }
    }
  });

  const finalY = (doc as any).lastAutoTable.finalY || 110;

  // Summary and QR Code Area
  const summaryY = finalY + 15;
  
  // Left side: QR Code and Notes
  try {
    const qrDataUrl = await QRCode.toDataURL(
      `INV:${invoice.invoiceId}|AMT:${invoice.totalAmount}|NUR:${nursery.id}`,
      { errorCorrectionLevel: 'M', margin: 1, color: { dark: '#1f2937' } }
    );
    doc.addImage(qrDataUrl, 'PNG', 14, summaryY, 35, 35);
    doc.setFontSize(8);
    doc.setTextColor(150, 150, 150);
    doc.text("Scan to verify authenticity", 14, summaryY + 40);
  } catch (err) {
    console.error("Error generating QR code for PDF:", err);
  }

  // Right side: Totals
  doc.setFontSize(10);
  doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  
  let totalY = summaryY + 5;
  doc.text("Subtotal:", 140, totalY);
  doc.text(`Rs. ${invoice.subtotal.toLocaleString()}`, 196, totalY, { align: "right" });
  
  totalY += 7;
  if (isIntraState) {
    doc.text("CGST:", 140, totalY);
    doc.text(`Rs. ${(invoice.gstAmount / 2).toLocaleString()}`, 196, totalY, { align: "right" });
    totalY += 7;
    doc.text("SGST:", 140, totalY);
    doc.text(`Rs. ${(invoice.gstAmount / 2).toLocaleString()}`, 196, totalY, { align: "right" });
  } else {
    doc.text("IGST:", 140, totalY);
    doc.text(`Rs. ${invoice.gstAmount.toLocaleString()}`, 196, totalY, { align: "right" });
  }

  totalY += 10;
  doc.setFillColor(primaryColor[0], primaryColor[1], primaryColor[2]);
  doc.rect(135, totalY - 6, 65, 10, 'F');
  doc.setFont("helvetica", "bold");
  doc.setFontSize(12);
  doc.setTextColor(255, 255, 255);
  doc.text("TOTAL AMOUNT:", 140, totalY);
  doc.text(`Rs. ${invoice.totalAmount.toLocaleString()}`, 196, totalY, { align: "right" });

  // Terms & Conditions
  const termsY = totalY + 25;
  doc.setFontSize(9);
  doc.setFont("helvetica", "bold");
  doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  doc.text("TERMS & CONDITIONS:", 14, termsY);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  doc.setTextColor(textColor[0], textColor[1], textColor[2]);
  const terms = [
    "1. All disputes are subject to local jurisdiction.",
    "2. Goods once sold will not be taken back or exchanged.",
    "3. Please check the plants at the time of delivery.",
    "4. Interest @18% p.a. will be charged if payment is not made within due date."
  ];
  terms.forEach((term, i) => {
    doc.text(term, 14, termsY + 5 + (i * 4));
  });

  // Signature
  const sigY = termsY + 5;
  doc.setFontSize(10);
  doc.setFont("helvetica", "bold");
  doc.setTextColor(secondaryColor[0], secondaryColor[1], secondaryColor[2]);
  doc.text("For " + nursery.name.toUpperCase(), 196, sigY, { align: "right" });
  
  doc.setDrawColor(200, 200, 200);
  doc.line(150, sigY + 25, 196, sigY + 25);
  doc.setFontSize(8);
  doc.setFont("helvetica", "normal");
  doc.text("Authorized Signatory", 173, sigY + 30, { align: "center" });

  // Paid Stamp
  if (invoice.status === 'paid') {
    doc.setDrawColor(16, 185, 129);
    doc.setLineWidth(1);
    doc.roundedRect(80, sigY + 10, 40, 15, 3, 3, 'D');
    doc.setFontSize(16);
    doc.setFont("helvetica", "bold");
    doc.setTextColor(16, 185, 129);
    doc.text("PAID", 100, sigY + 20, { align: "center" });
  }

  // Footer
  doc.setFontSize(8);
  doc.setTextColor(150, 150, 150);
  doc.text("This is a computer generated invoice and does not require a physical signature.", 105, 285, { align: "center" });
  doc.text("Thank you for choosing " + nursery.name + "!", 105, 290, { align: "center" });

  // Save PDF
  doc.save(`${invoice.invoiceId}.pdf`);
};
