// Cache bust: 2026-03-26T17:38:00Z
import React, { useState, useEffect } from "react";
import { 
  Users, 
  Plus, 
  Search, 
  Filter, 
  Calendar, 
  Clock, 
  CheckCircle2, 
  XCircle,
  MoreVertical,
  Phone,
  Mail,
  Award,
  CreditCard,
  ShieldAlert,
  ChevronRight,
  X,
  Save,
  Trash2,
  AlertCircle,
  IndianRupee,
  Download,
  Activity,
  Copy,
  User,
  FileText,
  Building
} from "lucide-react";
import { UserProfile, Worker, Attendance, Payroll } from "../types";
import { cn, formatDate } from "../lib/utils";
import { format } from "date-fns";
import { motion, AnimatePresence } from "motion/react";
import { supabase } from "../lib/supabase";

export default function Workers({ user, initialTab }: { user: UserProfile, initialTab?: "list" | "attendance" | "payroll" | "pending" }) {
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [pendingWorkers, setPendingWorkers] = useState<UserProfile[]>([]);
  const [attendance, setAttendance] = useState<Attendance[]>([]);
  const [monthlyAttendance, setMonthlyAttendance] = useState<Attendance[]>([]);
  const [payrolls, setPayrolls] = useState<Payroll[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState<"list" | "attendance" | "payroll" | "pending">(
    initialTab || (user.role === 'worker' ? "attendance" : "list")
  );
  const [showAddModal, setShowAddModal] = useState(false);
  const [editingWorker, setEditingWorker] = useState<Partial<Worker> | null>(null);
  const [viewingWorker, setViewingWorker] = useState<Worker | null>(null);
  const [selectedMonth, setSelectedMonth] = useState(format(new Date(), 'yyyy-MM'));
  const [selectedDate, setSelectedDate] = useState(format(new Date(), 'yyyy-MM-dd'));
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [attendanceSearchQuery, setAttendanceSearchQuery] = useState("");

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    if (!user.nurseryId && user.role !== "super_admin") {
      setLoading(false);
      return;
    }

    const nurseryId = user.nurseryId;
    if (!nurseryId) return;

    const fetchData = async () => {
      try {
        const monthStart = `${selectedMonth}-01`;
        const monthEndDate = new Date(`${selectedMonth}-01T00:00:00`);
        monthEndDate.setMonth(monthEndDate.getMonth() + 1);
        monthEndDate.setDate(0);
        const monthEnd = monthEndDate.toISOString().split('T')[0];

        // Fetch Workers
        let workersQuery = supabase
          .from('workers')
          .select('*')
          .eq('nursery_id', nurseryId);
        
        if (user.role === 'worker') {
          workersQuery = workersQuery.eq('user_id', user.uid);
        }
        
        const { data: workersData } = await workersQuery;
        
        if (workersData) {
          setWorkers(workersData.map(w => ({
            id: w.id,
            userId: w.user_id,
            nurseryId: w.nursery_id,
            fullName: w.full_name,
            role: w.role,
            phone: w.phone,
            email: w.email,
            baseSalary: w.base_salary,
            status: w.status,
            joinedDate: w.joined_date,
            photoUrl: w.photo_url,
            createdAt: w.created_at,
            emergencyContactName: w.emergency_contact_name,
            emergencyContactPhone: w.emergency_contact_phone,
            idProofType: w.id_proof_type,
            idProofNumber: w.id_proof_number,
            bankAccountNumber: w.bank_account_number,
            bankIfsc: w.bank_ifsc
          })));
        }

        // Fetch Pending Workers (Only for admins/managers)
        if (user.role !== 'worker') {
          const { data: pendingData } = await supabase
            .from('profiles')
            .select('*')
            .eq('role', 'worker')
            .eq('is_verified', false)
            .eq('nursery_id', nurseryId);
          if (pendingData) {
            const workerUserIds = workersData?.map(w => w.user_id).filter(Boolean) || [];
            const filteredPending = pendingData.filter(p => !workerUserIds.includes(p.id));
            
            setPendingWorkers(filteredPending.map(p => ({
              uid: p.id,
              email: p.email,
              fullName: p.full_name,
              role: p.role,
              nurseryId: p.nursery_id,
              isVerified: p.is_verified,
              createdAt: p.created_at,
              phone: p.phone,
              emergencyContactName: p.emergencyContactName,
              emergencyContactPhone: p.emergencyContactPhone,
              idProofType: p.idProofType,
              idProofNumber: p.idProofNumber
            })));
          }
        }

        // Fetch Attendance for selected date
        let attendanceQuery = supabase
          .from('attendance')
          .select('*')
          .eq('nursery_id', nurseryId)
          .eq('date', selectedDate);
        
        if (user.role === 'worker' && workersData && workersData.length > 0) {
          attendanceQuery = attendanceQuery.eq('worker_id', workersData[0].id);
        }
        
        const { data: attendanceData } = await attendanceQuery;
        if (attendanceData) {
          setAttendance(attendanceData.map(a => ({
            id: a.id,
            workerId: a.worker_id,
            nurseryId: a.nursery_id,
            date: a.date,
            status: a.status,
            checkIn: a.check_in,
            checkOut: a.check_out,
            notes: a.notes
          })));
        }

        let monthlyAttendanceQuery = supabase
          .from('attendance')
          .select('*')
          .eq('nursery_id', nurseryId)
          .gte('date', monthStart)
          .lte('date', monthEnd);

        if (user.role === 'worker' && workersData && workersData.length > 0) {
          monthlyAttendanceQuery = monthlyAttendanceQuery.eq('worker_id', workersData[0].id);
        }

        const { data: monthlyAttendanceData } = await monthlyAttendanceQuery;
        if (monthlyAttendanceData) {
          setMonthlyAttendance(monthlyAttendanceData.map(a => ({
            id: a.id,
            workerId: a.worker_id,
            nurseryId: a.nursery_id,
            date: a.date,
            status: a.status,
            checkIn: a.check_in,
            checkOut: a.check_out,
            notes: a.notes
          })));
        } else {
          setMonthlyAttendance([]);
        }

        // Fetch Payroll
        let payrollQuery = supabase
          .from('payroll')
          .select('*')
          .eq('nursery_id', nurseryId)
          .eq('month', selectedMonth);
          
        if (user.role === 'worker' && workersData && workersData.length > 0) {
          payrollQuery = payrollQuery.eq('worker_id', workersData[0].id);
        }
        
        const { data: payrollData } = await payrollQuery;
        if (payrollData) {
          setPayrolls(payrollData.map(p => ({
            id: p.id,
            workerId: p.worker_id,
            nurseryId: p.nursery_id,
            month: p.month,
            baseSalary: p.base_salary,
            bonus: p.bonus,
            deductions: p.deductions,
            netSalary: p.net_salary,
            status: p.status,
            paidDate: p.paid_date,
            createdAt: p.created_at
          })));
        } else {
          setPayrolls([]);
        }

      } catch (error) {
        console.error('Error fetching workers data:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();

    // Real-time subscriptions
    const workersSub = supabase
      .channel('workers-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'workers', filter: `nursery_id=eq.${nurseryId}` }, fetchData)
      .subscribe();

    const profilesSub = supabase
      .channel('profiles-pending-changes')
      .on('postgres_changes', { 
        event: '*', 
        schema: 'public', 
        table: 'profiles', 
        filter: `nursery_id=eq.${nurseryId}` 
      }, fetchData)
      .subscribe();

    const attendanceSub = supabase
      .channel('attendance-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'attendance', filter: `nursery_id=eq.${nurseryId}` }, fetchData)
      .subscribe();

    const payrollSub = supabase
      .channel('payroll-changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'payroll', filter: `nursery_id=eq.${nurseryId}` }, fetchData)
      .subscribe();

    return () => {
      supabase.removeChannel(workersSub);
      supabase.removeChannel(profilesSub);
      supabase.removeChannel(attendanceSub);
      supabase.removeChannel(payrollSub);
    };
  }, [user.nurseryId, selectedDate, selectedMonth]);

  const handleApproveWorker = async (profile: UserProfile) => {
    if (!user.nurseryId) return;
    setSaving(true);
    try {
      // 1. Update profile to verified (might fail due to RLS, ignore if so)
      await supabase
        .from('profiles')
        .update({ is_verified: true })
        .eq('id', profile.uid);

      // 2. Create worker record
      const { error: workerError } = await supabase
        .from('workers')
        .insert([{
          user_id: profile.uid, // Use user_id for linking
          full_name: profile.fullName,
          role: 'worker',
          phone: profile.phone || '0000000000',
          email: profile.email,
          emergency_contact_name: profile.emergencyContactName,
          emergency_contact_phone: profile.emergencyContactPhone,
          id_proof_type: profile.idProofType,
          id_proof_number: profile.idProofNumber,
          nursery_id: user.nurseryId,
          status: 'active',
          joined_date: new Date().toISOString().split('T')[0],
          base_salary: 15000, // Default salary
        }]);

      if (workerError) throw workerError;

      showToast(`${profile.fullName} approved successfully!`, "success");
      
      // Update local state immediately for better UX
      setPendingWorkers(prev => prev.filter(p => p.uid !== profile.uid));
      
      // Small delay before reload to let toast show
      setTimeout(() => {
        window.location.reload();
      }, 1500);
    } catch (error: any) {
      console.error('Error approving worker:', error);
      showToast(error.message || "Failed to approve worker.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleRejectWorker = async (profile: UserProfile) => {
    if (!window.confirm(`Are you sure you want to reject ${profile.fullName}?`)) return;
    setSaving(true);
    try {
      // Remove nursery_id from profile to reject the request
      const { error } = await supabase
        .from('profiles')
        .update({ nursery_id: null })
        .eq('id', profile.uid);
      
      if (error) throw error;

      showToast(`${profile.fullName} request rejected.`, "success");
      // Refresh data
      window.location.reload();
    } catch (error: any) {
      console.error('Error rejecting worker:', error);
      showToast(error.message || "Failed to reject worker.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleSaveWorker = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingWorker || !user.nurseryId) return;

    setSaving(true);
    try {
      if (editingWorker.id) {
        const { error } = await supabase
          .from('workers')
          .update({
            full_name: editingWorker.fullName,
            role: editingWorker.role,
            phone: editingWorker.phone,
            email: editingWorker.email,
            base_salary: editingWorker.baseSalary,
            status: editingWorker.status,
            emergency_contact_name: editingWorker.emergencyContactName,
            emergency_contact_phone: editingWorker.emergencyContactPhone,
            id_proof_type: editingWorker.idProofType,
            id_proof_number: editingWorker.idProofNumber,
            bank_account_number: editingWorker.bankAccountNumber,
            bank_ifsc: editingWorker.bankIfsc
          })
          .eq('id', editingWorker.id);
        if (error) throw error;
      } else {
        const { error } = await supabase
          .from('workers')
          .insert([{
            full_name: editingWorker.fullName,
            role: editingWorker.role,
            phone: editingWorker.phone,
            email: editingWorker.email,
            base_salary: editingWorker.baseSalary,
            nursery_id: user.nurseryId,
            status: 'active',
            joined_date: new Date().toISOString(),
            created_at: new Date().toISOString(),
            emergency_contact_name: editingWorker.emergencyContactName,
            emergency_contact_phone: editingWorker.emergencyContactPhone,
            id_proof_type: editingWorker.idProofType,
            id_proof_number: editingWorker.idProofNumber,
            bank_account_number: editingWorker.bankAccountNumber,
            bank_ifsc: editingWorker.bankIfsc
          }]);
        if (error) throw error;
        window.location.reload();
      }
      setShowAddModal(false);
      setEditingWorker(null);
      showToast(editingWorker.id ? "Worker updated successfully!" : "Worker added successfully!", "success");
    } catch (error: any) {
      console.error('Error saving worker:', error);
      showToast(error.message || "Failed to save worker.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteWorker = async (id: string) => {
    if (!window.confirm("Are you sure you want to delete this worker? This will also delete their attendance and payroll records.")) return;
    
    try {
      const { error } = await supabase
        .from('workers')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
      window.location.reload();
      showToast("Worker deleted successfully!", "success");
    } catch (error: any) {
      console.error('Error deleting worker:', error);
      showToast(error.message || "Failed to delete worker.", "error");
    }
  };

  const handleMarkAttendance = async (workerId: string, status: Attendance['status']) => {
    if (!user.nurseryId) return;

    const existing = attendance.find(a => a.workerId === workerId);
    try {
      if (existing) {
        const { error } = await supabase
          .from('attendance')
          .update({
            status
          })
          .eq('id', existing.id);
        if (error) throw error;
      } else {
        const { error } = await supabase
          .from('attendance')
          .insert([{
            worker_id: workerId,
            nursery_id: user.nurseryId,
            date: selectedDate,
            status,
            check_in: new Date().toISOString(),
            created_at: new Date().toISOString()
          }]);
        if (error) throw error;
      }
      showToast(`Attendance marked as ${status}`, "success");
    } catch (error: any) {
      console.error('Error marking attendance:', error);
      showToast(error.message || "Failed to mark attendance.", "error");
    }
  };

  const handleCheckOut = async (workerId: string) => {
    const existing = attendance.find(a => a.workerId === workerId);
    if (!existing) return;

    try {
      const { error } = await supabase
        .from('attendance')
        .update({
          check_out: new Date().toISOString()
        })
        .eq('id', existing.id);
      if (error) throw error;
      showToast("Checked out successfully!", "success");
    } catch (error: any) {
      console.error('Error checking out:', error);
      showToast(error.message || "Failed to check out.", "error");
    }
  };

  const handleExportAttendanceCsv = async () => {
    if (!user.nurseryId) return;

    setSaving(true);
    try {
      const { data: allAttendance, error } = await supabase
        .from('attendance')
        .select('*')
        .eq('nursery_id', user.nurseryId)
        .order('date', { ascending: true });

      if (error) throw error;

      const workerMap = new Map(
        workers.map((worker) => [
          worker.id,
          {
            fullName: worker.fullName || 'Unknown Worker',
            role: worker.role || '',
            phone: worker.phone || '',
            email: worker.email || '',
          },
        ])
      );

      const formatExcelDate = (value?: string) => {
        if (!value) return '';
        const parsed = new Date(value);
        if (Number.isNaN(parsed.getTime())) {
          return value;
        }
        return format(parsed, 'yyyy-MM-dd');
      };

      const formatExcelDateTime = (value?: string) => {
        if (!value) return '';
        const parsed = new Date(value);
        if (Number.isNaN(parsed.getTime())) {
          return value;
        }
        return format(parsed, 'yyyy-MM-dd HH:mm:ss');
      };

      const escapeXml = (value: unknown) =>
        String(value ?? '')
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;')
          .replace(/'/g, '&apos;');

      const sanitizeWorksheetName = (value: string, fallback: string) => {
        const cleaned = value.replace(/[\\/*?:[\]]/g, ' ').trim();
        return (cleaned || fallback).slice(0, 31);
      };

      const recordsByWorker = new Map<string, {
        worker: {
          fullName: string;
          role: string;
          phone: string;
          email: string;
        };
        rows: any[];
      }>();

      (allAttendance || []).forEach((record: any) => {
        const worker = workerMap.get(record.worker_id) || {
          fullName: 'Unknown Worker',
          role: '',
          phone: '',
          email: '',
        };

        if (!recordsByWorker.has(record.worker_id)) {
          recordsByWorker.set(record.worker_id, {
            worker,
            rows: [],
          });
        }

        recordsByWorker.get(record.worker_id)!.rows.push(record);
      });

      const worksheets = Array.from(recordsByWorker.entries()).map(([workerId, payload], index) => {
        const sheetName = sanitizeWorksheetName(payload.worker.fullName, `Worker ${index + 1}`);
        const rowsXml = payload.rows
          .sort((a, b) => String(a.date || '').localeCompare(String(b.date || '')))
          .map((record) => `
      <Row>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.fullName)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.role)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.phone)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.email)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(formatExcelDate(record.date))}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(record.status || '')}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(formatExcelDateTime(record.check_in))}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(formatExcelDateTime(record.check_out))}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(record.notes || '')}</Data></Cell>
      </Row>`)
          .join('');

        return `
  <Worksheet ss:Name="${escapeXml(sheetName)}">
    <Table>
      <Column ss:Width="140"/>
      <Column ss:Width="110"/>
      <Column ss:Width="120"/>
      <Column ss:Width="180"/>
      <Column ss:Width="95"/>
      <Column ss:Width="90"/>
      <Column ss:Width="130"/>
      <Column ss:Width="130"/>
      <Column ss:Width="220"/>
      <Row>
        <Cell><Data ss:Type="String">worker_name</Data></Cell>
        <Cell><Data ss:Type="String">worker_role</Data></Cell>
        <Cell><Data ss:Type="String">phone</Data></Cell>
        <Cell><Data ss:Type="String">email</Data></Cell>
        <Cell><Data ss:Type="String">date</Data></Cell>
        <Cell><Data ss:Type="String">status</Data></Cell>
        <Cell><Data ss:Type="String">check_in</Data></Cell>
        <Cell><Data ss:Type="String">check_out</Data></Cell>
        <Cell><Data ss:Type="String">notes</Data></Cell>
      </Row>
      ${rowsXml || `
      <Row>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.fullName)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.role)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.phone)}</Data></Cell>
        <Cell><Data ss:Type="String">${escapeXml(payload.worker.email)}</Data></Cell>
        <Cell><Data ss:Type="String"></Data></Cell>
        <Cell><Data ss:Type="String"></Data></Cell>
        <Cell><Data ss:Type="String"></Data></Cell>
        <Cell><Data ss:Type="String"></Data></Cell>
        <Cell><Data ss:Type="String">No attendance records</Data></Cell>
      </Row>`}
    </Table>
  </Worksheet>`;
      });

      if (!worksheets.length) {
        throw new Error('No attendance records found to export.');
      }

      const workbookXml = `<?xml version="1.0"?>
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"
 xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:x="urn:schemas-microsoft-com:office:excel"
 xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"
 xmlns:html="http://www.w3.org/TR/REC-html40">
  <Styles>
    <Style ss:ID="Header">
      <Font ss:Bold="1"/>
    </Style>
  </Styles>
  ${worksheets}
</Workbook>`;

      const blob = new Blob([workbookXml], { type: 'application/vnd.ms-excel;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `attendance-by-worker-${user.nurseryId}-${new Date().toISOString().slice(0, 10)}.xls`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);

      showToast('Attendance workbook exported successfully.', 'success');
    } catch (error: any) {
      console.error('Error exporting attendance CSV:', error);
      showToast(error.message || 'Failed to export attendance workbook.', 'error');
    } finally {
      setSaving(false);
    }
  };

  const handleMarkPayrollPaid = async (payrollId: string) => {
    setSaving(true);
    try {
      const { error } = await supabase
        .from('payroll')
        .update({
          status: 'paid',
          paid_date: new Date().toISOString()
        })
        .eq('id', payrollId);

      if (error) throw error;
      showToast('Payroll marked as paid.', 'success');
    } catch (error: any) {
      console.error('Error updating payroll:', error);
      showToast(error.message || 'Failed to update payroll.', 'error');
    } finally {
      setSaving(false);
    }
  };

  const handleExportPayrollCsv = () => {
    const escapeCsvValue = (value: unknown) => {
      const text = String(value ?? "");
      if (text.includes('"') || text.includes(',') || text.includes('\n')) {
        return `"${text.replace(/"/g, '""')}"`;
      }
      return text;
    };

    const rows = payrolls.map((payroll) => {
      const worker = workers.find((item) => item.id === payroll.workerId);
      return [
        worker?.fullName || 'Unknown Worker',
        worker?.role || '',
        payroll.month,
        payroll.baseSalary,
        payroll.bonus ?? 0,
        payroll.deductions ?? 0,
        payroll.netSalary,
        payroll.status,
        payroll.paidDate ? format(new Date(payroll.paidDate), 'yyyy-MM-dd HH:mm:ss') : '',
      ].map(escapeCsvValue).join(',');
    });

    const csvContent = [
      'worker_name,worker_role,month,base_salary,bonus,deductions,net_salary,status,paid_date',
      ...rows,
    ].join('\n');

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `payroll-${selectedMonth}-${user.nurseryId || 'nursery'}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showToast(`Payroll CSV exported for ${selectedMonth}.`, 'success');
  };

  const generateMonthlyPayroll = async () => {
    if (!user.nurseryId) return;
    
    const month = selectedMonth;
    setSaving(true);

    try {
      // 1. Get all workers
      const { data: allWorkers } = await supabase
        .from('workers')
        .select('*')
        .eq('nursery_id', user.nurseryId);

      if (!allWorkers) return;

      // 2. Get all attendance for the month
      const startOfMonth = `${month}-01`;
      const endOfMonthDate = new Date(`${month}-01T00:00:00`);
      endOfMonthDate.setMonth(endOfMonthDate.getMonth() + 1);
      endOfMonthDate.setDate(0);
      const endOfMonth = endOfMonthDate.toISOString().split('T')[0];
      const { data: monthAttendance } = await supabase
        .from('attendance')
        .select('*')
        .eq('nursery_id', user.nurseryId)
        .gte('date', startOfMonth)
        .lte('date', endOfMonth);

      if (!monthAttendance) return;

      // 3. Generate payroll for each worker
      for (const worker of allWorkers) {
        const workerAttendance = monthAttendance.filter(a => a.worker_id === worker.id);
        const attendanceUnits = workerAttendance.reduce((total, entry) => {
          if (entry.status === 'present') return total + 1;
          if (entry.status === 'half_day') return total + 0.5;
          return total;
        }, 0);
        const dailyRate = worker.base_salary / 30;
        const netSalary = Math.round(dailyRate * attendanceUnits);

        // Check if payroll already exists
        const existingPayroll = payrolls.find(p => p.workerId === worker.id && p.month === month);
        
        if (existingPayroll) {
          await supabase
            .from('payroll')
            .update({
              base_salary: worker.base_salary,
              bonus: 0,
              deductions: 0,
              net_salary: netSalary
            })
            .eq('id', existingPayroll.id);
        } else {
          await supabase
            .from('payroll')
            .insert([{
              worker_id: worker.id,
              nursery_id: user.nurseryId,
              month,
              base_salary: worker.base_salary,
              bonus: 0,
              deductions: 0,
              net_salary: netSalary,
              status: 'pending',
              created_at: new Date().toISOString()
            }]);
        }
      }
      showToast(`Payroll generated for ${month}`, "success");
    } catch (error: any) {
      console.error('Error generating payroll:', error);
      showToast(error.message || "Failed to generate payroll.", "error");
    } finally {
      setSaving(false);
    }
  };

  const filteredWorkers = workers.filter(w => 
    (w.fullName?.toLowerCase() || "").includes(searchQuery.toLowerCase()) ||
    (w.role?.toLowerCase() || "").includes(searchQuery.toLowerCase())
  );

  const filteredAttendanceWorkers = workers.filter((worker) => {
    const query = attendanceSearchQuery.trim().toLowerCase();
    if (!query) {
      return true;
    }

    return (worker.fullName?.toLowerCase() || "").includes(query);
  });

  const getAttendanceStatus = (workerId: string) => {
    return attendance.find(a => a.workerId === workerId)?.status || 'absent';
  };

  const getMonthlyAttendanceSummary = (workerId: string) => {
    const records = monthlyAttendance.filter((entry) => entry.workerId === workerId);

    return records.reduce(
      (summary, record) => {
        if (record.status === 'present') summary.present += 1;
        if (record.status === 'absent') summary.absent += 1;
        if (record.status === 'leave') summary.leave += 1;
        if (record.status === 'half_day') summary.halfDay += 1;
        return summary;
      },
      { present: 0, absent: 0, leave: 0, halfDay: 0 }
    );
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-emerald-600"></div>
      </div>
    );
  }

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
            <Activity className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">
            {user.role === 'worker' ? "My Attendance & Payroll" : "Staff Management"}
          </h2>
          <div className="flex flex-wrap items-center gap-3 mt-2">
            <p className="text-stone-500 text-sm">
              {user.role === 'worker' 
                ? "View your daily attendance and monthly payroll records." 
                : "Track attendance, tasks, and payroll for your nursery staff."}
            </p>
            {user.nurseryId && user.role !== 'worker' && (
              <div className="flex items-center gap-2 bg-emerald-50 border border-emerald-100 pl-3 pr-1 py-1 rounded-full shadow-sm group">
                <span className="text-[10px] font-black text-emerald-600 uppercase tracking-widest">Nursery ID:</span>
                <span className="font-mono text-[10px] font-bold text-emerald-700 select-all">{user.nurseryId}</span>
                <button
                  onClick={() => {
                    navigator.clipboard.writeText(user.nurseryId || "");
                    showToast("Nursery ID copied to clipboard!", "success");
                  }}
                  className="p-1.5 hover:bg-emerald-100 rounded-full text-emerald-600 transition-all"
                  title="Copy Nursery ID"
                >
                  <Copy className="w-3 h-3" />
                </button>
              </div>
            )}
          </div>
        </div>
        
        <div className="bg-white p-1.5 rounded-[1.5rem] border border-stone-200 shadow-sm flex gap-1 overflow-x-auto no-scrollbar whitespace-nowrap max-w-full">
          {user.role !== 'worker' && (
            <>
              <button 
                onClick={() => setActiveTab("pending")}
                className={cn(
                  "px-6 py-2.5 rounded-2xl text-sm font-bold transition-all flex items-center gap-2 shrink-0",
                  activeTab === "pending" ? "bg-amber-600 text-white shadow-lg shadow-amber-600/20" : "text-amber-600 bg-amber-50 hover:bg-amber-100"
                )}
              >
                <ShieldAlert className="w-4 h-4" />
                Pending Approvals
                {pendingWorkers.length > 0 && (
                  <span className="flex items-center gap-1">
                    <span className="w-5 h-5 bg-red-500 text-white text-[10px] font-bold rounded-full flex items-center justify-center border-2 border-white">
                      {pendingWorkers.length}
                    </span>
                  </span>
                )}
              </button>
              <button 
                onClick={() => setActiveTab("list")}
                className={cn(
                  "px-6 py-2.5 rounded-2xl text-sm font-bold transition-all flex items-center gap-2 shrink-0",
                  activeTab === "list" ? "bg-emerald-600 text-white shadow-lg shadow-emerald-600/20" : "text-stone-500 hover:bg-stone-50"
                )}
              >
                <Users className="w-4 h-4" />
                Staff List
              </button>
            </>
          )}
          <button 
            onClick={() => setActiveTab("attendance")}
            className={cn(
              "px-6 py-2.5 rounded-2xl text-sm font-bold transition-all flex items-center gap-2 shrink-0",
              activeTab === "attendance" ? "bg-emerald-600 text-white shadow-lg shadow-emerald-600/20" : "text-stone-500 hover:bg-stone-50"
            )}
          >
            <Clock className="w-4 h-4" />
            Attendance
          </button>
          <button 
            onClick={() => setActiveTab("payroll")}
            className={cn(
              "px-6 py-2.5 rounded-2xl text-sm font-bold transition-all flex items-center gap-2 shrink-0",
              activeTab === "payroll" ? "bg-emerald-600 text-white shadow-lg shadow-emerald-600/20" : "text-stone-500 hover:bg-stone-50"
            )}
          >
            <CreditCard className="w-4 h-4" />
            Payroll
          </button>
        </div>
      </div>

      {activeTab === "list" && user.role !== 'worker' && (
        <div className="space-y-6">
          {pendingWorkers.length > 0 && (
            <motion.div 
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              className="bg-amber-50 border border-amber-200 p-6 rounded-[2.5rem] flex flex-col sm:flex-row items-center justify-between gap-4 shadow-sm"
            >
              <div className="flex items-center gap-4 text-center sm:text-left">
                <div className="w-12 h-12 bg-amber-100 rounded-2xl flex items-center justify-center shrink-0">
                  <ShieldAlert className="w-6 h-6 text-amber-600" />
                </div>
                <div>
                  <h4 className="text-lg font-bold text-amber-900">{pendingWorkers.length} New Worker Request{pendingWorkers.length > 1 ? 's' : ''}</h4>
                  <p className="text-amber-700/70 text-sm font-medium">There are workers waiting for your approval to join the nursery.</p>
                </div>
              </div>
              <button 
                onClick={() => setActiveTab("pending")}
                className="bg-amber-600 hover:bg-amber-700 text-white px-8 py-3 rounded-2xl font-bold text-sm shadow-lg shadow-amber-600/20 transition-all flex items-center gap-2 whitespace-nowrap"
              >
                Go to Pending Tab <ChevronRight className="w-4 h-4" />
              </button>
            </motion.div>
          )}

          <div className="flex flex-col md:flex-row gap-4">
            <div className="flex-1 relative">
              <Search className="w-5 h-5 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
              <input 
                type="text" 
                placeholder="Search workers by name or role..." 
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full pl-12 pr-4 py-3 bg-white border border-stone-100 rounded-2xl text-sm focus:ring-2 focus:ring-emerald-500 transition-all shadow-sm"
              />
            </div>
            <button 
              onClick={() => {
                setEditingWorker({ role: 'worker', baseSalary: 15000 });
                setShowAddModal(true);
              }}
              className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center justify-center gap-2"
            >
              <Plus className="w-5 h-5" />
              Add Worker
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {filteredWorkers.map((worker, i) => (
              <motion.div 
                key={worker.id}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: i * 0.1 }}
                className="bg-white p-6 rounded-[2.5rem] border border-stone-100 shadow-sm hover:shadow-xl transition-all group"
              >
                <div className="flex items-center justify-between mb-6">
                  <div className="w-16 h-16 rounded-[1.5rem] bg-emerald-100 flex items-center justify-center text-emerald-700 font-bold text-xl border-4 border-emerald-50 shadow-inner">
                    {worker.fullName.charAt(0)}
                  </div>
                  <div className={cn(
                    "px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest",
                    worker.status === "active" ? "bg-emerald-50 text-emerald-600" : "bg-red-50 text-red-600"
                  )}>
                    {worker.status}
                  </div>
                </div>

                <h3 className="text-xl font-bold text-stone-900 mb-1">{worker.fullName}</h3>
                <p className="text-stone-500 text-sm font-medium mb-6 capitalize">{worker.role.replace('_', ' ')}</p>

                <div className="space-y-3 mb-8">
                  <div className="flex items-center gap-3 text-stone-500 text-sm">
                    <Phone className="w-4 h-4" />
                    {worker.phone}
                  </div>
                  <div className="flex items-center gap-3 text-stone-500 text-sm">
                    <IndianRupee className="w-4 h-4 text-emerald-500" />
                    Base: ₹{worker.baseSalary.toLocaleString()}
                  </div>
                </div>

                <div className="pt-6 border-t border-stone-50 flex items-center justify-between">
                  <button 
                    onClick={() => setViewingWorker(worker)}
                    className="text-emerald-600 font-bold text-sm hover:underline"
                  >
                    View Profile
                  </button>
                  <button 
                    onClick={() => handleDeleteWorker(worker.id)}
                    className="p-2 hover:bg-red-50 rounded-xl text-red-400"
                  >
                    <Trash2 className="w-5 h-5" />
                  </button>
                  <button 
                    onClick={() => {
                      setEditingWorker(worker);
                      setShowAddModal(true);
                    }}
                    className="p-2 hover:bg-stone-50 rounded-xl text-stone-400"
                  >
                    <MoreVertical className="w-5 h-5" />
                  </button>
                </div>
              </motion.div>
            ))}
            {filteredWorkers.length === 0 && (
              <div className="col-span-full py-20 text-center bg-stone-50 rounded-[3rem] border-2 border-dashed border-stone-200">
                <Users className="w-16 h-16 text-stone-300 mx-auto mb-4" />
                <p className="text-stone-500 font-medium">No workers found. Add your first staff member.</p>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === "attendance" && (
        <div className="bg-white rounded-[3rem] border border-stone-100 shadow-xl overflow-hidden">
          <div className="p-8 border-b border-stone-100 flex flex-col lg:flex-row lg:items-center justify-between gap-6 bg-stone-50/50">
            <div>
              <h3 className="text-xl font-bold text-stone-900">Daily Attendance</h3>
              <div className="flex flex-wrap items-center gap-3 mt-3">
                <input 
                  type="date" 
                  value={selectedDate}
                  onChange={(e) => setSelectedDate(e.target.value)}
                  className="bg-white border border-stone-200 rounded-xl px-3 py-2 text-sm font-bold text-emerald-600 focus:ring-0"
                />
                {user.role !== 'worker' && (
                  <input 
                    type="month" 
                    value={selectedMonth}
                    onChange={(e) => setSelectedMonth(e.target.value)}
                    className="bg-white border border-stone-200 rounded-xl px-3 py-2 text-sm font-bold text-stone-900 focus:ring-0"
                  />
                )}
              </div>
            </div>
            <div className="flex flex-col sm:flex-row gap-4">
              {user.role !== 'worker' && (
                <div className="relative">
                  <Search className="w-4 h-4 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={attendanceSearchQuery}
                    onChange={(e) => setAttendanceSearchQuery(e.target.value)}
                    placeholder="Search worker by name"
                    className="w-full sm:w-64 bg-white border border-stone-200 rounded-xl pl-10 pr-4 py-2.5 text-sm text-stone-900 placeholder:text-stone-400 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
                  />
                </div>
              )}
              <div className="flex items-center gap-4 text-sm font-bold">
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full bg-emerald-500"></div>
                  <span className="text-stone-600">{attendance.filter(a => a.status === 'present').length} Present</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full bg-red-500"></div>
                  <span className="text-stone-600">{workers.length - attendance.filter(a => a.status === 'present').length} Absent</span>
                </div>
              </div>
              {user.role !== 'worker' && (
                <button
                  onClick={handleExportAttendanceCsv}
                  disabled={saving}
                  className="bg-stone-900 text-white px-4 py-2 rounded-xl font-bold text-xs hover:bg-stone-800 disabled:opacity-60 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-2"
                >
                  <Download className="w-3.5 h-3.5" />
                  {saving ? 'Exporting...' : 'Export'}
                </button>
              )}
            </div>
          </div>

          <div className="hidden md:block overflow-x-auto">
            <table className="w-full text-left">
              <thead>
                <tr className="bg-stone-50/50 text-stone-400 text-[10px] font-bold uppercase tracking-[0.2em]">
                  <th className="px-8 py-4">Worker</th>
                  {user.role !== 'worker' && <th className="px-8 py-4">Monthly Summary</th>}
                  <th className="px-8 py-4">Status</th>
                  <th className="px-8 py-4">Check In</th>
                  <th className="px-8 py-4">Check Out</th>
                  {user.role !== 'worker' && <th className="px-8 py-4 text-right">Quick Actions</th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-50">
                {filteredAttendanceWorkers.map((worker) => {
                  const status = getAttendanceStatus(worker.id);
                  const monthlySummary = getMonthlyAttendanceSummary(worker.id);
                  return (
                    <tr key={worker.id} className="hover:bg-stone-50/30 transition-colors">
                      <td className="px-8 py-6">
                        <div className="flex items-center gap-3">
                          <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-500 font-bold text-sm">
                            {worker.fullName.charAt(0)}
                          </div>
                          <div>
                            <p className="font-bold text-stone-900">{worker.fullName}</p>
                            <p className="text-xs text-stone-500 capitalize">{worker.role.replace('_', ' ')}</p>
                          </div>
                        </div>
                      </td>
                      {user.role !== 'worker' && (
                        <td className="px-8 py-6">
                          <div className="flex flex-wrap gap-2">
                            <span className="px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 text-[10px] font-bold uppercase tracking-widest">
                              {monthlySummary.present} Present
                            </span>
                            <span className="px-2.5 py-1 rounded-full bg-red-50 text-red-700 text-[10px] font-bold uppercase tracking-widest">
                              {monthlySummary.absent} Absent
                            </span>
                            <span className="px-2.5 py-1 rounded-full bg-amber-50 text-amber-700 text-[10px] font-bold uppercase tracking-widest">
                              {monthlySummary.leave} Leave
                            </span>
                            <span className="px-2.5 py-1 rounded-full bg-sky-50 text-sky-700 text-[10px] font-bold uppercase tracking-widest">
                              {monthlySummary.halfDay} Half Day
                            </span>
                          </div>
                        </td>
                      )}
                      <td className="px-8 py-6">
                        <div className={cn(
                          "inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-bold",
                          status === "present" ? "bg-emerald-50 text-emerald-600" : 
                          status === "leave" ? "bg-amber-50 text-amber-600" :
                          "bg-red-50 text-red-600"
                        )}>
                          {status === "present" ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                          {status}
                        </div>
                      </td>
                      <td className="px-8 py-6">
                        <div className="flex items-center gap-2 text-stone-600 font-medium">
                          <Clock className="w-4 h-4 text-emerald-500" />
                          {attendance.find(a => a.workerId === worker.id)?.checkIn ? 
                            new Date(attendance.find(a => a.workerId === worker.id)!.checkIn).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) 
                            : "--:--"
                          }
                        </div>
                      </td>
                      <td className="px-8 py-6">
                        <div className="flex items-center gap-2 text-stone-600 font-medium">
                          <Clock className="w-4 h-4 text-red-400" />
                          {attendance.find(a => a.workerId === worker.id)?.checkOut ? 
                            new Date(attendance.find(a => a.workerId === worker.id)!.checkOut).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) 
                            : "--:--"
                          }
                        </div>
                      </td>
                      {user.role !== 'worker' && (
                        <td className="px-8 py-6 text-right">
                          <div className="flex justify-end gap-2">
                            {status === 'present' && !attendance.find(a => a.workerId === worker.id)?.checkOut && (
                              <button 
                                onClick={() => handleCheckOut(worker.id)}
                                className="px-3 py-1.5 rounded-lg text-xs font-bold bg-stone-800 text-white hover:bg-stone-900 transition-all"
                              >
                                Check Out
                              </button>
                            )}
                            <button 
                              onClick={() => handleMarkAttendance(worker.id, 'present')}
                              className={cn(
                                "px-3 py-1.5 rounded-lg text-xs font-bold transition-all",
                                status === 'present' ? "bg-emerald-600 text-white" : "bg-stone-100 text-stone-500 hover:bg-emerald-50 hover:text-emerald-600"
                              )}
                            >
                              Present
                            </button>
                            <button 
                              onClick={() => handleMarkAttendance(worker.id, 'absent')}
                              className={cn(
                                "px-3 py-1.5 rounded-lg text-xs font-bold transition-all",
                                status === 'absent' ? "bg-red-600 text-white" : "bg-stone-100 text-stone-500 hover:bg-red-50 hover:text-red-600"
                              )}
                            >
                              Absent
                            </button>
                            <button 
                              onClick={() => handleMarkAttendance(worker.id, 'leave')}
                              className={cn(
                                "px-3 py-1.5 rounded-lg text-xs font-bold transition-all",
                                status === 'leave' ? "bg-amber-500 text-white" : "bg-stone-100 text-stone-500 hover:bg-amber-50 hover:text-amber-600"
                              )}
                            >
                              Leave
                            </button>
                          </div>
                        </td>
                      )}
                    </tr>
                  );
                })}
                {filteredAttendanceWorkers.length === 0 && (
                  <tr>
                    <td colSpan={user.role !== 'worker' ? 6 : 4} className="px-8 py-12 text-center text-stone-500 font-medium">
                      No workers matched that name.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {/* Mobile Attendance Card View */}
          <div className="md:hidden divide-y divide-stone-100">
            {filteredAttendanceWorkers.map((worker) => {
              const status = getAttendanceStatus(worker.id);
              const attRecord = attendance.find(a => a.workerId === worker.id);
              const monthlySummary = getMonthlyAttendanceSummary(worker.id);
              return (
                <div key={worker.id} className="p-6 space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-500 font-bold text-sm">
                        {worker.fullName.charAt(0)}
                      </div>
                      <div>
                        <p className="font-bold text-stone-900">{worker.fullName}</p>
                        <p className="text-xs text-stone-500 capitalize">{worker.role.replace('_', ' ')}</p>
                      </div>
                    </div>
                    <div className={cn(
                      "inline-flex items-center gap-2 px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest",
                      status === "present" ? "bg-emerald-50 text-emerald-600" : 
                      status === "leave" ? "bg-amber-50 text-amber-600" :
                      "bg-red-50 text-red-600"
                    )}>
                      {status}
                    </div>
                  </div>

                  {user.role !== 'worker' && (
                    <div className="flex flex-wrap gap-2">
                      <span className="px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 text-[10px] font-bold uppercase tracking-widest">
                        {monthlySummary.present} Present
                      </span>
                      <span className="px-2.5 py-1 rounded-full bg-red-50 text-red-700 text-[10px] font-bold uppercase tracking-widest">
                        {monthlySummary.absent} Absent
                      </span>
                      <span className="px-2.5 py-1 rounded-full bg-amber-50 text-amber-700 text-[10px] font-bold uppercase tracking-widest">
                        {monthlySummary.leave} Leave
                      </span>
                      <span className="px-2.5 py-1 rounded-full bg-sky-50 text-sky-700 text-[10px] font-bold uppercase tracking-widest">
                        {monthlySummary.halfDay} Half Day
                      </span>
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-4 py-3 border-y border-stone-50">
                    <div>
                      <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-1">Check In</p>
                      <div className="flex items-center gap-2 text-stone-600 font-medium text-sm">
                        <Clock className="w-3.5 h-3.5 text-emerald-500" />
                        {attRecord?.checkIn ? new Date(attRecord.checkIn).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : "--:--"}
                      </div>
                    </div>
                    <div>
                      <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-1">Check Out</p>
                      <div className="flex items-center gap-2 text-stone-600 font-medium text-sm">
                        <Clock className="w-3.5 h-3.5 text-red-400" />
                        {attRecord?.checkOut ? new Date(attRecord.checkOut).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : "--:--"}
                      </div>
                    </div>
                  </div>

                  {user.role !== 'worker' && (
                    <div className="flex flex-wrap gap-2 pt-2">
                      <button 
                        onClick={() => handleMarkAttendance(worker.id, 'present')}
                        className={cn(
                          "flex-1 py-2 rounded-xl text-xs font-bold transition-all",
                          status === 'present' ? "bg-emerald-600 text-white" : "bg-stone-50 text-stone-500"
                        )}
                      >
                        Present
                      </button>
                      <button 
                        onClick={() => handleMarkAttendance(worker.id, 'absent')}
                        className={cn(
                          "flex-1 py-2 rounded-xl text-xs font-bold transition-all",
                          status === 'absent' ? "bg-red-600 text-white" : "bg-stone-50 text-stone-500"
                        )}
                      >
                        Absent
                      </button>
                      <button 
                        onClick={() => handleMarkAttendance(worker.id, 'leave')}
                        className={cn(
                          "flex-1 py-2 rounded-xl text-xs font-bold transition-all",
                          status === 'leave' ? "bg-amber-500 text-white" : "bg-stone-50 text-stone-500"
                        )}
                      >
                        Leave
                      </button>
                      {status === 'present' && !attRecord?.checkOut && (
                        <button 
                          onClick={() => handleCheckOut(worker.id)}
                          className="w-full py-2 bg-stone-900 text-white rounded-xl text-xs font-bold mt-1"
                        >
                          Check Out
                        </button>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
            {filteredAttendanceWorkers.length === 0 && (
              <div className="p-10 text-center">
                <p className="text-stone-500 font-medium">No workers matched that name.</p>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === "payroll" && (
        <div className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="flex items-center gap-4 bg-white p-2 rounded-2xl border border-stone-100 shadow-sm">
              <input 
                type="month" 
                value={selectedMonth}
                onChange={(e) => setSelectedMonth(e.target.value)}
                className="bg-transparent border-none focus:ring-0 font-bold text-stone-900"
              />
            </div>
            <button
              onClick={handleExportPayrollCsv}
              disabled={saving || payrolls.length === 0}
              className="bg-stone-900 text-white px-6 py-2.5 rounded-xl font-bold text-sm hover:bg-stone-800 disabled:opacity-60 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-2"
            >
              <Download className="w-4 h-4" />
              Export Payroll
            </button>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="text-sm font-medium text-stone-500">
              Payroll month: <span className="font-bold text-stone-900">{selectedMonth}</span>
            </div>
            <div className="flex items-center gap-4">
              <div className="bg-white p-4 rounded-2xl border border-stone-100 shadow-sm flex items-center gap-3">
                <div className="p-2 bg-emerald-50 text-emerald-600 rounded-lg">
                  <IndianRupee className="w-4 h-4" />
                </div>
                <div>
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-widest">Total Payout</p>
                  <p className="text-lg font-bold text-stone-900">₹{payrolls.reduce((acc, p) => acc + p.netSalary, 0).toLocaleString()}</p>
                </div>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-white p-6 rounded-[2rem] border border-stone-100 shadow-sm">
              <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Total Monthly Payout</p>
              <h4 className="text-3xl font-bold text-stone-900 flex items-center gap-2">
                <IndianRupee className="w-6 h-6 text-emerald-500" />
                {payrolls.reduce((acc, p) => acc + p.netSalary, 0).toLocaleString()}
              </h4>
            </div>
            <div className="bg-white p-6 rounded-[2rem] border border-stone-100 shadow-sm">
              <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Pending Payments</p>
              <h4 className="text-3xl font-bold text-stone-900">
                {payrolls.filter(p => p.status === 'pending').length}
              </h4>
            </div>
            <div className="bg-white p-6 rounded-[2rem] border border-stone-100 shadow-sm">
              <p className="text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Selected Month</p>
              <h4 className="text-3xl font-bold text-stone-900">
                {format(new Date(`${selectedMonth}-01T00:00:00`), 'MMMM yyyy')}
              </h4>
            </div>
          </div>

          <div className="bg-white rounded-[3rem] border border-stone-100 shadow-xl overflow-hidden">
            <div className="p-8 border-b border-stone-100 flex items-center justify-between bg-stone-50/50">
              <h3 className="text-xl font-bold text-stone-900">Payroll Records</h3>
              {user.role !== 'worker' && (
                <div className="flex gap-3">
                  <button
                    onClick={handleExportPayrollCsv}
                    disabled={saving || payrolls.length === 0}
                    className="bg-stone-100 text-stone-600 px-4 py-2 rounded-xl font-bold text-sm hover:bg-stone-200 disabled:opacity-60 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-2"
                  >
                    <Download className="w-4 h-4" />
                    Export
                  </button>
                  <button 
                    onClick={generateMonthlyPayroll}
                    disabled={saving}
                    className="px-6 py-2.5 bg-emerald-600 text-white rounded-xl font-bold text-sm hover:bg-emerald-700 transition-all shadow-lg shadow-emerald-200 disabled:opacity-50"
                  >
                    {saving ? "Processing..." : "Generate Monthly Payroll"}
                  </button>
                </div>
              )}
            </div>
            
            <div className="hidden md:block overflow-x-auto">
              <table className="w-full text-left">
                <thead>
                  <tr className="bg-stone-50/50 text-stone-400 text-[10px] font-bold uppercase tracking-[0.2em]">
                    <th className="px-8 py-4">Worker</th>
                    <th className="px-8 py-4">Month</th>
                    <th className="px-8 py-4">Base Salary</th>
                    <th className="px-8 py-4">Net Payout</th>
                    <th className="px-8 py-4">Status</th>
                    <th className="px-8 py-4">Paid Date</th>
                    <th className="px-8 py-4 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-50">
                  {payrolls.map((payroll) => {
                    const worker = workers.find(w => w.id === payroll.workerId);
                    return (
                      <tr key={payroll.id} className="hover:bg-stone-50/30 transition-colors">
                        <td className="px-8 py-6">
                          <div className="flex items-center gap-3">
                            <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-500 font-bold text-sm">
                              {worker?.fullName.charAt(0) || '?'}
                            </div>
                            <div>
                              <p className="font-bold text-stone-900">{worker?.fullName || 'Unknown'}</p>
                              <p className="text-xs text-stone-500 capitalize">{worker?.role.replace('_', ' ')}</p>
                            </div>
                          </div>
                        </td>
                        <td className="px-8 py-6 text-stone-600 font-medium">
                          {payroll.month}
                        </td>
                        <td className="px-8 py-6 text-stone-600 font-medium">
                          ₹{payroll.baseSalary.toLocaleString()}
                        </td>
                        <td className="px-8 py-6 font-bold text-emerald-600">
                          ₹{payroll.netSalary.toLocaleString()}
                        </td>
                        <td className="px-8 py-6">
                          <span className={cn(
                            "px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest",
                            payroll.status === "paid" ? "bg-emerald-50 text-emerald-600" : "bg-amber-50 text-amber-600"
                          )}>
                            {payroll.status}
                          </span>
                        </td>
                        <td className="px-8 py-6 text-stone-600 font-medium">
                          {payroll.paidDate ? format(new Date(payroll.paidDate), 'yyyy-MM-dd') : '--'}
                        </td>
                        <td className="px-8 py-6 text-right">
                          {payroll.status === 'pending' && user.role !== 'worker' && (
                            <button 
                              onClick={() => handleMarkPayrollPaid(payroll.id)}
                              className="text-emerald-600 font-bold text-sm hover:underline"
                            >
                              Mark as Paid
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                  {payrolls.length === 0 && (
                    <tr>
                      <td colSpan={7} className="px-8 py-12 text-center text-stone-500">
                        No payroll records found for this month.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>

            {/* Mobile Payroll Card View */}
            <div className="md:hidden divide-y divide-stone-100">
              {payrolls.map((payroll) => {
                const worker = workers.find(w => w.id === payroll.workerId);
                return (
                  <div key={payroll.id} className="p-6 space-y-4">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <div className="w-10 h-10 rounded-xl bg-stone-100 flex items-center justify-center text-stone-500 font-bold text-sm">
                          {worker?.fullName.charAt(0) || '?'}
                        </div>
                        <div>
                          <p className="font-bold text-stone-900">{worker?.fullName || 'Unknown'}</p>
                          <p className="text-xs text-stone-500">{payroll.month}</p>
                        </div>
                      </div>
                      <span className={cn(
                        "px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-widest",
                        payroll.status === "paid" ? "bg-emerald-50 text-emerald-600" : "bg-amber-50 text-amber-600"
                      )}>
                        {payroll.status}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-4 py-3 border-y border-stone-50">
                      <div>
                        <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-1">Base Salary</p>
                        <p className="font-bold text-stone-800 text-sm">₹{payroll.baseSalary.toLocaleString()}</p>
                      </div>
                      <div className="text-right">
                        <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-1">Net Payout</p>
                        <p className="font-bold text-emerald-600 text-sm">₹{payroll.netSalary.toLocaleString()}</p>
                      </div>
                    </div>

                    <div className="text-xs text-stone-500">
                      Paid Date: {payroll.paidDate ? format(new Date(payroll.paidDate), 'yyyy-MM-dd') : '--'}
                    </div>

                    {payroll.status === 'pending' && user.role !== 'worker' && (
                      <button 
                        onClick={() => handleMarkPayrollPaid(payroll.id)}
                        className="w-full py-3 bg-emerald-600 text-white rounded-2xl font-bold text-sm shadow-lg shadow-emerald-100"
                      >
                        Mark as Paid
                      </button>
                    )}
                  </div>
                );
              })}
              {payrolls.length === 0 && (
                <div className="p-12 text-center text-stone-500">
                  No payroll records found for this month.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {activeTab === "pending" && user.role !== 'worker' && (
        <div className="space-y-6">
          <div className="bg-amber-50 border border-amber-100 p-6 rounded-[2rem] flex items-start gap-4">
            <div className="w-12 h-12 bg-amber-100 rounded-2xl flex items-center justify-center shrink-0">
              <ShieldAlert className="w-6 h-6 text-amber-600" />
            </div>
            <div>
              <h4 className="text-lg font-bold text-amber-900">Pending Approvals</h4>
              <p className="text-amber-700/70 text-sm">These workers have requested to join your nursery. Verify them to grant access to the worker dashboard.</p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {pendingWorkers.map((profile) => (
              <motion.div 
                key={profile.uid}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="bg-white p-6 rounded-[2.5rem] border border-stone-100 shadow-sm hover:shadow-xl transition-all"
              >
                <div className="flex items-center gap-4 mb-6">
                  <div className="w-14 h-14 rounded-2xl bg-stone-100 flex items-center justify-center text-stone-400 font-bold text-xl">
                    {profile.fullName.charAt(0)}
                  </div>
                  <div>
                    <h3 className="font-bold text-stone-900">{profile.fullName}</h3>
                    <p className="text-xs text-stone-500">{profile.email}</p>
                  </div>
                </div>

                <div className="space-y-3 mb-8">
                  <div className="flex items-center gap-3 text-stone-500 text-sm">
                    <Calendar className="w-4 h-4" />
                    Requested on {new Date(profile.createdAt).toLocaleDateString()}
                  </div>
                  {profile.phone && (
                    <div className="flex items-center gap-3 text-stone-500 text-sm">
                      <Phone className="w-4 h-4" />
                      {profile.phone}
                    </div>
                  )}
                  {profile.emergencyContactName && (
                    <div className="flex items-center gap-3 text-stone-500 text-sm">
                      <User className="w-4 h-4" />
                      Emergency: {profile.emergencyContactName} {profile.emergencyContactPhone ? `(${profile.emergencyContactPhone})` : ''}
                    </div>
                  )}
                  {profile.idProofType && (
                    <div className="flex items-center gap-3 text-stone-500 text-sm">
                      <FileText className="w-4 h-4" />
                      {profile.idProofType}: {profile.idProofNumber}
                    </div>
                  )}
                </div>

                <div className="flex gap-3">
                  <button 
                    onClick={() => handleApproveWorker(profile)}
                    disabled={saving}
                    className="flex-1 py-3 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl font-bold text-sm transition-all shadow-lg shadow-emerald-100 flex items-center justify-center gap-2"
                  >
                    {saving ? "..." : <CheckCircle2 className="w-4 h-4" />}
                    Approve
                  </button>
                  <button 
                    onClick={() => handleRejectWorker(profile)}
                    disabled={saving}
                    className="flex-1 py-3 bg-stone-100 hover:bg-stone-200 text-stone-600 rounded-xl font-bold text-sm transition-all flex items-center justify-center gap-2"
                  >
                    <XCircle className="w-4 h-4" />
                    Reject
                  </button>
                </div>
              </motion.div>
            ))}
            {pendingWorkers.length === 0 && (
              <div className="col-span-full py-20 text-center bg-stone-50 rounded-[3rem] border-2 border-dashed border-stone-200">
                <CheckCircle2 className="w-16 h-16 text-stone-300 mx-auto mb-4" />
                <p className="text-stone-500 font-medium">No pending approval requests.</p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* View Worker Profile Modal */}
      <AnimatePresence>
        {viewingWorker && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="bg-white rounded-[3rem] w-full max-w-2xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            >
              <div className="relative h-24 md:h-32 bg-emerald-600 shrink-0">
                <button 
                  onClick={() => setViewingWorker(null)}
                  className="absolute top-4 right-4 md:top-6 md:right-6 p-2 bg-white/20 hover:bg-white/30 rounded-full text-white transition-colors"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
              
              <div className="overflow-y-auto px-6 pb-6 md:px-8 md:pb-8">
                <div className="relative -mt-10 md:-mt-12 mb-4 md:mb-6">
                  <div className="w-20 h-20 md:w-24 md:h-24 rounded-[2rem] bg-white p-1 shadow-xl">
                    <div className="w-full h-full rounded-[1.8rem] bg-emerald-100 flex items-center justify-center text-emerald-700 font-bold text-2xl md:text-3xl">
                      {viewingWorker.fullName.charAt(0)}
                    </div>
                  </div>
                </div>

                <div className="flex flex-col sm:flex-row sm:justify-between sm:items-start gap-4 mb-6 md:mb-8">
                  <div>
                    <h3 className="text-2xl md:text-3xl font-bold text-stone-900">{viewingWorker.fullName}</h3>
                    <p className="text-stone-500 font-medium capitalize">{viewingWorker.role.replace('_', ' ')}</p>
                  </div>
                  <div className={cn(
                    "self-start px-4 py-1.5 rounded-full text-xs font-bold uppercase tracking-widest",
                    viewingWorker.status === "active" ? "bg-emerald-50 text-emerald-600" : "bg-red-50 text-red-600"
                  )}>
                    {viewingWorker.status}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 md:gap-6 mb-6 md:mb-8">
                  <div className="p-5 md:p-6 rounded-[2rem] bg-stone-50 border border-stone-100">
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-4">Contact Information</p>
                    <div className="space-y-4">
                      <div className="flex items-center gap-3 text-stone-600">
                        <Phone className="w-5 h-5 text-emerald-500 shrink-0" />
                        <span className="font-medium text-sm md:text-base break-all">{viewingWorker.phone}</span>
                      </div>
                      <div className="flex items-center gap-3 text-stone-600">
                        <Mail className="w-5 h-5 text-emerald-500 shrink-0" />
                        <span className="font-medium text-sm md:text-base break-all">{viewingWorker.email || 'No email provided'}</span>
                      </div>
                      {viewingWorker.emergencyContactName && (
                        <div className="flex items-start gap-3 text-stone-600">
                          <Users className="w-5 h-5 text-emerald-500 shrink-0 mt-0.5" />
                          <div className="flex flex-col">
                            <span className="text-xs text-stone-400">Emergency Contact</span>
                            <span className="font-medium text-sm md:text-base">{viewingWorker.emergencyContactName} ({viewingWorker.emergencyContactPhone})</span>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="p-5 md:p-6 rounded-[2rem] bg-stone-50 border border-stone-100">
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-4">Employment Details</p>
                    <div className="space-y-4">
                      <div className="flex items-center gap-3 text-stone-600">
                        <IndianRupee className="w-5 h-5 text-emerald-500 shrink-0" />
                        <span className="font-medium text-sm md:text-base">₹{viewingWorker.baseSalary.toLocaleString()} / month</span>
                      </div>
                      <div className="flex items-center gap-3 text-stone-600">
                        <Calendar className="w-5 h-5 text-emerald-500 shrink-0" />
                        <span className="font-medium text-sm md:text-base">Joined {new Date(viewingWorker.joinedDate).toLocaleDateString()}</span>
                      </div>
                    </div>
                  </div>

                  <div className="p-5 md:p-6 rounded-[2rem] bg-stone-50 border border-stone-100 col-span-1 md:col-span-2">
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest mb-4">Identification & Bank Details</p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div className="space-y-4">
                        <div className="flex items-start gap-3 text-stone-600">
                          <FileText className="w-5 h-5 text-emerald-500 shrink-0 mt-0.5" />
                          <div className="flex flex-col">
                            <span className="text-xs text-stone-400">ID Proof ({viewingWorker.idProofType || 'N/A'})</span>
                            <span className="font-medium text-sm md:text-base break-all">{viewingWorker.idProofNumber || 'Not provided'}</span>
                          </div>
                        </div>
                      </div>
                      <div className="space-y-4">
                        <div className="flex items-start gap-3 text-stone-600">
                          <Building className="w-5 h-5 text-emerald-500 shrink-0 mt-0.5" />
                          <div className="flex flex-col">
                            <span className="text-xs text-stone-400">Bank Account</span>
                            <span className="font-medium text-sm md:text-base break-all">{viewingWorker.bankAccountNumber || 'Not provided'}</span>
                            {viewingWorker.bankIfsc && <span className="text-xs text-stone-500 break-all">IFSC: {viewingWorker.bankIfsc}</span>}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="flex flex-col sm:flex-row gap-3 md:gap-4 mt-6">
                  <button
                    onClick={() => {
                      setEditingWorker(viewingWorker);
                      setViewingWorker(null);
                      setShowAddModal(true);
                    }}
                    className="flex-1 px-6 py-3 md:py-4 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg shadow-emerald-200 flex items-center justify-center gap-2"
                  >
                    <Save className="w-5 h-5" />
                    Edit Profile
                  </button>
                  <button
                    onClick={() => setViewingWorker(null)}
                    className="flex-1 px-6 py-3 md:py-4 bg-stone-100 text-stone-600 rounded-2xl font-bold hover:bg-stone-200 transition-all"
                  >
                    Close
                  </button>
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Add/Edit Worker Modal */}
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
                <h3 className="text-xl font-bold text-stone-900">
                  {editingWorker?.id ? "Edit Worker" : "Add New Worker"}
                </h3>
                <button 
                  onClick={() => setShowAddModal(false)}
                  className="p-2 hover:bg-stone-200 rounded-xl transition-colors"
                >
                  <X className="w-5 h-5 text-stone-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-8">
                <form onSubmit={handleSaveWorker} className="space-y-6">
                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Full Name</label>
                    <input 
                      type="text" 
                      value={editingWorker?.fullName || ""}
                      onChange={(e) => setEditingWorker(prev => ({ ...prev!, fullName: e.target.value }))}
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      placeholder="Enter worker's full name"
                      required
                    />
                  </div>
                  
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Role</label>
                      <select 
                        value={editingWorker?.role || "worker"}
                        onChange={(e) => setEditingWorker(prev => ({ ...prev!, role: e.target.value as any }))}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      >
                        <option value="worker">Worker</option>
                        <option value="manager">Manager</option>
                        <option value="supervisor">Supervisor</option>
                        <option value="grafting_specialist">Grafting Specialist</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Phone</label>
                      <input 
                        type="tel" 
                        value={editingWorker?.phone || ""}
                        onChange={(e) => setEditingWorker(prev => ({ ...prev!, phone: e.target.value }))}
                        className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        placeholder="+91 XXXXX XXXXX"
                        required
                      />
                    </div>
                  </div>

                  <div>
                    <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Email</label>
                    <input 
                      type="email" 
                      value={editingWorker?.email || ""}
                      onChange={(e) => setEditingWorker(prev => ({ ...prev!, email: e.target.value }))}
                      className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                      placeholder="worker@example.com"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Base Salary (Monthly)</label>
                      <div className="relative">
                        <IndianRupee className="w-4 h-4 absolute left-4 top-1/2 -translate-y-1/2 text-stone-400" />
                        <input 
                          type="number" 
                          value={editingWorker?.baseSalary || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, baseSalary: parseInt(e.target.value) }))}
                          className="w-full pl-10 pr-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          required
                        />
                      </div>
                    </div>
                    {editingWorker?.id && (
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Status</label>
                        <select 
                          value={editingWorker?.status || "active"}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, status: e.target.value as any }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        >
                          <option value="active">Active</option>
                          <option value="inactive">Inactive</option>
                        </select>
                      </div>
                    )}
                  </div>

                  <div className="pt-4 border-t border-stone-100">
                    <h4 className="text-sm font-bold text-stone-900 mb-4">Emergency Contact</h4>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Name</label>
                        <input 
                          type="text" 
                          value={editingWorker?.emergencyContactName || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, emergencyContactName: e.target.value }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="Contact name"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Phone</label>
                        <input 
                          type="tel" 
                          value={editingWorker?.emergencyContactPhone || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, emergencyContactPhone: e.target.value }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="Contact phone"
                        />
                      </div>
                    </div>
                  </div>

                  <div className="pt-4 border-t border-stone-100">
                    <h4 className="text-sm font-bold text-stone-900 mb-4">Identification</h4>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">ID Type</label>
                        <select 
                          value={editingWorker?.idProofType || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, idProofType: e.target.value }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                        >
                          <option value="">Select ID Type</option>
                          <option value="Aadhaar">Aadhaar</option>
                          <option value="PAN">PAN</option>
                          <option value="Voter ID">Voter ID</option>
                          <option value="Driving License">Driving License</option>
                        </select>
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">ID Number</label>
                        <input 
                          type="text" 
                          value={editingWorker?.idProofNumber || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, idProofNumber: e.target.value }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="ID number"
                        />
                      </div>
                    </div>
                  </div>

                  <div className="pt-4 border-t border-stone-100">
                    <h4 className="text-sm font-bold text-stone-900 mb-4">Bank Details</h4>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">Account Number</label>
                        <input 
                          type="text" 
                          value={editingWorker?.bankAccountNumber || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, bankAccountNumber: e.target.value }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="Account number"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-bold text-stone-400 uppercase tracking-widest mb-2">IFSC Code</label>
                        <input 
                          type="text" 
                          value={editingWorker?.bankIfsc || ""}
                          onChange={(e) => setEditingWorker(prev => ({ ...prev!, bankIfsc: e.target.value }))}
                          className="w-full px-4 py-3 bg-stone-50 border border-stone-200 rounded-xl focus:ring-2 focus:ring-emerald-500"
                          placeholder="IFSC code"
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
                      className="flex-1 px-6 py-3 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg shadow-emerald-200 flex items-center justify-center gap-2"
                    >
                      {saving ? "Saving..." : (
                        <>
                          <Save className="w-5 h-5" />
                          Save Worker
                        </>
                      )}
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
