import React, { useEffect, useState } from 'react';
import { supabase } from '../../lib/supabase';
import { Worker, Attendance } from '../../types';
import { useAuth } from '../auth/AuthGuard';
import { 
  Plus, 
  Search, 
  Filter, 
  MoreVertical, 
  UserPlus, 
  Clock, 
  Calendar, 
  Phone, 
  Mail, 
  MapPin, 
  CheckCircle2, 
  XCircle, 
  AlertCircle,
  ChevronRight,
  X,
  CreditCard,
  DollarSign,
  Users2,
  UserCheck,
  UserX
} from 'lucide-react';
import { format, startOfMonth, endOfMonth, eachDayOfInterval } from 'date-fns';
import { cn } from '../../lib/utils';

const WorkerList: React.FC = () => {
  const { user } = useAuth();
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [pendingWorkers, setPendingWorkers] = useState<any[]>([]);
  const [attendance, setAttendance] = useState<Attendance[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [filterRole, setFilterRole] = useState<string>('all');
  const [selectedWorker, setSelectedWorker] = useState<Worker | null>(null);

  const [newWorker, setNewWorker] = useState({
    fullName: '',
    email: '',
    phone: '',
    role: 'worker' as const,
    status: 'active' as const,
    baseSalary: 0,
    joinedDate: new Date().toISOString().split('T')[0],
  });

  useEffect(() => {
    if (!user?.nurseryId) return;

    const fetchData = async () => {
      const [workersRes, attendanceRes, pendingRes] = await Promise.all([
        supabase.from('workers').select('*').eq('nursery_id', user.nurseryId),
        supabase.from('attendance').select('*').eq('nursery_id', user.nurseryId),
        supabase.from('profiles').select('*').eq('nursery_id', user.nurseryId).eq('role', 'worker').eq('is_verified', false)
      ]);

      if (workersRes.data) {
        setWorkers(workersRes.data.map((w: any) => ({
          id: w.id,
          userId: w.user_id,
          nurseryId: w.nursery_id,
          fullName: w.full_name,
          phone: w.phone,
          email: w.email,
          role: w.role,
          status: w.status,
          baseSalary: w.base_salary,
          joinedDate: w.joined_date,
          avatarUrl: w.photo_url,
          nfcCardUid: w.nfc_card_uid,
          emergencyContactName: w.emergency_contact_name,
          emergencyContactPhone: w.emergency_contact_phone,
          idProofType: w.id_proof_type,
          idProofNumber: w.id_proof_number,
          bankAccountNumber: w.bank_account_number,
          bankIfsc: w.bank_ifsc
        })));
      }
      if (attendanceRes.data) {
        setAttendance(attendanceRes.data.map((a: any) => ({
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
      if (pendingRes.data) {
        const workerUserIds = workersRes.data?.map(w => w.user_id).filter(Boolean) || [];
        const filteredPending = pendingRes.data.filter(p => !workerUserIds.includes(p.id));
        setPendingWorkers(filteredPending);
      }
      setLoading(false);
    };

    fetchData();

    const workersChannel = supabase.channel('worker_list_workers')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'workers', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchData())
      .subscribe();

    const attendanceChannel = supabase.channel('worker_list_attendance')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'attendance', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchData())
      .subscribe();

    return () => {
      supabase.removeChannel(workersChannel);
      supabase.removeChannel(attendanceChannel);
    };
  }, [user?.nurseryId]);

  const handleAddWorker = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user?.nurseryId) return;

    try {
      const { error } = await supabase.from('workers').insert([{
        full_name: newWorker.fullName,
        phone: newWorker.phone,
        role: newWorker.role,
        status: newWorker.status,
        base_salary: newWorker.baseSalary,
        joined_date: newWorker.joinedDate,
        nursery_id: user.nurseryId,
        created_at: new Date().toISOString(),
      }]);

      if (error) throw error;

      setShowAddModal(false);
      setNewWorker({
        fullName: '',
        email: '',
        phone: '',
        role: 'worker',
        status: 'active',
        baseSalary: 0,
        joinedDate: new Date().toISOString().split('T')[0],
      });
    } catch (error) {
      console.error('Error adding worker:', error);
    }
  };

  const getAttendanceStatus = (workerId: string) => {
    const today = format(new Date(), 'yyyy-MM-dd');
    const record = attendance.find(a => a.workerId === workerId && a.date === today);
    return record?.status || 'absent';
  };

  const handleVerifyWorker = async (profileId: string) => {
    try {
      // 1. Update profile to verified (might fail due to RLS, ignore if so)
      await supabase
        .from('profiles')
        .update({ is_verified: true })
        .eq('id', profileId);

      // Also create a record in the workers table if not exists
      const profile = pendingWorkers.find(p => p.id === profileId || p.uid === profileId);
      if (profile) {
        await supabase.from('workers').insert({
          user_id: profileId,
          nursery_id: user?.nurseryId,
          full_name: profile.full_name,
          phone: profile.phone || '0000000000',
          role: 'worker',
          status: 'active',
          base_salary: 15000,
          joined_date: new Date().toISOString().split('T')[0]
        });
      }

      // Refresh data
      const fetchData = async () => {
        const [workersRes, attendanceRes, pendingRes] = await Promise.all([
          supabase.from('workers').select('*').eq('nursery_id', user?.nurseryId),
          supabase.from('attendance').select('*').eq('nursery_id', user?.nurseryId),
          supabase.from('profiles').select('*').eq('nursery_id', user?.nurseryId).eq('role', 'worker').eq('is_verified', false)
        ]);
        if (workersRes.data) {
          setWorkers(workersRes.data.map((w: any) => ({
            id: w.id,
            userId: w.user_id,
            nurseryId: w.nursery_id,
            fullName: w.full_name,
            phone: w.phone,
            email: w.email,
            role: w.role,
            status: w.status,
            baseSalary: w.base_salary,
            joinedDate: w.joined_date,
            avatarUrl: w.photo_url,
            nfcCardUid: w.nfc_card_uid,
            emergencyContactName: w.emergency_contact_name,
            emergencyContactPhone: w.emergency_contact_phone,
            idProofType: w.id_proof_type,
            idProofNumber: w.id_proof_number,
            bankAccountNumber: w.bank_account_number,
            bankIfsc: w.bank_ifsc
          })));
        }
        if (attendanceRes.data) {
          setAttendance(attendanceRes.data.map((a: any) => ({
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
        if (pendingRes.data) {
          const workerUserIds = workersRes.data?.map(w => w.user_id).filter(Boolean) || [];
          const filteredPending = pendingRes.data.filter(p => !workerUserIds.includes(p.id));
          setPendingWorkers(filteredPending);
        }
      };
      fetchData();
    } catch (error) {
      console.error('Error verifying worker:', error);
    }
  };

  const handleRejectWorker = async (profileId: string) => {
    try {
      const { error } = await supabase
        .from('profiles')
        .update({ nursery_id: null }) // Remove from nursery
        .eq('id', profileId);

      if (error) throw error;
      
      // Refresh data
      const fetchData = async () => {
        const [workersRes, attendanceRes, pendingRes] = await Promise.all([
          supabase.from('workers').select('*').eq('nursery_id', user?.nurseryId),
          supabase.from('attendance').select('*').eq('nursery_id', user?.nurseryId),
          supabase.from('profiles').select('*').eq('nursery_id', user?.nurseryId).eq('role', 'worker').eq('is_verified', false)
        ]);
        if (workersRes.data) {
          setWorkers(workersRes.data.map((w: any) => ({
            id: w.id,
            userId: w.user_id,
            nurseryId: w.nursery_id,
            fullName: w.full_name,
            phone: w.phone,
            email: w.email,
            role: w.role,
            status: w.status,
            baseSalary: w.base_salary,
            joinedDate: w.joined_date,
            avatarUrl: w.photo_url,
            nfcCardUid: w.nfc_card_uid,
            emergencyContactName: w.emergency_contact_name,
            emergencyContactPhone: w.emergency_contact_phone,
            idProofType: w.id_proof_type,
            idProofNumber: w.id_proof_number,
            bankAccountNumber: w.bank_account_number,
            bankIfsc: w.bank_ifsc
          })));
        }
        if (attendanceRes.data) {
          setAttendance(attendanceRes.data.map((a: any) => ({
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
        if (pendingRes.data) {
          const workerUserIds = workersRes.data?.map(w => w.user_id).filter(Boolean) || [];
          const filteredPending = pendingRes.data.filter(p => !workerUserIds.includes(p.id));
          setPendingWorkers(filteredPending);
        }
      };
      fetchData();
    } catch (error) {
      console.error('Error rejecting worker:', error);
    }
  };

  const filteredWorkers = workers.filter(worker => {
    const matchesSearch = (worker.fullName?.toLowerCase() || "").includes(searchTerm.toLowerCase()) ||
                         worker.phone?.includes(searchTerm);
    const matchesRole = filterRole === 'all' || worker.role === filterRole;
    return matchesSearch && matchesRole;
  });

  return (
    <div className="p-8 space-y-8 bg-slate-50 min-h-full">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 tracking-tight">DEBUG: Worker Management</h1>
          <p className="text-slate-500 mt-1">Manage nursery staff, track attendance, and process payroll.</p>
        </div>
        <button
          onClick={() => setShowAddModal(true)}
          className="px-6 py-3 bg-emerald-600 text-white rounded-xl font-bold hover:bg-emerald-700 transition-all flex items-center gap-2 shadow-lg shadow-emerald-600/20"
        >
          <UserPlus className="w-5 h-5" />
          Add New Worker
        </button>
      </div>

      {/* Pending Approvals Section */}
      {pendingWorkers.length > 0 && (
        <div className="space-y-4">
          <div className="flex items-center gap-2 text-amber-600">
            <AlertCircle className="w-5 h-5" />
            <h2 className="text-lg font-bold">Pending Worker Approvals ({pendingWorkers.length})</h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {pendingWorkers.map((p) => (
              <div key={p.uid} className="bg-white p-6 rounded-2xl shadow-sm border border-amber-100 flex items-center justify-between gap-4">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 bg-amber-50 text-amber-600 rounded-xl flex items-center justify-center font-bold">
                    {p.full_name?.charAt(0) || 'W'}
                  </div>
                  <div>
                    <p className="font-bold text-slate-900">{p.full_name}</p>
                    <p className="text-xs text-slate-500">{p.email}</p>
                  </div>
                </div>
                <div className="flex gap-2">
                  <button 
                    onClick={() => handleVerifyWorker(p.uid)}
                    className="p-2 bg-emerald-50 text-emerald-600 rounded-lg hover:bg-emerald-100 transition-colors"
                    title="Approve Worker"
                  >
                    <UserCheck className="w-5 h-5" />
                  </button>
                  <button 
                    onClick={() => handleRejectWorker(p.uid)}
                    className="p-2 bg-red-50 text-red-600 rounded-lg hover:bg-red-100 transition-colors"
                    title="Reject Worker"
                  >
                    <UserX className="w-5 h-5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Stats Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {[
          { label: 'Total Staff', value: workers.length, icon: Users2, color: 'blue' },
          { label: 'Present Today', value: workers.filter(w => getAttendanceStatus(w.id) === 'present').length, icon: CheckCircle2, color: 'emerald' },
          { label: 'On Leave', value: workers.filter(w => getAttendanceStatus(w.id) === 'leave').length, icon: Calendar, color: 'amber' },
        ].map((stat, i) => (
          <div key={i} className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 flex items-center gap-4">
            <div className={`p-3 rounded-xl bg-${stat.color}-50 text-${stat.color}-600`}>
              <stat.icon className="w-6 h-6" />
            </div>
            <div>
              <p className="text-sm font-medium text-slate-500">{stat.label}</p>
              <h3 className="text-2xl font-bold text-slate-900">{stat.value}</h3>
            </div>
          </div>
        ))}
      </div>

      {/* Filters & Search */}
      <div className="bg-white p-4 rounded-2xl shadow-sm border border-slate-100 flex flex-col md:flex-row gap-4">
        <div className="relative flex-1">
          <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-slate-400" />
          <input
            type="text"
            placeholder="Search by name or phone..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-12 pr-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 transition-all"
          />
        </div>
        <div className="flex gap-2">
          <select
            value={filterRole}
            onChange={(e) => setFilterRole(e.target.value)}
            className="px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-emerald-500/20 text-slate-600 font-medium"
          >
            <option value="all">All Roles</option>
            <option value="manager">Manager</option>
            <option value="supervisor">Supervisor</option>
            <option value="worker">Worker</option>
          </select>
          <button className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-slate-600 hover:bg-slate-100 transition-colors">
            <Filter className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Worker Table */}
      <div className="bg-white rounded-3xl shadow-sm border border-slate-100 overflow-hidden">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-100">
              <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-wider">Worker</th>
              <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-wider">Role & Status</th>
              <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-wider">Attendance</th>
              <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-wider">Salary</th>
              <th className="px-6 py-4 text-xs font-bold text-slate-400 uppercase tracking-wider">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-50">
            {filteredWorkers.map((worker) => (
              <tr key={worker.id} className="hover:bg-slate-50/50 transition-colors group">
                <td className="px-6 py-4">
                  <div className="flex items-center gap-4">
                    <div className="w-10 h-10 bg-emerald-100 text-emerald-700 rounded-xl flex items-center justify-center font-bold">
                      {worker.fullName.charAt(0)}
                    </div>
                    <div>
                      <p className="text-sm font-bold text-slate-900">{worker.fullName}</p>
                      <p className="text-xs text-slate-500">{worker.phone}</p>
                    </div>
                  </div>
                </td>
                <td className="px-6 py-4">
                  <div className="space-y-1.5">
                    <span className="px-2 py-0.5 bg-slate-100 text-slate-600 rounded-md text-[10px] font-bold uppercase tracking-wider">
                      {worker.role}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <div className={`w-1.5 h-1.5 rounded-full ${worker.status === 'active' ? 'bg-emerald-500' : 'bg-red-500'}`} />
                      <span className="text-xs text-slate-500 capitalize">{worker.status}</span>
                    </div>
                  </div>
                </td>
                <td className="px-6 py-4">
                  <div className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold ${
                    getAttendanceStatus(worker.id) === 'present' ? 'bg-emerald-50 text-emerald-700' :
                    getAttendanceStatus(worker.id) === 'leave' ? 'bg-amber-50 text-amber-700' :
                    'bg-red-50 text-red-700'
                  }`}>
                    {getAttendanceStatus(worker.id) === 'present' ? <CheckCircle2 className="w-3.5 h-3.5" /> :
                     getAttendanceStatus(worker.id) === 'leave' ? <AlertCircle className="w-3.5 h-3.5" /> :
                     <XCircle className="w-3.5 h-3.5" />}
                    {getAttendanceStatus(worker.id).toUpperCase()}
                  </div>
                </td>
                <td className="px-6 py-4">
                  <div className="flex items-center gap-1 text-sm font-bold text-slate-900">
                    <DollarSign className="w-3.5 h-3.5 text-slate-400" />
                    {worker.baseSalary.toLocaleString()}
                  </div>
                  <p className="text-[10px] text-slate-400">Base Monthly</p>
                </td>
                <td className="px-6 py-4">
                  <div className="flex items-center gap-2">
                    <button className="p-2 hover:bg-emerald-50 text-slate-400 hover:text-emerald-600 rounded-lg transition-colors">
                      <Clock className="w-4 h-4" />
                    </button>
                    <button className="p-2 hover:bg-blue-50 text-slate-400 hover:text-blue-600 rounded-lg transition-colors">
                      <CreditCard className="w-4 h-4" />
                    </button>
                    <button className="p-2 hover:bg-slate-100 text-slate-400 hover:text-slate-900 rounded-lg transition-colors">
                      <MoreVertical className="w-4 h-4" />
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Add Worker Modal */}
      {showAddModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm">
          <div className="bg-white rounded-[2.5rem] shadow-2xl w-full max-w-2xl overflow-hidden animate-in fade-in zoom-in duration-200 flex flex-col max-h-[90vh]">
            <div className="p-6 md:p-8 border-b border-slate-100 flex items-center justify-between bg-emerald-50/50 shrink-0">
              <div>
                <h2 className="text-xl md:text-2xl font-bold text-slate-900">Add New Worker</h2>
                <p className="text-xs md:text-sm text-slate-500 mt-1">Register a new staff member for your nursery.</p>
              </div>
              <button onClick={() => setShowAddModal(false)} className="p-2 md:p-3 hover:bg-white rounded-xl transition-colors">
                <X className="w-5 h-5 md:w-6 md:h-6 text-slate-400" />
              </button>
            </div>
            
            <div className="overflow-y-auto p-6 md:p-8">
              <form onSubmit={handleAddWorker} className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Full Name</label>
                    <input
                      type="text"
                      required
                      value={newWorker.fullName}
                      onChange={(e) => setNewWorker({...newWorker, fullName: e.target.value})}
                      placeholder="e.g. Mohammad Iqbal"
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Phone Number</label>
                    <input
                      type="tel"
                      required
                      value={newWorker.phone}
                      onChange={(e) => setNewWorker({...newWorker, phone: e.target.value})}
                      placeholder="+91 XXXXX XXXXX"
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Email (Optional)</label>
                    <input
                      type="email"
                      value={newWorker.email}
                      onChange={(e) => setNewWorker({...newWorker, email: e.target.value})}
                      placeholder="worker@example.com"
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Role</label>
                    <select
                      value={newWorker.role}
                      onChange={(e) => setNewWorker({...newWorker, role: e.target.value as any})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    >
                      <option value="worker">Worker</option>
                      <option value="supervisor">Supervisor</option>
                      <option value="manager">Manager</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Base Salary (₹)</label>
                    <input
                      type="number"
                      required
                      value={newWorker.baseSalary}
                      onChange={(e) => setNewWorker({...newWorker, baseSalary: Number(e.target.value)})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Joining Date</label>
                    <input
                      type="date"
                      required
                      value={newWorker.joinedDate}
                      onChange={(e) => setNewWorker({...newWorker, joinedDate: e.target.value})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                </div>

                <div className="pt-6 flex flex-col sm:flex-row gap-4 sticky bottom-0 bg-white pb-2 border-t border-slate-100 mt-6">
                  <button
                    type="button"
                    onClick={() => setShowAddModal(false)}
                    className="w-full sm:flex-1 py-4 bg-slate-100 text-slate-600 rounded-2xl font-bold hover:bg-slate-200 transition-all"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="w-full sm:flex-1 py-4 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg shadow-emerald-600/20"
                  >
                    Register Worker
                  </button>
                </div>
              </form>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default WorkerList;
