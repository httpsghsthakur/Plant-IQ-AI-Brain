import React, { useState, useEffect } from "react";
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  LineChart, 
  Line,
  AreaChart,
  Area,
  PieChart,
  Pie,
  Cell
} from 'recharts';
import { 
  ShieldCheck, 
  Users, 
  Building2, 
  CreditCard, 
  Activity, 
  Search, 
  MoreVertical,
  ArrowUpRight,
  TrendingUp,
  AlertCircle,
  CheckCircle2,
  X,
  ShieldAlert,
  Settings,
  LayoutDashboard,
  UserCog,
  MonitorDot,
  BarChart3,
  FileText,
  LifeBuoy,
  History,
  Lock,
  Plus,
  Filter,
  Download,
  Mail,
  Phone,
  MapPin,
  Calendar,
  Clock,
  ExternalLink,
  Trash2,
  Edit3,
  Eye,
  Check,
  AlertTriangle,
  Info,
  ChevronRight,
  ChevronLeft,
  RefreshCcw,
  Globe,
  Database,
  Cpu,
  Zap,
  HardDrive,
  MessageSquare,
  Clock as ClockIcon,
  CheckCircle,
  Star
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { UserProfile, Nursery, PlantVariety } from "../types";
import { cn, formatDate } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { generateInvoicePDF } from "../lib/pdf";
import CreateInvoiceModal from "../components/CreateInvoiceModal";
import { normalizeSelfSignupRole, openExternalUrl } from "../lib/security";

type AdminTab = 
  | "overview" 
  | "nurseries" 
  | "varieties"
  | "subscriptions" 
  | "invoices"
  | "users" 
  | "system" 
  | "analytics" 
  | "content" 
  | "inquiries"
  | "settings" 
  | "support" 
  | "logs";

export default function Admin({ user, initialTab = "overview" }: { user: UserProfile, initialTab?: AdminTab }) {
  const [activeTab, setActiveTab] = useState<AdminTab>(initialTab);

  useEffect(() => {
    setActiveTab(initialTab);
  }, [initialTab]);
  const [nurseries, setNurseries] = useState<Nursery[]>([]);
  const [users, setUsers] = useState<UserProfile[]>([]);
  const [varieties, setVarieties] = useState<PlantVariety[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedNursery, setSelectedNursery] = useState<Nursery | null>(null);
  const [showNurseryModal, setShowNurseryModal] = useState(false);
  const [showUserModal, setShowUserModal] = useState(false);
  const [showVarietyModal, setShowVarietyModal] = useState(false);
  const [saving, setSaving] = useState(false);
  const [newNursery, setNewNursery] = useState<Partial<Nursery>>({
    name: "",
    type: "commercial",
    capacity: 1000,
    address: "",
    city: "",
    state: "",
    pincode: "",
    ownerId: ""
  });
  const [newUser, setNewUser] = useState<Partial<UserProfile>>({
    fullName: "",
    email: "",
    role: "nursery_owner",
    nurseryId: ""
  });
  const [newVariety, setNewVariety] = useState<Partial<PlantVariety>>({
    name: "",
    scientificName: "",
    category: "walnut",
    description: "",
    idealTempMin: 15,
    idealTempMax: 35,
    origin: "",
    wateringInstructions: "",
    sunlightRequirements: "",
    soilType: "",
    buyLink: ""
  });

  const fetchData = async () => {
    setLoading(true);
    
    // Fetch Nurseries
    const fetchNurseries = async () => {
      const { data, error } = await supabase
        .from('nurseries')
        .select('*')
        .order('created_at', { ascending: false })
        .limit(50);
      
      if (error) {
        console.error("Error fetching nurseries:", error);
      } else {
        setNurseries(data.map(n => ({
          id: n.id,
          name: n.name,
          ownerId: n.owner_id,
          address: n.address,
          city: n.city,
          state: n.state,
          pincode: n.pincode,
          type: n.type,
          capacity: n.capacity,
          isVerified: n.is_verified,
          createdAt: n.created_at,
          latitude: n.latitude,
          longitude: n.longitude,
          description: n.description
        })) as Nursery[]);
      }
    };

    // Fetch Users
    const fetchUsers = async () => {
      const { data, error } = await supabase
        .from('profiles')
        .select('*')
        .limit(50);
      
      if (error) {
        console.error("Error fetching users:", error);
      } else {
        setUsers(data.map(u => ({
          uid: u.id,
          email: u.email,
          fullName: u.full_name,
          role: u.role,
          nurseryId: u.nursery_id,
          avatarUrl: u.avatar_url,
          phone: u.phone,
          createdAt: u.created_at,
          isVerified: u.is_verified,
          isTwoFactorEnabled: u.is_two_factor_enabled,
          language: u.language
        })) as UserProfile[]);
      }
    };

    // Fetch Varieties
    const fetchVarieties = async () => {
      const { data, error } = await supabase
        .from('varieties')
        .select('*')
        .order('name', { ascending: true });
      
      if (error) {
        console.error("Error fetching varieties:", error);
      } else if (data) {
        setVarieties(data.map(v => ({
          id: v.id,
          name: v.name,
          scientificName: v.scientific_name,
          category: v.category,
          description: v.description,
          imageUrl: v.image_url,
          averageGrowthDays: v.average_growth_days,
          idealTempMin: v.ideal_temp_min,
          idealTempMax: v.ideal_temp_max,
          origin: v.origin,
          wateringInstructions: v.watering_instructions,
          sunlightRequirements: v.sunlight_requirements,
          soilType: v.soil_type,
          buyLink: v.buy_link,
          createdAt: v.created_at
        })) as PlantVariety[]);
      }
    };

    await Promise.all([fetchNurseries(), fetchUsers(), fetchVarieties()]);
    setLoading(false);
  };

  useEffect(() => {
    fetchData();

    // Real-time subscriptions
    const nurseriesChannel = supabase
      .channel('admin_nurseries_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'nurseries' }, () => {
        fetchData();
      })
      .subscribe();

    const usersChannel = supabase
      .channel('admin_users_changes')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'profiles' }, () => {
        fetchData();
      })
      .subscribe();

    return () => {
      supabase.removeChannel(nurseriesChannel);
      supabase.removeChannel(usersChannel);
    };
  }, []);

  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);

  const showToast = (message: string, type: 'success' | 'error' = 'success') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  const toggleNurseryStatus = async (nurseryId: string, currentStatus: boolean) => {
    try {
      const { error } = await supabase
        .from('nurseries')
        .update({ is_verified: !currentStatus })
        .eq('id', nurseryId);

      if (error) throw error;

      if (selectedNursery?.id === nurseryId) {
        setSelectedNursery(prev => prev ? { ...prev, isVerified: !currentStatus } : null);
      }
      showToast(`Nursery ${!currentStatus ? 'verified' : 'unverified'} successfully`);
    } catch (error) {
      showToast("Failed to update nursery status", "error");
      console.error(error);
    }
  };

  const handleAddNursery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newNursery.ownerId) {
      showToast("Please select an owner for the nursery", "error");
      return;
    }
    setSaving(true);
    try {
      const { error } = await supabase
        .from('nurseries')
        .insert([{
          name: newNursery.name,
          type: newNursery.type,
          capacity: newNursery.capacity,
          address: newNursery.address,
          city: newNursery.city,
          state: newNursery.state,
          pincode: newNursery.pincode,
          owner_id: newNursery.ownerId,
          is_verified: true,
          created_at: new Date().toISOString()
        }]);

      if (error) throw error;
      
      setShowNurseryModal(false);
      setNewNursery({
        name: "",
        type: "commercial",
        capacity: 1000,
        address: "",
        city: "",
        state: "",
        pincode: "",
        ownerId: ""
      });
      showToast("Nursery registered successfully!", "success");
      fetchData();
    } catch (error: any) {
      console.error('Error adding nursery:', error);
      showToast(error.message || "Failed to register nursery.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleAddUser = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      // For a real app, we would use supabase.auth.admin.createUser via a server-side function.
      // Since we are on the client, we'll generate a random ID for the profile.
      // Note: This user won't be able to log in until an auth user is created with this ID.
      const tempId = crypto.randomUUID();
      
      const { error } = await supabase
        .from('profiles')
        .insert([{
          id: tempId,
          full_name: newUser.fullName,
          email: newUser.email,
          role: normalizeSelfSignupRole(newUser.role),
          nursery_id: newUser.nurseryId || null,
          created_at: new Date().toISOString()
        }]);

      if (error) throw error;
      
      setShowUserModal(false);
      setNewUser({
        fullName: "",
        email: "",
        role: "nursery_owner",
        nurseryId: ""
      });
      showToast("User profile created successfully!", "success");
      fetchData();
    } catch (error: any) {
      console.error('Error adding user:', error);
      showToast(error.message || "Failed to create user profile.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleAddVariety = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      const { error } = await supabase
        .from('varieties')
        .insert([{
          name: newVariety.name,
          scientific_name: newVariety.scientificName,
          category: newVariety.category,
          description: newVariety.description,
          ideal_temp_min: newVariety.idealTempMin,
          ideal_temp_max: newVariety.idealTempMax,
          origin: newVariety.origin,
          watering_instructions: newVariety.wateringInstructions,
          sunlight_requirements: newVariety.sunlightRequirements,
          soil_type: newVariety.soilType,
          buy_link: newVariety.buyLink,
          created_at: new Date().toISOString()
        }]);

      if (error) throw error;
      
      setShowVarietyModal(false);
      setNewVariety({
        name: "",
        scientificName: "",
        category: "walnut",
        description: "",
        idealTempMin: 15,
        idealTempMax: 35,
        origin: "",
        wateringInstructions: "",
        sunlightRequirements: "",
        soilType: "",
        buyLink: ""
      });
      showToast("Variety added successfully!", "success");
      fetchData();
    } catch (error: any) {
      console.error('Error adding variety:', error);
      showToast(error.message || "Failed to add variety.", "error");
    } finally {
      setSaving(false);
    }
  };

  const seedSampleData = async () => {
    try {
      // Seed some sample nurseries
      const sampleNurseries = [
        { name: "Green Valley Nursery", ownerId: "system", address: "123 Green St", city: "Srinagar", state: "J&K", pincode: "190001", type: "commercial", capacity: 50000, isVerified: true, createdAt: new Date().toISOString() },
        { name: "Mountain View Plants", ownerId: "system", address: "456 Hill Rd", city: "Jammu", state: "J&K", pincode: "180001", type: "government", capacity: 100000, isVerified: false, createdAt: new Date().toISOString() }
      ];
      for (const n of sampleNurseries) {
        await supabase.from('nurseries').insert([n]);
      }
      showToast("Sample data seeded successfully!");
    } catch (error) {
      showToast("Failed to seed sample data", "error");
      console.error("Error seeding data:", error);
    }
  };

  const navItems = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "nurseries", label: "Nurseries", icon: Building2 },
    { id: "varieties", label: "Varieties", icon: Globe },
    { id: "subscriptions", label: "Billing", icon: CreditCard },
    { id: "invoices", label: "Invoices", icon: FileText },
    { id: "users", label: "Users", icon: UserCog },
    { id: "system", label: "System", icon: MonitorDot },
    { id: "analytics", label: "Analytics", icon: BarChart3 },
    { id: "content", label: "Content", icon: FileText },
    { id: "inquiries", label: "Contact Inquiries", icon: MessageSquare },
    { id: "support", label: "Support", icon: LifeBuoy },
    { id: "logs", label: "Logs", icon: History },
    { id: "settings", label: "Settings", icon: Settings },
  ];

  const renderContent = () => {
    switch (activeTab) {
      case "overview":
        return <OverviewTab nurseries={nurseries} users={users} />;
      case "nurseries":
        return <NurseriesTab nurseries={nurseries} toggleStatus={toggleNurseryStatus} onSelect={setSelectedNursery} onAdd={() => setShowNurseryModal(true)} showToast={showToast} />;
      case "varieties":
        return <VarietiesTab varieties={varieties} onAdd={() => setShowVarietyModal(true)} />;
      case "subscriptions":
        return <SubscriptionsTab showToast={showToast} />;
      case "invoices":
        return <InvoicesTab showToast={showToast} user={user} />;
      case "users":
        return <UsersTab users={users} showToast={showToast} onAdd={() => setShowUserModal(true)} />;
      case "system":
        return <SystemTab showToast={showToast} />;
      case "analytics":
        return <AnalyticsTab showToast={showToast} />;
      case "content":
        return <ContentTab showToast={showToast} />;
      case "inquiries":
        return <InquiriesTab showToast={showToast} />;
      case "support":
        return <SupportTab showToast={showToast} />;
      case "logs":
        return <LogsTab showToast={showToast} />;
      case "settings":
        return <SettingsTab seedSampleData={seedSampleData} showToast={showToast} />;
      default:
        return <OverviewTab nurseries={nurseries} users={users} />;
    }
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto pb-20 font-sans">
      {/* Toast Notification */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: 50, scale: 0.9 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 50, scale: 0.9 }}
            className={cn(
              "fixed bottom-8 right-8 px-8 py-4 rounded-2xl shadow-2xl z-50 font-bold flex items-center gap-4 border border-white/10 backdrop-blur-xl",
              toast.type === 'success' ? "bg-primary-600/90 text-white" : "bg-red-600/90 text-white"
            )}
          >
            {toast.type === 'success' ? <CheckCircle2 className="w-6 h-6" /> : <AlertCircle className="w-6 h-6" />}
            <span className="text-sm uppercase tracking-widest">{toast.message}</span>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-8">
        <div>
          <h2 className="text-3xl md:text-4xl font-bold text-zinc-100 flex items-center gap-4 font-serif">
            <div className="p-3 bg-primary-600/20 rounded-2xl border border-primary-600/30">
              <ShieldCheck className="w-8 h-8 text-primary-500" />
            </div>
            Super Admin Panel
          </h2>
          <div className="flex items-center gap-3 mt-2">
            <p className="text-zinc-400 font-medium">Platform-wide management and business intelligence.</p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <div className="bg-zinc-900/50 px-5 py-3 rounded-2xl border border-zinc-800 flex items-center gap-3 text-sm font-bold text-zinc-400 shadow-sm">
            <Activity className="w-4 h-4 text-primary-500" />
            System Status: <span className="text-primary-500">Optimal</span>
          </div>
        </div>
      </div>

      {/* Sub Navigation */}
      <div className="flex items-center gap-3 overflow-x-auto pb-4 no-scrollbar">
        {navItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id as AdminTab)}
            className={cn(
              "flex items-center gap-3 px-6 py-3.5 rounded-2xl text-xs font-black uppercase tracking-[0.2em] whitespace-nowrap transition-all border",
              activeTab === item.id 
                ? "bg-primary-600 text-white shadow-xl shadow-primary-600/20 border-primary-500" 
                : "bg-zinc-900/50 text-zinc-500 hover:bg-zinc-800 border-zinc-800 hover:text-zinc-300"
            )}
          >
            <item.icon className="w-4 h-4" />
            {item.label}
          </button>
        ))}
      </div>

      {/* Main Content Area */}
      <motion.div
        key={activeTab}
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.3, ease: "easeOut" }}
      >
        {renderContent()}
      </motion.div>

      {/* Add Nursery Modal */}
      <AnimatePresence>
        {showNurseryModal && (
          <div className="fixed inset-0 z-[60] flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-zinc-900 rounded-[3rem] w-full max-w-2xl shadow-2xl overflow-hidden border border-zinc-800 flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-10 border-b border-zinc-800 flex justify-between items-center bg-zinc-900/50 shrink-0">
                <div>
                  <h3 className="text-xl md:text-2xl font-bold text-zinc-100 font-serif">Register New Nursery</h3>
                  <p className="text-xs md:text-sm text-zinc-500 font-medium mt-1">Add a new nursery to the platform.</p>
                </div>
                <button onClick={() => setShowNurseryModal(false)} className="p-2 md:p-3 hover:bg-zinc-800 rounded-2xl transition-all">
                  <X className="w-5 h-5 md:w-6 md:h-6 text-zinc-500" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-10">
                <form onSubmit={handleAddNursery} className="space-y-8">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
                    <div className="col-span-full space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Nursery Name</label>
                      <input 
                        type="text" 
                        value={newNursery.name}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, name: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Type</label>
                      <input 
                        type="text"
                        list="nursery-types"
                        value={newNursery.type}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, type: e.target.value as any }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        placeholder="e.g. Commercial, Research"
                      />
                      <datalist id="nursery-types">
                        <option value="commercial">Commercial</option>
                        <option value="research">Research</option>
                        <option value="government">Government</option>
                        <option value="private">Private</option>
                      </datalist>
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Capacity</label>
                      <input 
                        type="number" 
                        value={newNursery.capacity}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, capacity: parseInt(e.target.value) }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="col-span-full space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Address</label>
                      <input 
                        type="text" 
                        value={newNursery.address}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, address: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">City</label>
                      <input 
                        type="text" 
                        value={newNursery.city}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, city: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">State</label>
                      <input 
                        type="text" 
                        value={newNursery.state}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, state: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Pincode</label>
                      <input 
                        type="text" 
                        value={newNursery.pincode}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, pincode: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="col-span-full space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Owner</label>
                      <select 
                        value={newNursery.ownerId}
                        onChange={(e) => setNewNursery(prev => ({ ...prev, ownerId: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all appearance-none"
                        required
                      >
                        <option value="">Select Owner</option>
                        {users.filter(u => u.role === 'nursery_owner' || u.role === 'super_admin').map(u => (
                          <option key={u.uid} value={u.uid}>{u.fullName} ({u.email})</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-4 pt-6 sticky bottom-0 bg-zinc-900 pb-2">
                    <button
                      type="button"
                      onClick={() => setShowNurseryModal(false)}
                      className="w-full sm:flex-1 px-8 py-4 bg-zinc-800 text-zinc-400 rounded-2xl font-bold hover:bg-zinc-700 transition-all uppercase tracking-widest text-xs"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="w-full sm:flex-1 px-8 py-4 bg-primary-600 text-white rounded-2xl font-bold hover:bg-primary-500 transition-all shadow-xl shadow-primary-600/20 flex items-center justify-center gap-3 uppercase tracking-widest text-xs disabled:opacity-50"
                    >
                      {saving ? "Registering..." : "Register Nursery"}
                    </button>
                  </div>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Add Variety Modal */}
      <AnimatePresence>
        {showVarietyModal && (
          <div className="fixed inset-0 z-[60] flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-zinc-900 rounded-[3rem] w-full max-w-2xl shadow-2xl overflow-hidden border border-zinc-800 flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-10 border-b border-zinc-800 flex justify-between items-center bg-zinc-900/50 shrink-0">
                <div>
                  <h3 className="text-xl md:text-2xl font-bold text-zinc-100 font-serif">Add Plant Variety</h3>
                  <p className="text-xs md:text-sm text-zinc-500 font-medium mt-1">Define a new plant variety for the platform.</p>
                </div>
                <button onClick={() => setShowVarietyModal(false)} className="p-2 md:p-3 hover:bg-zinc-800 rounded-2xl transition-all">
                  <X className="w-5 h-5 md:w-6 md:h-6 text-zinc-500" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-10">
                <form onSubmit={handleAddVariety} className="space-y-8">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6 md:gap-8">
                    <div className="col-span-full space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Variety Name</label>
                      <input 
                        type="text" 
                        value={newVariety.name}
                        onChange={(e) => setNewVariety(prev => ({ ...prev, name: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                        placeholder="e.g. Suneel S1 Walnut"
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Scientific Name</label>
                      <input 
                        type="text" 
                        value={newVariety.scientificName}
                        onChange={(e) => setNewVariety(prev => ({ ...prev, scientificName: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        placeholder="e.g. Juglans regia"
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Category</label>
                      <input 
                        type="text"
                        list="variety-categories"
                        value={newVariety.category}
                        onChange={(e) => setNewVariety(prev => ({ ...prev, category: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        placeholder="e.g. Walnut, Apple"
                      />
                      <datalist id="variety-categories">
                        <option value="walnut">Walnut</option>
                        <option value="apple">Apple</option>
                        <option value="almond">Almond</option>
                        <option value="cherry">Cherry</option>
                        <option value="other">Other</option>
                      </datalist>
                    </div>
                    <div className="col-span-full space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Description</label>
                      <textarea 
                        value={newVariety.description}
                        onChange={(e) => setNewVariety(prev => ({ ...prev, description: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all h-32 resize-none"
                        placeholder="Enter variety characteristics..."
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Ideal Temp Min (°C)</label>
                      <input 
                        type="number" 
                        value={newVariety.idealTempMin}
                        onChange={(e) => setNewVariety(prev => ({ ...prev, idealTempMin: parseInt(e.target.value) }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Ideal Temp Max (°C)</label>
                      <input 
                        type="number" 
                        value={newVariety.idealTempMax}
                        onChange={(e) => setNewVariety(prev => ({ ...prev, idealTempMax: parseInt(e.target.value) }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                      />
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row pt-6 border-t border-zinc-800 gap-4 sticky bottom-0 bg-zinc-900 pb-2">
                    <button 
                      type="button"
                      onClick={() => setShowVarietyModal(false)}
                      className="w-full sm:flex-1 px-8 py-4 bg-zinc-800 text-zinc-400 rounded-2xl font-black text-xs uppercase tracking-[0.2em] hover:bg-zinc-700 transition-all"
                    >
                      Cancel
                    </button>
                    <button 
                      type="submit"
                      disabled={saving}
                      className="w-full sm:flex-1 px-10 py-4 bg-primary-600 text-white rounded-2xl font-black text-xs uppercase tracking-[0.2em] shadow-xl shadow-primary-600/20 hover:bg-primary-500 transition-all disabled:opacity-50"
                    >
                      {saving ? "Adding..." : "Add Variety"}
                    </button>
                  </div>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Add User Modal */}
      <AnimatePresence>
        {showUserModal && (
          <div className="fixed inset-0 z-[60] flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-zinc-900 rounded-[3rem] w-full max-w-xl shadow-2xl overflow-hidden border border-zinc-800 flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-10 border-b border-zinc-800 flex justify-between items-center bg-zinc-900/50 shrink-0">
                <div>
                  <h3 className="text-xl md:text-2xl font-bold text-zinc-100 font-serif">Create User Profile</h3>
                  <p className="text-xs md:text-sm text-zinc-500 font-medium mt-1">Manually add a user to the system.</p>
                </div>
                <button onClick={() => setShowUserModal(false)} className="p-2 md:p-3 hover:bg-zinc-800 rounded-2xl transition-all">
                  <X className="w-5 h-5 md:w-6 md:h-6 text-zinc-500" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-10">
                <form onSubmit={handleAddUser} className="space-y-8">
                  <div className="space-y-6">
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Full Name</label>
                      <input 
                        type="text" 
                        value={newUser.fullName}
                        onChange={(e) => setNewUser(prev => ({ ...prev, fullName: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Email Address</label>
                      <input 
                        type="email" 
                        value={newUser.email}
                        onChange={(e) => setNewUser(prev => ({ ...prev, email: e.target.value }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        required
                      />
                    </div>
                    <div className="space-y-2">
                      <label className="block text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] ml-1">Role</label>
                      <input 
                        type="text"
                        list="user-roles"
                        value={newUser.role}
                        onChange={(e) => setNewUser(prev => ({ ...prev, role: normalizeSelfSignupRole(e.target.value) }))}
                        className="w-full px-5 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
                        placeholder="e.g. Nursery Owner or Worker"
                      />
                      <datalist id="user-roles">
                        <option value="nursery_owner">Nursery Owner</option>
                        <option value="worker">Worker</option>
                      </datalist>
                    </div>
                  </div>

                  <div className="flex flex-col sm:flex-row gap-4 pt-6 sticky bottom-0 bg-zinc-900 pb-2">
                    <button
                      type="button"
                      onClick={() => setShowUserModal(false)}
                      className="w-full sm:flex-1 px-8 py-4 bg-zinc-800 text-zinc-400 rounded-2xl font-bold hover:bg-zinc-700 transition-all uppercase tracking-widest text-xs"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="w-full sm:flex-1 px-8 py-4 bg-primary-600 text-white rounded-2xl font-bold hover:bg-primary-500 transition-all shadow-xl shadow-primary-600/20 flex items-center justify-center gap-3 uppercase tracking-widest text-xs disabled:opacity-50"
                    >
                      {saving ? "Creating..." : "Create User"}
                    </button>
                  </div>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Nursery Details Modal (Shared) */}
      <AnimatePresence>
        {selectedNursery && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/40 backdrop-blur-sm">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-white rounded-[2.5rem] shadow-2xl w-full max-w-2xl overflow-hidden border border-stone-100"
            >
              <div className="p-8 border-b border-stone-100 flex items-center justify-between bg-stone-50/50">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 rounded-2xl bg-emerald-600 flex items-center justify-center text-white font-bold text-xl">
                    {selectedNursery.name.charAt(0)}
                  </div>
                  <div>
                    <h3 className="text-2xl font-bold text-stone-900">{selectedNursery.name}</h3>
                    <p className="text-stone-500 text-sm">Nursery ID: {selectedNursery.id}</p>
                  </div>
                </div>
                <button 
                  onClick={() => setSelectedNursery(null)}
                  className="p-3 hover:bg-white rounded-2xl text-stone-400 hover:text-stone-600 transition-all shadow-sm"
                >
                  <X className="w-6 h-6" />
                </button>
              </div>

              <div className="p-8 grid grid-cols-2 gap-8">
                <div className="space-y-6">
                  <div>
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">Owner ID</label>
                    <p className="text-stone-900 font-medium mt-1">{selectedNursery.ownerId}</p>
                  </div>
                  <div>
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">Location</label>
                    <p className="text-stone-900 font-medium mt-1">
                      {selectedNursery.address}<br />
                      {selectedNursery.city}, {selectedNursery.state} - {selectedNursery.pincode}
                    </p>
                  </div>
                  <div>
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">Type</label>
                    <p className="text-stone-900 font-medium mt-1 capitalize">{selectedNursery.type}</p>
                  </div>
                </div>
                <div className="space-y-6">
                  <div>
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">Capacity</label>
                    <p className="text-stone-900 font-medium mt-1">{selectedNursery.capacity.toLocaleString()} Plants</p>
                  </div>
                  <div>
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">Verification Status</label>
                    <div className="mt-2">
                      <button 
                        onClick={() => toggleNurseryStatus(selectedNursery.id, selectedNursery.isVerified)}
                        className={cn(
                          "w-full py-3 rounded-xl font-bold text-sm transition-all flex items-center justify-center gap-2",
                          selectedNursery.isVerified 
                            ? "bg-emerald-50 text-emerald-600 hover:bg-emerald-100" 
                            : "bg-amber-50 text-amber-600 hover:bg-amber-100"
                        )}
                      >
                        {selectedNursery.isVerified ? "Revoke Verification" : "Verify Nursery"}
                      </button>
                    </div>
                  </div>
                  <div>
                    <label className="text-[10px] font-bold uppercase tracking-[0.2em] text-stone-400">Created At</label>
                    <p className="text-stone-900 font-medium mt-1">{formatDate(selectedNursery.createdAt)}</p>
                  </div>
                </div>
              </div>

              <div className="p-8 bg-stone-50/50 border-t border-stone-100 flex justify-end">
                <button 
                  onClick={() => setSelectedNursery(null)}
                  className="px-8 py-3 bg-stone-900 text-white rounded-xl font-bold shadow-lg shadow-stone-900/20 hover:bg-stone-800 transition-all"
                >
                  Close Details
                </button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}

// Sub-components for Tabs

function OverviewTab({ nurseries, users }: { nurseries: Nursery[], users: UserProfile[] }) {
  const stats = [
    { label: "Total Revenue", value: "₹12.4L", change: "+15%", icon: CreditCard, color: "emerald" },
    { label: "Active Nurseries", value: nurseries.length.toString(), change: "+12", icon: Building2, color: "blue" },
    { label: "Total Users", value: users.length.toString(), change: "+85", icon: Users, color: "purple" },
    { label: "System Uptime", value: "99.9%", change: "Stable", icon: Activity, color: "amber" },
  ];

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
        {stats.map((stat, i) => (
          <motion.div 
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className="bg-zinc-900/50 p-7 rounded-[2.5rem] border border-zinc-800 shadow-sm hover:border-primary-500/50 transition-all group relative overflow-hidden"
          >
            <div className="absolute top-0 right-0 w-24 h-24 bg-zinc-800/50 rounded-full -mr-12 -mt-12 group-hover:bg-primary-600/10 transition-colors" />
            <div className="relative z-10">
              <div className="flex items-center justify-between mb-6">
                <div className={cn(
                  "p-4 rounded-2xl transition-all group-hover:scale-110 shadow-sm border border-white/5",
                  stat.color === "emerald" ? "bg-primary-600/20 text-primary-500" :
                  stat.color === "blue" ? "bg-blue-600/20 text-blue-500" :
                  stat.color === "purple" ? "bg-purple-600/20 text-purple-500" :
                  "bg-amber-600/20 text-amber-500"
                )}>
                  <stat.icon className="w-6 h-6" />
                </div>
                <span className="text-[10px] font-black text-primary-500 bg-primary-500/10 px-2 py-1 rounded-lg uppercase tracking-wider">{stat.change}</span>
              </div>
              <p className="text-zinc-500 text-[10px] font-black uppercase tracking-[0.2em]">{stat.label}</p>
              <h3 className="text-3xl font-bold text-zinc-100 mt-2 font-serif">{stat.value}</h3>
            </div>
          </motion.div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <div className="bg-zinc-900/50 p-8 md:p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <div className="flex items-center justify-between mb-10">
            <h3 className="text-2xl font-bold text-zinc-100 font-serif">Recent Platform Activity</h3>
            <button className="text-primary-500 font-bold text-xs uppercase tracking-widest hover:text-primary-400 transition-colors">View All</button>
          </div>
          <div className="space-y-8">
            {[1, 2, 3, 4].map((i) => (
              <div key={i} className="flex items-start gap-5 group cursor-pointer">
                <div className="w-12 h-12 rounded-2xl bg-zinc-800 flex items-center justify-center border border-white/5 group-hover:bg-primary-600/20 transition-all">
                  <Zap className="w-6 h-6 text-zinc-500 group-hover:text-primary-500" />
                </div>
                <div className="flex-1">
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">New Nursery Registered</p>
                    <span className="text-[10px] font-black text-zinc-600 uppercase tracking-widest">2h ago</span>
                  </div>
                  <p className="text-xs text-zinc-500 mt-1 font-medium leading-relaxed">Green Valley Nursery joined the platform. Verification pending.</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-zinc-900/50 p-8 md:p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-2xl font-bold text-zinc-100 mb-10 font-serif">System Health Metrics</h3>
          <div className="space-y-10">
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <div className="p-2 bg-primary-600/20 rounded-lg">
                    <Cpu className="w-5 h-5 text-primary-500" />
                  </div>
                  <span className="text-sm font-bold text-zinc-300">CPU Utilization</span>
                </div>
                <span className="text-sm font-black text-primary-500">12.4%</span>
              </div>
              <div className="w-full bg-zinc-800 h-2.5 rounded-full overflow-hidden">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: "12.4%" }}
                  className="bg-primary-600 h-full rounded-full shadow-[0_0_10px_rgba(34,197,94,0.5)]" 
                />
              </div>
            </div>

            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <div className="p-2 bg-blue-600/20 rounded-lg">
                    <HardDrive className="w-5 h-5 text-blue-500" />
                  </div>
                  <span className="text-sm font-bold text-zinc-300">Memory Usage</span>
                </div>
                <span className="text-sm font-black text-blue-500">45.8%</span>
              </div>
              <div className="w-full bg-zinc-800 h-2.5 rounded-full overflow-hidden">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: "45.8%" }}
                  className="bg-blue-600 h-full rounded-full shadow-[0_0_10px_rgba(37,99,235,0.5)]" 
                />
              </div>
            </div>

            <div className="flex items-center justify-between p-6 bg-zinc-800/30 rounded-[2rem] border border-white/5">
              <div className="flex items-center gap-4">
                <div className="p-3 bg-purple-600/20 rounded-xl">
                  <Globe className="w-6 h-6 text-purple-500" />
                </div>
                <div>
                  <p className="text-sm font-bold text-zinc-100">Network Traffic</p>
                  <p className="text-[10px] font-black text-zinc-500 uppercase tracking-widest mt-0.5">Global Edge Nodes</p>
                </div>
              </div>
              <div className="flex items-center gap-2 px-4 py-2 bg-primary-500/10 rounded-full">
                <div className="w-2 h-2 bg-primary-500 rounded-full animate-pulse" />
                <span className="text-[10px] font-black text-primary-500 uppercase tracking-widest">Normal</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function NurseriesTab({ 
  nurseries, 
  toggleStatus, 
  onSelect,
  onAdd,
  showToast
}: { 
  nurseries: Nursery[], 
  toggleStatus: (id: string, status: boolean) => Promise<void>, 
  onSelect: (nursery: Nursery) => void,
  onAdd: () => void,
  showToast: (msg: string, type?: 'success' | 'error') => void
}) {
  const [searchTerm, setSearchTerm] = useState("");
  const filtered = nurseries.filter(n => (n.name?.toLowerCase() || "").includes(searchTerm.toLowerCase()));

  return (
    <div className="bg-zinc-900/50 rounded-[3rem] border border-zinc-800 shadow-xl overflow-hidden">
      <div className="p-10 border-b border-zinc-800 flex flex-col md:flex-row md:items-center justify-between gap-8 bg-zinc-900/30">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Nursery Management</h3>
          <p className="text-sm text-zinc-500 font-medium mt-1">Review and verify nursery registrations.</p>
        </div>
        <div className="flex items-center gap-4 flex-1 md:max-w-2xl">
          <div className="flex-1 relative">
            <Search className="w-5 h-5 absolute left-5 top-1/2 -translate-y-1/2 text-zinc-500" />
            <input 
              type="text" 
              placeholder="Search nurseries..." 
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-14 pr-6 py-4 bg-zinc-800/50 border border-zinc-700 rounded-[1.5rem] text-sm text-zinc-100 focus:outline-none focus:ring-2 focus:ring-primary-600/50 transition-all shadow-inner"
            />
          </div>
          <button 
            onClick={onAdd}
            className="bg-primary-600 hover:bg-primary-500 text-white px-6 py-4 rounded-[1.5rem] font-bold text-xs uppercase tracking-widest transition-all flex items-center gap-3 shadow-lg shadow-primary-600/20"
          >
            <Plus className="w-4 h-4" />
            Register Nursery
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left">
          <thead>
            <tr className="bg-zinc-900/50 text-zinc-500 text-[10px] font-black uppercase tracking-[0.2em]">
              <th className="px-10 py-6">Nursery Name</th>
              <th className="px-10 py-6">Location</th>
              <th className="px-10 py-6">Status</th>
              <th className="px-10 py-6">Capacity</th>
              <th className="px-10 py-6 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/50">
            {filtered.length > 0 ? filtered.map((nursery) => (
              <tr key={nursery.id} className="hover:bg-zinc-800/30 transition-colors group">
                <td className="px-10 py-8">
                  <div className="flex items-center gap-5">
                    <div className="w-12 h-12 rounded-2xl bg-primary-600/10 flex items-center justify-center text-primary-500 font-bold border border-primary-600/20 group-hover:scale-110 transition-transform">
                      {nursery.name?.charAt(0) || "?"}
                    </div>
                    <div>
                      <p className="font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">{nursery.name}</p>
                      <p className="text-[10px] text-zinc-600 font-black uppercase tracking-widest mt-1">{formatDate(nursery.createdAt)}</p>
                    </div>
                  </div>
                </td>
                <td className="px-10 py-8">
                  <p className="text-sm text-zinc-400 font-medium">{nursery.city}, {nursery.state}</p>
                </td>
                <td className="px-10 py-8">
                  <button 
                    onClick={() => toggleStatus(nursery.id, nursery.isVerified)}
                    className={cn(
                      "inline-flex items-center gap-2 px-4 py-1.5 rounded-full text-[10px] font-black uppercase tracking-widest transition-all border",
                      nursery.isVerified 
                        ? "bg-primary-500/10 text-primary-500 border-primary-500/20" 
                        : "bg-amber-500/10 text-amber-500 border-amber-500/20"
                    )}
                  >
                    {nursery.isVerified ? <CheckCircle2 className="w-3.5 h-3.5" /> : <ShieldAlert className="w-3.5 h-3.5" />}
                    {nursery.isVerified ? "Verified" : "Pending"}
                  </button>
                </td>
                <td className="px-10 py-8">
                  <span className="text-xs font-bold text-zinc-300">{nursery.capacity.toLocaleString()} Plants</span>
                </td>
                <td className="px-10 py-8 text-right">
                  <button 
                    onClick={() => onSelect(nursery)}
                    className="p-3 hover:bg-zinc-800 rounded-2xl text-zinc-500 hover:text-primary-500 transition-all border border-transparent hover:border-zinc-700"
                  >
                    <Settings className="w-5 h-5" />
                  </button>
                </td>
              </tr>
            )) : (
              <tr>
                <td colSpan={5} className="px-10 py-32 text-center">
                  <div className="flex flex-col items-center gap-6">
                    <div className="w-20 h-20 rounded-[2rem] bg-zinc-800/50 flex items-center justify-center text-zinc-700 border border-zinc-800">
                      <Building2 className="w-10 h-10" />
                    </div>
                    <p className="text-zinc-500 font-medium max-w-xs">No nurseries found. Seed sample data or wait for registrations.</p>
                  </div>
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SubscriptionsTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  const plans = [
    { name: "Starter", price: "₹999", period: "/mo", users: "Up to 5", nurseries: "1 Nursery", features: ["Basic Inventory", "QR Tracking", "Sales Reports"], active: 45, color: "blue" },
    { name: "Professional", price: "₹2,499", period: "/mo", users: "Up to 20", nurseries: "3 Nurseries", features: ["AI Disease Detection", "IoT Integration", "Advanced Analytics", "Payroll Management"], popular: true, active: 128, color: "primary" },
    { name: "Enterprise", price: "Custom", period: "", users: "Unlimited", nurseries: "Unlimited", features: ["Multi-location Support", "Custom API Access", "Dedicated Support", "White-labeling"], active: 12, color: "purple" },
  ];

  return (
    <div className="space-y-10">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
        {plans.map((plan, i) => (
          <motion.div 
            key={plan.name}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.1 }}
            className={cn(
              "bg-zinc-900/50 p-10 rounded-[3rem] border shadow-xl relative overflow-hidden flex flex-col group",
              plan.popular ? "border-primary-500/50 ring-4 ring-primary-500/5" : "border-zinc-800"
            )}
          >
            {plan.popular && (
              <div className="absolute top-8 right-[-45px] bg-primary-600 text-white text-[10px] font-black uppercase tracking-[0.2em] py-2 px-14 rotate-45 shadow-lg">
                Popular
              </div>
            )}
            <h3 className="text-3xl font-bold text-zinc-100 font-serif">{plan.name}</h3>
            <div className="mt-6 flex items-baseline gap-2">
              <span className="text-5xl font-bold text-zinc-100 font-serif">{plan.price}</span>
              <span className="text-sm text-zinc-500 font-medium">{plan.period}</span>
            </div>
            <p className="text-zinc-400 text-sm mt-3 font-medium">{plan.users} users · {plan.nurseries}</p>
            
            <div className="mt-10 space-y-5 flex-1">
              {plan.features.map((feature) => (
                <div key={feature} className="flex items-center gap-4 group/item">
                  <div className="p-1 bg-primary-600/20 rounded-full group-hover/item:scale-110 transition-transform">
                    <Check className="w-3.5 h-3.5 text-primary-500" />
                  </div>
                  <span className="text-sm text-zinc-400 group-hover:text-zinc-200 transition-colors font-medium">{feature}</span>
                </div>
              ))}
            </div>

            <div className="mt-10 pt-8 border-t border-zinc-800">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">Active Subscriptions</span>
                <span className="text-2xl font-bold text-zinc-100 font-serif">{plan.active}</span>
              </div>
            </div>

            <button 
              onClick={() => showToast(`Managing ${plan.name} plan...`)}
              className={cn(
                "w-full mt-8 py-5 rounded-[1.5rem] font-black text-xs uppercase tracking-[0.2em] transition-all shadow-xl",
                plan.popular 
                  ? "bg-primary-600 text-white hover:bg-primary-500 shadow-primary-600/20" 
                  : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700 border border-zinc-700"
              )}
            >
              Manage Plan
            </button>
          </motion.div>
        ))}
      </div>

      <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
        <div className="flex items-center justify-between mb-10">
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Recent Transactions</h3>
          <button className="text-primary-500 font-bold text-xs uppercase tracking-widest hover:text-primary-400 transition-colors">View History</button>
        </div>
        <div className="space-y-6">
          {[1, 2, 3].map((i) => (
            <div key={i} className="flex items-center justify-between p-6 hover:bg-zinc-800/50 rounded-[2rem] transition-all border border-transparent hover:border-white/5 group">
              <div className="flex items-center gap-5">
                <div className="w-14 h-14 rounded-2xl bg-zinc-800 flex items-center justify-center text-zinc-400 group-hover:bg-primary-600/20 group-hover:text-primary-500 transition-all border border-white/5">
                  <CreditCard className="w-6 h-6" />
                </div>
                <div>
                  <p className="font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">Green Valley Nursery</p>
                  <p className="text-xs text-zinc-500 font-medium mt-1">Professional Plan · Monthly</p>
                </div>
              </div>
              <div className="text-right">
                <p className="text-xl font-bold text-zinc-100 font-serif">₹2,499</p>
                <div className="flex items-center justify-end gap-2 mt-1">
                  <div className="w-1.5 h-1.5 bg-primary-500 rounded-full" />
                  <p className="text-[10px] text-primary-500 font-black uppercase tracking-widest">Success</p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function InvoicesTab({ showToast, user }: { showToast: (msg: string, type?: 'success' | 'error') => void, user: UserProfile }) {
  const [invoices, setInvoices] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState("");
  const [showCreateModal, setShowCreateModal] = useState(false);

  useEffect(() => {
    const fetchInvoices = async () => {
      const { data, error } = await supabase
        .from('invoices')
        .select(`
          *,
          nurseries(name),
          customers(full_name)
        `)
        .order('created_at', { ascending: false })
        .limit(50);
      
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

        // Add customerName to the data
        const enrichedData = (data || []).map(inv => ({
          ...inv,
          customerName: inv.customers?.full_name || profileMap[inv.user_id] || "Unknown Customer"
        }));

        setInvoices(enrichedData);
      }
      setLoading(false);
    };

    fetchInvoices();
  }, []);

  const filtered = invoices.filter(inv => 
    (inv.invoice_id?.toLowerCase() || "").includes(searchTerm.toLowerCase()) ||
    (inv.nurseries?.name?.toLowerCase() || "").includes(searchTerm.toLowerCase())
  );

  const handleDownloadPDF = async (inv: any) => {
    try {
      if (!inv.id) throw new Error("Invoice ID is missing");
      
      showToast("Generating PDF...", "success");
      
      // Fetch items
      const { data: itemsData, error: itemsError } = await supabase
        .from('invoice_items')
        .select('*')
        .eq('invoice_id', inv.id);
        
      if (itemsError) throw itemsError;

      // Fetch nursery
      let nurseryData = null;
      if (inv.nursery_id && inv.nursery_id !== "null") {
        const { data } = await supabase
          .from('nurseries')
          .select('*')
          .eq('id', inv.nursery_id)
          .single();
        nurseryData = data;
      }

      // Fetch customer
      let customerProfile: UserProfile | null = null;
      if (inv.customer_id && inv.customer_id !== "null") {
        const { data: customerData } = await supabase
          .from('customers')
          .select('*')
          .eq('id', inv.customer_id)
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
      } else if (inv.user_id && inv.user_id !== "null") {
        const { data: customerData } = await supabase
          .from('profiles')
          .select('*')
          .eq('id', inv.user_id)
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
      const nursery: Nursery = {
        id: inv.nursery_id,
        name: nurseryData?.name || inv.nurseries?.name || "Nursery",
        ownerId: nurseryData?.owner_id || "",
        address: nurseryData?.address || "",
        city: nurseryData?.city || "",
        state: nurseryData?.state || "",
        pincode: nurseryData?.pincode || "",
        phone: nurseryData?.phone || "",
        email: nurseryData?.email || "",
        type: nurseryData?.type || "retail",
        capacity: nurseryData?.capacity || 0,
        isVerified: nurseryData?.is_verified || true,
        gstNumber: nurseryData?.gst_number || "",
        createdAt: nurseryData?.created_at || ""
      };

      // Map customer
      const customer: UserProfile = customerProfile || {
        uid: inv.user_id || "guest",
        email: "",
        fullName: inv.customerName || "Customer",
        role: "buyer",
        nurseryId: "",
        createdAt: ""
      };

      // Map invoice
      const invoice = {
        id: inv.id,
        invoiceId: inv.invoice_id,
        nurseryId: inv.nursery_id,
        userId: inv.user_id,
        customerId: inv.customer_id,
        subtotal: inv.subtotal || 0,
        gstAmount: inv.gst_amount || 0,
        totalAmount: inv.total_amount || 0,
        status: inv.status,
        paymentMethod: inv.payment_method,
        billingAddress: inv.billing_address,
        shippingAddress: inv.shipping_address,
        createdAt: inv.created_at,
        dueDate: inv.due_date,
        qrCode: inv.qr_code,
        pdfUrl: inv.pdf_url
      };

      await generateInvoicePDF(invoice as any, items, nursery, customer);
      showToast("PDF downloaded successfully!", "success");
    } catch (err) {
      console.error("Error generating PDF:", err);
      showToast("Failed to generate PDF", "error");
    }
  };

  return (
    <div className="bg-zinc-900/50 rounded-[3rem] border border-zinc-800 shadow-xl overflow-hidden">
      <div className="p-10 border-b border-zinc-800 flex flex-col sm:flex-row sm:items-center justify-between gap-8 bg-zinc-900/30">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Global Invoices</h3>
          <p className="text-sm text-zinc-500 font-medium mt-1">Monitor all invoices generated across the platform.</p>
        </div>
        <div className="flex items-center gap-4">
          <button 
            onClick={() => setShowCreateModal(true)}
            className="bg-primary-500 text-zinc-900 px-6 py-4 rounded-2xl font-black text-[10px] uppercase tracking-widest hover:bg-primary-400 transition-all flex items-center gap-2 whitespace-nowrap"
          >
            <Plus className="w-4 h-4" />
            Create Invoice
          </button>
          <div className="relative flex-1 sm:w-80">
            <Search className="absolute left-5 top-1/2 -translate-y-1/2 w-5 h-5 text-zinc-500" />
            <input
              type="text"
              placeholder="Search invoices..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-14 pr-6 py-4 bg-zinc-800/50 border border-zinc-700 rounded-2xl text-zinc-100 font-medium focus:outline-none focus:ring-2 focus:ring-primary-500 transition-all"
            />
          </div>
        </div>
      </div>
      
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-zinc-800/50 bg-zinc-900/30">
              <th className="p-8 text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] whitespace-nowrap">Invoice ID</th>
              <th className="p-8 text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] whitespace-nowrap">Nursery</th>
              <th className="p-8 text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] whitespace-nowrap">Customer</th>
              <th className="p-8 text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] whitespace-nowrap">Amount</th>
              <th className="p-8 text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] whitespace-nowrap">Status</th>
              <th className="p-8 text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] whitespace-nowrap text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/50">
            {loading ? (
              <tr>
                <td colSpan={6} className="p-16 text-center">
                  <div className="w-10 h-10 border-4 border-primary-500 border-t-transparent rounded-full animate-spin mx-auto"></div>
                </td>
              </tr>
            ) : filtered.length > 0 ? (
              filtered.map((inv) => (
                <tr key={inv.id} className="hover:bg-zinc-800/30 transition-all group">
                  <td className="p-8">
                    <div className="flex items-center gap-4">
                      <div className="w-12 h-12 rounded-[1.25rem] bg-zinc-800 flex items-center justify-center text-zinc-400 border border-zinc-700">
                        <FileText className="w-6 h-6" />
                      </div>
                      <div>
                        <p className="font-bold text-zinc-100">{inv.invoice_id}</p>
                        <p className="text-xs text-zinc-500 font-medium">{formatDate(inv.created_at)}</p>
                      </div>
                    </div>
                  </td>
                  <td className="p-8">
                    <p className="font-bold text-zinc-100">{inv.nurseries?.name || "N/A"}</p>
                    <p className="text-xs text-zinc-500 font-medium">ID: {inv.nursery_id}</p>
                  </td>
                  <td className="p-8">
                    <p className="font-bold text-zinc-100">{inv.profiles?.full_name || "N/A"}</p>
                  </td>
                  <td className="p-8">
                    <p className="font-bold text-zinc-100">₹{inv.total_amount?.toLocaleString()}</p>
                    <p className="text-xs text-zinc-500 font-medium">GST: ₹{inv.gst_amount?.toLocaleString()}</p>
                  </td>
                  <td className="p-8">
                    <span className={cn(
                      "inline-flex items-center gap-2 px-4 py-2 rounded-xl text-[10px] font-black uppercase tracking-widest border",
                      inv.status === 'paid' ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" :
                      inv.status === 'sent' ? "bg-blue-500/10 text-blue-400 border-blue-500/20" :
                      inv.status === 'overdue' ? "bg-red-500/10 text-red-400 border-red-500/20" :
                      "bg-zinc-800 text-zinc-400 border-zinc-700"
                    )}>
                      {inv.status}
                    </span>
                  </td>
                  <td className="p-8 text-right">
                    <div className="flex items-center justify-end gap-3 opacity-0 group-hover:opacity-100 transition-opacity">
                      {inv.pdf_url ? (
                        <button 
                          onClick={() => openExternalUrl(inv.pdf_url)}
                          className="p-3 hover:bg-zinc-800 rounded-xl transition-all text-zinc-400 hover:text-white"
                          title="Download PDF"
                        >
                          <Download className="w-5 h-5" />
                        </button>
                      ) : (
                        <button 
                          onClick={() => handleDownloadPDF(inv)}
                          className="p-3 hover:bg-zinc-800 rounded-xl transition-all text-zinc-400 hover:text-white"
                          title="Generate PDF"
                        >
                          <Download className="w-5 h-5" />
                        </button>
                      )}
                      <button className="p-3 hover:bg-zinc-800 rounded-xl transition-all text-zinc-400 hover:text-white">
                        <MoreVertical className="w-5 h-5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={6} className="p-16 text-center">
                  <div className="w-20 h-20 rounded-3xl bg-zinc-800/50 flex items-center justify-center text-zinc-600 mx-auto mb-6 border border-zinc-700">
                    <FileText className="w-10 h-10" />
                  </div>
                  <p className="text-zinc-500 font-medium">No invoices found.</p>
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <AnimatePresence>
        {showCreateModal && (
          <CreateInvoiceModal
            user={user}
            onClose={() => setShowCreateModal(false)}
            onSuccess={() => {
              setShowCreateModal(false);
              // Refresh invoices
              const fetchInvoices = async () => {
                const { data } = await supabase
                  .from('invoices')
                  .select(`*, nurseries(name), profiles(full_name)`)
                  .order('created_at', { ascending: false })
                  .limit(50);
                setInvoices(data || []);
              };
              fetchInvoices();
            }}
            showToast={showToast}
          />
        )}
      </AnimatePresence>
    </div>
  );
}

function UsersTab({ users, showToast, onAdd }: { users: UserProfile[], showToast: (msg: string, type?: 'success' | 'error') => void, onAdd: () => void }) {
  const [searchTerm, setSearchTerm] = useState("");
  const filtered = users.filter(u => (u.fullName?.toLowerCase() || "").includes(searchTerm.toLowerCase()) || (u.email?.toLowerCase() || "").includes(searchTerm.toLowerCase()));

  return (
    <div className="bg-zinc-900/50 rounded-[3rem] border border-zinc-800 shadow-xl overflow-hidden">
      <div className="p-10 border-b border-zinc-800 flex flex-col md:flex-row md:items-center justify-between gap-8 bg-zinc-900/30">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">User Management</h3>
          <p className="text-sm text-zinc-500 font-medium mt-1">Manage platform access and user roles.</p>
        </div>
        <div className="flex items-center gap-4 flex-1 md:max-w-2xl">
          <div className="flex-1 relative">
            <Search className="w-5 h-5 absolute left-5 top-1/2 -translate-y-1/2 text-zinc-500" />
            <input 
              type="text" 
              placeholder="Search users..." 
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-14 pr-6 py-4 bg-zinc-800/50 border border-zinc-700 rounded-[1.5rem] text-sm text-zinc-100 focus:outline-none focus:ring-2 focus:ring-primary-600/50 transition-all shadow-inner"
            />
          </div>
          <button 
            onClick={onAdd}
            className="bg-primary-600 hover:bg-primary-500 text-white px-6 py-4 rounded-[1.5rem] font-bold text-xs uppercase tracking-widest transition-all flex items-center gap-3 shadow-lg shadow-primary-600/20"
          >
            <Plus className="w-4 h-4" />
            Create User
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left">
          <thead>
            <tr className="bg-zinc-900/50 text-zinc-500 text-[10px] font-black uppercase tracking-[0.2em]">
              <th className="px-10 py-6">User Profile</th>
              <th className="px-10 py-6">Role</th>
              <th className="px-10 py-6">Nursery ID</th>
              <th className="px-10 py-6">Status</th>
              <th className="px-10 py-6 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/50">
            {filtered.length > 0 ? filtered.map((u) => (
              <tr key={u.uid} className="hover:bg-zinc-800/30 transition-colors group">
                <td className="px-10 py-8">
                  <div className="flex items-center gap-5">
                    <img src={u.avatarUrl || `https://ui-avatars.com/api/?name=${u.fullName}&background=22c55e&color=fff`} className="w-12 h-12 rounded-2xl border border-white/5 group-hover:scale-110 transition-transform" alt="" />
                    <div>
                      <p className="font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">{u.fullName}</p>
                      <p className="text-xs text-zinc-500 font-medium">{u.email}</p>
                    </div>
                  </div>
                </td>
                <td className="px-10 py-8">
                  <span className={cn(
                    "px-4 py-1.5 rounded-full text-[10px] font-black uppercase tracking-widest border",
                    u.role === "nursery_owner" ? "bg-purple-500/10 text-purple-500 border-purple-500/20" :
                    u.role === "super_admin" ? "bg-zinc-100 text-zinc-900 border-zinc-100" :
                    "bg-blue-500/10 text-blue-500 border-blue-500/20"
                  )}>
                    {u.role.replace("_", " ")}
                  </span>
                </td>
                <td className="px-10 py-8">
                  <p className="text-sm text-zinc-400 font-mono">{u.nurseryId || "N/A"}</p>
                </td>
                <td className="px-10 py-8">
                  <span className="flex items-center gap-2.5 text-[10px] font-black uppercase tracking-widest text-primary-500">
                    <div className="w-2 h-2 bg-primary-500 rounded-full animate-pulse shadow-[0_0_8px_rgba(34,197,94,0.5)]" />
                    Active
                  </span>
                </td>
                <td className="px-10 py-8 text-right">
                  <button 
                    onClick={() => showToast(`Actions for ${u.fullName} coming soon!`)}
                    className="p-3 hover:bg-zinc-800 rounded-2xl text-zinc-500 hover:text-zinc-100 transition-all border border-transparent hover:border-zinc-700"
                  >
                    <MoreVertical className="w-5 h-5" />
                  </button>
                </td>
              </tr>
            )) : (
              <tr>
                <td colSpan={5} className="px-10 py-32 text-center">
                  <div className="flex flex-col items-center gap-6">
                    <div className="w-20 h-20 rounded-[2rem] bg-zinc-800/50 flex items-center justify-center text-zinc-700 border border-zinc-800">
                      <Users className="w-10 h-10" />
                    </div>
                    <p className="text-zinc-500 font-medium">No users found matching your search.</p>
                  </div>
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SystemTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  return (
    <div className="space-y-10">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl group hover:border-blue-500/50 transition-all">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-zinc-100 font-serif">Database</h3>
            <div className="p-3 bg-blue-600/20 rounded-2xl text-blue-500 group-hover:scale-110 transition-transform">
              <Database className="w-6 h-6" />
            </div>
          </div>
          <div className="space-y-6">
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Connections</span>
              <span className="text-sm font-bold text-zinc-100">124 Active</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Latency</span>
              <span className="text-sm font-bold text-primary-500">14ms</span>
            </div>
            <div className="space-y-3">
              <div className="flex justify-between text-[10px] font-black text-zinc-500 uppercase tracking-widest">
                <span>Storage</span>
                <span>1.2 GB / 5 GB</span>
              </div>
              <div className="w-full bg-zinc-800 h-2 rounded-full overflow-hidden">
                <div className="bg-blue-600 h-full w-[24%]" />
              </div>
            </div>
          </div>
        </div>

        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl group hover:border-amber-500/50 transition-all">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-zinc-100 font-serif">API Gateway</h3>
            <div className="p-3 bg-amber-600/20 rounded-2xl text-amber-500 group-hover:scale-110 transition-transform">
              <Zap className="w-6 h-6" />
            </div>
          </div>
          <div className="space-y-6">
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Requests/sec</span>
              <span className="text-sm font-bold text-zinc-100">450 req/s</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Error Rate</span>
              <span className="text-sm font-bold text-primary-500">0.02%</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Avg Response</span>
              <span className="text-sm font-bold text-zinc-100">120ms</span>
            </div>
          </div>
        </div>

        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl group hover:border-purple-500/50 transition-all">
          <div className="flex items-center justify-between mb-8">
            <h3 className="text-xl font-bold text-zinc-100 font-serif">Server Load</h3>
            <div className="p-3 bg-purple-600/20 rounded-2xl text-purple-500 group-hover:scale-110 transition-transform">
              <Cpu className="w-6 h-6" />
            </div>
          </div>
          <div className="space-y-6">
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">CPU Usage</span>
              <span className="text-sm font-bold text-zinc-100">24%</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Memory</span>
              <span className="text-sm font-bold text-zinc-100">4.2 GB / 8 GB</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-xs font-black text-zinc-500 uppercase tracking-widest">Uptime</span>
              <span className="text-sm font-bold text-zinc-300">14d 6h 22m</span>
            </div>
          </div>
        </div>
      </div>

      <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
        <div className="flex items-center justify-between mb-10">
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">System Logs</h3>
          <button className="text-primary-500 font-bold text-xs uppercase tracking-widest hover:text-primary-400 transition-colors">Clear Logs</button>
        </div>
        <div className="space-y-4 font-mono text-[11px]">
          {[1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="flex gap-6 p-5 bg-zinc-800/30 rounded-2xl border border-white/5 hover:bg-zinc-800/50 transition-all group">
              <span className="text-zinc-600 font-black">2026-03-20 12:45:32</span>
              <span className="text-blue-500 font-black uppercase tracking-widest">[INFO]</span>
              <span className="text-zinc-400 group-hover:text-zinc-200 transition-colors">Successfully processed subscription renewal for Nursery ID: 8823</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function AnalyticsTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  const revenueData = [
    { name: 'Jan', revenue: 45000 },
    { name: 'Feb', revenue: 52000 },
    { name: 'Mar', revenue: 48000 },
    { name: 'Apr', revenue: 61000 },
    { name: 'May', revenue: 55000 },
    { name: 'Jun', revenue: 67000 },
  ];

  const userData = [
    { name: 'Jan', users: 120 },
    { name: 'Feb', users: 150 },
    { name: 'Mar', users: 180 },
    { name: 'Apr', users: 240 },
    { name: 'May', users: 310 },
    { name: 'Jun', users: 450 },
  ];

  const COLORS = ['#22c55e', '#3b82f6', '#a855f7'];

  return (
    <div className="space-y-10">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-2xl font-bold text-zinc-100 mb-10 font-serif">Revenue Growth</h3>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={revenueData}>
                <defs>
                  <linearGradient id="colorRevAdmin" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#22c55e" stopOpacity={0.2}/>
                    <stop offset="95%" stopColor="#22c55e" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#27272a" />
                <XAxis 
                  dataKey="name" 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fontSize: 10, fill: '#71717a', fontWeight: 900 }} 
                  dy={10}
                />
                <YAxis 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fontSize: 10, fill: '#71717a', fontWeight: 900 }} 
                />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#18181b', borderRadius: '16px', border: '1px solid #27272a', boxShadow: '0 20px 25px -5px rgb(0 0 0 / 0.5)' }}
                  itemStyle={{ color: '#22c55e', fontWeight: 'bold' }}
                />
                <Area type="monotone" dataKey="revenue" stroke="#22c55e" strokeWidth={4} fillOpacity={1} fill="url(#colorRevAdmin)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-2xl font-bold text-zinc-100 mb-10 font-serif">User Acquisition</h3>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={userData}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#27272a" />
                <XAxis 
                  dataKey="name" 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fontSize: 10, fill: '#71717a', fontWeight: 900 }} 
                  dy={10}
                />
                <YAxis 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fontSize: 10, fill: '#71717a', fontWeight: 900 }} 
                />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#18181b', borderRadius: '16px', border: '1px solid #27272a', boxShadow: '0 20px 25px -5px rgb(0 0 0 / 0.5)' }}
                  itemStyle={{ color: '#3b82f6', fontWeight: 'bold' }}
                />
                <Line type="monotone" dataKey="users" stroke="#3b82f6" strokeWidth={4} dot={{ r: 6, fill: '#3b82f6', strokeWidth: 3, stroke: '#18181b' }} activeDot={{ r: 8, strokeWidth: 0 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h4 className="text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] mb-8">Top Regions</h4>
          <div className="space-y-6">
            {[
              { region: "Maharashtra", value: 45, color: "bg-primary-500" },
              { region: "Karnataka", value: 32, color: "bg-blue-500" },
              { region: "Gujarat", value: 28, color: "bg-purple-500" },
              { region: "Tamil Nadu", value: 24, color: "bg-amber-500" }
            ].map((item) => (
              <div key={item.region} className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-bold text-zinc-300">{item.region}</span>
                  <span className="text-xs font-black text-zinc-500">{item.value}%</span>
                </div>
                <div className="w-full h-2 bg-zinc-800 rounded-full overflow-hidden">
                  <motion.div 
                    initial={{ width: 0 }}
                    animate={{ width: `${item.value}%` }}
                    className={cn("h-full rounded-full", item.color)} 
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
        
        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h4 className="text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] mb-8">Nursery Types</h4>
          <div className="h-[250px] flex items-center justify-center">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={[
                    { name: 'Commercial', value: 65 },
                    { name: 'Government', value: 25 },
                    { name: 'Research', value: 10 },
                  ]}
                  innerRadius={70}
                  outerRadius={90}
                  paddingAngle={8}
                  dataKey="value"
                >
                  {[0, 1, 2].map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} stroke="none" />
                  ))}
                </Pie>
                <Tooltip 
                  contentStyle={{ backgroundColor: '#18181b', borderRadius: '12px', border: '1px solid #27272a' }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="flex justify-center gap-4 mt-4">
            {['Commercial', 'Govt', 'Research'].map((label, i) => (
              <div key={label} className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full" style={{ backgroundColor: COLORS[i] }} />
                <span className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">{label}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl flex flex-col items-center justify-center text-center">
          <h4 className="text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em] mb-6">Retention Rate</h4>
          <div className="relative">
            <svg className="w-40 h-40">
              <circle className="text-zinc-800" strokeWidth="10" stroke="currentColor" fill="transparent" r="70" cx="80" cy="80" />
              <circle className="text-primary-500" strokeWidth="10" strokeDasharray={440} strokeDashoffset={440 - (440 * 94.2) / 100} strokeLinecap="round" stroke="currentColor" fill="transparent" r="70" cx="80" cy="80" />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <h3 className="text-4xl font-bold text-zinc-100 font-serif">94.2%</h3>
              <p className="text-[10px] text-primary-500 font-black uppercase tracking-widest mt-1">+2.4%</p>
            </div>
          </div>
          <p className="text-xs text-zinc-500 font-medium mt-6">Platform-wide customer retention.</p>
        </div>
      </div>
    </div>
  );
}

function ContentTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  return (
    <div className="space-y-10">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Content Management</h3>
          <p className="text-sm text-zinc-500 font-medium mt-1">Manage platform-wide educational content and blogs.</p>
        </div>
        <button 
          onClick={() => showToast("Create post feature coming soon!")}
          className="flex items-center justify-center gap-3 px-8 py-4 bg-primary-600 text-white rounded-2xl font-black text-xs uppercase tracking-[0.2em] shadow-xl shadow-primary-600/20 hover:bg-primary-500 transition-all"
        >
          <Plus className="w-5 h-5" />
          Create New Post
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
        {[1, 2, 3].map((i) => (
          <div key={i} className="bg-zinc-900/50 rounded-[2.5rem] border border-zinc-800 shadow-xl overflow-hidden group hover:border-primary-500/30 transition-all">
            <div className="aspect-video bg-zinc-800 relative overflow-hidden">
              <img src={`https://picsum.photos/seed/plant${i}/800/450`} className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-500" alt="" referrerPolicy="no-referrer" />
              <div className="absolute inset-0 bg-gradient-to-t from-zinc-950/80 to-transparent opacity-60" />
              <div className="absolute top-5 right-5 flex gap-2">
                <button 
                  onClick={() => showToast("Edit post feature coming soon!")}
                  className="p-2.5 bg-zinc-900/80 backdrop-blur-md rounded-xl text-zinc-400 hover:text-primary-500 hover:bg-zinc-900 transition-all border border-white/5"
                >
                  <Edit3 className="w-4 h-4" />
                </button>
                <button 
                  onClick={() => showToast("Delete post feature coming soon!")}
                  className="p-2.5 bg-zinc-900/80 backdrop-blur-md rounded-xl text-red-400 hover:text-red-500 hover:bg-zinc-900 transition-all border border-white/5"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            </div>
            <div className="p-8">
              <span className="text-[10px] font-black text-primary-500 uppercase tracking-[0.2em] bg-primary-500/10 px-3 py-1.5 rounded-lg border border-primary-500/20">Blog Post</span>
              <h4 className="text-xl font-bold text-zinc-100 mt-5 group-hover:text-primary-500 transition-colors font-serif leading-tight">How to optimize nursery space for maximum yield</h4>
              <p className="text-sm text-zinc-500 mt-4 line-clamp-2 font-medium leading-relaxed">Learn the best practices for arranging your nursery zones and managing plant density...</p>
              <div className="mt-8 pt-6 border-t border-zinc-800 flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <img src={`https://ui-avatars.com/api/?name=Admin&background=18181b&color=22c55e`} className="w-8 h-8 rounded-xl border border-white/5" alt="" />
                  <span className="text-xs text-zinc-500 font-bold">Admin · 2 days ago</span>
                </div>
                <span className="text-[10px] font-black text-zinc-400 flex items-center gap-2 uppercase tracking-widest">
                  <Eye className="w-4 h-4 text-primary-500" /> 1.2k
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function SupportTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  return (
    <div className="space-y-10">
      <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
        {[
          { label: "Open Tickets", value: "12", icon: MessageSquare, color: "text-blue-500", bg: "bg-blue-500/10" },
          { label: "Avg Response", value: "2.4h", icon: Clock, color: "text-primary-500", bg: "bg-primary-500/10" },
          { label: "Resolution Rate", value: "98%", icon: CheckCircle, color: "text-purple-500", bg: "bg-purple-500/10" },
          { label: "Satisfaction", value: "4.9/5", icon: Star, color: "text-amber-500", bg: "bg-amber-500/10" }
        ].map((stat) => (
          <div key={stat.label} className="bg-zinc-900/50 p-8 rounded-[2.5rem] border border-zinc-800 shadow-xl group hover:border-zinc-700 transition-all">
            <div className={cn("p-3 rounded-2xl w-fit mb-6 group-hover:scale-110 transition-transform", stat.bg, stat.color)}>
              <stat.icon className="w-6 h-6" />
            </div>
            <p className="text-[10px] font-black text-zinc-500 uppercase tracking-[0.2em]">{stat.label}</p>
            <h3 className="text-3xl font-bold text-zinc-100 mt-2 font-serif">{stat.value}</h3>
          </div>
        ))}
      </div>

      <div className="bg-zinc-900/50 rounded-[3rem] border border-zinc-800 shadow-xl overflow-hidden">
        <div className="p-10 border-b border-zinc-800 flex items-center justify-between bg-zinc-900/30">
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Active Support Tickets</h3>
          <button className="text-primary-500 font-bold text-xs uppercase tracking-widest hover:text-primary-400 transition-colors">View All</button>
        </div>
        <div className="divide-y divide-zinc-800/50">
          {[1, 2, 3].map((i) => (
            <div key={i} className="p-10 hover:bg-zinc-800/30 transition-all group flex items-center justify-between">
              <div className="flex items-center gap-8">
                <div className="w-16 h-16 rounded-[1.5rem] bg-zinc-800 flex items-center justify-center text-zinc-500 border border-white/5 group-hover:border-primary-500/30 transition-all">
                  <MessageSquare className="w-8 h-8" />
                </div>
                <div>
                  <div className="flex items-center gap-4">
                    <h4 className="text-lg font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">IoT Sensor Calibration Issue</h4>
                    <span className="px-3 py-1 bg-amber-500/10 text-amber-500 text-[10px] font-black uppercase tracking-widest rounded-lg border border-amber-500/20">High Priority</span>
                  </div>
                  <p className="text-sm text-zinc-500 mt-2 font-medium">Ticket #TK-8823 · Opened by Green Valley Nursery · 2 hours ago</p>
                </div>
              </div>
              <button 
                onClick={() => showToast("Ticket details coming soon!")}
                className="px-8 py-3 bg-zinc-800 text-zinc-100 rounded-xl font-black text-[10px] uppercase tracking-widest border border-zinc-700 hover:bg-zinc-700 transition-all"
              >
                Respond
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function LogsTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  return (
    <div className="bg-zinc-900/50 rounded-[3rem] border border-zinc-800 shadow-xl overflow-hidden">
      <div className="p-10 border-b border-zinc-800 flex items-center justify-between bg-zinc-900/30">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Audit Logs</h3>
          <p className="text-sm text-zinc-500 font-medium mt-1">Detailed history of all administrative actions.</p>
        </div>
        <button className="px-8 py-3 bg-zinc-800 text-zinc-100 rounded-xl font-black text-[10px] uppercase tracking-widest border border-zinc-700 hover:bg-zinc-700 transition-all">Export CSV</button>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left">
          <thead>
            <tr className="bg-zinc-900/50 text-zinc-500 text-[10px] font-black uppercase tracking-[0.2em]">
              <th className="px-10 py-6">Timestamp</th>
              <th className="px-10 py-6">Admin</th>
              <th className="px-10 py-6">Action</th>
              <th className="px-10 py-6">Target</th>
              <th className="px-10 py-6">IP Address</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/50 font-mono text-[11px]">
            {[1, 2, 3, 4, 5, 6, 7, 8].map((i) => (
              <tr key={i} className="hover:bg-zinc-800/30 transition-colors group">
                <td className="px-10 py-6 text-zinc-500">2026-03-21 14:22:05</td>
                <td className="px-10 py-6">
                  <span className="text-zinc-100 font-bold">gt64384@gmail.com</span>
                </td>
                <td className="px-10 py-6">
                  <span className="px-3 py-1 bg-blue-500/10 text-blue-500 rounded-lg border border-blue-500/20 font-black uppercase tracking-widest text-[9px]">Update Plan</span>
                </td>
                <td className="px-10 py-6 text-zinc-400">Subscription #SUB-992</td>
                <td className="px-10 py-6 text-zinc-600">192.168.1.45</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function VarietiesTab({ varieties, onAdd }: { varieties: PlantVariety[], onAdd: () => void }) {
  return (
    <div className="space-y-10">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Plant Varieties</h3>
          <p className="text-sm text-zinc-500 font-medium mt-1">Manage the global database of plant varieties available on the platform.</p>
        </div>
        <button 
          onClick={onAdd}
          className="flex items-center justify-center gap-3 px-8 py-4 bg-primary-600 text-white rounded-2xl font-black text-xs uppercase tracking-[0.2em] shadow-xl shadow-primary-600/20 hover:bg-primary-500 transition-all"
        >
          <Plus className="w-5 h-5" />
          Add New Variety
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
        {varieties.map((variety) => (
          <div key={variety.id} className="bg-zinc-900/50 rounded-[2.5rem] border border-zinc-800 shadow-xl overflow-hidden group hover:border-primary-500/30 transition-all">
            <div className="aspect-video bg-zinc-800 relative overflow-hidden">
              <img src={variety.imageUrl || `https://picsum.photos/seed/${variety.name}/800/450`} className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-500" alt="" referrerPolicy="no-referrer" />
              <div className="absolute inset-0 bg-gradient-to-t from-zinc-950/80 to-transparent opacity-60" />
              <div className="absolute top-5 right-5 flex gap-2">
                <button className="p-2.5 bg-zinc-900/80 backdrop-blur-md rounded-xl text-zinc-400 hover:text-primary-500 hover:bg-zinc-900 transition-all border border-white/5">
                  <Edit3 className="w-4 h-4" />
                </button>
              </div>
            </div>
            <div className="p-8">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-black text-primary-500 uppercase tracking-[0.2em] bg-primary-500/10 px-3 py-1.5 rounded-lg border border-primary-500/20">{variety.category}</span>
                <span className="text-[10px] font-black text-zinc-500 uppercase tracking-widest">{variety.scientificName}</span>
              </div>
              <h4 className="text-xl font-bold text-zinc-100 mt-5 group-hover:text-primary-500 transition-colors font-serif leading-tight">{variety.name}</h4>
              <p className="text-sm text-zinc-500 mt-4 line-clamp-2 font-medium leading-relaxed">{variety.description || "No description provided."}</p>
              
              <div className="mt-8 pt-6 border-t border-zinc-800 grid grid-cols-2 gap-4">
                <div>
                  <p className="text-[9px] font-black text-zinc-500 uppercase tracking-widest">Origin</p>
                  <p className="text-xs text-zinc-300 font-bold mt-1">{variety.origin || "Unknown"}</p>
                </div>
                <div>
                  <p className="text-[9px] font-black text-zinc-500 uppercase tracking-widest">Ideal Temp</p>
                  <p className="text-xs text-zinc-300 font-bold mt-1">{variety.idealTempMin}°C - {variety.idealTempMax}°C</p>
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function SettingsTab({ seedSampleData, showToast }: { seedSampleData: () => void, showToast: (msg: string, type?: 'success' | 'error') => void }) {
  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-10">
      <div className="lg:col-span-2 space-y-10">
        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-2xl font-bold text-zinc-100 mb-10 font-serif">Platform Settings</h3>
          <div className="space-y-10">
            <div className="flex items-center justify-between p-8 bg-zinc-800/30 rounded-[2rem] border border-white/5 group hover:border-primary-500/30 transition-all">
              <div>
                <p className="font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">Maintenance Mode</p>
                <p className="text-sm text-zinc-500 font-medium mt-1">Temporarily disable platform access for customers.</p>
              </div>
              <div className="w-14 h-8 bg-zinc-800 rounded-full relative cursor-pointer border border-zinc-700">
                <div className="absolute left-1 top-1 w-6 h-6 bg-zinc-500 rounded-full transition-all" />
              </div>
            </div>
            <div className="flex items-center justify-between p-8 bg-zinc-800/30 rounded-[2rem] border border-white/5 group hover:border-primary-500/30 transition-all">
              <div>
                <p className="font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">New Registrations</p>
                <p className="text-sm text-zinc-500 font-medium mt-1">Allow new nurseries to sign up on the platform.</p>
              </div>
              <div className="w-14 h-8 bg-primary-600 rounded-full relative cursor-pointer border border-primary-500/50 shadow-[0_0_15px_rgba(34,197,94,0.3)]">
                <div className="absolute right-1 top-1 w-6 h-6 bg-white rounded-full transition-all" />
              </div>
            </div>
            <div className="flex items-center justify-between p-8 bg-zinc-800/30 rounded-[2rem] border border-white/5 group hover:border-primary-500/30 transition-all">
              <div>
                <p className="font-bold text-zinc-100 group-hover:text-primary-500 transition-colors">Automatic Backups</p>
                <p className="text-sm text-zinc-500 font-medium mt-1">Daily system-wide database backups.</p>
              </div>
              <div className="w-14 h-8 bg-primary-600 rounded-full relative cursor-pointer border border-primary-500/50 shadow-[0_0_15px_rgba(34,197,94,0.3)]">
                <div className="absolute right-1 top-1 w-6 h-6 bg-white rounded-full transition-all" />
              </div>
            </div>
          </div>
        </div>

        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-2xl font-bold text-zinc-100 mb-10 font-serif">Developer Tools</h3>
          <div className="p-10 bg-amber-500/5 border border-amber-500/20 rounded-[2.5rem] flex items-center justify-between gap-10">
            <div className="flex items-center gap-8">
              <div className="p-5 bg-amber-500/10 rounded-[1.5rem] text-amber-500 border border-amber-500/20">
                <Database className="w-8 h-8" />
              </div>
              <div>
                <p className="font-bold text-amber-500 text-lg">Database Seeding</p>
                <p className="text-sm text-amber-500/60 font-medium mt-1">Populate the platform with sample nurseries, users, and data.</p>
              </div>
            </div>
            <button 
              onClick={seedSampleData}
              className="px-10 py-4 bg-amber-500 text-zinc-900 rounded-2xl font-black text-xs uppercase tracking-[0.2em] shadow-xl shadow-amber-500/20 hover:bg-amber-400 transition-all whitespace-nowrap"
            >
              Seed Sample Data
            </button>
          </div>
        </div>
      </div>

      <div className="space-y-10">
        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-xl font-bold text-zinc-100 mb-8 font-serif">Security</h3>
          <div className="space-y-8">
            <button className="w-full px-8 py-4 bg-zinc-800 text-zinc-100 rounded-2xl font-black text-[10px] uppercase tracking-widest border border-zinc-700 hover:bg-zinc-700 transition-all">Change Admin Password</button>
            <button className="w-full px-8 py-4 bg-zinc-800 text-zinc-100 rounded-2xl font-black text-[10px] uppercase tracking-widest border border-zinc-700 hover:bg-zinc-700 transition-all">Manage API Keys</button>
            <button className="w-full px-8 py-4 bg-zinc-800 text-zinc-100 rounded-2xl font-black text-[10px] uppercase tracking-widest border border-zinc-700 hover:bg-zinc-700 transition-all">Two-Factor Auth</button>
          </div>
        </div>

        <div className="bg-zinc-900/50 p-10 rounded-[3rem] border border-zinc-800 shadow-xl">
          <h3 className="text-xl font-bold text-zinc-100 mb-8 font-serif">System Info</h3>
          <div className="space-y-5">
            <div className="flex justify-between text-sm">
              <span className="text-zinc-500 font-medium">Version</span>
              <span className="text-zinc-100 font-bold">v2.4.0-stable</span>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-zinc-500 font-medium">Environment</span>
              <span className="text-primary-500 font-black uppercase tracking-widest text-[10px]">Production</span>
            </div>
            <div className="flex justify-between text-sm">
              <span className="text-zinc-500 font-medium">Last Deploy</span>
              <span className="text-zinc-100 font-bold">2 hours ago</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

interface ContactSubmission {
  id: string;
  full_name: string;
  email: string;
  nursery_name?: string | null;
  inquiry_type: string;
  message: string;
  status: 'new' | 'reviewed' | 'resolved';
  created_at: string;
}

function InquiriesTab({ showToast }: { showToast: (msg: string, type?: 'success' | 'error') => void }) {
  const [inquiries, setInquiries] = useState<ContactSubmission[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState<'all' | 'new' | 'reviewed' | 'resolved'>('all');

  const fetchInquiries = async () => {
    setLoading(true);
    try {
      const { data, error } = await supabase
        .from('contact_submissions')
        .select('*')
        .order('created_at', { ascending: false });

      if (error) throw error;
      setInquiries((data || []) as ContactSubmission[]);
    } catch (err: any) {
      showToast(err?.message || "Failed to load contact inquiries", "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchInquiries();
  }, []);

  const updateStatus = async (id: string, status: 'new' | 'reviewed' | 'resolved') => {
    try {
      const { error } = await supabase
        .from('contact_submissions')
        .update({ status, updated_at: new Date().toISOString() })
        .eq('id', id);

      if (error) throw error;
      setInquiries(prev => prev.map(item => (item.id === id ? { ...item, status } : item)));
      showToast(`Inquiry marked as ${status}`);
    } catch (err: any) {
      showToast(err?.message || "Failed to update inquiry status", "error");
    }
  };

  const deleteInquiry = async (id: string) => {
    try {
      const { error } = await supabase
        .from('contact_submissions')
        .delete()
        .eq('id', id);

      if (error) throw error;
      setInquiries(prev => prev.filter(item => item.id !== id));
      showToast("Inquiry deleted");
    } catch (err: any) {
      showToast(err?.message || "Failed to delete inquiry", "error");
    }
  };

  const filtered = inquiries.filter(item => {
    const matchesStatus = statusFilter === 'all' || item.status === statusFilter;
    const q = search.trim().toLowerCase();
    const matchesSearch =
      !q ||
      item.full_name.toLowerCase().includes(q) ||
      item.email.toLowerCase().includes(q) ||
      (item.nursery_name || '').toLowerCase().includes(q) ||
      item.message.toLowerCase().includes(q);
    return matchesStatus && matchesSearch;
  });

  const statusBadge = (status: ContactSubmission['status']) => {
    switch (status) {
      case 'new':
        return "bg-emerald-500/15 text-emerald-400 border-emerald-500/30";
      case 'reviewed':
        return "bg-amber-500/15 text-amber-400 border-amber-500/30";
      case 'resolved':
        return "bg-zinc-700/40 text-zinc-300 border-zinc-600/40";
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-zinc-900/50 p-6 sm:p-8 rounded-[2.5rem] border border-zinc-800 shadow-xl flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h3 className="text-2xl font-bold text-zinc-100 font-serif">Contact Form Entries</h3>
          <p className="text-zinc-400 text-sm mt-1">
            Review incoming demo, sales, support, and partnership inquiries from the public Contact page.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-zinc-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search name, email, nursery..."
              className="pl-10 pr-4 py-2.5 bg-zinc-950 border border-zinc-800 rounded-xl text-sm text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-primary-500"
            />
          </div>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as any)}
            className="px-4 py-2.5 bg-zinc-950 border border-zinc-800 rounded-xl text-sm text-zinc-100 focus:outline-none focus:border-primary-500"
          >
            <option value="all">All Statuses</option>
            <option value="new">New</option>
            <option value="reviewed">Reviewed</option>
            <option value="resolved">Resolved</option>
          </select>
          <button
            type="button"
            onClick={fetchInquiries}
            className="inline-flex items-center gap-2 px-4 py-2.5 bg-zinc-800 hover:bg-zinc-700 text-zinc-100 rounded-xl text-xs font-bold uppercase tracking-wider transition-all"
          >
            <RefreshCcw className="w-4 h-4" />
            Refresh
          </button>
        </div>
      </div>

      {loading ? (
        <div className="bg-zinc-900/50 p-12 rounded-[2.5rem] border border-zinc-800 text-center text-zinc-400">
          Loading contact submissions...
        </div>
      ) : filtered.length === 0 ? (
        <div className="bg-zinc-900/50 p-12 rounded-[2.5rem] border border-zinc-800 text-center">
          <MessageSquare className="w-10 h-10 text-zinc-600 mx-auto mb-3" />
          <p className="text-zinc-200 font-semibold">No contact entries found</p>
          <p className="text-zinc-500 text-sm mt-1">
            {inquiries.length === 0
              ? "Submissions from the public Contact page will appear here once submitted."
              : "Try clearing your search or status filter."}
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {filtered.map((item) => (
            <div
              key={item.id}
              className="bg-zinc-900/50 p-6 sm:p-8 rounded-[2rem] border border-zinc-800 hover:border-zinc-700 transition-all space-y-4"
            >
              <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-3">
                    <h4 className="text-lg font-bold text-zinc-100">{item.full_name}</h4>
                    <span className={cn("px-2.5 py-0.5 rounded-full text-[10px] font-black uppercase tracking-widest border", statusBadge(item.status))}>
                      {item.status}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-widest bg-zinc-800 text-zinc-300 border border-zinc-700">
                      {item.inquiry_type}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-400">
                    <span className="inline-flex items-center gap-1.5">
                      <Mail className="w-3.5 h-3.5 text-zinc-500" />
                      {item.email}
                    </span>
                    {item.nursery_name && (
                      <span className="inline-flex items-center gap-1.5">
                        <Building2 className="w-3.5 h-3.5 text-zinc-500" />
                        {item.nursery_name}
                      </span>
                    )}
                    <span className="inline-flex items-center gap-1.5">
                      <Clock className="w-3.5 h-3.5 text-zinc-500" />
                      {formatDate(item.created_at)}
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {item.status !== 'reviewed' && (
                    <button
                      type="button"
                      onClick={() => updateStatus(item.id, 'reviewed')}
                      className="px-3.5 py-2 bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/30 rounded-xl text-xs font-bold transition-all"
                    >
                      Mark Reviewed
                    </button>
                  )}
                  {item.status !== 'resolved' && (
                    <button
                      type="button"
                      onClick={() => updateStatus(item.id, 'resolved')}
                      className="px-3.5 py-2 bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 rounded-xl text-xs font-bold transition-all"
                    >
                      Resolve
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => deleteInquiry(item.id)}
                    className="p-2 bg-red-500/10 hover:bg-red-500/20 text-red-400 border border-red-500/20 rounded-xl transition-all"
                    title="Delete inquiry"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              </div>

              <p className="text-sm text-zinc-300 leading-relaxed whitespace-pre-wrap bg-zinc-950/60 p-4 rounded-2xl border border-zinc-800/80">
                {item.message}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
