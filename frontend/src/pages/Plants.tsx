import React, { useState, useEffect } from "react";
import { 
  Plus, 
  Search, 
  Filter, 
  MoreVertical, 
  QrCode, 
  History, 
  Camera,
  ChevronRight,
  Leaf,
  MapPin,
  Calendar,
  Tag,
  X,
  Save,
  ArrowUpDown,
  ChevronDown,
  Activity,
  Trash2,
  Zap,
  Sparkles,
  Loader2,
  AlertCircle,
  CheckCircle2,
  AlertTriangle,
  Edit
} from "lucide-react";
import { Plant, UserProfile, Zone, PlantVariety, AIAnalysis } from "../types";
import { cn, formatDate } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { QRCodeSVG } from "qrcode.react";
import { format } from "date-fns";
import { supabase } from "../lib/supabase";
import { runAIAnalysis, getPlantAnalysisHistory } from "../services/ai";

export default function Plants({ user }: { user: UserProfile }) {
  const [plants, setPlants] = useState<Plant[]>([]);
  const [zones, setZones] = useState<Zone[]>([]);
  const [varieties, setVarieties] = useState<PlantVariety[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [showAddModal, setShowAddModal] = useState(false);
  const [showEditModal, setShowEditModal] = useState(false);
  const [showTestQrModal, setShowTestQrModal] = useState(false);
  const [testQrType, setTestQrType] = useState<'available' | 'sold'>('available');
  const [selectedPlant, setSelectedPlant] = useState<Plant | null>(null);
  const [analyzingAI, setAnalyzingAI] = useState(false);
  const [latestAnalysis, setLatestAnalysis] = useState<AIAnalysis | null>(null);

  useEffect(() => {
    if (selectedPlant) {
      fetchLatestAnalysis(selectedPlant.id);
    } else {
      setLatestAnalysis(null);
    }
  }, [selectedPlant]);

  const fetchLatestAnalysis = async (plantId: string) => {
    const history = await getPlantAnalysisHistory(plantId);
    if (history.length > 0) {
      setLatestAnalysis(history[0]);
    }
  };

  const handleRunAIAnalysis = async () => {
    if (!selectedPlant) return;
    setAnalyzingAI(true);
    try {
      const res = await runAIAnalysis(selectedPlant, user.uid);
      if (res) {
        setLatestAnalysis(res);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setAnalyzingAI(false);
    }
  };
  const [saving, setSaving] = useState(false);
  const [viewMode, setViewMode] = useState<'individual' | 'variety'>('variety');
  const [toast, setToast] = useState<{ message: string; type: 'success' | 'error' } | null>(null);
  const [sortBy, setSortBy] = useState<string>("date");
  const [page, setPage] = useState(0);
  const [hasMore, setHasMore] = useState(true);
  const PAGE_SIZE = 12;

  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('desc');
  const [filterStatus, setFilterStatus] = useState<string>("all");
  const [filterStage, setFilterStage] = useState<string>("all");
  const [filterHealth, setFilterHealth] = useState<string>("all");
  const [filterPriceMin, setFilterPriceMin] = useState<number | "">("");
  const [filterPriceMax, setFilterPriceMax] = useState<number | "">("");

  const [newPlant, setNewPlant] = useState<Partial<Plant> & { quantity?: number }>({
    status: 'active',
    stage: 'seedling',
    health: 'healthy',
    varietyName: '',
    zoneName: '',
    plantedDate: new Date().toISOString().split('T')[0],
    quantity: 1,
    price: 0
  });

  const [editPlant, setEditPlant] = useState<Partial<Plant>>({});

  const showToast = (message: string, type: 'success' | 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3000);
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchQuery);
    }, 500);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  useEffect(() => {
    setPage(0);
    setPlants([]);
    setHasMore(true);
    fetchData(0, true);
  }, [debouncedSearch, filterStatus, filterStage, filterHealth, sortBy, sortOrder]);

  // Real-time updates subscription
  useEffect(() => {
    if (!user.nurseryId) return;

    const plantsChannel = supabase
      .channel(`plants_inventory_sync_${user.nurseryId}`)
      .on(
        'postgres_changes',
        {
          event: '*', // Listen to All changes (INSERT, UPDATE, DELETE)
          schema: 'public',
          table: 'plants',
          filter: `nursery_id=eq.${user.nurseryId}`
        },
        () => {
          // Robust refresh: Reset and re-fetch to ensure pagination and filters stay consistent
          setPage(0);
          setPlants([]);
          setHasMore(true);
          fetchData(0, true);
        }
      )
      .subscribe();

    return () => {
      supabase.removeChannel(plantsChannel);
    };
  }, [user.nurseryId]);

  const fetchData = async (pageNum: number = 0, isInitial: boolean = false) => {
    if (!user.nurseryId) return;
    if (isInitial) setLoading(true);
    else setLoadingMore(true);

    try {
      // Fetch Plants with pagination and filters
      let query = supabase.from('plants').select(`
        *,
        varieties:plant_varieties (name, category),
        zones (name, zone_type)
      `)
      .eq('nursery_id', user.nurseryId)
      .range(pageNum * PAGE_SIZE, (pageNum + 1) * PAGE_SIZE - 1);

      if (debouncedSearch) {
        query = query.or(`plant_code.ilike.%${debouncedSearch}%,nfc_uid.ilike.%${debouncedSearch}%,variety_name.ilike.%${debouncedSearch}%,plant_varieties(name).ilike.%${debouncedSearch}%`);
      }

      if (filterStatus !== 'all') query = query.eq('status', filterStatus);
      if (filterStage !== 'all') query = query.eq('stage', filterStage);
      if (filterHealth !== 'all') query = query.eq('current_health', filterHealth);

      // Sorting
      const sortCol = sortBy === 'date' ? 'planted_date' : 
                      sortBy === 'health' ? 'current_health' :
                      sortBy === 'stage' ? 'stage' :
                      sortBy === 'price' ? 'price' : 'created_at';
      
      query = query.order(sortCol, { ascending: sortOrder === 'asc' });

      const [plantsRes, zonesRes, varietiesRes] = await Promise.all([
        query,
        pageNum === 0 ? supabase.from('zones').select('*').eq('nursery_id', user.nurseryId) : Promise.resolve({ data: null }),
        pageNum === 0 ? supabase.from('plant_varieties').select('*') : Promise.resolve({ data: null })
      ]);
      
      if (plantsRes.data) {
        const newPlants = plantsRes.data.map(p => ({
          id: p.id,
          nurseryId: p.nursery_id,
          zoneId: p.zone_id,
          varietyId: p.variety_id,
          qrCode: p.qr_code,
          plantCode: p.plant_code,
          nfcUid: p.nfc_uid,
          status: p.status,
          stage: p.stage,
          plantedDate: p.planted_date,
          health: p.current_health,
          price: p.price,
          photoUrl: p.photo_url,
          varietyName: p.varieties?.name || p.variety_name,
          zoneName: p.zones?.name,
          source: p.source,
          parentPlantId: p.parent_plant_id,
          currentHeightCm: p.current_height_cm,
          expectedHarvestDate: p.expected_harvest_date,
          actualHarvestDate: p.actual_harvest_date,
          grade: p.grade,
          notes: p.notes,
          treeSize: p.tree_size,
          growthRate: p.growth_rate
        }));

        if (isInitial) {
          setPlants(newPlants);
        } else {
          setPlants(prev => [...prev, ...newPlants]);
        }

        setHasMore(plantsRes.data.length === PAGE_SIZE);
      }

      if (zonesRes?.data) {
        setZones(zonesRes.data.map(z => ({
          id: z.id,
          nurseryId: z.nursery_id,
          name: z.name,
          type: z.type,
          capacity: z.capacity,
          currentUsage: z.current_usage,
          status: z.status,
          description: z.description,
          createdAt: z.created_at,
          climateZone: z.climate_zone,
          soilType: z.soil_type
        })));
      }

      if (varietiesRes?.data) {
        setVarieties(varietiesRes.data.map(v => ({
          id: v.id,
          name: v.name,
          scientificName: v.scientific_name,
          category: v.category,
          description: v.description,
          imageUrl: v.image_url,
          averageGrowthDays: v.average_growth_days,
          idealTempMin: v.ideal_temp_min,
          idealTempMax: v.ideal_temp_max,
          createdAt: v.created_at
        })));
      }

    } catch (error) {
      console.error('Error fetching plants data:', error);
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  };

  const handleLoadMore = () => {
    const nextPage = page + 1;
    setPage(nextPage);
    fetchData(nextPage);
  };

  const handleAddPlant = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user.nurseryId) {
      showToast("You must be associated with a nursery to add plants.", "error");
      return;
    }

    setSaving(true);
    console.log('Starting handleAddPlant with user:', user);
    console.log('New plant data:', newPlant);
    
    try {
      // Find or create variety
      let varietyId = '';
      if (newPlant.varietyName) {
        const existingVariety = varieties.find(v => v.name.toLowerCase() === newPlant.varietyName?.toLowerCase());
        if (existingVariety) {
          varietyId = existingVariety.id;
        } else {
          // Create new variety
          const { data: newV, error: vErr } = await supabase
            .from('plant_varieties')
            .insert({ name: newPlant.varietyName, category: 'General' })
            .select()
            .single();
          if (!vErr && newV) varietyId = newV.id;
        }
      }

      // Find or create zone
      let zoneId = '';
      if (newPlant.zoneName) {
        const existingZone = zones.find(z => z.name.toLowerCase() === newPlant.zoneName?.toLowerCase());
        if (existingZone) {
          zoneId = existingZone.id;
        } else {
          // Create new zone
          const { data: newZ, error: zErr } = await supabase
            .from('zones')
            .insert({ name: newPlant.zoneName, nursery_id: user.nurseryId, type: 'open_field', capacity: 1000 })
            .select()
            .single();
          if (!zErr && newZ) zoneId = newZ.id;
        }
      }

      const quantity = newPlant.quantity || 1;
      const plantsToInsert = [];
      
      for (let i = 0; i < quantity; i++) {
        const qrCode = Math.random().toString(36).substring(2, 15);
        const plantCode = `PIQ-${Math.random().toString(36).substring(2, 6).toUpperCase()}-${i+1}`;
        
        plantsToInsert.push({
          nursery_id: user.nurseryId,
          variety_id: varietyId || null,
          zone_id: zoneId || null,
          qr_code: qrCode,
          plant_code: plantCode,
          status: (newPlant.status || 'active').toLowerCase(),
          stage: (newPlant.stage || 'seedling').toLowerCase(),
          planted_date: newPlant.plantedDate,
          current_health: (newPlant.health || 'healthy').toLowerCase(),
          price: newPlant.price || 0,
          tree_size: newPlant.treeSize || 'small',
          growth_rate: newPlant.growthRate || 'normal',
          created_at: new Date().toISOString()
        });
      }
      
      console.log('Attempting to insert plants:', plantsToInsert);
      const { data, error } = await supabase
        .from('plants')
        .insert(plantsToInsert)
        .select();

      if (error) {
        console.error('Supabase insert error:', error);
        throw error;
      }

      console.log('Successfully inserted plants:', data);
      
      // Trigger automatic AI analysis for the first plant in the batch as a background task
      if (data && data.length > 0) {
        const firstPlant = data[0];
        const mappedPlant: Plant = {
          id: firstPlant.id,
          nurseryId: firstPlant.nursery_id,
          varietyId: firstPlant.variety_id,
          qrCode: firstPlant.qr_code,
          plantCode: firstPlant.plant_code,
          status: firstPlant.status,
          stage: firstPlant.stage,
          plantedDate: firstPlant.planted_date,
          health: firstPlant.current_health,
          price: firstPlant.price,
          varietyName: newPlant.varietyName,
          treeSize: firstPlant.tree_size,
          growthRate: firstPlant.growth_rate
        };
        runAIAnalysis(mappedPlant, user.uid).catch(err => console.error('Auto AI Analysis Error:', err));
      }
      
      fetchData();
      setShowAddModal(false);
      setNewPlant({
        status: 'active',
        stage: 'seedling',
        health: 'healthy',
        varietyName: '',
        zoneName: '',
        plantedDate: new Date().toISOString().split('T')[0],
        quantity: 1,
        price: 0
      });
      showToast(`${quantity} plant${quantity > 1 ? 's' : ''} added successfully!`, "success");
    } catch (error: any) {
      console.error('Error adding plant:', error);
      showToast(error.message || "Failed to add plant.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleUpdatePlant = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPlant || !user.nurseryId) return;
    
    setSaving(true);
    try {
      // Find or create variety
      let varietyId = selectedPlant.varietyId;
      if (editPlant.varietyName && editPlant.varietyName !== selectedPlant.varietyName) {
        const { data: newV } = await supabase
          .from('plant_varieties')
          .insert({ name: editPlant.varietyName, category: 'General' })
          .select()
          .single();
        if (newV) varietyId = newV.id;
      }

      const { error } = await supabase
        .from('plants')
        .update({
          variety_id: varietyId,
          status: editPlant.status,
          stage: editPlant.stage,
          current_health: editPlant.health,
          price: editPlant.price,
          planted_date: editPlant.plantedDate,
          tree_size: editPlant.treeSize,
          growth_rate: editPlant.growthRate,
          notes: editPlant.notes
        })
        .eq('id', selectedPlant.id);

      if (error) throw error;
      
      showToast("Plant updated successfully", "success");
      setShowEditModal(false);
      fetchData();
      setSelectedPlant(null);
    } catch (error: any) {
      showToast(error.message || "Failed to update plant", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDeletePlant = async (id: string) => {
    if (!confirm("Are you sure you want to delete this plant? All associated lifecycle history and AI records will be permanently removed.")) return;
    
    try {
      setSaving(true);
      // Delete child records first to satisfy foreign key constraints
      await supabase.from('actions').delete().eq('plant_id', id);
      await supabase.from('ai_analyses').delete().eq('plant_id', id);
      
      const { error } = await supabase
        .from('plants')
        .delete()
        .eq('id', id);
      
      if (error) throw error;
      fetchData();
      showToast("Plant and all history deleted successfully", "success");
      setSelectedPlant(null);
    } catch (error: any) {
      showToast(error.message || "Failed to delete plant", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleClearAllPlants = async () => {
    if (!confirm("Are you sure you want to delete ALL plants in this nursery? This will also wipe all activity logs and AI history. This action cannot be undone.")) return;
    
    try {
      setSaving(true);
      // Delete child records first
      await supabase.from('actions').delete().eq('nursery_id', user.nurseryId);
      await supabase.from('ai_analyses').delete().eq('nursery_id', user.nurseryId);
      
      const { error } = await supabase
        .from('plants')
        .delete()
        .eq('nursery_id', user.nurseryId);
      
      if (error) throw error;
      fetchData();
      showToast("All plants and history cleared successfully", "success");
    } catch (error: any) {
      showToast(error.message || "Failed to clear plants", "error");
    } finally {
      setSaving(false);
    }
  };

  const varietySummaries = plants.reduce((acc, plant) => {
    const varietyName = plant.varietyName || "Unknown Variety";
    if (!acc[varietyName]) {
      acc[varietyName] = {
        name: varietyName,
        count: 0,
        stage: plant.stage,
        health: plant.health,
        photoUrl: plant.photoUrl,
        plants: []
      };
    }
    acc[varietyName].count++;
    acc[varietyName].plants.push(plant);
    return acc;
  }, {} as Record<string, { name: string; count: number; stage: string; health: string; photoUrl?: string; plants: Plant[] }>);

  const summaries = Object.values(varietySummaries);

  const getZoneName = (zoneId?: string) => {
    return zones.find(z => z.id === zoneId)?.name || "Unassigned";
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
            <Activity className="w-5 h-5" />
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <h2 className="text-3xl md:text-4xl font-bold text-zinc-900 font-serif">Plant Inventory</h2>
          <p className="text-zinc-500 mt-2 font-medium">Manage and track your walnut saplings.</p>
        </div>
        <div className="flex items-center gap-4">
          <button 
            onClick={() => setShowTestQrModal(true)}
            className="px-6 py-3 bg-white border border-zinc-200 text-zinc-600 rounded-2xl font-bold hover:bg-zinc-50 transition-all flex items-center gap-2 shadow-sm"
          >
            <QrCode className="w-5 h-5" />
            Test QR
          </button>
          <button 
            onClick={() => setShowAddModal(true)}
            className="btn-premium bg-primary-600 text-white flex items-center justify-center gap-3 px-8 shadow-xl shadow-primary-600/20"
          >
            <Plus className="w-5 h-5" />
            Add New Plant
          </button>
        </div>
      </div>

      {/* Filters & Search */}
      <div className="bg-white p-6 rounded-[2.5rem] border border-zinc-100 shadow-sm card-shadow space-y-6">
        <div className="flex flex-col md:flex-row gap-5">
          <div className="flex-1 relative">
            <Search className="w-5 h-5 absolute left-5 top-1/2 -translate-y-1/2 text-zinc-400" />
            <input 
              type="text" 
              placeholder="Search by ID or variety..." 
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="input-premium pl-14 w-full"
            />
          </div>
          <div className="flex gap-3">
            <div className="relative group">
              <input 
                type="text"
                list="sort-by-list"
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value)}
                className="pl-12 pr-10 py-4 bg-zinc-50 hover:bg-zinc-100 rounded-2xl text-zinc-600 font-bold text-xs transition-all uppercase tracking-widest cursor-pointer border-none focus:ring-2 focus:ring-primary-500 w-48"
                placeholder="Sort by..."
              />
              <datalist id="sort-by-list">
                <option value="date">Planted Date</option>
                <option value="health">Health Status</option>
                <option value="stage">Growth Stage</option>
                <option value="price">Price</option>
              </datalist>
              <ArrowUpDown className="w-4 h-4 text-primary-600 absolute left-5 top-1/2 -translate-y-1/2 pointer-events-none" />
            </div>
            <button
              onClick={() => setSortOrder(prev => prev === 'asc' ? 'desc' : 'asc')}
              className="p-4 bg-zinc-50 hover:bg-zinc-100 rounded-2xl text-primary-600 transition-all"
              title={sortOrder === 'asc' ? "Sort Ascending" : "Sort Descending"}
            >
              <ArrowUpDown className={cn("w-5 h-5 transition-transform", sortOrder === 'desc' && "rotate-180")} />
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 pt-4 border-t border-zinc-50">
          <div className="flex items-center gap-2 mr-2">
            <Filter className="w-4 h-4 text-zinc-400" />
            <span className="text-[10px] font-black text-zinc-400 uppercase tracking-widest">Filters:</span>
          </div>
          
          <div className="flex gap-2">
            <input 
              type="text"
              list="filter-status-list"
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
              className="px-4 py-2 bg-zinc-50 hover:bg-zinc-100 rounded-xl text-zinc-600 font-bold text-[10px] transition-all uppercase tracking-widest border-none focus:ring-2 focus:ring-primary-500 w-32"
              placeholder="Status..."
            />
            <datalist id="filter-status-list">
              <option value="all">All Status</option>
              <option value="active">Active</option>
              <option value="sold">Sold</option>
              <option value="dead">Dead</option>
            </datalist>

            <input 
              type="text"
              list="filter-stage-list"
              value={filterStage}
              onChange={(e) => setFilterStage(e.target.value)}
              className="px-4 py-2 bg-zinc-50 hover:bg-zinc-100 rounded-xl text-zinc-600 font-bold text-[10px] transition-all uppercase tracking-widest border-none focus:ring-2 focus:ring-primary-500 w-32"
              placeholder="Stage..."
            />
            <datalist id="filter-stage-list">
              <option value="all">All Stages</option>
              <option value="seedling">Seedling</option>
              <option value="vegetative">Vegetative</option>
              <option value="grafted">Grafted</option>
              <option value="flowering">Flowering</option>
              <option value="fruiting">Fruiting</option>
            </datalist>

            <input 
              type="text"
              list="filter-health-list"
              value={filterHealth}
              onChange={(e) => setFilterHealth(e.target.value)}
              className="px-4 py-2 bg-zinc-50 hover:bg-zinc-100 rounded-xl text-zinc-600 font-bold text-[10px] transition-all uppercase tracking-widest border-none focus:ring-2 focus:ring-primary-500 w-32"
              placeholder="Health..."
            />
            <datalist id="filter-health-list">
              <option value="all">All Health</option>
              <option value="healthy">Healthy</option>
              <option value="stressed">Stressed</option>
              <option value="diseased">Diseased</option>
            </datalist>
          </div>

          <div className="flex items-center gap-3 bg-zinc-50 px-4 py-1.5 rounded-xl border border-zinc-100">
            <span className="text-[10px] font-black text-zinc-400 uppercase tracking-widest">Price:</span>
            <input 
              type="number" 
              placeholder="Min"
              value={filterPriceMin}
              onChange={(e) => setFilterPriceMin(e.target.value === "" ? "" : Number(e.target.value))}
              className="w-16 bg-transparent border-none text-[10px] font-bold focus:ring-0 p-0"
            />
            <span className="text-zinc-300">-</span>
            <input 
              type="number" 
              placeholder="Max"
              value={filterPriceMax}
              onChange={(e) => setFilterPriceMax(e.target.value === "" ? "" : Number(e.target.value))}
              className="w-16 bg-transparent border-none text-[10px] font-bold focus:ring-0 p-0"
            />
          </div>

          {searchQuery || filterStatus !== "all" || filterStage !== "all" || filterHealth !== "all" || filterPriceMin !== "" || filterPriceMax !== "" ? (
            <button 
              onClick={() => {
                setFilterStatus("all");
                setFilterStage("all");
                setFilterHealth("all");
                setSearchQuery("");
                setFilterPriceMin("");
                setFilterPriceMax("");
              }}
              className="px-4 py-2 text-red-500 font-bold text-[10px] uppercase tracking-widest hover:bg-red-50 rounded-xl transition-all"
            >
              Reset
            </button>
          ) : (
            <button 
              onClick={handleClearAllPlants}
              className="px-4 py-2 text-red-500 font-bold text-[10px] uppercase tracking-widest hover:bg-red-50 rounded-xl transition-all"
            >
              Clear All Data
            </button>
          )}
        </div>
      </div>

      {/* View Mode Toggle */}
      <div className="flex items-center gap-4 mb-8">
        <button 
          onClick={() => setViewMode('variety')}
          className={cn(
            "px-6 py-2 rounded-xl font-bold text-sm transition-all",
            viewMode === 'variety' ? "bg-primary-600 text-white shadow-lg" : "bg-white text-zinc-500 border border-zinc-100"
          )}
        >
          By Variety
        </button>
        <button 
          onClick={() => setViewMode('individual')}
          className={cn(
            "px-6 py-2 rounded-xl font-bold text-sm transition-all",
            viewMode === 'individual' ? "bg-primary-600 text-white shadow-lg" : "bg-white text-zinc-500 border border-zinc-100"
          )}
        >
          Individual Plants
        </button>
      </div>

      {/* Plant Grid */}
      <div className="space-y-8">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
          <AnimatePresence>
            {viewMode === 'variety' ? (
              summaries.map((summary, i) => (
                <motion.div
                  key={summary.name}
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.9 }}
                  transition={{ delay: i * 0.05 }}
                  onClick={() => {
                    setSelectedPlant(summary.plants[0]);
                  }}
                  className="bg-white rounded-[3rem] border border-zinc-100 shadow-sm overflow-hidden hover:shadow-2xl hover:shadow-zinc-200/50 transition-all cursor-pointer group card-shadow"
                >
                  <div className="relative h-56 bg-zinc-100 overflow-hidden">
                    {summary.photoUrl ? (
                      <img src={summary.photoUrl} alt={summary.name} className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-700" />
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-zinc-200">
                        <Leaf className="w-20 h-20" />
                      </div>
                    )}
                    <div className="absolute top-6 left-6">
                      <span className="px-4 py-1.5 rounded-full text-[10px] font-black uppercase tracking-[0.2em] shadow-lg backdrop-blur-md border border-white/20 bg-primary-600 text-white">
                        {summary.count} Plants
                      </span>
                    </div>
                  </div>

                  <div className="p-8">
                    <div className="flex items-center justify-between mb-3">
                      <h3 className="text-xl font-bold text-zinc-900 font-serif group-hover:text-primary-600 transition-colors">{summary.name}</h3>
                      <span className="text-primary-600 font-black text-[10px] uppercase tracking-widest bg-primary-50 px-3 py-1 rounded-lg">{summary.stage}</span>
                    </div>
                    <p className="text-zinc-500 text-sm font-bold mb-6">Health: <span className="text-emerald-600">{summary.health}</span></p>
                    
                    <div className="pt-6 border-t border-zinc-50 flex items-center justify-between">
                      <div className="flex items-center gap-3 text-zinc-400">
                        <Zap className="w-4 h-4 text-primary-600" />
                        <span className="text-xs font-bold uppercase tracking-wider">Active Variety</span>
                      </div>
                      <button 
                        onClick={(e) => {
                          e.stopPropagation();
                          setSearchQuery(summary.name);
                          setViewMode('individual');
                        }}
                        className="text-primary-600 text-xs font-bold uppercase tracking-widest hover:underline"
                      >
                        View All
                      </button>
                    </div>
                  </div>
                </motion.div>
              ))
            ) : (
              plants.map((plant, i) => (
                <motion.div
                  key={plant.id}
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.9 }}
                  transition={{ delay: i * 0.05 }}
                  onClick={() => setSelectedPlant(plant)}
                  className="bg-white rounded-[3rem] border border-zinc-100 shadow-sm overflow-hidden hover:shadow-2xl hover:shadow-zinc-200/50 transition-all cursor-pointer group card-shadow"
                >
                  <div className="relative h-56 bg-zinc-100 overflow-hidden">
                    {plant.photoUrl ? (
                      <img src={plant.photoUrl} alt={plant.plantCode} className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-700" />
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-zinc-200">
                        <Leaf className="w-20 h-20" />
                      </div>
                    )}
                    <div className="absolute top-6 left-6">
                      <span className={cn(
                        "px-4 py-1.5 rounded-full text-[10px] font-black uppercase tracking-[0.2em] shadow-lg backdrop-blur-md border border-white/20",
                        plant.status === "active" ? "bg-primary-500/90 text-white" : "bg-red-500/90 text-white"
                      )}>
                        {plant.status}
                      </span>
                    </div>
                    <div className="absolute top-6 right-6">
                      <button 
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedPlant(plant);
                        }}
                        className="p-3 bg-white/90 backdrop-blur-md rounded-2xl text-zinc-600 shadow-lg hover:bg-white transition-all hover:scale-110 active:scale-95"
                      >
                        <QrCode className="w-5 h-5" />
                      </button>
                    </div>
                  </div>

                  <div className="p-8">
                    <div className="flex items-center justify-between mb-3">
                      <h3 className="text-xl font-bold text-zinc-900 font-serif group-hover:text-primary-600 transition-colors">{plant.plantCode}</h3>
                      <span className="text-primary-600 font-black text-[10px] uppercase tracking-widest bg-primary-50 px-3 py-1 rounded-lg">{plant.stage}</span>
                    </div>
                    <p className="text-zinc-500 text-sm font-bold mb-6">{plant.varietyName || "Suneel S1 Walnut"}</p>
                    
                    <div className="grid grid-cols-2 gap-6 pt-6 border-t border-zinc-50">
                      <div className="flex items-center gap-3 text-zinc-400">
                        <Calendar className="w-4 h-4 text-primary-600" />
                        <span className="text-xs font-bold uppercase tracking-wider">{formatDate(plant.plantedDate)}</span>
                      </div>
                      <div className="flex items-center gap-3 text-zinc-400">
                        <MapPin className="w-4 h-4 text-primary-600" />
                        <span className="text-xs font-bold uppercase tracking-wider truncate">{getZoneName(plant.zoneId)}</span>
                      </div>
                    </div>
                  </div>
                </motion.div>
              ))
            )}
          </AnimatePresence>
        </div>

        {hasMore && viewMode === 'individual' && (
          <div className="flex justify-center pt-8">
            <button
              onClick={handleLoadMore}
              disabled={loadingMore}
              className="px-10 py-4 bg-white border border-zinc-200 text-zinc-600 rounded-2xl font-bold hover:bg-zinc-50 transition-all flex items-center gap-3 shadow-sm disabled:opacity-50"
            >
              {loadingMore ? (
                <div className="w-5 h-5 border-2 border-primary-600 border-t-transparent rounded-full animate-spin" />
              ) : (
                <>
                  <ChevronDown className="w-5 h-5" />
                  Load More Plants
                </>
              )}
            </button>
          </div>
        )}
      </div>

      {/* Add Plant Modal */}
      <AnimatePresence>
        {showAddModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-zinc-900/60 backdrop-blur-md">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-white rounded-[3rem] w-full max-w-2xl shadow-2xl overflow-hidden border border-zinc-100 flex flex-col max-h-[90vh]"
            >
              <div className="p-6 md:p-10 border-b border-zinc-100 flex justify-between items-center bg-zinc-50/50 shrink-0">
                <div>
                  <h3 className="text-2xl font-bold text-zinc-900 font-serif">Add New Plant</h3>
                  <p className="text-sm text-zinc-400 font-medium mt-1">Register a new sapling to your inventory.</p>
                </div>
                <button 
                  onClick={() => setShowAddModal(false)}
                  className="p-3 hover:bg-zinc-200 rounded-2xl transition-all hover:rotate-90"
                >
                  <X className="w-6 h-6 text-zinc-400" />
                </button>
              </div>
              
              <div className="overflow-y-auto p-6 md:p-10">
                <form onSubmit={handleAddPlant} className="space-y-8">
                  {/* Basic Info */}
                  <div className="space-y-6">
                    <h4 className="text-sm font-bold text-zinc-900 uppercase tracking-widest border-b border-zinc-100 pb-2">Basic Info</h4>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Variety</label>
                        <input 
                          type="text"
                          list="varieties-list"
                          placeholder="Type variety name..."
                          value={newPlant.varietyName || ""}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, varietyName: e.target.value }))}
                          className="input-premium w-full"
                          required
                        />
                        <datalist id="varieties-list">
                          {varieties.map(v => (
                            <option key={v.id} value={v.name} />
                          ))}
                        </datalist>
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Number of Plants</label>
                        <input 
                          type="number"
                          min="1"
                          max="100"
                          value={newPlant.quantity || 1}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, quantity: Number(e.target.value) }))}
                          className="input-premium w-full"
                          required
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Price (₹)</label>
                        <input 
                          type="number"
                          placeholder="0.00"
                          value={newPlant.price || ""}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, price: Number(e.target.value) }))}
                          className="input-premium w-full"
                        />
                      </div>
                    </div>
                  </div>

                  {/* Plant Details */}
                  <div className="space-y-6">
                    <h4 className="text-sm font-bold text-zinc-900 uppercase tracking-widest border-b border-zinc-100 pb-2">Plant Details</h4>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Zone / Block</label>
                        <input 
                          type="text"
                          list="zones-list"
                          placeholder="Type zone name..."
                          value={newPlant.zoneName || ""}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, zoneName: e.target.value }))}
                          className="input-premium w-full"
                          required
                        />
                        <datalist id="zones-list">
                          {zones.map(z => (
                            <option key={z.id} value={z.name} />
                          ))}
                        </datalist>
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Current Stage</label>
                        <select 
                          value={newPlant.stage || "seedling"}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, stage: e.target.value as any }))}
                          className="input-premium w-full"
                        >
                          <option value="seedling">Seedling</option>
                          <option value="vegetative">Vegetative</option>
                          <option value="grafted">Grafted</option>
                          <option value="flowering">Flowering</option>
                          <option value="fruiting">Fruiting</option>
                        </select>
                      </div>
                    </div>
                  </div>

                  {/* Health & Status */}
                  <div className="space-y-6">
                    <h4 className="text-sm font-bold text-zinc-900 uppercase tracking-widest border-b border-zinc-100 pb-2">Health & Status</h4>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Status</label>
                        <select 
                          value={newPlant.status || "active"}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, status: e.target.value as any }))}
                          className="input-premium w-full"
                        >
                          <option value="active">Active</option>
                          <option value="sold">Sold</option>
                          <option value="dead">Dead</option>
                          <option value="transferred">Transferred</option>
                        </select>
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Health Status</label>
                        <select 
                          value={newPlant.health || "healthy"}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, health: e.target.value as any }))}
                          className="input-premium w-full"
                        >
                          <option value="healthy">Healthy</option>
                          <option value="stressed">Stressed</option>
                          <option value="diseased">Diseased</option>
                        </select>
                      </div>
                      <div className="space-y-2 md:col-span-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Planted Date</label>
                        <input 
                          type="date" 
                          value={newPlant.plantedDate || ""}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, plantedDate: e.target.value }))}
                          className="input-premium w-full"
                          required
                        />
                      </div>
                    </div>
                  </div>

                  {/* AI Context */}
                  <div className="space-y-6">
                    <h4 className="text-sm font-bold text-zinc-900 uppercase tracking-widest border-b border-zinc-100 pb-2">AI Context (Optional)</h4>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Tree Size</label>
                        <select 
                          value={newPlant.treeSize || "small"}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, treeSize: e.target.value as any }))}
                          className="input-premium w-full"
                        >
                          <option value="small">Small (Seedling/Sapling)</option>
                          <option value="medium">Medium (Young Tree)</option>
                          <option value="large">Large (Mature Tree)</option>
                        </select>
                      </div>
                      <div className="space-y-2">
                        <label className="block text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em] ml-1">Growth Rate</label>
                        <select 
                          value={newPlant.growthRate || "normal"}
                          onChange={(e) => setNewPlant(prev => ({ ...prev, growthRate: e.target.value as any }))}
                          className="input-premium w-full"
                        >
                          <option value="slow">Slow</option>
                          <option value="normal">Normal</option>
                          <option value="fast">Fast</option>
                        </select>
                      </div>
                    </div>
                  </div>

                  <div className="sticky bottom-0 pt-6 pb-2 bg-white border-t border-zinc-100 flex gap-4 mt-8">
                    <button
                      type="button"
                      onClick={() => setShowAddModal(false)}
                      className="btn-premium bg-zinc-100 text-zinc-600 flex-1"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={saving}
                      className="btn-premium bg-primary-600 text-white flex-1 shadow-xl shadow-primary-600/20"
                    >
                      {saving ? "Saving..." : (
                        <>
                          <Save className="w-5 h-5" />
                          Add Plant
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

      {/* Plant Detail Modal */}
      {selectedPlant && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-zinc-900/80 backdrop-blur-md">
          <motion.div 
            initial={{ opacity: 0, scale: 0.95, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            className="bg-white w-full max-w-5xl rounded-[3rem] md:rounded-[4rem] overflow-hidden shadow-2xl flex flex-col md:flex-row max-h-[90vh] border border-zinc-100"
          >
            <div className="md:w-1/2 bg-zinc-100 relative shrink-0 h-48 md:h-auto">
              {selectedPlant.photoUrl ? (
                <img src={selectedPlant.photoUrl} className="w-full h-full object-cover" />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-zinc-200">
                  <Leaf className="w-24 h-24 md:w-40 md:h-40" />
                </div>
              )}
              <button 
                onClick={() => setSelectedPlant(null)}
                className="absolute top-4 left-4 md:top-8 md:left-8 p-3 md:p-4 bg-white/90 backdrop-blur-md rounded-2xl md:rounded-[2rem] shadow-xl text-zinc-600 hover:bg-white transition-all hover:-translate-x-1"
              >
                <ChevronRight className="w-5 h-5 md:w-6 md:h-6 rotate-180" />
              </button>
            </div>

            <div className="md:w-1/2 p-6 md:p-12 lg:p-16 overflow-y-auto">
              <div className="flex items-start justify-between mb-8 md:mb-10">
                <div>
                  <h2 className="text-3xl md:text-4xl font-bold text-zinc-900 font-serif">{selectedPlant.plantCode}</h2>
                  <p className="text-primary-600 font-black uppercase tracking-[0.3em] text-[10px] mt-2 md:mt-3 bg-primary-50 inline-block px-3 py-1 md:px-4 md:py-1.5 rounded-full">{selectedPlant.varietyName || "Suneel S1 Walnut"}</p>
                </div>
                <div className="p-3 md:p-5 bg-zinc-50 rounded-2xl md:rounded-[2.5rem] border border-zinc-100 shadow-sm shrink-0">
                  <QRCodeSVG value={`${window.location.origin}/plant/${selectedPlant.id}`} size={60} className="md:w-[80px] md:h-[80px]" />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-6 md:gap-10 mb-8 md:mb-12">
                <div className="space-y-1 md:space-y-2">
                  <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Status</p>
                  <p className="text-base md:text-lg font-bold text-zinc-800 capitalize">{selectedPlant.status}</p>
                </div>
                <div className="space-y-1 md:space-y-2">
                  <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Current Stage</p>
                  <p className="text-base md:text-lg font-bold text-zinc-800 capitalize">{selectedPlant.stage}</p>
                </div>
                <div className="space-y-1 md:space-y-2">
                  <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Planted Date</p>
                  <p className="text-base md:text-lg font-bold text-zinc-800">{formatDate(selectedPlant.plantedDate)}</p>
                </div>
                <div className="space-y-1 md:space-y-2">
                  <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Zone</p>
                  <p className="text-base md:text-lg font-bold text-zinc-800">{getZoneName(selectedPlant.zoneId)}</p>
                </div>
                <div className="space-y-1 md:space-y-2">
                  <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Health Status</p>
                  <p className="text-base md:text-lg font-bold text-primary-600 capitalize">{selectedPlant.health}</p>
                </div>
                {selectedPlant.treeSize && (
                  <div className="space-y-1 md:space-y-2">
                    <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Tree Size</p>
                    <p className="text-base md:text-lg font-bold text-zinc-800 capitalize">{selectedPlant.treeSize}</p>
                  </div>
                )}
                {selectedPlant.growthRate && (
                  <div className="space-y-1 md:space-y-2">
                    <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.2em]">Growth Rate</p>
                    <p className="text-base md:text-lg font-bold text-zinc-800 capitalize">{selectedPlant.growthRate}</p>
                  </div>
                )}
              </div>

              {latestAnalysis && (
                <div className="mb-8 p-6 bg-emerald-50/50 rounded-3xl border border-emerald-100/50 space-y-4">
                  <div className="flex items-center justify-between">
                    <h4 className="text-xs font-black text-emerald-700 uppercase tracking-widest flex items-center gap-2">
                      <Sparkles className="w-3 h-3" /> Latest AI Insight
                    </h4>
                    <span className="text-[10px] text-emerald-600 font-bold">
                      {format(new Date(latestAnalysis.createdAt), 'MMM d, h:mm a')}
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    <div className={cn(
                      "px-3 py-1 rounded-lg text-[10px] font-bold uppercase flex items-center gap-1.5",
                      latestAnalysis.healthStatus === 'Healthy' ? "bg-emerald-100 text-emerald-700" :
                      latestAnalysis.healthStatus === 'Warning' ? "bg-amber-100 text-amber-700" :
                      "bg-red-100 text-red-700"
                    )}>
                      {latestAnalysis.healthStatus === 'Healthy' ? <CheckCircle2 className="w-3 h-3" /> : 
                       latestAnalysis.healthStatus === 'Warning' ? <AlertTriangle className="w-3 h-3" /> : 
                       <AlertCircle className="w-3 h-3" />}
                      {latestAnalysis.healthStatus}
                    </div>
                    <p className="text-xs font-bold text-stone-700">{latestAnalysis.detectedIssues}</p>
                  </div>
                  <p className="text-xs text-stone-600 italic line-clamp-2">"{latestAnalysis.recommendations}"</p>
                </div>
              )}

              <div className="space-y-3 md:space-y-5">
                <button 
                  onClick={handleRunAIAnalysis}
                  disabled={analyzingAI}
                  className="w-full py-4 md:py-5 bg-emerald-600 text-white rounded-2xl md:rounded-[2rem] font-bold shadow-xl shadow-emerald-600/20 hover:bg-emerald-700 transition-all flex items-center justify-center gap-3 text-xs md:text-sm uppercase tracking-widest disabled:opacity-50"
                >
                  {analyzingAI ? (
                    <Loader2 className="w-4 h-4 md:w-5 md:h-5 animate-spin" />
                  ) : (
                    <Sparkles className="w-4 h-4 md:w-5 md:h-5" />
                  )}
                  Run AI Analysis
                </button>
                <button 
                  onClick={() => {
                    setEditPlant({ ...selectedPlant });
                    setShowEditModal(true);
                  }}
                  className="w-full py-4 md:py-5 bg-zinc-900 text-white rounded-2xl md:rounded-[2rem] font-bold shadow-xl shadow-zinc-900/20 hover:bg-black transition-all flex items-center justify-center gap-3 text-xs md:text-sm uppercase tracking-widest"
                >
                  <Edit className="w-4 h-4 md:w-5 md:h-5" />
                  Edit Plant Details
                </button>
                <button 
                  onClick={() => handleDeletePlant(selectedPlant.id)}
                  className="w-full py-4 md:py-5 bg-red-600 text-white rounded-2xl md:rounded-[2rem] font-bold shadow-xl shadow-red-600/20 hover:bg-red-700 transition-all flex items-center justify-center gap-3 text-xs md:text-sm uppercase tracking-widest"
                >
                  <Trash2 className="w-4 h-4 md:w-5 md:h-5" />
                  Delete Plant
                </button>
                <button className="w-full py-4 md:py-5 bg-primary-600 text-white rounded-2xl md:rounded-[2rem] font-bold shadow-xl shadow-primary-600/20 hover:bg-primary-700 transition-all flex items-center justify-center gap-3 text-xs md:text-sm uppercase tracking-widest">
                  <Camera className="w-4 h-4 md:w-5 md:h-5" />
                  Update Progress Photo
                </button>
                <button className="w-full py-4 md:py-5 bg-zinc-900 text-white rounded-2xl md:rounded-[2rem] font-bold shadow-xl shadow-zinc-900/20 hover:bg-zinc-800 transition-all flex items-center justify-center gap-3 text-xs md:text-sm uppercase tracking-widest">
                  <History className="w-4 h-4 md:w-5 md:h-5" />
                  View Timeline
                </button>
              </div>
            </div>
          </motion.div>
        </div>
      )}
      {/* Edit Plant Modal */}
      <AnimatePresence>
        {showEditModal && (
          <div className="fixed inset-0 z-[60] flex items-center justify-center p-4 bg-zinc-900/60 backdrop-blur-md">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-white rounded-[3rem] w-full max-w-2xl shadow-2xl overflow-hidden border border-zinc-100 flex flex-col max-h-[90vh]"
            >
              <div className="p-10 border-b border-zinc-100 flex justify-between items-center bg-zinc-50/50">
                <div>
                  <h3 className="text-2xl font-bold text-zinc-900 font-serif">Edit Plant</h3>
                  <p className="text-sm text-zinc-400 font-medium mt-1">Update details for {selectedPlant?.plantCode}</p>
                </div>
                <button onClick={() => setShowEditModal(false)} className="p-3 hover:bg-zinc-200 rounded-2xl transition-all"><X className="w-6 h-6 text-zinc-400" /></button>
              </div>
              
              <div className="overflow-y-auto p-10">
                <form onSubmit={handleUpdatePlant} className="space-y-8">
                  <div className="grid grid-cols-2 gap-6">
                    <div className="space-y-2">
                      <label className="text-[10px] font-black text-zinc-400 uppercase tracking-widest ml-1">Variety</label>
                      <input 
                        type="text" value={editPlant.varietyName || ""} 
                        onChange={e => setEditPlant(p => ({...p, varietyName: e.target.value}))}
                        className="input-premium w-full"
                      />
                    </div>
                    <div className="space-y-2">
                        <label className="text-[10px] font-black text-zinc-400 uppercase tracking-widest ml-1">Price (₹)</label>
                        <input 
                          type="number" value={editPlant.price || 0} 
                          onChange={e => setEditPlant(p => ({...p, price: Number(e.target.value)}))}
                          className="input-premium w-full"
                        />
                    </div>
                    <div className="space-y-2">
                        <label className="text-[10px] font-black text-zinc-400 uppercase tracking-widest ml-1">Status</label>
                        <select 
                          value={editPlant.status || "active"} 
                          onChange={e => setEditPlant(p => ({...p, status: e.target.value as any}))}
                          className="input-premium w-full"
                        >
                          <option value="active">Active</option>
                          <option value="sold">Sold</option>
                          <option value="dead">Dead</option>
                        </select>
                    </div>
                    <div className="space-y-2">
                        <label className="text-[10px] font-black text-zinc-400 uppercase tracking-widest ml-1">Current Stage</label>
                        <select 
                          value={editPlant.stage || "seedling"} 
                          onChange={e => setEditPlant(p => ({...p, stage: e.target.value as any}))}
                          className="input-premium w-full"
                        >
                          <option value="seedling">Seedling</option>
                          <option value="vegetative">Vegetative</option>
                          <option value="grafted">Grafted</option>
                          <option value="flowering">Flowering</option>
                          <option value="fruiting">Fruiting</option>
                        </select>
                    </div>
                  </div>
                  <button type="submit" disabled={saving} className="w-full py-5 bg-primary-600 text-white rounded-[2rem] font-bold shadow-xl shadow-primary-600/20 hover:bg-primary-700 transition-all flex items-center justify-center gap-3">
                    {saving ? <Loader2 className="animate-spin" /> : <Save className="w-5 h-5" />}
                    Save Changes
                  </button>
                </form>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Test QR Modal */}
      <AnimatePresence>
        {showTestQrModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-zinc-900/60 backdrop-blur-md">
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 20 }}
              className="bg-white w-full max-w-md rounded-[3rem] shadow-2xl overflow-hidden"
            >
              <div className="p-10 text-center">
                <div className="flex items-center justify-between mb-8">
                  <h3 className="text-2xl font-bold text-zinc-900 font-serif">Test QR Code</h3>
                  <button 
                    onClick={() => setShowTestQrModal(false)}
                    className="p-2 hover:bg-zinc-100 rounded-xl transition-all text-zinc-400"
                  >
                    <X className="w-5 h-5" />
                  </button>
                </div>

                <div className="flex bg-zinc-100 p-1 rounded-2xl mb-6">
                  <button 
                    onClick={() => setTestQrType('available')}
                    className={cn(
                      "flex-1 py-2 rounded-xl text-xs font-bold transition-all",
                      testQrType === 'available' ? "bg-white text-emerald-600 shadow-sm" : "text-zinc-500"
                    )}
                  >
                    Available
                  </button>
                  <button 
                    onClick={() => setTestQrType('sold')}
                    className={cn(
                      "flex-1 py-2 rounded-xl text-xs font-bold transition-all",
                      testQrType === 'sold' ? "bg-white text-red-600 shadow-sm" : "text-zinc-500"
                    )}
                  >
                    Sold Out
                  </button>
                </div>                <div className="bg-zinc-50 p-8 rounded-[2.5rem] border-2 border-dashed border-zinc-200 flex flex-col items-center gap-6 mb-8">
                  <div className="bg-white p-6 rounded-3xl shadow-xl">
                    <QRCodeSVG 
                      value={`${window.location.origin}/plant/${testQrType === 'available' ? 'test-plant-001' : 'test-plant-sold'}`} 
                      size={200}
                      level="H"
                      includeMargin={true}
                    />
                  </div>
                  <div className="space-y-2">
                    <p className="text-sm font-bold text-zinc-900">
                      Sample {testQrType === 'available' ? 'Available' : 'Sold'} Plant URL
                    </p>
                    <p className="text-[10px] text-zinc-400 font-mono break-all px-4 bg-zinc-100 py-2 rounded-xl mt-2">
                      {`${window.location.origin}/plant/${testQrType === 'available' ? 'test-plant-001' : 'test-plant-sold'}`}
                    </p>
                  </div>
                </div>

                <button 
                  onClick={() => setShowTestQrModal(false)}
                  className="w-full py-4 bg-primary-600 text-white rounded-2xl font-bold hover:bg-primary-700 transition-all shadow-xl shadow-primary-600/20"
                >
                  Close
                </button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}
