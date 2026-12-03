import React, { useEffect, useState } from "react";
import { UserProfile, Plant, Zone } from "../../types";
import { supabase } from "../../lib/supabase";
import { 
  Search, 
  Filter, 
  Sprout, 
  MapPin, 
  Calendar, 
  ChevronRight,
  AlertCircle,
  CheckCircle2,
  Tag,
  RefreshCw,
  X
} from "lucide-react";
import { format } from "date-fns";
import { cn } from "../../lib/utils";
import { motion, AnimatePresence } from "motion/react";

export default function WorkerPlantList({ user }: { user: UserProfile }) {
  const [plants, setPlants] = useState<Plant[]>([]);
  const [zones, setZones] = useState<Zone[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [filterStatus, setFilterStatus] = useState<string>("all");
  const [page, setPage] = useState(0);
  const [hasMore, setHasMore] = useState(true);
  const PAGE_SIZE = 10;

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchTerm);
    }, 500);
    return () => clearTimeout(timer);
  }, [searchTerm]);

  useEffect(() => {
    setPage(0);
    setPlants([]);
    setHasMore(true);
    fetchData(0, true);
  }, [debouncedSearch, filterStatus]);

  const fetchData = async (pageNum: number = 0, isInitial: boolean = false) => {
    if (isInitial) setLoading(true);
    else setLoadingMore(true);

    try {
      let query = supabase.from('plants').select(`
        *,
        varieties:plant_varieties (name),
        zones (name)
      `, { count: 'exact' })
      .eq('nursery_id', user.nurseryId)
      .order('created_at', { ascending: false })
      .range(pageNum * PAGE_SIZE, (pageNum + 1) * PAGE_SIZE - 1);

      if (debouncedSearch) {
        query = query.or(`plant_code.ilike.%${debouncedSearch}%,nfc_uid.ilike.%${debouncedSearch}%,variety_name.ilike.%${debouncedSearch}%,plant_varieties(name).ilike.%${debouncedSearch}%`);
      }

      if (filterStatus !== 'all') {
        query = query.eq('status', filterStatus);
      }

      const [plantsRes, zonesRes] = await Promise.all([
        query,
        pageNum === 0 ? supabase.from('zones').select('*').eq('nursery_id', user.nurseryId) : Promise.resolve({ data: null })
      ]);

      if (plantsRes.data) {
        const newPlants = plantsRes.data.map(p => ({
          ...p,
          plantCode: p.plant_code,
          qrCode: p.qr_code,
          nfcUid: p.nfc_uid,
          nurseryId: p.nursery_id,
          zoneId: p.zone_id,
          varietyId: p.variety_id,
          plantedDate: p.planted_date,
          photoUrl: p.photo_url,
          health: p.current_health,
          varietyName: (p as any).varieties?.name || p.variety_name,
          zoneName: (p as any).zones?.name
        })) as any;

        if (isInitial) {
          setPlants(newPlants);
        } else {
          setPlants(prev => [...prev, ...newPlants]);
        }

        setHasMore(plantsRes.data.length === PAGE_SIZE);
      }
      
      if (zonesRes.data) setZones(zonesRes.data);
    } catch (error) {
      console.error('Error fetching plants:', error);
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

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'active': return 'bg-emerald-50 text-emerald-600 border-emerald-100';
      case 'sold': return 'bg-blue-50 text-blue-600 border-blue-100';
      case 'dead': return 'bg-red-50 text-red-600 border-red-100';
      case 'transferred': return 'bg-amber-50 text-amber-600 border-amber-100';
      default: return 'bg-stone-50 text-stone-600 border-stone-100';
    }
  };

  return (
    <div className="p-6 space-y-8 font-sans max-w-2xl mx-auto">
      <header className="flex items-center justify-between">
        <div className="space-y-1">
          <h1 className="text-3xl font-black text-stone-900 uppercase tracking-tighter">Plant List</h1>
          <p className="text-stone-500 font-medium text-sm">View all plants in the nursery.</p>
        </div>
        <button 
          onClick={() => fetchData(0, true)}
          className="p-3 bg-white border border-stone-100 rounded-2xl text-stone-400 hover:text-emerald-600 transition-all shadow-sm"
        >
          <RefreshCw className={cn("w-5 h-5", loading && "animate-spin")} />
        </button>
      </header>

      <div className="space-y-4">
        <div className="relative">
          <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-stone-400" />
          <input
            type="text"
            placeholder="Search ID, Variety, or Tag..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-12 pr-4 py-4 bg-white border border-stone-100 rounded-[1.5rem] focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 transition-all shadow-sm font-medium"
          />
        </div>

        <div className="flex gap-2 overflow-x-auto pb-2 scrollbar-hide">
          {['all', 'active', 'sold', 'dead', 'transferred'].map((status) => (
            <button
              key={status}
              onClick={() => setFilterStatus(status)}
              className={cn(
                "px-5 py-2.5 rounded-full text-[10px] font-black uppercase tracking-widest transition-all whitespace-nowrap border",
                filterStatus === status 
                  ? "bg-stone-900 text-white border-stone-900 shadow-lg shadow-stone-900/20" 
                  : "bg-white text-stone-400 border-stone-100 hover:border-stone-200"
              )}
            >
              {status}
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-4">
        {loading ? (
          <div className="space-y-4">
            {[1, 2, 3, 4].map(i => (
              <div key={i} className="h-32 bg-stone-100 rounded-[2.5rem] animate-pulse" />
            ))}
          </div>
        ) : plants.length === 0 ? (
          <div className="text-center py-12 bg-stone-50 rounded-[3rem] border-2 border-dashed border-stone-200">
            <Sprout className="w-12 h-12 text-stone-300 mx-auto mb-4" />
            <p className="text-stone-500 font-bold">No plants found.</p>
          </div>
        ) : (
          <div className="space-y-4">
            {plants.map((plant) => (
              <motion.div 
                key={plant.id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="bg-white p-6 rounded-[2.5rem] border border-stone-100 shadow-sm hover:shadow-md transition-all group"
              >
                <div className="flex items-start justify-between mb-4">
                  <div className="flex items-center gap-4">
                    <div className="w-14 h-14 bg-stone-50 rounded-2xl flex items-center justify-center text-stone-300 overflow-hidden">
                      {plant.photoUrl ? (
                        <img src={plant.photoUrl} alt={plant.plantCode} className="w-full h-full object-cover" />
                      ) : (
                        <Sprout className="w-7 h-7" />
                      )}
                    </div>
                    <div>
                      <h3 className="font-bold text-stone-900 text-lg leading-tight">{plant.varietyName || 'Unknown Variety'}</h3>
                      <div className="flex items-center gap-2 mt-1">
                        <span className="text-[10px] font-black text-emerald-600 uppercase tracking-widest">{plant.plantCode}</span>
                        {plant.nfcUid && (
                          <div className="flex items-center gap-1 px-2 py-0.5 bg-stone-100 rounded-md text-[8px] font-black text-stone-500 uppercase tracking-widest">
                            <Tag className="w-2 h-2" />
                            {plant.nfcUid}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className={cn(
                    "p-2 rounded-xl",
                    plant.health === 'healthy' ? "bg-emerald-50 text-emerald-600" : "bg-red-50 text-red-600"
                  )}>
                    {plant.health === 'healthy' ? <CheckCircle2 className="w-5 h-5" /> : <AlertCircle className="w-5 h-5" />}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-4 mb-4">
                  <div className="flex items-center gap-2 text-[10px] font-black text-stone-400 uppercase tracking-widest">
                    <MapPin className="w-3 h-3" />
                    {plant.zoneName || 'Unassigned'}
                  </div>
                  <div className="flex items-center gap-2 text-[10px] font-black text-stone-400 uppercase tracking-widest">
                    <Calendar className="w-3 h-3" />
                    {format(new Date(plant.plantedDate), 'MMM d, yyyy')}
                  </div>
                </div>

                <div className="flex items-center justify-between pt-4 border-t border-stone-50">
                  <span className={cn(
                    "px-4 py-1.5 rounded-full text-[10px] font-black uppercase tracking-widest border",
                    getStatusColor(plant.status)
                  )}>
                    {plant.status}
                  </span>
                  <button className="flex items-center gap-2 text-[10px] font-black text-stone-900 uppercase tracking-widest hover:gap-3 transition-all">
                    View Details
                    <ChevronRight className="w-4 h-4" />
                  </button>
                </div>
              </motion.div>
            ))}

            {hasMore && (
              <button
                onClick={handleLoadMore}
                disabled={loadingMore}
                className="w-full py-4 bg-white border border-stone-100 rounded-[2rem] text-[10px] font-black uppercase tracking-widest text-stone-400 hover:text-emerald-600 hover:border-emerald-100 transition-all flex items-center justify-center gap-2"
              >
                {loadingMore ? (
                  <RefreshCw className="w-4 h-4 animate-spin" />
                ) : (
                  <>
                    Load More Plants
                    <ChevronRight className="w-4 h-4 rotate-90" />
                  </>
                )}
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
