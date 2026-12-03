import React, { useEffect, useState } from "react";
import { UserProfile } from "../../types";
import { supabase } from "../../lib/supabase";
import { 
  Activity, 
  Calendar, 
  Clock, 
  Sprout, 
  ChevronRight,
  Search,
  Droplets,
  SearchCode,
  Zap,
  Leaf
} from "lucide-react";
import { format } from "date-fns";
import { cn } from "../../lib/utils";

export default function WorkerActivity({ user }: { user: UserProfile }) {
  const [activities, setActivities] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [page, setPage] = useState(0);
  const [hasMore, setHasMore] = useState(true);
  const PAGE_SIZE = 15;

  useEffect(() => {
    fetchActivities(0, true);
  }, []);

  const fetchActivities = async (pageNum: number = 0, isInitial: boolean = false) => {
    if (isInitial) setLoading(true);
    else setLoadingMore(true);

    // Fetch from 'actions' table which stores nursery work
    const { data, error } = await supabase
      .from('actions')
      .select(`
        *,
        plants (
          plant_code,
          variety_name,
          plant_varieties (name)
        )
      `)
      .eq('worker_id', user.uid)
      .order('timestamp', { ascending: false })
      .range(pageNum * PAGE_SIZE, (pageNum + 1) * PAGE_SIZE - 1);

    if (data) {
      if (isInitial) {
        setActivities(data);
      } else {
        setActivities(prev => [...prev, ...data]);
      }
      setHasMore(data.length === PAGE_SIZE);
    }
    setLoading(false);
    setLoadingMore(false);
  };

  const handleLoadMore = () => {
    const nextPage = page + 1;
    setPage(nextPage);
    fetchActivities(nextPage);
  };

  const getActionIcon = (actionType: string) => {
    const type = actionType.toLowerCase();
    if (type.includes('water')) return <Droplets className="w-5 h-5" />;
    if (type.includes('inspect')) return <SearchCode className="w-5 h-5" />;
    if (type.includes('fertil')) return <Zap className="w-5 h-5" />;
    if (type.includes('graft')) return <Sprout className="w-5 h-5" />;
    return <Activity className="w-5 h-5" />;
  };

  const getActionColor = (actionType: string) => {
    const type = actionType.toLowerCase();
    if (type.includes('water')) return 'bg-blue-50 text-blue-600 border-blue-100';
    if (type.includes('inspect')) return 'bg-amber-50 text-amber-600 border-amber-100';
    if (type.includes('fertil')) return 'bg-purple-50 text-purple-600 border-purple-100';
    if (type.includes('graft')) return 'bg-emerald-50 text-emerald-600 border-emerald-100';
    return 'bg-stone-50 text-stone-600 border-stone-100';
  };

  return (
    <div className="p-6 space-y-8 font-sans max-w-2xl mx-auto pb-24">
      <header className="space-y-2">
        <h1 className="text-3xl font-black text-stone-900 uppercase tracking-tighter">My Activity Log</h1>
        <p className="text-stone-500 font-medium text-sm">Review all actions you've taken in the nursery.</p>
      </header>

      <div className="space-y-4">
        {loading ? (
          <div className="space-y-4">
            {[1, 2, 3].map(i => (
              <div key={i} className="h-24 bg-stone-100 rounded-3xl animate-pulse" />
            ))}
          </div>
        ) : activities.length === 0 ? (
          <div className="text-center py-20 bg-stone-50 rounded-[3rem] border-2 border-dashed border-stone-200">
            <Activity className="w-12 h-12 text-stone-300 mx-auto mb-4" />
            <p className="text-stone-500 font-bold uppercase tracking-widest text-xs">No activity records found</p>
          </div>
        ) : (
          <div className="space-y-3">
            {activities.map((activity) => (
              <div 
                key={activity.id}
                onClick={() => window.location.href = `/plant/${activity.plant_id}`}
                className="bg-white p-5 rounded-[2rem] border border-stone-100 shadow-sm flex items-center gap-4 group hover:shadow-md hover:border-emerald-200 transition-all cursor-pointer"
              >
                <div className={cn(
                  "w-12 h-12 rounded-2xl flex items-center justify-center border transition-all group-hover:scale-110",
                  getActionColor(activity.action_type)
                )}>
                  {getActionIcon(activity.action_type)}
                </div>
                
                <div className="flex-1 min-w-0">
                  <h3 className="font-black text-stone-900 capitalize text-lg leading-tight uppercase tracking-tight">
                    {activity.action_type}
                  </h3>
                  <div className="flex flex-wrap items-center gap-2 mt-1.5">
                    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 bg-stone-100 rounded-lg text-[10px] font-black text-stone-500 uppercase tracking-widest border border-stone-200">
                      <Leaf className="w-3 h-3" />
                      {activity.plants?.plant_varieties?.name || activity.plants?.variety_name || "Unknown Plant"}
                    </span>
                    <span className="text-stone-300 text-[10px]">·</span>
                    <div className="flex items-center gap-1 text-[10px] font-bold text-stone-400 uppercase tracking-widest">
                      <Clock className="w-3 h-3" />
                      {format(new Date(activity.timestamp), 'hh:mm a')}
                    </div>
                  </div>
                </div>

                <div className="text-right hidden sm:block">
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-widest mb-1.5">Date</p>
                  <p className="text-sm font-black text-stone-800">{format(new Date(activity.timestamp), 'MMM dd')}</p>
                </div>

                <ChevronRight className="w-5 h-5 text-stone-300 group-hover:text-emerald-500 transition-colors ml-2" />
              </div>
            ))}

            {hasMore && (
              <div className="flex justify-center pt-6">
                <button
                  onClick={handleLoadMore}
                  disabled={loadingMore}
                  className="px-8 py-3 bg-white border border-stone-200 text-stone-600 rounded-2xl font-black uppercase tracking-widest text-xs hover:bg-stone-50 transition-all flex items-center gap-2 shadow-sm disabled:opacity-50"
                >
                  {loadingMore ? (
                    <div className="w-4 h-4 border-2 border-emerald-600 border-t-transparent rounded-full animate-spin" />
                  ) : (
                    "Load More Actions"
                  )}
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
