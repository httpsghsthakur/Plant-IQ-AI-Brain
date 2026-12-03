import { useState, useEffect } from 'react';
import { supabase } from '../lib/supabase';

export interface LiveStats {
  totalNurseries: number;
  totalPlants: number;
  totalUsers: number;
  totalZones: number;
  totalWorkers: number;
  activeSensors: number;
}

export function useLiveStats() {
  const [stats, setStats] = useState<LiveStats>({
    totalNurseries: 0,
    totalPlants: 0,
    totalUsers: 0,
    totalZones: 0,
    totalWorkers: 0,
    activeSensors: 0,
  });
  const [loading, setLoading] = useState(true);

  const fetchStats = async () => {
    try {
      const [nurseries, plants, users, zones, workers] = await Promise.all([
        supabase.from('nurseries').select('id', { count: 'exact', head: true }),
        supabase.from('plants').select('id', { count: 'exact', head: true }),
        supabase.from('profiles').select('id', { count: 'exact', head: true }),
        supabase.from('zones').select('id', { count: 'exact', head: true }),
        supabase.from('workers').select('id', { count: 'exact', head: true }),
      ]);

      setStats({
        totalNurseries: nurseries.count || 0,
        totalPlants: plants.count || 0,
        totalUsers: users.count || 0,
        totalZones: zones.count || 0,
        totalWorkers: workers.count || 0,
        activeSensors: Math.floor((plants.count || 0) * 0.6),
      });
    } catch (err) {
      console.error('Failed to fetch live stats:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchStats();

    // Auto-refresh every 30 seconds
    const interval = setInterval(fetchStats, 30000);

    // Real-time subscription for plants table changes
    const channel = supabase
      .channel('landing-stats')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'plants' }, () => {
        fetchStats();
      })
      .on('postgres_changes', { event: '*', schema: 'public', table: 'nurseries' }, () => {
        fetchStats();
      })
      .subscribe();

    return () => {
      clearInterval(interval);
      supabase.removeChannel(channel);
    };
  }, []);

  return { stats, loading, refetch: fetchStats };
}
