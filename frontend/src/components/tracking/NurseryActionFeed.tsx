import React, { useEffect, useMemo, useState } from 'react';
import { Activity, Clock3, Filter, Loader2, Radio, ShieldCheck, UserRound } from 'lucide-react';
import { PlantAction } from '../../types';
import { cn, formatDate } from '../../lib/utils';
import { fetchPlantActions, subscribeToPlantActions } from '../../lib/nurseryTracking';
import { supabase } from '../../lib/supabase';

type Props = {
  nurseryId: string;
  plantId?: string;
  title?: string;
  compact?: boolean;
};

export default function NurseryActionFeed({ nurseryId, plantId, title = 'Live Nursery Feed', compact = false }: Props) {
  const [actions, setActions] = useState<PlantAction[]>([]);
  const [loading, setLoading] = useState(true);
  const [workerFilter, setWorkerFilter] = useState('');
  const [machineFilter, setMachineFilter] = useState('');
  const [timeFilter, setTimeFilter] = useState<'24h' | '7d' | '30d' | 'all'>('24h');

  useEffect(() => {
    const load = async () => {
      try {
        setLoading(true);
        setActions(await fetchPlantActions(nurseryId, plantId ? { plantId } : {}));
      } catch (error) {
        console.error('Failed to load plant actions', error);
      } finally {
        setLoading(false);
      }
    };

    load();

    const channel = subscribeToPlantActions(nurseryId, (action) => {
      setActions((current) => [action, ...current].slice(0, 100));
    });

    return () => {
      supabase.removeChannel(channel);
    };
  }, [nurseryId, plantId]);

  const filteredActions = useMemo(() => {
    const threshold = (() => {
      if (timeFilter === 'all') return null;
      const date = new Date();
      if (timeFilter === '24h') date.setHours(date.getHours() - 24);
      if (timeFilter === '7d') date.setDate(date.getDate() - 7);
      if (timeFilter === '30d') date.setDate(date.getDate() - 30);
      return date;
    })();

    return actions.filter((action) => {
      if (plantId && action.plantId !== plantId) return false;
      if (workerFilter && action.workerId !== workerFilter) return false;
      if (machineFilter && action.machineId !== machineFilter) return false;
      if (threshold && new Date(action.timestamp) < threshold) return false;
      return true;
    });
  }, [actions, machineFilter, plantId, timeFilter, workerFilter]);

  const workers = useMemo(
    () =>
      Array.from(new Map(actions.map((action) => [action.workerId, { id: action.workerId, name: action.workerName || action.workerId }])).values()),
    [actions],
  );

  const machines = useMemo(
    () =>
      Array.from(new Map(actions.map((action) => [action.machineId, { id: action.machineId, name: action.machineName || action.machineId }])).values()),
    [actions],
  );

  const performance = useMemo(() => {
    const counts = new Map<string, { workerId: string; workerName: string; count: number }>();
    filteredActions.forEach((action) => {
      const key = action.workerId;
      const current = counts.get(key) || {
        workerId: key,
        workerName: action.workerName || key,
        count: 0,
      };
      current.count += 1;
      counts.set(key, current);
    });
    return Array.from(counts.values()).sort((a, b) => b.count - a.count).slice(0, compact ? 3 : 5);
  }, [compact, filteredActions]);

  return (
    <div className="bg-white rounded-[2rem] border border-zinc-100 shadow-sm overflow-hidden">
      <div className="p-6 md:p-8 border-b border-zinc-100 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <p className="text-[10px] font-black text-emerald-600 uppercase tracking-[0.24em]">Realtime Owner Visibility</p>
            <h3 className="text-2xl font-bold text-zinc-900 mt-2">{title}</h3>
          </div>
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-emerald-50 border border-emerald-100 text-emerald-700 text-xs font-black uppercase tracking-[0.18em]">
            <Radio className="w-4 h-4" />
            Live Actions
          </div>
        </div>

        <div className={cn('grid gap-3', compact ? 'grid-cols-1 md:grid-cols-3' : 'grid-cols-1 md:grid-cols-4')}>
          <div className="rounded-[1.5rem] bg-zinc-50 border border-zinc-100 p-4">
            <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em] mb-2">Total Actions</p>
            <p className="text-2xl font-bold text-zinc-900">{filteredActions.length}</p>
          </div>
          <div className="rounded-[1.5rem] bg-zinc-50 border border-zinc-100 p-4">
            <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em] mb-2">Workers Active</p>
            <p className="text-2xl font-bold text-zinc-900">{new Set(filteredActions.map((action) => action.workerId)).size}</p>
          </div>
          <div className="rounded-[1.5rem] bg-zinc-50 border border-zinc-100 p-4">
            <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em] mb-2">Machines Used</p>
            <p className="text-2xl font-bold text-zinc-900">{new Set(filteredActions.map((action) => action.machineId)).size}</p>
          </div>
          {!compact ? (
            <div className="rounded-[1.5rem] bg-zinc-50 border border-zinc-100 p-4">
              <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em] mb-2">Scope</p>
              <p className="text-sm font-bold text-zinc-900 break-all">{plantId || nurseryId}</p>
            </div>
          ) : null}
        </div>

        <div className={cn('grid gap-3', compact ? 'grid-cols-1 md:grid-cols-3' : 'grid-cols-1 md:grid-cols-4')}>
          <div className="space-y-2">
            <label className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em]">Worker</label>
            <select value={workerFilter} onChange={(event) => setWorkerFilter(event.target.value)} className="w-full px-4 py-3 rounded-2xl bg-zinc-50 border border-zinc-200 font-medium outline-none focus:border-emerald-500">
              <option value="">All workers</option>
              {workers.map((worker) => (
                <option key={worker.id} value={worker.id}>{worker.name}</option>
              ))}
            </select>
          </div>
          <div className="space-y-2">
            <label className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em]">Machine</label>
            <select value={machineFilter} onChange={(event) => setMachineFilter(event.target.value)} className="w-full px-4 py-3 rounded-2xl bg-zinc-50 border border-zinc-200 font-medium outline-none focus:border-emerald-500">
              <option value="">All machines</option>
              {machines.map((machine) => (
                <option key={machine.id} value={machine.id}>{machine.name}</option>
              ))}
            </select>
          </div>
          <div className="space-y-2">
            <label className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em]">Time Window</label>
            <select value={timeFilter} onChange={(event) => setTimeFilter(event.target.value as '24h' | '7d' | '30d' | 'all')} className="w-full px-4 py-3 rounded-2xl bg-zinc-50 border border-zinc-200 font-medium outline-none focus:border-emerald-500">
              <option value="24h">Last 24 hours</option>
              <option value="7d">Last 7 days</option>
              <option value="30d">Last 30 days</option>
              <option value="all">All time</option>
            </select>
          </div>
          {!compact ? (
            <div className="rounded-[1.5rem] bg-emerald-50 border border-emerald-100 p-4 flex items-center gap-3">
              <Filter className="w-5 h-5 text-emerald-600" />
              <p className="text-sm font-medium text-emerald-800">Every action remains append-only and machine-linked.</p>
            </div>
          ) : null}
        </div>
      </div>

      <div className={cn('grid gap-0', compact ? 'grid-cols-1' : 'grid-cols-1 xl:grid-cols-[0.75fr_1.25fr]')}>
        {!compact ? (
          <div className="p-6 md:p-8 border-b xl:border-b-0 xl:border-r border-zinc-100 bg-zinc-50/60">
            <div className="flex items-center gap-3 mb-5">
              <UserRound className="w-5 h-5 text-emerald-600" />
              <h4 className="font-bold text-zinc-900">Worker Performance</h4>
            </div>
            <div className="space-y-3">
              {performance.length > 0 ? performance.map((entry) => (
                <div key={entry.workerId} className="rounded-[1.5rem] bg-white border border-zinc-100 p-4 flex items-center justify-between gap-4">
                  <div>
                    <p className="font-bold text-zinc-900">{entry.workerName}</p>
                    <p className="text-xs font-black text-zinc-400 uppercase tracking-[0.2em] mt-1">{entry.workerId}</p>
                  </div>
                  <div className="text-right">
                    <p className="text-2xl font-bold text-zinc-900">{entry.count}</p>
                    <p className="text-[10px] font-black text-zinc-400 uppercase tracking-[0.22em]">actions</p>
                  </div>
                </div>
              )) : (
                <div className="rounded-[1.5rem] bg-white border border-dashed border-zinc-200 p-6 text-center text-zinc-400 font-medium">
                  No worker activity yet.
                </div>
              )}
            </div>
          </div>
        ) : null}

        <div className="p-6 md:p-8">
          <div className="flex items-center gap-3 mb-5">
            <Activity className="w-5 h-5 text-emerald-600" />
            <h4 className="font-bold text-zinc-900">{plantId ? 'Plant History' : 'Action Timeline'}</h4>
          </div>
          {loading ? (
            <div className="rounded-[1.5rem] bg-zinc-50 border border-zinc-100 p-10 flex items-center justify-center gap-3 text-zinc-400">
              <Loader2 className="w-5 h-5 animate-spin" />
              Loading actions...
            </div>
          ) : filteredActions.length === 0 ? (
            <div className="rounded-[1.5rem] bg-zinc-50 border border-dashed border-zinc-200 p-10 text-center">
              <ShieldCheck className="w-10 h-10 text-zinc-300 mx-auto mb-3" />
              <p className="font-bold text-zinc-700">No actions match the current filters.</p>
            </div>
          ) : (
            <div className="space-y-3 max-h-[540px] overflow-y-auto pr-1">
              {filteredActions.map((action) => (
                <div key={action.id} className="rounded-[1.5rem] border border-zinc-100 bg-white p-4 shadow-sm">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <p className="font-bold text-zinc-900">
                        {action.workerName || action.workerId} ({action.machineName || action.machineId}) {humanizeAction(action.actionType)} {action.plantCode || action.plantId}
                      </p>
                      <p className="text-sm text-zinc-500 mt-1">
                        {action.plantVarietyName || 'Tracked plant'} · RFID {action.metadata?.rfidTag || 'N/A'}
                      </p>
                    </div>
                    <div className="text-right shrink-0">
                      <p className="text-xs font-black text-zinc-400 uppercase tracking-[0.22em]">{formatDate(action.timestamp)}</p>
                      <p className="text-xs text-zinc-400 mt-1">{new Date(action.timestamp).toLocaleTimeString()}</p>
                    </div>
                  </div>
                  {action.metadata?.notes ? (
                    <p className="mt-3 text-sm text-zinc-600">{action.metadata.notes}</p>
                  ) : null}
                  <div className="mt-3 flex flex-wrap gap-2">
                    <span className="px-3 py-1 rounded-full bg-emerald-50 text-emerald-700 text-[10px] font-black uppercase tracking-[0.18em]">
                      {humanizeAction(action.actionType)}
                    </span>
                    <span className="px-3 py-1 rounded-full bg-zinc-50 text-zinc-600 text-[10px] font-black uppercase tracking-[0.18em]">
                      Worker {action.workerName || action.workerId}
                    </span>
                    <span className="px-3 py-1 rounded-full bg-zinc-50 text-zinc-600 text-[10px] font-black uppercase tracking-[0.18em]">
                      Machine {action.machineName || action.machineId}
                    </span>
                    {action.actionType === 'grafting' && action.graft ? (
                      <span className="px-3 py-1 rounded-full bg-amber-50 text-amber-700 text-[10px] font-black uppercase tracking-[0.18em]">
                        Parent {action.graft.parentPlantId} · Donor {action.graft.donorPlantId}
                      </span>
                    ) : null}
                    {action.metadata?.quantity ? (
                      <span className="px-3 py-1 rounded-full bg-blue-50 text-blue-700 text-[10px] font-black uppercase tracking-[0.18em]">
                        {action.metadata.quantity}{action.metadata.unit ? ` ${action.metadata.unit}` : ''}
                      </span>
                    ) : null}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function humanizeAction(actionType: string) {
  return actionType.replace('_', ' ');
}
