import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Bluetooth,
  CheckCircle2,
  CloudOff,
  Link2,
  Loader2,
  PlusCircle,
  RefreshCw,
  ScanLine,
  Search,
  ShieldCheck,
  Sprout,
  Unplug,
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { UserProfile, Plant, PlantActionType, NurseryMachine, RfidScanEvent } from '../../types';
import { cn, formatDate } from '../../lib/utils';
import {
  createPlantForRfid,
  createPlantAction,
  fetchNurseryMachines,
  fetchPlantByRfidTag,
  fetchPlantsForLinking,
  findWorkerRecord,
  generatePlantCode,
  generateQrCode,
  getOfflineQueuedActionsCount,
  linkRfidToPlant,
  pairBluetoothMachine,
  queueOfflineAction,
  syncOfflineActions,
} from '../../lib/nurseryTracking';

const actionOptions: { value: PlantActionType; label: string; hint: string }[] = [
  { value: 'watering', label: 'Watering', hint: 'Irrigation or manual watering' },
  { value: 'fertilizing', label: 'Fertilizing', hint: 'Nutrient or compost application' },
  { value: 'pruning', label: 'Pruning', hint: 'Structure, canopy, or deadwood work' },
  { value: 'inspection', label: 'Inspection', hint: 'Observation, quality, or health check' },
  { value: 'disease_treatment', label: 'Disease Treatment', hint: 'Pest, fungal, or treatment event' },
  { value: 'grafting', label: 'Grafting', hint: 'Lineage-aware graft operation' },
  { value: 'custom', label: 'Custom', hint: 'Other nursery-specific activity' },
];

export default function ScanPlant({ user }: { user: UserProfile }) {
  const [machines, setMachines] = useState<NurseryMachine[]>([]);
  const [workerRecord, setWorkerRecord] = useState<{ id: string; full_name?: string } | null>(null);
  const [selectedMachineId, setSelectedMachineId] = useState('');
  const [connectionState, setConnectionState] = useState<{ deviceName?: string; bluetoothId?: string; machineId?: string; connected: boolean }>({ connected: false });
  const [disconnectMachine, setDisconnectMachine] = useState<null | (() => Promise<void>)>(null);
  const [lastScan, setLastScan] = useState<RfidScanEvent | null>(null);
  const [resolvedPlant, setResolvedPlant] = useState<Plant | null>(null);
  const [linkSearch, setLinkSearch] = useState('');
  const [linkCandidates, setLinkCandidates] = useState<Plant[]>([]);
  const [selectedPlantId, setSelectedPlantId] = useState('');
  const [loadingCandidates, setLoadingCandidates] = useState(false);
  const [busy, setBusy] = useState(false);
  const [queueCount, setQueueCount] = useState(getOfflineQueuedActionsCount());
  const [actionOpen, setActionOpen] = useState(false);
  const [toast, setToast] = useState<{ type: 'success' | 'error'; message: string } | null>(null);
  const [pairingTrace, setPairingTrace] = useState<string[]>([]);
  const [pendingPlantDraft, setPendingPlantDraft] = useState<null | {
    rfidTag: string;
    plantCode: string;
    qrCode: string;
    varietyName: string;
    plantType: string;
    plantedDate: string;
  }>(null);
  const [formData, setFormData] = useState({
    actionType: 'watering' as PlantActionType,
    customLabel: '',
    notes: '',
    quantity: '',
    unit: '',
    parentPlantId: '',
    donorPlantId: '',
    graftMethod: '',
    unionStatus: 'pending',
  });

  const selectedMachine = useMemo(
    () => machines.find((machine) => machine.machineId === selectedMachineId) || machines[0] || null,
    [machines, selectedMachineId],
  );
  const selectedLinkPlant = useMemo(() => linkCandidates.find((plant) => plant.id === selectedPlantId) || null, [linkCandidates, selectedPlantId]);

  const showToast = (message: string, type: 'success' | 'error' = 'success') => {
    setToast({ message, type });
    window.setTimeout(() => setToast(null), 3200);
  };

  const pushPairingTrace = (message: string) => {
    setPairingTrace((current) => {
      const next = [...current, `${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })} - ${message}`];
      return next.slice(-8);
    });
  };

  useEffect(() => {
    if (!user.nurseryId) return;

    const load = async () => {
      try {
        const [machineRows, worker] = await Promise.all([
          fetchNurseryMachines(user.nurseryId),
          findWorkerRecord(user.uid, user.nurseryId),
        ]);

        setMachines(machineRows);
        if (machineRows.length > 0) setSelectedMachineId(machineRows[0].machineId);
        setWorkerRecord(worker || null);
      } catch (error) {
        console.error(error);
        showToast('Unable to load machine registry for this nursery.', 'error');
      }
    };

    load();
  }, [user.nurseryId, user.uid]);

  useEffect(() => {
    if (!machines.length) {
      if (selectedMachineId) {
        setSelectedMachineId('');
      }
      return;
    }

    const hasSelectedMachine = machines.some((machine) => machine.machineId === selectedMachineId);
    if (!selectedMachineId || !hasSelectedMachine) {
      setSelectedMachineId(machines[0].machineId);
    }
  }, [machines, selectedMachineId]);

  useEffect(() => {
    if (!user.nurseryId) return;

    const loadCandidates = async () => {
      setLoadingCandidates(true);
      try {
        setLinkCandidates(await fetchPlantsForLinking(user.nurseryId!, linkSearch));
      } catch (error) {
        console.error(error);
      } finally {
        setLoadingCandidates(false);
      }
    };

    loadCandidates();
  }, [linkSearch, user.nurseryId]);

  useEffect(() => {
    if (resolvedPlant) {
      setFormData((current) => ({ ...current, parentPlantId: current.parentPlantId || resolvedPlant.id }));
    }
  }, [resolvedPlant]);

  useEffect(() => {
    const handleOnline = async () => {
      const result = await syncOfflineActions();
      setQueueCount(getOfflineQueuedActionsCount());
      if (result.synced > 0) showToast(`Synced ${result.synced} offline action${result.synced > 1 ? 's' : ''}.`);
    };

    window.addEventListener('online', handleOnline);
    return () => window.removeEventListener('online', handleOnline);
  }, []);

  const resetActionForm = () => {
    setFormData({
      actionType: 'watering',
      customLabel: '',
      notes: '',
      quantity: '',
      unit: '',
      parentPlantId: resolvedPlant?.id || '',
      donorPlantId: '',
      graftMethod: '',
      unionStatus: 'pending',
    });
  };

  const resetPendingPlantDraft = (rfidTag?: string) => {
    setPendingPlantDraft(
      rfidTag
        ? {
            rfidTag,
            plantCode: generatePlantCode(),
            qrCode: generateQrCode(),
            varietyName: '',
            plantType: '',
            plantedDate: new Date().toISOString().split('T')[0],
          }
        : null,
    );
  };

  const handleScannedEvent = async (scan: RfidScanEvent) => {
    if (!user.nurseryId) return;
    if (!workerRecord?.id) {
      showToast('Worker record not found for this account.', 'error');
      return;
    }

    setLastScan(scan);
    setSelectedPlantId('');
    resetActionForm();
    setPendingPlantDraft(null);

    try {
      let plant = await fetchPlantByRfidTag(user.nurseryId, scan.rfidTag);

      if (!plant) {
        setResolvedPlant(null);
        setActionOpen(false);
        resetPendingPlantDraft(scan.rfidTag);
        showToast(`RFID ${scan.rfidTag} is new. Enter plant details to create and link it.`);
        return;
      } else {
        showToast(`RFID ${scan.rfidTag} matched plant ${plant.plantCode}.`);
      }

      setResolvedPlant(plant);
      setFormData((current) => ({
        ...current,
        parentPlantId: plant.id,
      }));
      setActionOpen(true);
    } catch (error) {
      console.error(error);
      setResolvedPlant(null);
      setActionOpen(false);
      setPendingPlantDraft(null);
      showToast('The scan was received, but plant creation or lookup failed.', 'error');
    }
  };

  const handleCreatePlantFromDraft = async () => {
    if (!user.nurseryId || !workerRecord?.id || !pendingPlantDraft) {
      return showToast('Scan a tag first before creating a plant.', 'error');
    }

    if (!pendingPlantDraft.varietyName.trim()) {
      return showToast('Please enter the plant variety name.', 'error');
    }

    if (!pendingPlantDraft.plantType.trim()) {
      return showToast('Please enter the plant type.', 'error');
    }

    if (!pendingPlantDraft.plantedDate) {
      return showToast('Please choose the planted date.', 'error');
    }

    setBusy(true);
    try {
      const plant = await createPlantForRfid({
        nurseryId: user.nurseryId,
        rfidTag: pendingPlantDraft.rfidTag,
        workerId: workerRecord.id,
        varietyName: pendingPlantDraft.varietyName,
        plantType: pendingPlantDraft.plantType,
        plantedDate: pendingPlantDraft.plantedDate,
        plantCode: pendingPlantDraft.plantCode,
        qrCode: pendingPlantDraft.qrCode,
      });

      await createPlantAction({
        plantId: plant.id,
        nurseryId: user.nurseryId,
        workerId: workerRecord.id,
        machineId: lastScan?.machineId || connectionState.machineId || selectedMachine?.machineId || 'ble-machine',
        actionType: 'custom',
        metadata: {
          customLabel: 'plant_created_and_rfid_linked',
          rfidTag: pendingPlantDraft.rfidTag,
          plantCode: plant.plantCode,
          qrCode: pendingPlantDraft.qrCode,
          varietyName: pendingPlantDraft.varietyName,
          plantType: pendingPlantDraft.plantType,
          plantedDate: pendingPlantDraft.plantedDate,
          bluetoothSession: connectionState.bluetoothId || null,
          notes: 'First-time RFID link created from worker entry machine flow.',
        },
      });

      setResolvedPlant(plant);
      setFormData((current) => ({ ...current, parentPlantId: plant.id }));
      setActionOpen(true);
      setPendingPlantDraft(null);
      showToast(`Plant ${plant.plantCode} created, linked, and saved to the nursery plant list.`);
    } catch (error: any) {
      console.error(error);
      showToast(error.message || 'Failed to create and link the plant.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleConnect = async () => {
    if (!user.nurseryId) return showToast('A nursery must be assigned before pairing machines.', 'error');
    if (!workerRecord?.id) return showToast('Worker record not found for this account.', 'error');

    setBusy(true);
    setPairingTrace([]);
    pushPairingTrace(`Secure context: ${window.isSecureContext ? 'yes' : 'no'}`);
    pushPairingTrace(`Web Bluetooth available: ${'bluetooth' in navigator ? 'yes' : 'no'}`);
    try {
      const session = await pairBluetoothMachine({
        nurseryId: user.nurseryId,
        knownMachine: selectedMachine,
        onScan: handleScannedEvent,
        onDisconnect: () => {
          setConnectionState({ connected: false });
          setDisconnectMachine(null);
          pushPairingTrace('Connection dropped after pairing');
          showToast('Bluetooth machine disconnected.', 'error');
        },
        onStatus: pushPairingTrace,
      });

      setDisconnectMachine(() => session.disconnect);
      setConnectionState({
        connected: true,
        deviceName: session.connection.deviceName,
        bluetoothId: session.connection.bluetoothId,
        machineId: session.connection.machine?.machineId,
      });
      pushPairingTrace('UI marked machine as connected');
      showToast(`Paired with ${session.connection.deviceName}.`);
    } catch (error: any) {
      console.error(error);
      pushPairingTrace(`Pairing failed: ${error.message || 'Unknown error'}`);
      showToast(error.message || 'Bluetooth pairing failed.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = async () => {
    if (!disconnectMachine) return;

    setBusy(true);
    try {
      await disconnectMachine();
      setConnectionState({ connected: false });
      setDisconnectMachine(null);
      showToast('Machine disconnected.');
    } catch (error: any) {
      console.error(error);
      showToast(error.message || 'Unable to disconnect cleanly.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const handlePermanentLink = async () => {
    if (!user.nurseryId || !lastScan?.rfidTag || !selectedPlantId || !workerRecord?.id) {
      return showToast('Scan a tag and choose a plant before linking.', 'error');
    }

    setBusy(true);
    try {
      const linkedPlant = await linkRfidToPlant({
        nurseryId: user.nurseryId,
        plantId: selectedPlantId,
        rfidTag: lastScan.rfidTag,
        workerId: workerRecord.id,
      });

      if (linkedPlant) {
        await createPlantAction({
          plantId: linkedPlant.id,
          nurseryId: user.nurseryId,
          workerId: workerRecord.id,
          machineId: lastScan?.machineId || connectionState.machineId || selectedMachine?.machineId || 'ble-machine',
          actionType: 'custom',
          metadata: {
            customLabel: 'rfid_linked_to_existing_plant',
            rfidTag: lastScan.rfidTag,
            plantCode: linkedPlant.plantCode,
            linkedPlantId: linkedPlant.id,
            bluetoothSession: connectionState.bluetoothId || null,
            notes: 'RFID permanently linked to an existing plant from worker entry machine flow.',
          },
        });
      }

      setResolvedPlant(linkedPlant);
      setFormData((current) => ({ ...current, parentPlantId: linkedPlant?.id || current.parentPlantId }));
      showToast(`RFID ${lastScan.rfidTag} is now permanently linked to ${selectedLinkPlant?.plantCode || 'the selected plant'}.`);
    } catch (error: any) {
      console.error(error);
      showToast(error.message || 'Permanent RFID linking failed.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleActionSubmit = async () => {
    if (!user.nurseryId || !workerRecord?.id || !resolvedPlant || !lastScan?.machineId) {
      return showToast('A linked plant, worker, and machine are required to save an action.', 'error');
    }

    if (formData.actionType === 'custom' && !formData.customLabel.trim()) {
      return showToast('Custom actions require a label.', 'error');
    }

    if (formData.actionType === 'grafting') {
      if (!formData.parentPlantId || !formData.donorPlantId) {
        return showToast('Grafting requires both parent and donor plant IDs.', 'error');
      }
      if (formData.parentPlantId === formData.donorPlantId) {
        return showToast('Parent and donor plants must be different.', 'error');
      }
    }

    const payload = {
      plantId: resolvedPlant.id,
      nurseryId: user.nurseryId,
      workerId: workerRecord.id,
      machineId: lastScan.machineId,
      actionType: formData.actionType,
      metadata: {
        notes: formData.notes.trim() || null,
        quantity: formData.quantity ? Number(formData.quantity) : null,
        unit: formData.unit.trim() || null,
        customLabel: formData.actionType === 'custom' ? formData.customLabel.trim() : null,
        rfidTag: lastScan.rfidTag,
        bluetoothSession: connectionState.bluetoothId,
      },
      graft: formData.actionType === 'grafting' ? {
        parentPlantId: formData.parentPlantId,
        donorPlantId: formData.donorPlantId,
        graftMethod: formData.graftMethod.trim() || undefined,
        unionStatus: formData.unionStatus as 'pending' | 'successful' | 'failed',
        notes: formData.notes.trim() || undefined,
      } : undefined,
    };

    setBusy(true);
    try {
      if (!navigator.onLine) {
        queueOfflineAction(payload);
        setQueueCount(getOfflineQueuedActionsCount());
        showToast('Device is offline. Action queued for auto-sync.');
      } else {
        await createPlantAction(payload);
        showToast('Append-only action saved and broadcast to the owner feed.');
      }

      setActionOpen(false);
      resetActionForm();
    } catch (error: any) {
      console.error(error);
      queueOfflineAction(payload);
      setQueueCount(getOfflineQueuedActionsCount());
      showToast(error.message || 'Action write failed, so it was queued offline instead.', 'error');
    } finally {
      setBusy(false);
    }
  };

  const simulateScan = async () => {
    if (!connectionState.connected || !selectedMachine) {
      return showToast('Pair a Bluetooth machine before simulating scans.', 'error');
    }

    await handleScannedEvent({
      rfidTag: `RFID-${Math.random().toString(36).slice(2, 8).toUpperCase()}`,
      machineId: selectedMachine.machineId,
      timestamp: new Date().toISOString(),
    });
  };

  return (
    <div className="p-6 pb-24 max-w-4xl mx-auto space-y-8 font-sans">
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: -24 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -24 }}
            className={cn(
              'fixed top-6 left-6 right-6 z-[100] rounded-2xl px-5 py-4 shadow-2xl flex items-center gap-3 font-bold text-sm',
              toast.type === 'success' ? 'bg-emerald-600 text-white' : 'bg-red-600 text-white',
            )}
          >
            {toast.type === 'success' ? <CheckCircle2 className="w-5 h-5" /> : <AlertCircle className="w-5 h-5" />}
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      <header className="space-y-3">
        <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-emerald-50 border border-emerald-100 text-emerald-700 text-xs font-black uppercase tracking-[0.22em]">
          <ShieldCheck className="w-4 h-4" />
          Multi-tenant Bluetooth Action Flow
        </div>
        <h1 className="text-3xl font-black tracking-tight text-stone-900">Bluetooth RFID Plant Actions</h1>
        <p className="text-stone-500 font-medium max-w-3xl">
          Pair a registered nursery machine, receive RFID/NFC scans over Bluetooth, permanently lock tags to existing plants, and save append-only actions with worker and machine identity.
        </p>
      </header>

      <section className="grid grid-cols-1 xl:grid-cols-[1.2fr_0.8fr] gap-6">
        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-6 space-y-5">
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em]">Machine Pairing</p>
              <h2 className="text-2xl font-bold text-stone-900 mt-2">Entry Machine Connection</h2>
            </div>
            <div className={cn(
              'px-4 py-2 rounded-full text-xs font-black uppercase tracking-[0.2em]',
              connectionState.connected ? 'bg-emerald-100 text-emerald-700' : 'bg-red-50 text-red-600',
            )}>
              {connectionState.connected ? 'Connected' : 'Disconnected'}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Registered Machine</label>
              <select
                value={selectedMachineId}
                onChange={(event) => setSelectedMachineId(event.target.value)}
                className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 font-bold text-stone-700 outline-none focus:border-emerald-500"
              >
                {machines.length === 0 ? <option value="">No machine registry found</option> : null}
                {machines.map((machine) => (
                  <option key={machine.id} value={machine.machineId}>
                    {machine.name || machine.machineId} · {machine.bluetoothId}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-2">
              <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Worker Identity</label>
              <div className="px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 font-bold text-stone-700">
                {workerRecord ? `${workerRecord.full_name || user.fullName} · ${workerRecord.id}` : 'Resolving worker record...'}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="rounded-[1.5rem] bg-stone-50 border border-stone-100 p-4">
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em] mb-2">Nursery Scope</p>
              <p className="font-mono text-sm font-bold text-stone-900 break-all">{user.nurseryId || 'No nursery assigned'}</p>
            </div>
            <div className="rounded-[1.5rem] bg-stone-50 border border-stone-100 p-4">
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em] mb-2">Bluetooth Device</p>
              <p className="font-bold text-stone-900">{connectionState.deviceName || 'Not paired yet'}</p>
            </div>
            <div className="rounded-[1.5rem] bg-stone-50 border border-stone-100 p-4">
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em] mb-2">Offline Queue</p>
              <p className="font-bold text-stone-900">{queueCount} pending action{queueCount === 1 ? '' : 's'}</p>
            </div>
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              onClick={handleConnect}
              disabled={busy || connectionState.connected}
              className="px-6 py-4 rounded-2xl bg-emerald-600 text-white font-black uppercase tracking-[0.18em] shadow-lg shadow-emerald-600/20 disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-3"
            >
              {busy && !connectionState.connected ? <Loader2 className="w-5 h-5 animate-spin" /> : <Bluetooth className="w-5 h-5" />}
              Secure Pair
            </button>
            <button
              onClick={handleDisconnect}
              disabled={busy || !connectionState.connected}
              className="px-6 py-4 rounded-2xl bg-white border border-stone-200 text-stone-700 font-black uppercase tracking-[0.18em] disabled:opacity-50 flex items-center gap-3"
            >
              <Unplug className="w-5 h-5" />
              Disconnect
            </button>
            <button
              onClick={simulateScan}
              disabled={!connectionState.connected || busy}
              className="px-6 py-4 rounded-2xl bg-stone-900 text-white font-black uppercase tracking-[0.18em] disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-3"
            >
              <ScanLine className="w-5 h-5" />
              Simulate Scan
            </button>
            <button
              onClick={async () => {
                const result = await syncOfflineActions();
                setQueueCount(getOfflineQueuedActionsCount());
                showToast(`Sync complete: ${result.synced} sent, ${result.failed} still queued.`);
              }}
              disabled={busy || queueCount === 0}
              className="px-6 py-4 rounded-2xl bg-blue-50 text-blue-700 border border-blue-100 font-black uppercase tracking-[0.18em] disabled:opacity-50 flex items-center gap-3"
            >
              <RefreshCw className="w-5 h-5" />
              Sync Queue
            </button>
          </div>

          {!selectedMachine ? (
            <div className="rounded-[1.5rem] border border-amber-200 bg-amber-50 p-4 text-amber-800 text-sm font-medium">
              No registered machine is selected for this nursery, so pairing is disabled. Add or fix a machine record first.
            </div>
          ) : null}

          {!('bluetooth' in navigator) ? (
            <div className="rounded-[1.5rem] border border-amber-200 bg-amber-50 p-4 text-amber-800 text-sm font-medium">
              Web Bluetooth is unavailable in this browser. Use a Chromium-based mobile browser or your packaged app shell to pair BLE hardware.
            </div>
          ) : null}

          <div className="rounded-[1.5rem] border border-stone-200 bg-stone-50 p-4 space-y-3">
            <div className="flex items-center justify-between gap-4">
              <div>
                <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">BLE Trace</p>
                <p className="text-sm font-medium text-stone-600 mt-1">Use this on Android to see exactly where pairing stops.</p>
              </div>
              <button
                onClick={() => setPairingTrace([])}
                type="button"
                className="text-xs font-black uppercase tracking-[0.18em] text-stone-500"
              >
                Clear
              </button>
            </div>
            <div className="rounded-2xl bg-white border border-stone-200 p-3 min-h-28">
              {pairingTrace.length > 0 ? (
                <div className="space-y-2">
                  {pairingTrace.map((line, index) => (
                    <p key={`${line}-${index}`} className="font-mono text-xs text-stone-700 break-words">
                      {line}
                    </p>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-stone-400 font-medium">No pairing events yet. Tap `Secure Pair` to start the trace.</p>
              )}
            </div>
          </div>
        </div>

        <div className="bg-stone-900 text-white rounded-[2rem] p-6 shadow-xl space-y-4 overflow-hidden relative">
          <div className="absolute top-0 right-0 w-40 h-40 rounded-full bg-emerald-500/20 blur-3xl -mr-10 -mt-10" />
          <div className="relative z-10">
            <p className="text-[10px] font-black text-emerald-400 uppercase tracking-[0.24em]">Latest Scan Packet</p>
            <h2 className="text-2xl font-bold mt-2">Machine Input Stream</h2>
          </div>
          <div className="relative z-10 rounded-[1.5rem] bg-white/5 border border-white/10 p-5 space-y-4">
            <div>
              <p className="text-[10px] uppercase tracking-[0.22em] text-stone-400 font-black">RFID Tag</p>
              <p className="font-mono text-lg font-bold text-white mt-1">{lastScan?.rfidTag || 'Waiting for scan...'}</p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-[0.22em] text-stone-400 font-black">Machine ID</p>
              <p className="font-bold text-white mt-1">{lastScan?.machineId || connectionState.machineId || 'No machine session yet'}</p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-[0.22em] text-stone-400 font-black">Timestamp</p>
              <p className="font-bold text-white mt-1">{lastScan?.timestamp ? new Date(lastScan.timestamp).toLocaleString() : 'Waiting for event'}</p>
            </div>
          </div>
          <div className="relative z-10 flex items-center gap-3 rounded-[1.5rem] px-4 py-4 bg-white/5 border border-white/10">
            {navigator.onLine ? <CheckCircle2 className="w-5 h-5 text-emerald-400" /> : <CloudOff className="w-5 h-5 text-amber-300" />}
            <p className="text-sm font-medium text-stone-200">
              {navigator.onLine ? 'Real-time sync is active for owner visibility.' : 'Offline mode active. Actions will auto-sync when connectivity returns.'}
            </p>
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 xl:grid-cols-[1fr_1fr] gap-6">
        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-6 space-y-5">
          <div className="flex items-center justify-between gap-4">
            <div>
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em]">RFID Mapping</p>
              <h2 className="text-2xl font-bold text-stone-900 mt-2">Permanent Plant Resolution</h2>
            </div>
            <div className={cn(
              'px-3 py-2 rounded-full text-xs font-black uppercase tracking-[0.18em]',
              resolvedPlant ? 'bg-emerald-100 text-emerald-700' : 'bg-amber-50 text-amber-700',
            )}>
              {resolvedPlant ? 'Linked Plant Found' : 'Needs Link'}
            </div>
          </div>

          {resolvedPlant ? (
            <div className="rounded-[1.75rem] border border-emerald-100 bg-emerald-50/60 p-5 space-y-4">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <p className="text-[10px] font-black text-emerald-600 uppercase tracking-[0.22em]">Resolved Plant</p>
                  <h3 className="text-xl font-bold text-stone-900 mt-2">{resolvedPlant.plantCode}</h3>
                  <p className="text-stone-500 font-medium mt-1">{resolvedPlant.varietyName || 'Unknown variety'}</p>
                </div>
                <div className="w-14 h-14 rounded-2xl bg-white text-emerald-600 flex items-center justify-center">
                  <Sprout className="w-7 h-7" />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Plant ID</p>
                  <p className="font-bold text-stone-900 mt-1">{resolvedPlant.id}</p>
                </div>
                <div>
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Planted</p>
                  <p className="font-bold text-stone-900 mt-1">{formatDate(resolvedPlant.plantedDate)}</p>
                </div>
              </div>
              <button
                onClick={() => {
                  setActionOpen((current) => !current);
                  if (!actionOpen) resetActionForm();
                }}
                className="w-full px-6 py-4 rounded-2xl bg-stone-900 text-white font-black uppercase tracking-[0.18em] flex items-center justify-center gap-3"
              >
                <PlusCircle className="w-5 h-5" />
                {actionOpen ? 'Close Action Composer' : 'Add New Action'}
              </button>
            </div>
          ) : pendingPlantDraft ? (
            <div className="rounded-[1.75rem] border border-amber-100 bg-amber-50/60 p-5 space-y-5">
              <div>
                <p className="text-[10px] font-black text-amber-700 uppercase tracking-[0.22em]">First-Time RFID Setup</p>
                <h3 className="text-xl font-bold text-stone-900 mt-2">Create and Link New Plant</h3>
                <p className="text-sm text-stone-600 mt-2">
                  This RFID is new. Once you save this plant, it will be linked here and visible in the nursery owner plant list.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-[1.25rem] bg-white border border-amber-100 p-4">
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">RFID Tag</p>
                  <p className="font-mono text-sm font-bold text-stone-900 mt-2 break-all">{pendingPlantDraft.rfidTag}</p>
                </div>
                <div className="rounded-[1.25rem] bg-white border border-amber-100 p-4">
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Plant ID</p>
                  <p className="font-mono text-sm font-bold text-stone-900 mt-2 break-all">{pendingPlantDraft.plantCode}</p>
                </div>
                <div className="rounded-[1.25rem] bg-white border border-amber-100 p-4 md:col-span-2">
                  <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Unique QR Code</p>
                  <p className="font-mono text-sm font-bold text-stone-900 mt-2 break-all">{pendingPlantDraft.qrCode}</p>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Plant Variety Name</label>
                  <input
                    value={pendingPlantDraft.varietyName}
                    onChange={(event) =>
                      setPendingPlantDraft((current) =>
                        current ? { ...current, varietyName: event.target.value } : current,
                      )
                    }
                    placeholder="Example: Walnut Chandler"
                    className="w-full px-4 py-4 rounded-2xl bg-white border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Plant Type</label>
                  <input
                    value={pendingPlantDraft.plantType}
                    onChange={(event) =>
                      setPendingPlantDraft((current) =>
                        current ? { ...current, plantType: event.target.value } : current,
                      )
                    }
                    placeholder="Example: Walnut / Grafted / Seedling"
                    className="w-full px-4 py-4 rounded-2xl bg-white border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                  />
                </div>
              </div>

              <div className="space-y-2">
                <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Date of Planted</label>
                <input
                  type="date"
                  value={pendingPlantDraft.plantedDate}
                  onChange={(event) =>
                    setPendingPlantDraft((current) =>
                      current ? { ...current, plantedDate: event.target.value } : current,
                    )
                  }
                  className="w-full px-4 py-4 rounded-2xl bg-white border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                />
              </div>

              <div className="flex flex-wrap gap-3">
                <button
                  onClick={handleCreatePlantFromDraft}
                  disabled={busy}
                  className="px-6 py-4 rounded-2xl bg-emerald-600 text-white font-black uppercase tracking-[0.18em] shadow-lg shadow-emerald-600/20 disabled:opacity-50 flex items-center gap-3"
                >
                  {busy ? <Loader2 className="w-5 h-5 animate-spin" /> : <PlusCircle className="w-5 h-5" />}
                  Save Plant and Link RFID
                </button>
                <button
                  onClick={() => resetPendingPlantDraft(lastScan?.rfidTag)}
                  type="button"
                  className="px-6 py-4 rounded-2xl bg-white border border-stone-200 text-stone-700 font-black uppercase tracking-[0.18em]"
                >
                  Regenerate IDs
                </button>
              </div>
            </div>
          ) : (
            <div className="rounded-[1.75rem] border border-dashed border-stone-200 bg-stone-50 p-6">
              <p className="font-bold text-stone-900">Unlinked RFID detected</p>
              <p className="text-sm text-stone-500 mt-2">
                Choose an existing plant ID from this nursery. Once linked, the RFID mapping cannot be reassigned.
              </p>

              <div className="mt-5 space-y-3">
                <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Search Existing Plants</label>
                <div className="relative">
                  <Search className="w-4 h-4 text-stone-400 absolute left-4 top-1/2 -translate-y-1/2" />
                  <input
                    value={linkSearch}
                    onChange={(event) => setLinkSearch(event.target.value)}
                    placeholder="Search plant code"
                    className="w-full pl-11 pr-4 py-4 rounded-2xl bg-white border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                  />
                </div>
              </div>

              <div className="mt-4 rounded-[1.5rem] border border-stone-200 bg-white overflow-hidden">
                {loadingCandidates ? (
                  <div className="p-6 text-center text-stone-400 font-medium">Loading plant IDs...</div>
                ) : linkCandidates.length === 0 ? (
                  <div className="p-6 text-center text-stone-400 font-medium">No plants found in this nursery scope.</div>
                ) : (
                  <div className="max-h-72 overflow-y-auto divide-y divide-stone-100">
                    {linkCandidates.map((plant) => (
                      <button
                        key={plant.id}
                        onClick={() => setSelectedPlantId(plant.id)}
                        className={cn(
                          'w-full text-left p-4 transition-colors',
                          selectedPlantId === plant.id ? 'bg-emerald-50' : 'hover:bg-stone-50',
                        )}
                      >
                        <div className="flex items-center justify-between gap-4">
                          <div>
                            <p className="font-bold text-stone-900">{plant.plantCode}</p>
                            <p className="text-sm text-stone-500 mt-1">{plant.varietyName || 'Unknown variety'}</p>
                          </div>
                          <div className="text-right">
                            <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Current Tag</p>
                            <p className="font-mono text-xs text-stone-700 mt-1">{plant.nfcUid || 'Unlinked'}</p>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <button
                onClick={handlePermanentLink}
                disabled={busy || !selectedPlantId || !lastScan?.rfidTag}
                className="mt-5 w-full px-6 py-4 rounded-2xl bg-emerald-600 text-white font-black uppercase tracking-[0.18em] disabled:opacity-50 flex items-center justify-center gap-3"
              >
                {busy ? <Loader2 className="w-5 h-5 animate-spin" /> : <Link2 className="w-5 h-5" />}
                Permanently Link RFID to Plant ID
              </button>
            </div>
          )}
        </div>

        <div className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-6 space-y-5">
          <div>
            <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em]">Action Policy</p>
            <h2 className="text-2xl font-bold text-stone-900 mt-2">Audit-Safe Rules</h2>
          </div>
          <div className="space-y-3">
            {[
              'All plant actions stay scoped to the active nursery_id.',
              'Every action stores worker identity, machine identity, and timestamp.',
              'RFID mappings are treated as permanent once assigned.',
              'Action history is append-only and intended for real-time owner visibility.',
              'Offline writes queue locally and sync back without dropping audit data.',
            ].map((item) => (
              <div key={item} className="flex items-start gap-3 rounded-[1.25rem] bg-stone-50 border border-stone-100 p-4">
                <CheckCircle2 className="w-5 h-5 text-emerald-600 mt-0.5 shrink-0" />
                <p className="text-sm font-medium text-stone-700">{item}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {actionOpen && resolvedPlant ? (
        <section className="bg-white rounded-[2rem] border border-stone-100 shadow-sm p-6 space-y-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-[10px] font-black text-stone-400 uppercase tracking-[0.24em]">Append-Only Action</p>
              <h2 className="text-2xl font-bold text-stone-900 mt-2">Add New Action for {resolvedPlant.plantCode}</h2>
            </div>
            <div className="px-4 py-2 rounded-full bg-stone-100 text-stone-600 text-xs font-black uppercase tracking-[0.18em]">
              Machine {lastScan?.machineId || connectionState.machineId}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {actionOptions.map((option) => (
              <button
                key={option.value}
                onClick={() => setFormData((current) => ({ ...current, actionType: option.value }))}
                className={cn(
                  'text-left rounded-[1.5rem] border p-4 transition-all',
                  formData.actionType === option.value
                    ? 'border-emerald-500 bg-emerald-50 shadow-sm'
                    : 'border-stone-200 hover:border-stone-300 bg-white',
                )}
              >
                <p className="font-bold text-stone-900">{option.label}</p>
                <p className="text-sm text-stone-500 mt-1">{option.hint}</p>
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Quantity</label>
              <input
                type="number"
                value={formData.quantity}
                onChange={(event) => setFormData((current) => ({ ...current, quantity: event.target.value }))}
                placeholder="Optional amount"
                className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
              />
            </div>
            <div className="space-y-2">
              <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Unit</label>
              <input
                value={formData.unit}
                onChange={(event) => setFormData((current) => ({ ...current, unit: event.target.value }))}
                placeholder="L, ml, g, minutes..."
                className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
              />
            </div>
          </div>

          {formData.actionType === 'custom' ? (
            <div className="space-y-2">
              <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Custom Action Label</label>
              <input
                value={formData.customLabel}
                onChange={(event) => setFormData((current) => ({ ...current, customLabel: event.target.value }))}
                placeholder="Example: root-zone flush"
                className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
              />
            </div>
          ) : null}

          {formData.actionType === 'grafting' ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-2">
                <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Parent Plant ID</label>
                <select
                  value={formData.parentPlantId}
                  onChange={(event) => setFormData((current) => ({ ...current, parentPlantId: event.target.value }))}
                  className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                >
                  <option value={resolvedPlant.id}>{resolvedPlant.plantCode}</option>
                  {linkCandidates.filter((plant) => plant.id !== resolvedPlant.id).slice(0, 20).map((plant) => (
                    <option key={plant.id} value={plant.id}>
                      {plant.plantCode}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-2">
                <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Donor Plant ID</label>
                <select
                  value={formData.donorPlantId}
                  onChange={(event) => setFormData((current) => ({ ...current, donorPlantId: event.target.value }))}
                  className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                >
                  <option value="">Select donor plant</option>
                  {linkCandidates.filter((plant) => plant.id !== formData.parentPlantId).slice(0, 20).map((plant) => (
                    <option key={plant.id} value={plant.id}>
                      {plant.plantCode}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-2">
                <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Graft Method</label>
                <input
                  value={formData.graftMethod}
                  onChange={(event) => setFormData((current) => ({ ...current, graftMethod: event.target.value }))}
                  placeholder="Cleft, whip, bark..."
                  className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                />
              </div>
              <div className="space-y-2">
                <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Union Status</label>
                <select
                  value={formData.unionStatus}
                  onChange={(event) => setFormData((current) => ({ ...current, unionStatus: event.target.value }))}
                  className="w-full px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
                >
                  <option value="pending">Pending</option>
                  <option value="successful">Successful</option>
                  <option value="failed">Failed</option>
                </select>
              </div>
            </div>
          ) : null}

          <div className="space-y-2">
            <label className="text-[10px] font-black text-stone-400 uppercase tracking-[0.22em]">Notes</label>
            <textarea
              value={formData.notes}
              onChange={(event) => setFormData((current) => ({ ...current, notes: event.target.value }))}
              placeholder="Add observations, treatment details, or inspection notes..."
              className="w-full min-h-[130px] px-4 py-4 rounded-2xl bg-stone-50 border border-stone-200 outline-none focus:border-emerald-500 font-medium"
            />
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              onClick={handleActionSubmit}
              disabled={busy}
              className="px-6 py-4 rounded-2xl bg-emerald-600 text-white font-black uppercase tracking-[0.18em] shadow-lg shadow-emerald-600/20 disabled:opacity-50 flex items-center gap-3"
            >
              {busy ? <Loader2 className="w-5 h-5 animate-spin" /> : <PlusCircle className="w-5 h-5" />}
              Save Append-Only Action
            </button>
            <button
              onClick={() => {
                setActionOpen(false);
                resetActionForm();
              }}
              className="px-6 py-4 rounded-2xl bg-white border border-stone-200 text-stone-700 font-black uppercase tracking-[0.18em]"
            >
              Cancel
            </button>
          </div>
        </section>
      ) : null}
    </div>
  );
}
