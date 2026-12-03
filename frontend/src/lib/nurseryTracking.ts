import { supabase } from './supabase';
import type {
  ActionFilters,
  BluetoothMachineConnection,
  GraftMetadata,
  NurseryMachine,
  Plant,
  PlantAction,
  PlantActionType,
  RfidScanEvent,
} from '../types';

const BLE_PROFILES = [
  {
    serviceUuid: '4fafc201-1fb5-459e-8fcc-c5c9c331914b',
    characteristicUuid: 'beb5483e-36e1-4688-b7f5-ea07361b26a8',
  },
  {
    serviceUuid: '0000ffe0-0000-1000-8000-00805f9b34fb',
    characteristicUuid: '0000ffe1-0000-1000-8000-00805f9b34fb',
  },
] as const;
const OFFLINE_QUEUE_KEY = 'plantiq-offline-actions-v1';

type QueueActionInput = {
  plantId: string;
  nurseryId: string;
  workerId: string;
  machineId: string;
  actionType: PlantActionType;
  timestamp?: string;
  metadata?: Record<string, any>;
  graft?: GraftMetadata;
};

type QueueItem = QueueActionInput & {
  queuedAt: string;
};

const textDecoder = new TextDecoder();

function wait(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

async function retry<T>(fn: () => Promise<T>, attempts = 3, delayMs = 300): Promise<T> {
  let lastError: unknown;

  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      if (attempt < attempts - 1) {
        await wait(delayMs);
      }
    }
  }

  throw lastError;
}

function mapPlant(row: any): Plant {
  return {
    id: row.id,
    nurseryId: row.nursery_id,
    zoneId: row.zone_id,
    varietyId: row.variety_id,
    qrCode: row.qr_code,
    plantCode: row.plant_code,
    status: row.status || 'active',
    stage: row.stage,
    health: row.current_health || row.health || 'healthy',
    plantedDate: row.planted_date,
    photoUrl: row.photo_url,
    nfcUid: row.nfc_uid || row.rfid_tag,
    varietyName: row.variety_name || row.plant_varieties?.name,
    zoneName: row.zone_name || row.zones?.name,
    notes: row.notes,
    lastWateredAt: row.last_watered_at,
    lastFertilizedAt: row.last_fertilized_at,
  } as Plant;
}

export function generatePlantCode() {
  const stamp = Date.now().toString(36).slice(-5).toUpperCase();
  const random = Math.random().toString(36).slice(2, 6).toUpperCase();
  return `PIQ-${stamp}-${random}`;
}

export function generateQrCode() {
  return crypto.randomUUID ? crypto.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function mapMachine(row: any): NurseryMachine {
  return {
    id: row.id,
    nurseryId: row.nursery_id,
    machineId: row.machine_id || row.id,
    bluetoothId: row.bluetooth_id,
    name: row.name,
    status: row.status || 'offline',
    lastSeenAt: row.last_seen_at,
  };
}

function mapAction(row: any): PlantAction {
  return {
    id: row.action_id || row.id,
    plantId: row.plant_id,
    nurseryId: row.nursery_id,
    workerId: row.worker_id,
    workerName: row.workers?.full_name,
    machineId: row.machine_id,
    machineName: row.machines?.name || row.machines?.machine_id,
    actionType: row.action_type,
    timestamp: row.timestamp,
    metadata: row.metadata || {},
    graft: row.metadata?.graft,
    plantCode: row.plants?.plant_code,
    plantVarietyName: row.plants?.variety_name || row.plants?.plant_varieties?.name,
  };
}

function readQueue(): QueueItem[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(OFFLINE_QUEUE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function writeQueue(queue: QueueItem[]) {
  if (typeof window === 'undefined') return;
  window.localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify(queue));
}

export function getOfflineQueuedActionsCount() {
  return readQueue().length;
}

export function queueOfflineAction(input: QueueActionInput) {
  const queue = readQueue();
  queue.push({
    ...input,
    queuedAt: new Date().toISOString(),
  });
  writeQueue(queue);
}

export async function syncOfflineActions() {
  const queue = readQueue();
  if (!queue.length) return { synced: 0, failed: 0 };

  const remaining: QueueItem[] = [];
  let synced = 0;

  for (const item of queue) {
    try {
      await createPlantAction(item);
      synced += 1;
    } catch {
      remaining.push(item);
    }
  }

  writeQueue(remaining);
  return { synced, failed: remaining.length };
}

export async function fetchNurseryMachines(nurseryId: string) {
  const { data, error } = await supabase
    .from('machines')
    .select('*')
    .eq('nursery_id', nurseryId)
    .order('machine_id', { ascending: true });

  if (error) throw error;
  return (data || []).map(mapMachine);
}

export async function findWorkerRecord(userId: string, nurseryId: string) {
  const { data, error } = await supabase
    .from('workers')
    .select('id, full_name, nursery_id')
    .eq('user_id', userId)
    .eq('nursery_id', nurseryId)
    .maybeSingle();

  if (error) throw error;
  return data;
}

export async function fetchPlantsForLinking(nurseryId: string, search = '') {
  let query = supabase
    .from('plants')
    .select('id, nursery_id, variety_id, qr_code, plant_code, status, stage, current_health, planted_date, photo_url, nfc_uid, rfid_tag, variety_name, plant_varieties(name)')
    .eq('nursery_id', nurseryId)
    .order('planted_date', { ascending: false })
    .limit(20);

  if (search.trim()) {
    query = query.or(`plant_code.ilike.%${search.trim()}%,qr_code.ilike.%${search.trim()}%`);
  }

  const { data, error } = await query;
  if (error) throw error;
  return (data || []).map(mapPlant);
}

export async function fetchPlantByRfidTag(nurseryId: string, rfidTag: string) {
  const { data, error } = await supabase
    .from('plants')
    .select('*, plant_varieties(name), zones(name)')
    .eq('nursery_id', nurseryId)
    .or(`rfid_tag.eq.${rfidTag},nfc_uid.eq.${rfidTag}`)
    .limit(1)
    .maybeSingle();

  if (error) throw error;
  return data ? mapPlant(data) : null;
}

export async function linkRfidToPlant(params: {
  nurseryId: string;
  plantId: string;
  rfidTag: string;
  workerId: string;
}) {
  const { nurseryId, plantId, rfidTag, workerId } = params;

  const { data: existingTag, error: existingTagError } = await supabase
    .from('plants')
    .select('id, plant_code, rfid_tag, nursery_id')
    .eq('nursery_id', nurseryId)
    .or(`rfid_tag.eq.${rfidTag},nfc_uid.eq.${rfidTag}`)
    .maybeSingle();

  if (existingTagError) throw existingTagError;
  if (existingTag && existingTag.id !== plantId) {
    throw new Error(`RFID tag ${rfidTag} is permanently linked to plant ${existingTag.plant_code}.`);
  }

  const { data: targetPlant, error: plantError } = await supabase
    .from('plants')
    .select('id, plant_code, rfid_tag, nfc_uid, nursery_id')
    .eq('id', plantId)
    .eq('nursery_id', nurseryId)
    .maybeSingle();

  if (plantError) throw plantError;
  if (!targetPlant) {
    throw new Error('Plant not found in this nursery.');
  }

  const currentTag = targetPlant.rfid_tag || targetPlant.nfc_uid;
  if (currentTag && currentTag !== rfidTag) {
    throw new Error(`Plant ${targetPlant.plant_code} already has permanent RFID mapping ${currentTag}.`);
  }

  const { error } = await supabase
    .from('plants')
    .update({
      rfid_tag: rfidTag,
      nfc_uid: rfidTag,
      linked_by_worker_id: workerId,
      linked_at: new Date().toISOString(),
    })
    .eq('id', plantId)
    .eq('nursery_id', nurseryId)
    .is('rfid_tag', null);

  if (error) throw error;

  return fetchPlantByRfidTag(nurseryId, rfidTag);
}

export async function createPlantForRfid(params: {
  nurseryId: string;
  rfidTag: string;
  workerId: string;
  varietyName: string;
  plantType: string;
  plantedDate: string;
  plantCode?: string;
  qrCode?: string;
}) {
  const existingPlant = await fetchPlantByRfidTag(params.nurseryId, params.rfidTag);
  if (existingPlant) {
    return existingPlant;
  }

  const normalizedVarietyName = params.varietyName.trim();
  const normalizedPlantType = params.plantType.trim() || 'General';
  if (!normalizedVarietyName) {
    throw new Error('Plant variety is required.');
  }

  let varietyId: string | null = null;
  try {
    const { data: existingVariety } = await supabase
      .from('plant_varieties')
      .select('id, name')
      .ilike('name', normalizedVarietyName)
      .limit(1)
      .maybeSingle();

    if (existingVariety?.id) {
      varietyId = existingVariety.id;
    }
  } catch {
    // Keep worker RFID onboarding independent from plant_varieties RLS rules.
  }

  const insertPayload = {
    nursery_id: params.nurseryId,
    variety_id: varietyId,
    variety_name: normalizedVarietyName,
    zone_id: null,
    qr_code: params.qrCode || generateQrCode(),
    plant_code: params.plantCode || generatePlantCode(),
    status: 'active',
    stage: 'seedling',
    planted_date: params.plantedDate,
    current_health: 'healthy',
    rfid_tag: params.rfidTag,
    nfc_uid: params.rfidTag,
    source: normalizedPlantType,
    notes: `Plant Type: ${normalizedPlantType}`,
    linked_by_worker_id: params.workerId,
    linked_at: new Date().toISOString(),
    created_at: new Date().toISOString(),
  };

  // Insert without variety_id to avoid RLS issues on plant_varieties table
  const { data: insertedData, error: insertError } = await supabase
    .from('plants')
    .insert({
      ...insertPayload,
      variety_id: null, // Explicitly set to null to bypass any RLS checks on plant_varieties
    })
    .select()
    .single();

  if (insertError) throw insertError;

  // Map the plant with the variety_name we already have from the input
  return mapPlant({ ...insertedData, variety_name: normalizedVarietyName });
}

export async function createPlantAction(input: QueueActionInput) {
  const payload = {
    plant_id: input.plantId,
    nursery_id: input.nurseryId,
    worker_id: input.workerId,
    machine_id: input.machineId,
    action_type: input.actionType,
    timestamp: input.timestamp || new Date().toISOString(),
    metadata: {
      ...(input.metadata || {}),
      graft: input.graft || null,
    },
  };

  const { data, error } = await supabase
    .from('actions')
    .insert(payload)
    .select('*, workers(full_name), plants(plant_code, variety_name, plant_varieties(name))')
    .single();

  if (error) throw error;
  return mapAction(data);
}

export async function fetchPlantActions(nurseryId: string, filters: ActionFilters = {}) {
  let query = supabase
    .from('actions')
    .select('*, workers(full_name), plants(plant_code, variety_name, plant_varieties(name))')
    .eq('nursery_id', nurseryId)
    .order('timestamp', { ascending: false })
    .limit(100);

  if (filters.workerId) query = query.eq('worker_id', filters.workerId);
  if (filters.machineId) query = query.eq('machine_id', filters.machineId);
  if (filters.plantId) query = query.eq('plant_id', filters.plantId);
  if (filters.actionType) query = query.eq('action_type', filters.actionType);
  if (filters.from) query = query.gte('timestamp', filters.from);
  if (filters.to) query = query.lte('timestamp', filters.to);

  const { data, error } = await query;
  if (error) throw error;
  return (data || []).map(mapAction);
}

export async function fetchOwnerFeed(nurseryId: string) {
  return fetchPlantActions(nurseryId);
}

export function subscribeToPlantActions(
  nurseryId: string,
  onEvent: (action: PlantAction) => void,
) {
  const channel = supabase
    .channel(`actions-feed-${nurseryId}`)
    .on(
      'postgres_changes',
      {
        event: 'INSERT',
        schema: 'public',
        table: 'actions',
        filter: `nursery_id=eq.${nurseryId}`,
      },
      async (payload) => {
        try {
          const { data, error } = await supabase
            .from('actions')
            .select('*, workers(full_name), plants(plant_code, variety_name, plant_varieties(name))')
            .eq('id', payload.new.id)
            .single();

          if (error) throw error;
          onEvent(mapAction(data));
        } catch (error) {
          console.error('Failed to hydrate realtime action payload', error);
        }
      },
    )
    .subscribe();

  return channel;
}

export async function validateMachineForNursery(params: {
  nurseryId: string;
  machineId?: string;
  bluetoothId?: string;
}) {
  let query = supabase
    .from('machines')
    .select('*')
    .eq('nursery_id', params.nurseryId)
    .limit(1);

  if (params.machineId) {
    query = query.eq('machine_id', params.machineId);
  } else if (params.bluetoothId) {
    query = query.eq('bluetooth_id', params.bluetoothId);
  }

  const { data, error } = await query.maybeSingle();
  if (error) throw error;
  return data ? mapMachine(data) : null;
}

export async function pairBluetoothMachine(params: {
  nurseryId: string;
  knownMachine?: NurseryMachine | null;
  onScan: (event: RfidScanEvent) => Promise<void> | void;
  onDisconnect?: () => void;
  onStatus?: (status: string) => void;
}) {
  params.onStatus?.('Checking Web Bluetooth support');
  if (!('bluetooth' in navigator)) {
    throw new Error('Web Bluetooth is not supported in this browser.');
  }
  params.onStatus?.('Opening Bluetooth device chooser');

  const requestedDevice = await (navigator as any).bluetooth.requestDevice({
    acceptAllDevices: true,
    optionalServices: BLE_PROFILES.map((profile) => profile.serviceUuid),
  });
  params.onStatus?.(`Device selected: ${requestedDevice.name || 'Unnamed BLE device'}`);

  const bluetoothId = requestedDevice.id;
  let validatedMachine =
    params.knownMachine ||
    (await validateMachineForNursery({
      nurseryId: params.nurseryId,
      bluetoothId,
    }));

  // Auto-register new machines on first pairing
  if (!validatedMachine) {
    params.onStatus?.('Registering new machine...');
    const newMachine = {
      nursery_id: params.nurseryId,
      machine_id: bluetoothId,
      bluetooth_id: bluetoothId,
      name: requestedDevice.name || 'Bluetooth Entry Machine',
      status: 'paired',
      last_seen_at: new Date().toISOString(),
    };

    try {
      const { data: insertedMachine, error: insertError } = await supabase
        .from('machines')
        .insert([newMachine])
        .select()
        .single();

      if (insertError) {
        console.error('Machine registration failed:', insertError);
        params.onStatus?.('Error: Machine registration failed - ' + insertError.message);
        throw insertError;
      }

      if (insertedMachine) {
        validatedMachine = mapMachine(insertedMachine);
        params.onStatus?.(`✓ Machine registered: ${insertedMachine.machine_id}`);
      }
    } catch (err: any) {
      console.error('Error registering machine:', err);
      params.onStatus?.('Error: Could not register machine - ' + (err.message || 'Unknown error'));
      throw new Error(`Failed to register Bluetooth machine: ${err.message || 'Unknown error'}`);
    }
  }

  const activeMachine: NurseryMachine = validatedMachine || {
    id: bluetoothId || requestedDevice.name || 'ble-machine',
    nurseryId: params.nurseryId,
    machineId: bluetoothId || requestedDevice.name || 'ble-machine',
    bluetoothId,
    name: requestedDevice.name || 'Bluetooth Entry Machine',
    status: 'paired',
    lastSeenAt: new Date().toISOString(),
  };

  params.onStatus?.(
    validatedMachine
      ? `Machine validated: ${activeMachine.name || activeMachine.machineId}`
      : `Machine registry missing; using fallback machine ${activeMachine.machineId}`,
  );

  const server = await retry(async () => {
    params.onStatus?.('Connecting to GATT server');
    const connectedServer = await requestedDevice.gatt?.connect();
    if (!connectedServer) {
      throw new Error('Unable to establish secure Bluetooth pairing.');
    }
    return connectedServer;
  }, 2, 250);
  params.onStatus?.('GATT server connected');

  let characteristic: {
    writeValueWithoutResponse?: (value: BufferSource) => Promise<void>;
    writeValue: (value: BufferSource) => Promise<void>;
    startNotifications?: () => Promise<unknown>;
    stopNotifications?: () => Promise<unknown>;
    addEventListener?: (type: string, listener: EventListenerOrEventListenerObject) => void;
    removeEventListener?: (type: string, listener: EventListenerOrEventListenerObject) => void;
  } | null = null;

  for (const profile of BLE_PROFILES) {
    try {
      params.onStatus?.(`Looking for service ${profile.serviceUuid}`);
      const service: any = await retry(
        () => server.getPrimaryService(profile.serviceUuid),
        3,
        350,
      );
      params.onStatus?.(`Service found: ${profile.serviceUuid}`);
      params.onStatus?.(`Looking for characteristic ${profile.characteristicUuid}`);
      characteristic = await retry(
        () => service.getCharacteristic(profile.characteristicUuid),
        3,
        350,
      );
      params.onStatus?.(`Characteristic found: ${profile.characteristicUuid}`);
      break;
    } catch {
      // Try the next supported BLE profile.
    }
  }

  if (!characteristic) {
    if (requestedDevice.gatt?.connected) {
      requestedDevice.gatt.disconnect();
    }
    throw new Error('Connected to the machine, but no supported BLE service/characteristic was found. Confirm the ESP32 UUIDs match the web app.');
  }

  params.onStatus?.('Starting BLE notifications');
  await retry(() => characteristic!.startNotifications(), 3, 350);
  params.onStatus?.('Notifications started');

  let latestScan: RfidScanEvent | null = null;

  const handleNotification = async (event: Event) => {
    const target = event.target as any;
    const value = target.value;
    if (!value) return;

    const raw = textDecoder
      .decode(value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength))
      .trim();
    if (!raw) return;

    let parsed: Partial<RfidScanEvent> = {};

    try {
      parsed = JSON.parse(raw);
    } catch {
      parsed = { rfidTag: raw };
    }

    latestScan = {
      rfidTag: parsed.rfidTag || raw,
      machineId: parsed.machineId || activeMachine.machineId,
      timestamp: parsed.timestamp || new Date().toISOString(),
    };

    await params.onScan(latestScan);
  };

  characteristic.addEventListener('characteristicvaluechanged', handleNotification);

  const handleGattDisconnect = () => {
    characteristic?.removeEventListener('characteristicvaluechanged', handleNotification);
    params.onStatus?.('BLE device disconnected');
    params.onDisconnect?.();
  };

  requestedDevice.addEventListener('gattserverdisconnected', handleGattDisconnect);

  const connection: BluetoothMachineConnection = {
    deviceId: requestedDevice.id,
    deviceName: requestedDevice.name || activeMachine.name || activeMachine.machineId,
    bluetoothId,
    machine: activeMachine,
    isConnected: true,
    lastScan: latestScan,
  };
  params.onStatus?.('Machine pairing complete');

  const disconnect = async () => {
    characteristic.removeEventListener('characteristicvaluechanged', handleNotification);
    requestedDevice.removeEventListener('gattserverdisconnected', handleGattDisconnect);
    try {
      await characteristic.stopNotifications();
    } catch {
      // Ignore notification cleanup errors during disconnect.
    }
    if (requestedDevice.gatt?.connected) {
      requestedDevice.gatt.disconnect();
    }
  };

  return {
    connection,
    disconnect,
  };
}
