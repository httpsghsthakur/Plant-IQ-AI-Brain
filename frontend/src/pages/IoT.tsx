import React, { Suspense, lazy, useState, useEffect, useEffectEvent } from "react";
import { 
  Thermometer, 
  Droplets, 
  Sun, 
  Wind, 
  AlertTriangle, 
  Plus, 
  RefreshCw,
  Activity,
  MapPin,
  Battery,
  Wifi,
  CheckCircle2,
  X,
  Clock,
  ShieldAlert,
  Siren,
  BadgeAlert,
  LoaderCircle
} from "lucide-react";
import { 
  LineChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  AreaChart,
  Area
} from "recharts";
import { UserProfile, SensorAlert } from "../types";
import { cn } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { supabase } from "../lib/supabase";
import { format, formatDistanceToNow } from "date-fns";

const WeatherForecast = lazy(() => import("../components/dashboard/WeatherForecast"));
const REFRESH_INTERVAL_MS = 10_000;

interface GroupedSensor {
  id: string;
  deviceId: string;
  location?: string;
  battery: number;
  status: 'healthy' | 'warning' | 'critical' | 'offline';
  lastUpdated: string;
  readings: {
    temperature?: number;
    humidity?: number;
    soil_moisture?: number;
    soil_temp?: number;
    soil_temperature?: number;
    light?: number;
    ph?: number;
    pump_status?: string;
  };
  units: {
    [key: string]: string;
  };
}

interface SensorMeta {
  deviceId: string;
  location: string;
}

interface AlertView extends SensorAlert {
  sensorName: string;
  sensorLocation: string;
  severity: "critical" | "warning" | "info";
  actionLabel?: string;
}

type NormalizedReading = {
  id: string;
  sensor_id: string;
  nursery_id?: string | null;
  type: string;
  value: number | string;
  unit?: string;
  timestamp: string;
};

const WIDE_READING_KEYS = [
  "temperature",
  "humidity",
  "soil_moisture",
  "soil_temp",
  "soil_temperature",
  "light",
  "ph",
  "pump_status",
] as const;

function getReadingSensorId(row: any): string {
  return String(
    row?.sensor_id ||
    row?.sensorId ||
    row?.device_id ||
    row?.deviceId ||
    row?.sensor ||
    row?.sensor_name ||
    row?.esp_id ||
    row?.esp32_id ||
    row?.mac_address ||
    "esp32-primary"
  );
}

function getReadingTimestamp(row: any): string | null {
  const timestamp = row?.timestamp || row?.created_at || row?.recorded_at || row?.updated_at;
  return timestamp ? String(timestamp) : null;
}

async function fetchSensorReadings(queryBuilder: any): Promise<any[]> {
  const primary = await queryBuilder.order('created_at', { ascending: false }).limit(300);
  if (!primary.error) {
    return primary.data || [];
  }

  const fallback = await queryBuilder.order('timestamp', { ascending: false }).limit(300);
  if (fallback.error) {
    throw fallback.error;
  }

  return fallback.data || [];
}

function normalizeReadingRows(row: any): NormalizedReading[] {
  const sensorId = getReadingSensorId(row);
  const type = row?.type || row?.reading_type || row?.metric || row?.kind;
  const timestamp = getReadingTimestamp(row);
  const rawValue = row?.value ?? row?.reading_value ?? row?.reading ?? row?.metric_value;

  if (type && rawValue !== undefined && timestamp) {
    return [{
      id: String(row?.id || `${sensorId}-${type}-${timestamp}`),
      sensor_id: sensorId,
      nursery_id: row?.nursery_id || row?.nurseryId || null,
      type: String(type),
      value: rawValue,
      unit: row?.unit || row?.reading_unit || "",
      timestamp,
    }];
  }

  if (!timestamp) {
    return [];
  }

  return WIDE_READING_KEYS.flatMap((key) => {
    const value = row?.[key];
    if (value === undefined || value === null) {
      return [];
    }

    return [{
      id: String(row?.id || `${sensorId}-${key}-${timestamp}`),
      sensor_id: sensorId,
      nursery_id: row?.nursery_id || row?.nurseryId || null,
      type: key,
      value,
      unit: row?.[`${key}_unit`] || row?.unit || "",
      timestamp,
    }];
  });
}

function dedupeReadings(rows: NormalizedReading[]): NormalizedReading[] {
  const deduped = new Map<string, NormalizedReading>();

  rows.forEach((row) => {
    deduped.set(`${row.sensor_id}:${row.type}:${row.timestamp}`, row);
  });

  return Array.from(deduped.values()).sort(
    (a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime(),
  );
}

function buildChartPoints(rows: NormalizedReading[]) {
  const grouped = new Map<string, { time: string; moisture?: number; temp?: number; timestamp: number }>();

  rows.forEach((row) => {
    const date = new Date(row.timestamp);
    const key = date.toISOString();
    const existing = grouped.get(key) || {
      time: format(date, 'HH:mm:ss'),
      timestamp: date.getTime(),
    };

    if (row.type === 'soil_moisture') {
      existing.moisture = Number(row.value);
    }

    if (row.type === 'temperature' || row.type === 'soil_temp' || row.type === 'soil_temperature') {
      existing.temp = Number(row.value);
    }

    grouped.set(key, existing);
  });

  return Array.from(grouped.values())
    .sort((a, b) => a.timestamp - b.timestamp)
    .slice(-20)
    .map(({ timestamp, ...point }) => point)
    .filter((point) => point.moisture !== undefined || point.temp !== undefined);
}

function getWideRowLatestReadings(row: any): { readings: GroupedSensor["readings"]; units: GroupedSensor["units"] } {
  const readings: GroupedSensor["readings"] = {};
  const units: GroupedSensor["units"] = {};

  WIDE_READING_KEYS.forEach((key) => {
    const value = row?.[key];
    if (value !== undefined && value !== null) {
      (readings as Record<string, number | string | undefined>)[key] = value;
      units[key] = row?.[`${key}_unit`] || row?.unit || "";
    }
  });

  return { readings, units };
}

function getAlertSeverity(alert: Pick<SensorAlert, "alert_type" | "message" | "value" | "threshold">): AlertView["severity"] {
  const message = alert.message?.toLowerCase() || "";
  const numericGap =
    typeof alert.value === "number" && typeof alert.threshold === "number"
      ? Math.abs(alert.value - alert.threshold)
      : 0;

  if (alert.alert_type === "offline") {
    return "critical";
  }

  if (alert.alert_type === "low_battery") {
    return typeof alert.value === "number" && alert.value <= 10 ? "critical" : "warning";
  }

  if (message.includes("critical") || message.includes("severe") || numericGap >= 20) {
    return "critical";
  }

  if (message.includes("low") || message.includes("high") || alert.alert_type === "threshold_exceeded") {
    return "warning";
  }

  return "info";
}

function getAlertActionLabel(alert: Pick<SensorAlert, "alert_type" | "message">): string | undefined {
  const message = alert.message?.toLowerCase() || "";

  if (alert.alert_type === "threshold_exceeded" && message.includes("moisture")) {
    return "Irrigate now";
  }

  if (alert.alert_type === "offline") {
    return "Check sensor";
  }

  if (alert.alert_type === "low_battery") {
    return "Replace battery";
  }

  return undefined;
}

function normalizeAlerts(alertRows: any[], sensorMetaById: Map<string, SensorMeta>): AlertView[] {
  const deduped = new Map<string, AlertView>();

  alertRows.forEach((row) => {
    const sensorMeta = sensorMetaById.get(row.sensor_id);
    const normalized: AlertView = {
      ...row,
      sensorName: sensorMeta?.deviceId || "Unknown Sensor",
      sensorLocation: sensorMeta?.location || "Unknown Location",
      severity: getAlertSeverity(row),
      actionLabel: getAlertActionLabel(row),
    };

    deduped.set(normalized.id, normalized);
  });

  return Array.from(deduped.values()).sort((a, b) => {
    const severityWeight = { critical: 0, warning: 1, info: 2 };
    const severityDelta = severityWeight[a.severity] - severityWeight[b.severity];

    if (severityDelta !== 0) {
      return severityDelta;
    }

    return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
  });
}

async function fetchAlertsBySensors(sensorIds: string[]): Promise<any[]> {
  if (!sensorIds.length) {
    return [];
  }

  const { data, error } = await supabase
    .from('sensor_alerts')
    .select('*')
    .in('sensor_id', sensorIds)
    .eq('acknowledged', false)
    .order('created_at', { ascending: false });

  if (error) {
    throw error;
  }

  return data || [];
}

export default function IoT({ user }: { user: UserProfile }) {
  const [sensors, setSensors] = useState<GroupedSensor[]>([]);
  const [alerts, setAlerts] = useState<AlertView[]>([]);
  const [chartData, setChartData] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [connected, setConnected] = useState(true);
  const [alertActionId, setAlertActionId] = useState<string | null>(null);
  const [lastRefreshed, setLastRefreshed] = useState<Date>(new Date());
  const [debugInfo, setDebugInfo] = useState<{
    srCount: number;
    iotCount: number;
    latestSr: any;
    latestIot: any;
    nurseryMatchMode: string;
  }>({ srCount: 0, iotCount: 0, latestSr: null, latestIot: null, nurseryMatchMode: "none" });
  const [toast, setToast] = useState<{ show: boolean; message: string; type: "success" | "error" }>({
    show: false,
    message: "",
    type: "success",
  });

  const applyRealtimeReading = (row: any) => {
    const normalizedRows = normalizeReadingRows(row);
    if (!normalizedRows.length) {
      return;
    }

    const filteredRows = normalizedRows.filter(
      (normalized) => !(user.nurseryId && normalized.nursery_id && normalized.nursery_id !== user.nurseryId),
    );

    if (!filteredRows.length) {
      return;
    }

    setSensors((prev) => {
      let nextSensors = [...prev];

      filteredRows.forEach((normalized) => {
        const existingSensor = nextSensors.find((sensor) => sensor.id === normalized.sensor_id);
        const nextTimestamp = new Date(normalized.timestamp).getTime();

        if (existingSensor) {
          const currentTimestamp = new Date(existingSensor.lastUpdated).getTime();
          const updatedSensor: GroupedSensor = {
            ...existingSensor,
            lastUpdated: nextTimestamp >= currentTimestamp ? normalized.timestamp : existingSensor.lastUpdated,
            readings: {
              ...existingSensor.readings,
              [normalized.type]: normalized.value,
            },
            units: {
              ...existingSensor.units,
              [normalized.type]: normalized.unit || existingSensor.units[normalized.type] || "",
            },
          };

          nextSensors = nextSensors.map((sensor) => (sensor.id === normalized.sensor_id ? updatedSensor : sensor));
        } else {
          nextSensors = [
            {
              id: normalized.sensor_id,
              deviceId: normalized.sensor_id,
              location: "Unknown Location",
              battery: 100,
              status: 'healthy',
              lastUpdated: normalized.timestamp,
              readings: {
                [normalized.type]: normalized.value,
              },
              units: {
                [normalized.type]: normalized.unit || "",
              },
            },
            ...nextSensors,
          ];
        }
      });

      return nextSensors;
    });

    setLastRefreshed(new Date());
  };

  const showToast = (message: string, type: "success" | "error" = "success") => {
    setToast({ show: true, message, type });
    setTimeout(() => setToast({ show: false, message: "", type: "success" }), 3000);
  };

  const fetchAlertsForSensors = async (sensorRows: any[]) => {
    const sensorMetaById = new Map<string, SensorMeta>();

    sensorRows.forEach((sensor) => {
      sensorMetaById.set(sensor.id, {
        deviceId: sensor.device_id || `Sensor-${String(sensor.id).slice(0, 8)}`,
        location: sensor.location_description || "Unknown Location",
      });
    });

    const sensorIds = sensorRows.map((sensor) => sensor.id);
    let alertRows: any[] = [];

    if (user.nurseryId) {
      const { data, error } = await supabase
        .from('sensor_alerts')
        .select('*')
        .eq('nursery_id', user.nurseryId)
        .eq('acknowledged', false)
        .order('created_at', { ascending: false });

      if (!error) {
        alertRows = data || [];
      }
    }

    if (alertRows.length === 0 && sensorIds.length > 0) {
      alertRows = await fetchAlertsBySensors(sensorIds);
    }

    if (alertRows.length === 0) {
      setAlerts([]);
      return;
    }

    const missingSensorIds = Array.from(
      new Set(
        alertRows
          .map((alert) => alert.sensor_id)
          .filter((sensorId) => sensorId && !sensorMetaById.has(sensorId)),
      ),
    );

    if (missingSensorIds.length > 0) {
      const { data: missingSensors, error: missingSensorsError } = await supabase
        .from('iot_sensors')
        .select('id, device_id, location_description')
        .in('id', missingSensorIds);

      if (!missingSensorsError && missingSensors) {
        missingSensors.forEach((sensor) => {
          sensorMetaById.set(sensor.id, {
            deviceId: sensor.device_id || `Sensor-${String(sensor.id).slice(0, 8)}`,
            location: sensor.location_description || "Unknown Location",
          });
        });
      }
    }

    setAlerts(normalizeAlerts(alertRows, sensorMetaById));
  };

  const fetchData = async (mode: "initial" | "background" = "background") => {
    if (mode === "initial") {
      setLoading(true);
    } else {
      setRefreshing(true);
    }

    try {
      let sensorsData: any[] = [];
      let iotReadingsData: NormalizedReading[] = [];
      let srData: NormalizedReading[] = [];
      let latestSensorRows: any[] = [];
      let nurseryMatchMode = "none";

      if (user.nurseryId) {
        console.log('Fetching data for nursery:', user.nurseryId);
        const { data: sData, error: sError } = await supabase
          .from('iot_sensors')
          .select('*')
          .eq('nursery_id', user.nurseryId);
        
        if (sError) throw sError;
        sensorsData = sData || [];

        const sensorIds = sensorsData.map((sensor) => sensor.id).filter(Boolean);

        try {
          const legacyBaseQuery = () => supabase
            .from('sensor_readings')
            .select('*');

          let legacyNurseryData: any[] = [];
          try {
            legacyNurseryData = await fetchSensorReadings(legacyBaseQuery().eq('nursery_id', user.nurseryId));
          } catch (legacyNurseryError) {
            console.warn('sensor_readings nursery_id lookup failed:', legacyNurseryError);
          }

          srData = (legacyNurseryData || []).flatMap(normalizeReadingRows);
          if (srData.length > 0) {
            latestSensorRows = legacyNurseryData || [];
            nurseryMatchMode = "sensor_readings.nursery_id";
          }

          if (srData.length === 0 && sensorIds.length > 0) {
            let legacySensorData: any[] = [];
            try {
              legacySensorData = await fetchSensorReadings(
                supabase
                  .from('sensor_readings')
                  .select('*')
                  .in('sensor_id', sensorIds)
              );
            } catch (legacySensorError) {
              console.warn('sensor_readings sensor_id lookup failed:', legacySensorError);
            }

            if (legacySensorData.length > 0) {
              srData = legacySensorData.flatMap(normalizeReadingRows);
              if (srData.length > 0) {
                latestSensorRows = legacySensorData;
                nurseryMatchMode = "sensor_readings.sensor_id";
              }
            }
          }

          if (srData.length === 0) {
            const latestSensorData = await fetchSensorReadings(
              supabase
                .from('sensor_readings')
                .select('*')
            );

            srData = (latestSensorData || []).flatMap(normalizeReadingRows);
            if (srData.length > 0) {
              latestSensorRows = latestSensorData || [];
              nurseryMatchMode = "sensor_readings.latest";
            }
          }

          const globalLatestSensorData = await fetchSensorReadings(
            supabase
              .from('sensor_readings')
              .select('*')
          );
          const currentLatestTimestamp = latestSensorRows[0]
            ? new Date(getReadingTimestamp(latestSensorRows[0]) || 0).getTime()
            : 0;
          const globalLatestTimestamp = globalLatestSensorData[0]
            ? new Date(getReadingTimestamp(globalLatestSensorData[0]) || 0).getTime()
            : 0;

          if (globalLatestTimestamp > currentLatestTimestamp) {
            latestSensorRows = globalLatestSensorData || [];
            srData = (globalLatestSensorData || []).flatMap(normalizeReadingRows);
            nurseryMatchMode = "sensor_readings.latest_global";
          }
        } catch (legacyError) {
          console.warn('Legacy sensor_readings lookup failed:', legacyError);
        }

        const { data: nurseryReadings, error: nurseryReadingsError } = await supabase
          .from('iot_readings')
          .select('*')
          .eq('nursery_id', user.nurseryId)
          .order('timestamp', { ascending: false })
          .limit(300);

        if (nurseryReadingsError) throw nurseryReadingsError;
        iotReadingsData = (nurseryReadings || []).flatMap(normalizeReadingRows);

        if (!nurseryMatchMode && iotReadingsData.length > 0) {
          nurseryMatchMode = "iot_readings.nursery_id";
        } else if (iotReadingsData.length === 0 && sensorIds.length > 0) {
          const { data: sensorLinkedReadings, error: sensorLinkedReadingsError } = await supabase
            .from('iot_readings')
            .select('*')
            .in('sensor_id', sensorIds)
            .order('timestamp', { ascending: false })
            .limit(300);

          if (sensorLinkedReadingsError) throw sensorLinkedReadingsError;
          iotReadingsData = (sensorLinkedReadings || []).flatMap(normalizeReadingRows);

          if (!nurseryMatchMode && iotReadingsData.length > 0) {
            nurseryMatchMode = "iot_readings.sensor_id";
          }
        }

      } else {
        sensorsData = [];
        iotReadingsData = [];
        srData = [];
      }

      const readingsData = dedupeReadings([...srData, ...iotReadingsData]);

      setDebugInfo({
        srCount: srData.length,
        iotCount: iotReadingsData.length,
        latestSr: latestSensorRows[0] || null,
        latestIot: iotReadingsData[0] || null,
        nurseryMatchMode,
      });

      const groupedMap = new Map<string, GroupedSensor>();
      const cardSourceRows = latestSensorRows.length > 0 ? [latestSensorRows[0]] : [];

      // 1. Prefer the newest raw sensor_readings row for cards.
      const sensorIdsFromLatestRow = new Set(cardSourceRows.map((row) => getReadingSensorId(row)).filter(Boolean));

      // 2. Fall back to broader reading history only if we have no raw latest row.
      const sensorIdsFromReadings = cardSourceRows.length === 0
        ? new Set(readingsData.map(r => r.sensor_id).filter(Boolean))
        : new Set<string>();

      // 3. Combine with sensorsData
      const allSensorIds = new Set([...sensorIdsFromLatestRow, ...sensorIdsFromReadings, ...sensorsData.map(s => s.id)]);
      
      allSensorIds.forEach(sid => {
        const s = sensorsData.find(sd => sd.id === sid);
        const sensorReadings = readingsData.filter(r => r.sensor_id === sid);
        const latestSensorRow = cardSourceRows.find((row) => getReadingSensorId(row) === sid);

        let latestReadings: any = {};
        let units: any = {};

        if (latestSensorRow) {
          const wideRowValues = getWideRowLatestReadings(latestSensorRow);
          latestReadings = wideRowValues.readings;
          units = wideRowValues.units;
        } else {
          sensorReadings.forEach(r => {
            if (latestReadings[r.type] === undefined) {
              latestReadings[r.type] = r.value;
              units[r.type] = r.unit;
            }
          });
        }

        groupedMap.set(sid, {
          id: sid,
          deviceId: s?.device_id || `Sensor-${sid.substring(0, 8)}`,
          location: s?.location_description || "Unknown Location",
          battery: s?.battery_level || 0,
          status: s ? (s.is_active ? (s.battery_level && s.battery_level < 20 ? 'warning' : 'healthy') : 'offline') : 'healthy',
          lastUpdated: getReadingTimestamp(latestSensorRow) || s?.last_reading_at || (sensorReadings[0]?.timestamp) || new Date().toISOString(),
          readings: latestReadings,
          units: units
        });
      });

      console.log('Final sensors state:', groupedMap.size, 'sensors');
      setSensors(
        Array.from(groupedMap.values()).sort(
          (a, b) => new Date(b.lastUpdated).getTime() - new Date(a.lastUpdated).getTime(),
        ),
      );
      await fetchAlertsForSensors(sensorsData);

      // Prepare chart data
      if (readingsData.length > 0) {
        console.log('Fetched sensor points:', readingsData.length, 'points');
      }

      setChartData(buildChartPoints(readingsData));
      setLastRefreshed(new Date());
    } catch (error) {
      console.error('Error fetching IoT data:', error);
      showToast("Failed to fetch IoT data", "error");
    } finally {
      if (mode === "initial") {
        setLoading(false);
      } else {
        setRefreshing(false);
      }
    }
  };

  const runFetchData = useEffectEvent((mode: "initial" | "background" = "background") => {
    void fetchData(mode);
  });

  useEffect(() => {
    runFetchData("initial");

    const iotFilter = user.nurseryId ? `nursery_id=eq.${user.nurseryId}` : undefined;

    const readingsChannel = supabase
      .channel('sensor-live')
      .on(
        'postgres_changes',
        {
          event: '*',
          schema: 'public',
          table: 'iot_readings',
          ...(iotFilter ? { filter: iotFilter } : {}),
        },
        (payload) => {
          applyRealtimeReading(payload.new);
          runFetchData("background");
        }
      )
      .on(
        'postgres_changes',
        {
          event: '*',
          schema: 'public',
          table: 'sensor_readings',
        },
        (payload) => {
          applyRealtimeReading(payload.new);
          runFetchData("background");
        }
      )
      .on('system', { event: '*' }, (payload: any) => {
        if (payload.status === 'closed' || payload.status === 'errored') {
          setConnected(false);
        } else if (payload.status === 'ok') {
          setConnected(true);
        }
      })
      .subscribe();

    const sensorMetaChannel = supabase
      .channel('sensor-meta-live')
      .on(
        'postgres_changes',
        {
          event: '*',
          schema: 'public',
          table: 'iot_sensors',
          ...(iotFilter ? { filter: iotFilter } : {}),
        },
        () => {
          runFetchData("background");
        }
      )
      .subscribe();

    // Subscribe to sensor_alerts (Real-time)
    const alertsSub = supabase
      .channel('alerts-live')
      .on(
        'postgres_changes',
        { event: '*', schema: 'public', table: 'sensor_alerts' },
        async payload => {
          const changedAlert = (payload.new || payload.old) as SensorAlert | undefined;
          const changedAlertNurseryId = (payload.new as any)?.nursery_id || (payload.old as any)?.nursery_id;

          if (!changedAlert?.sensor_id && !changedAlertNurseryId) {
            return;
          }

          if (user.nurseryId) {
            if (changedAlertNurseryId) {
              if (changedAlertNurseryId !== user.nurseryId) {
                return;
              }
            } else if (changedAlert.sensor_id) {
              const { data: sensorData } = await supabase
                .from('iot_sensors')
                .select('id, nursery_id')
                .eq('id', changedAlert.sensor_id)
                .maybeSingle();

              if (sensorData?.nursery_id !== user.nurseryId) {
                return;
              }
            }
          }

          runFetchData("background");

          if (payload.eventType === 'INSERT' && payload.new) {
            const inserted = payload.new as SensorAlert;
            if (!inserted.acknowledged) {
              showToast(`New alert: ${inserted.message}`, "error");
            }
          }
        }
      )
      .subscribe();

    const handleVisibilityRefresh = () => {
      if (!document.hidden) {
        runFetchData("background");
      }
    };

    const handleWindowFocus = () => {
      runFetchData("background");
    };

    document.addEventListener('visibilitychange', handleVisibilityRefresh);
    window.addEventListener('focus', handleWindowFocus);

    // Fallback: Refresh data every 30 seconds
    const interval = setInterval(() => {
      runFetchData("background");
    }, REFRESH_INTERVAL_MS);

    return () => {
      supabase.removeChannel(readingsChannel);
      supabase.removeChannel(sensorMetaChannel);
      supabase.removeChannel(alertsSub);
      document.removeEventListener('visibilitychange', handleVisibilityRefresh);
      window.removeEventListener('focus', handleWindowFocus);
      clearInterval(interval);
    };
  }, [user.nurseryId]);

  const handleRefresh = () => {
    runFetchData("background");
    showToast("Data refreshed successfully");
  };

  const handleIrrigate = async (alertId?: string) => {
    if (!alertId) {
      return;
    }

    setAlertActionId(alertId);
    try {
      const { error } = await supabase
        .from('sensor_alerts')
        .update({ 
          acknowledged: true, 
          acknowledged_by: user.uid,
          acknowledged_at: new Date().toISOString()
        })
        .eq('id', alertId);
      
      if (error) throw error;
      setAlerts(prev => prev.filter(alert => alert.id !== alertId));
      showToast("Irrigation system triggered", "success");
    } catch (error) {
      console.error('Error triggering irrigation:', error);
      showToast("Failed to trigger irrigation", "error");
    } finally {
      setAlertActionId(null);
    }
  };

  const handleDismissAlert = async (alertId: string) => {
    setAlertActionId(alertId);
    try {
      const { error } = await supabase
        .from('sensor_alerts')
        .update({ 
          acknowledged: true, 
          acknowledged_by: user.uid,
          acknowledged_at: new Date().toISOString()
        })
        .eq('id', alertId);
      
      if (error) throw error;
      setAlerts(prev => prev.filter(alert => alert.id !== alertId));
      showToast("Alert dismissed", "success");
    } catch (error) {
      console.error('Error dismissing alert:', error);
      showToast("Failed to dismiss alert", "error");
    } finally {
      setAlertActionId(null);
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'healthy': return 'text-emerald-600 bg-emerald-50';
      case 'warning': return 'text-amber-600 bg-amber-50';
      case 'critical': return 'text-red-600 bg-red-50';
      case 'offline': return 'text-stone-400 bg-stone-50';
      default: return 'text-stone-400 bg-stone-50';
    }
  };

  const getReadingColor = (type: string, value: any) => {
    if (type === 'soil_moisture') {
      if (value < 20) return 'text-red-600';
      if (value < 40) return 'text-amber-600';
      return 'text-emerald-600';
    }
    if (type === 'temperature' || type === 'soil_temp' || type === 'soil_temperature') {
      if (value > 35) return 'text-red-600';
      if (value > 30) return 'text-amber-600';
      return 'text-emerald-600';
    }
    if (type === 'pump_status') {
      return value === 'on' || value === 'ON' ? 'text-emerald-600' : 'text-stone-400';
    }
    return 'text-stone-900';
  };

  const getIcon = (type: string) => {
    switch (type) {
      case 'temperature':
      case 'soil_temp':
      case 'soil_temperature': return Thermometer;
      case 'humidity':
      case 'soil_moisture': return Droplets;
      case 'light': return Sun;
      case 'pump_status': return Activity;
      default: return Activity;
    }
  };

  const criticalAlerts = alerts.filter(alert => alert.severity === 'critical').length;
  const warningAlerts = alerts.filter(alert => alert.severity === 'warning').length;

  const getAlertBadgeClasses = (severity: AlertView["severity"]) => {
    switch (severity) {
      case 'critical':
        return 'bg-red-50 text-red-700 border-red-200';
      case 'warning':
        return 'bg-amber-50 text-amber-700 border-amber-200';
      default:
        return 'bg-sky-50 text-sky-700 border-sky-200';
    }
  };

  const getAlertAccent = (severity: AlertView["severity"]) => {
    switch (severity) {
      case 'critical':
        return 'bg-red-500';
      case 'warning':
        return 'bg-amber-500';
      default:
        return 'bg-sky-500';
    }
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold text-stone-900">IoT Monitoring</h2>
          <p className="text-stone-500 mt-1">Real-time environmental data from your nursery zones.</p>
          <div className="flex items-center gap-4 mt-2">
            {!connected && (
              <div className="flex items-center gap-2 text-red-600 text-xs font-bold uppercase tracking-widest">
                <AlertTriangle className="w-4 h-4" />
                Realtime disconnected
              </div>
            )}
            <div className="flex items-center gap-2 text-stone-400 text-[10px] font-bold uppercase tracking-widest">
              <Clock className="w-3 h-3" />
              Last Refreshed: {format(lastRefreshed, 'HH:mm:ss')}
            </div>
          </div>
        </div>
        <div className="flex gap-3">
          <button 
            onClick={handleRefresh}
            className="p-3 bg-white border border-stone-200 rounded-2xl text-stone-500 hover:bg-stone-50 transition-all shadow-sm"
          >
            <RefreshCw className={cn("w-5 h-5", loading && "animate-spin")} />
          </button>
          <button 
            onClick={() => showToast("Sensor registration feature coming soon")}
            className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-2xl font-bold shadow-lg shadow-emerald-600/20 transition-all flex items-center gap-2"
          >
            <Plus className="w-5 h-5" />
            Add Sensor
          </button>
        </div>
      </div>

      <Suspense
        fallback={
          <div className="bg-white p-8 rounded-[3rem] border border-stone-100 shadow-sm animate-pulse">
            <div className="h-6 w-44 bg-stone-100 rounded-full mb-6" />
            <div className="grid grid-cols-1 xl:grid-cols-[1fr_2fr] gap-6">
              <div className="h-56 rounded-[2rem] bg-stone-100" />
              <div className="h-56 rounded-[2rem] bg-stone-100" />
            </div>
          </div>
        }
      >
        <WeatherForecast user={user} />
      </Suspense>

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {[1, 2, 3].map(i => (
            <div key={i} className="bg-white p-8 rounded-[2.5rem] border border-stone-100 shadow-sm animate-pulse">
              <div className="h-48 bg-stone-50 rounded-3xl mb-4"></div>
              <div className="h-4 bg-stone-50 rounded w-1/2 mb-2"></div>
              <div className="h-4 bg-stone-50 rounded w-1/4"></div>
            </div>
          ))}
        </div>
      ) : sensors.length === 0 ? (
        <div className="bg-white p-20 text-center rounded-[3rem] border border-stone-100 shadow-sm">
          <Wifi className="w-16 h-16 text-stone-200 mx-auto mb-6" />
          <h3 className="text-2xl font-bold text-stone-900 mb-2">Waiting for data...</h3>
          <p className="text-stone-500">No matching sensor data was found for this nursery yet.</p>
          <p className="text-xs text-stone-400 mt-3">Check the debug panel below for the nursery match mode and latest raw rows.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
          {sensors.map((sensor, i) => (
            <motion.div 
              key={sensor.id}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.1 }}
              className="bg-white p-8 rounded-[2.5rem] border border-stone-100 shadow-sm hover:shadow-xl transition-all group relative overflow-hidden"
            >
              <div className="absolute top-0 right-0 p-8">
                <div className={cn(
                  "px-3 py-1 rounded-full text-[10px] font-black uppercase tracking-widest",
                  getStatusColor(sensor.status)
                )}>
                  {sensor.status}
                </div>
              </div>

              <div className="flex items-center gap-4 mb-8">
                <div className="p-4 bg-stone-50 rounded-2xl text-stone-400 group-hover:bg-emerald-50 group-hover:text-emerald-600 transition-colors">
                  <Wifi className="w-6 h-6" />
                </div>
                <div>
                  <h4 className="font-bold text-stone-900">{sensor.deviceId}</h4>
                  <div className="flex items-center gap-2 text-stone-400 text-[10px] font-bold uppercase tracking-widest">
                    <MapPin className="w-3 h-3" />
                    {sensor.location || 'Unknown Location'}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-6 mb-8">
                {Object.entries(sensor.readings).map(([type, value]) => {
                  const Icon = getIcon(type);
                  return (
                    <div key={type} className="space-y-1">
                      <div className="flex items-center gap-2 text-stone-400">
                        <Icon className="w-3 h-3" />
                        <span className="text-[10px] font-black uppercase tracking-widest">{type.replace('_', ' ')}</span>
                      </div>
                      <div className="flex items-baseline gap-1">
                        <span className={cn("text-2xl font-bold", getReadingColor(type, value as number))}>
                          {value as number}
                        </span>
                        <span className="text-xs font-bold text-stone-400">{sensor.units[type]}</span>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="pt-6 border-t border-stone-50 flex items-center justify-between">
                <div className="flex items-center gap-2 text-stone-400">
                  <Battery className={cn("w-4 h-4", sensor.battery < 20 ? "text-red-500" : "text-emerald-500")} />
                  <span className="text-xs font-bold">{sensor.battery}%</span>
                </div>
                <div className="flex items-center gap-2 text-stone-400">
                  <Clock className="w-3 h-3" />
                  <span className="text-[10px] font-bold uppercase">
                    {format(new Date(sensor.lastUpdated), 'HH:mm:ss')}
                  </span>
                </div>
              </div>
            </motion.div>
          ))}
        </div>
      )}

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <div className="bg-white p-8 rounded-[3rem] border border-stone-100 shadow-sm">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="text-xl font-bold text-stone-900">Soil Moisture Trends</h3>
              <p className="text-sm text-stone-500">Live data from all sensors</p>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-blue-500"></span>
              <span className="text-xs font-bold text-stone-400 uppercase">Moisture %</span>
            </div>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData}>
                <defs>
                  <linearGradient id="colorMoisture" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.1}/>
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="time" axisLine={false} tickLine={false} tick={{fill: '#94a3b8', fontSize: 12}} dy={10} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#94a3b8', fontSize: 12}} />
                <Tooltip 
                  contentStyle={{borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)'}}
                />
                <Area type="monotone" dataKey="moisture" stroke="#3b82f6" strokeWidth={3} fillOpacity={1} fill="url(#colorMoisture)" connectNulls />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white p-8 rounded-[3rem] border border-stone-100 shadow-sm">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h3 className="text-xl font-bold text-stone-900">Temperature Analysis</h3>
              <p className="text-sm text-stone-500">Live data from all sensors</p>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-amber-500"></span>
              <span className="text-xs font-bold text-stone-400 uppercase">Temp °C</span>
            </div>
          </div>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis dataKey="time" axisLine={false} tickLine={false} tick={{fill: '#94a3b8', fontSize: 12}} dy={10} />
                <YAxis axisLine={false} tickLine={false} tick={{fill: '#94a3b8', fontSize: 12}} />
                <Tooltip 
                  contentStyle={{borderRadius: '16px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)'}}
                />
                <Line type="monotone" dataKey="temp" stroke="#f59e0b" strokeWidth={3} dot={{fill: '#f59e0b', strokeWidth: 2, r: 4}} activeDot={{r: 6}} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Alerts Section */}
      <div className="bg-amber-50 border border-amber-100 p-8 rounded-[3rem]">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6 mb-6">
          <div className="flex items-center gap-4">
            <div className="p-3 bg-amber-500 text-white rounded-2xl shadow-lg shadow-amber-500/20">
              <AlertTriangle className="w-6 h-6" />
            </div>
            <div>
              <h3 className="text-xl font-bold text-amber-900">Active Alerts</h3>
              <p className="text-amber-700">{alerts.length} sensors require attention</p>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="bg-white/80 rounded-2xl border border-red-100 px-4 py-3 min-w-[110px]">
              <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-red-500">
                <Siren className="w-3.5 h-3.5" />
                Critical
              </div>
              <p className="text-2xl font-bold text-red-700 mt-2">{criticalAlerts}</p>
            </div>
            <div className="bg-white/80 rounded-2xl border border-amber-100 px-4 py-3 min-w-[110px]">
              <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-amber-500">
                <BadgeAlert className="w-3.5 h-3.5" />
                Warning
              </div>
              <p className="text-2xl font-bold text-amber-700 mt-2">{warningAlerts}</p>
            </div>
            <div className="bg-white/80 rounded-2xl border border-emerald-100 px-4 py-3 min-w-[110px]">
              <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest text-emerald-500">
                <ShieldAlert className="w-3.5 h-3.5" />
                Open
              </div>
              <p className="text-2xl font-bold text-emerald-700 mt-2">{alerts.length}</p>
            </div>
          </div>
        </div>
        
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {alerts.length > 0 ? (
            alerts.map((alert) => (
              <div key={alert.id} className="bg-white p-6 rounded-2xl border border-amber-100 shadow-sm">
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-start gap-4 min-w-0">
                    <div className={cn("w-2.5 h-2.5 rounded-full animate-pulse mt-2 shrink-0", getAlertAccent(alert.severity))} />
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2 mb-2">
                        <span className={cn("px-2.5 py-1 rounded-full border text-[10px] font-black uppercase tracking-widest", getAlertBadgeClasses(alert.severity))}>
                          {alert.severity}
                        </span>
                        <span className="text-[10px] font-black uppercase tracking-widest text-stone-400">
                          {alert.alert_type.replace('_', ' ')}
                        </span>
                      </div>
                      <p className="font-bold text-stone-900 leading-snug">{alert.message}</p>
                      <p className="text-sm text-stone-500 mt-1">{alert.sensorName} · {alert.sensorLocation}</p>
                      <p className="text-xs text-stone-400 mt-2">
                        {typeof alert.value === 'number' && `Current: ${alert.value}`}
                        {typeof alert.value === 'number' && typeof alert.threshold === 'number' && ' · '}
                        {typeof alert.threshold === 'number' && `Threshold: ${alert.threshold}`}
                        {(typeof alert.value === 'number' || typeof alert.threshold === 'number') && ' · '}
                        {format(new Date(alert.created_at), 'MMM d, HH:mm')} · {formatDistanceToNow(new Date(alert.created_at), { addSuffix: true })}
                      </p>
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-3 mt-5 pt-5 border-t border-stone-100">
                  {alert.actionLabel === "Irrigate now" && (
                    <button 
                      onClick={() => handleIrrigate(alert.id)}
                      disabled={alertActionId === alert.id}
                      className="inline-flex items-center gap-2 text-emerald-700 bg-emerald-50 hover:bg-emerald-100 disabled:opacity-60 disabled:cursor-not-allowed px-4 py-2 rounded-xl font-bold text-sm transition-colors"
                    >
                      {alertActionId === alert.id ? <LoaderCircle className="w-4 h-4 animate-spin" /> : null}
                      {alert.actionLabel}
                    </button>
                  )}
                  <button 
                    onClick={() => handleDismissAlert(alert.id)}
                    disabled={alertActionId === alert.id}
                    className="inline-flex items-center gap-2 text-stone-600 bg-stone-100 hover:bg-stone-200 disabled:opacity-60 disabled:cursor-not-allowed px-4 py-2 rounded-xl font-bold text-sm transition-colors"
                  >
                    {alertActionId === alert.id ? <LoaderCircle className="w-4 h-4 animate-spin" /> : null}
                    Dismiss
                  </button>
                </div>
              </div>
            ))
          ) : (
            <div className="col-span-2 bg-white/50 p-8 rounded-2xl border border-dashed border-amber-200 flex flex-col items-center justify-center text-center">
              <CheckCircle2 className="w-8 h-8 text-emerald-500 mb-2" />
              <p className="font-bold text-stone-900">All systems normal</p>
              <p className="text-sm text-stone-500">No active alerts at this time</p>
            </div>
          )}
        </div>
      </div>

      {/* Debug Section */}
      <div className="mt-12 p-6 bg-stone-100 rounded-[2rem] border border-stone-200">
        <h3 className="text-lg font-bold text-stone-900 mb-4">Debug Information</h3>
        <div className="space-y-2 text-xs font-mono text-stone-600">
          <p>Nursery ID: {user.nurseryId || 'Not Set'}</p>
          <p>Sensors Count: {sensors.length}</p>
          <p>Chart Points: {chartData.length}</p>
          <p>sensor_readings rows: {debugInfo.srCount}</p>
          <p>iot_readings rows: {debugInfo.iotCount}</p>
          <p>Match mode: {debugInfo.nurseryMatchMode || 'none'}</p>
          <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <p className="font-bold mb-1">Latest sensor_readings (Raw):</p>
              <pre className="bg-white p-4 rounded-xl overflow-auto max-h-40">
                {JSON.stringify(debugInfo.latestSr || 'No sensor_readings data found', null, 2)}
              </pre>
            </div>
            <div>
              <p className="font-bold mb-1">Latest iot_readings (Raw):</p>
              <pre className="bg-white p-4 rounded-xl overflow-auto max-h-40">
                {JSON.stringify(debugInfo.latestIot || 'No iot_readings data found', null, 2)}
              </pre>
            </div>
          </div>
        </div>
      </div>

      {/* Toast Notification */}
      <AnimatePresence>
        {toast.show && (
          <motion.div
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 50 }}
            className={cn(
              "fixed bottom-8 right-8 px-6 py-4 rounded-2xl shadow-2xl flex items-center gap-3 z-50",
              toast.type === "success" ? "bg-emerald-600 text-white" : "bg-red-600 text-white"
            )}
          >
            {toast.type === "success" ? <CheckCircle2 className="w-5 h-5" /> : <X className="w-5 h-5" />}
            <span className="font-bold">{toast.message}</span>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
