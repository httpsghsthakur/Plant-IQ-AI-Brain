import { supabase } from "./supabase";
import type { WeatherApiResponse } from "../server/weather";

type WeatherErrorResponse = {
  error?: {
    code?: string;
    message?: string;
    retryable?: boolean;
  };
};

const WEATHER_STORAGE_PREFIX = "plantiq.weather.v2";
const WEATHER_STORAGE_TTL_MS = 0;

type NurseryLocationRow = {
  id: string;
  name: string;
  latitude: number | null;
  longitude: number | null;
};

type ProfileRow = {
  id: string;
  role: string;
  nursery_id: string | null;
};

type WeatherApiProviderResponse = {
  current?: {
    temperature_2m?: number;
    relative_humidity_2m?: number;
    weather_code?: number;
  };
  daily?: {
    time?: string[];
    temperature_2m_min?: number[];
    temperature_2m_max?: number[];
    precipitation_probability_max?: number[];
    weather_code?: number[];
  };
};

type ResolvedNurseryLocation = {
  id: string;
  name: string;
  latitude: number;
  longitude: number;
};

function weatherCodeToCondition(code?: number): string {
  if (typeof code !== "number") {
    return "Unknown";
  }

  const descriptions: Record<number, string> = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
  };

  return descriptions[code] ?? `Code ${code}`;
}

function getCandidateApiOrigins() {
  const configuredBase = import.meta.env.VITE_API_BASE_URL?.trim();
  const proxyTarget = import.meta.env.VITE_API_PROXY_TARGET?.trim();
  const currentOrigin = window.location.origin;
  const candidates = [currentOrigin, configuredBase, proxyTarget];

  if (import.meta.env.DEV) {
    const isLocalHost =
      window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1";

    // Keep localhost fallback only for local development sessions.
    if (isLocalHost && currentOrigin !== "http://localhost:3000") {
      candidates.push("http://localhost:3000");
    }
  }

  return [...new Set(candidates.filter(Boolean))] as string[];
}

function getWeatherStorageKey(nurseryId: string) {
  return `${WEATHER_STORAGE_PREFIX}:${nurseryId}`;
}

function round(value: number) {
  return Math.round(value * 10) / 10;
}

function coordinatesMatch(a: number, b: number) {
  return Math.abs(a - b) < 0.0001;
}

function buildExtendedForecast(forecast: WeatherApiResponse["forecast"]) {
  return forecast.slice(0, 14).map((day) => ({
    ...day,
    is_estimated: false,
  }));
}

function normalizeProviderWeather(
  nursery: ResolvedNurseryLocation,
  payload: WeatherApiProviderResponse,
): WeatherApiResponse {
  const dates = payload.daily?.time ?? [];
  const minTemps = payload.daily?.temperature_2m_min ?? [];
  const maxTemps = payload.daily?.temperature_2m_max ?? [];
  const rainProbabilities = payload.daily?.precipitation_probability_max ?? [];
  const weatherCodes = payload.daily?.weather_code ?? [];

  const rowCount = Math.min(
    dates.length,
    minTemps.length,
    maxTemps.length,
    rainProbabilities.length,
    weatherCodes.length,
  );

  const baseForecast: WeatherApiResponse["forecast"] = [];

  for (let index = 0; index < rowCount; index += 1) {
    const date = dates[index];
    const minTemp = minTemps[index];
    const maxTemp = maxTemps[index];
    if (!date || typeof minTemp !== "number" || typeof maxTemp !== "number") {
      continue;
    }

    baseForecast.push({
      date,
      temp_min: round(minTemp),
      temp_max: round(maxTemp),
      rain_probability: round(Number(rainProbabilities[index] ?? 0)),
      condition: weatherCodeToCondition(weatherCodes[index]),
      is_estimated: false,
    });
  }

  if (!baseForecast.length) {
    throw new Error("Weather provider returned empty data");
  }

  const forecast = buildExtendedForecast(baseForecast);

  return {
    nurseryId: nursery.id,
    nurseryName: nursery.name,
    location: {
      lat: nursery.latitude,
      lon: nursery.longitude,
    },
    current: {
      temperature: round(payload.current?.temperature_2m ?? forecast[0].temp_max),
      humidity: round(payload.current?.relative_humidity_2m ?? 0),
      condition: weatherCodeToCondition(payload.current?.weather_code ?? weatherCodes[0]),
    },
    forecast,
    meta: {
      source: "open-meteo",
      cached: false,
      generatedAt: new Date().toISOString(),
      cacheTtlMinutes: 0,
      forecastDays: forecast.length,
      providerForecastDays: baseForecast.length,
      approximatedDays: 0,
    },
  };
}

async function resolveAuthorizedNurseryLocation(nurseryId?: string): Promise<ResolvedNurseryLocation> {
  const {
    data: { session },
  } = await supabase.auth.getSession();

  const userId = session?.user?.id;
  if (!userId) {
    throw new Error("Authentication required");
  }

  const { data: profile, error: profileError } = await supabase
    .from("profiles")
    .select("id, role, nursery_id")
    .eq("id", userId)
    .single();

  const typedProfile = profile as ProfileRow | null;
  if (profileError || !typedProfile) {
    throw new Error("User profile not found");
  }

  const activeNurseryId = nurseryId ?? typedProfile.nursery_id;
  if (!activeNurseryId) {
    throw new Error("Nursery not linked to authenticated user");
  }

  if (typedProfile.role !== "super_admin" && typedProfile.nursery_id !== activeNurseryId) {
    throw new Error("Requested nursery does not belong to authenticated user");
  }

  const { data: nursery, error: nurseryError } = await supabase
    .from("nurseries")
    .select("id, name, latitude, longitude")
    .eq("id", activeNurseryId)
    .single();

  const typedNursery = nursery as NurseryLocationRow | null;
  if (nurseryError || !typedNursery) {
    throw new Error("Nursery not found");
  }

  if (typeof typedNursery.latitude !== "number" || typeof typedNursery.longitude !== "number") {
    throw new Error("Nursery location not configured");
  }

  return {
    id: typedNursery.id,
    name: typedNursery.name,
    latitude: typedNursery.latitude,
    longitude: typedNursery.longitude,
  };
}

export function getCachedWeather(nurseryId?: string): WeatherApiResponse | null {
  if (WEATHER_STORAGE_TTL_MS <= 0) {
    return null;
  }

  if (!nurseryId) {
    return null;
  }

  try {
    const raw = window.localStorage.getItem(getWeatherStorageKey(nurseryId));
    if (!raw) {
      return null;
    }

    const parsed = JSON.parse(raw) as { savedAt: number; data: WeatherApiResponse };
    if (!parsed?.savedAt || !parsed?.data) {
      return null;
    }

    if (Date.now() - parsed.savedAt > WEATHER_STORAGE_TTL_MS) {
      window.localStorage.removeItem(getWeatherStorageKey(nurseryId));
      return null;
    }

    return {
      ...parsed.data,
      meta: {
        ...parsed.data.meta,
        cached: true,
      },
    };
  } catch {
    return null;
  }
}

function saveCachedWeather(nurseryId: string | undefined, weather: WeatherApiResponse) {
  if (WEATHER_STORAGE_TTL_MS <= 0) {
    return;
  }

  if (!nurseryId) {
    return;
  }

  try {
    window.localStorage.setItem(
      getWeatherStorageKey(nurseryId),
      JSON.stringify({
        savedAt: Date.now(),
        data: weather,
      }),
    );
  } catch {
    // Ignore localStorage errors and continue with the live response.
  }
}

async function fetchWeatherDirectly(nurseryId?: string): Promise<WeatherApiResponse> {
  const typedNursery = await resolveAuthorizedNurseryLocation(nurseryId);

  const url = new URL("https://api.open-meteo.com/v1/forecast");
  url.searchParams.set("latitude", String(typedNursery.latitude));
  url.searchParams.set("longitude", String(typedNursery.longitude));
  url.searchParams.set("forecast_days", "14");
  url.searchParams.set("timezone", "auto");
  url.searchParams.set("current", "temperature_2m,relative_humidity_2m,weather_code");
  url.searchParams.set("daily", "temperature_2m_min,temperature_2m_max,precipitation_probability_max,weather_code");

  const response = await fetch(url.toString(), {
    cache: "no-store",
    headers: {
      Accept: "application/json",
    },
  });

  if (!response.ok) {
    throw new Error("Weather provider request failed");
  }

  const payload = (await response.json()) as WeatherApiProviderResponse;
  return normalizeProviderWeather(
    {
      id: typedNursery.id,
      name: typedNursery.name,
      latitude: typedNursery.latitude,
      longitude: typedNursery.longitude,
    },
    payload,
  );
}

export async function fetchWeather(nurseryId?: string, options?: { forceRefresh?: boolean }): Promise<WeatherApiResponse> {
  const {
    data: { session },
  } = await supabase.auth.getSession();

  const accessToken = session?.access_token;

  if (!accessToken) {
    throw new Error("Authentication required");
  }

  let lastError: Error | null = null;
  const trustedNursery = await resolveAuthorizedNurseryLocation(nurseryId);

  for (const origin of getCandidateApiOrigins()) {
    const url = new URL("/api/weather", origin);
    if (nurseryId) {
      url.searchParams.set("nursery_id", nurseryId);
    }
    if (options?.forceRefresh) {
      url.searchParams.set("force_refresh", "1");
      url.searchParams.set("_ts", String(Date.now()));
    }

    try {
      const response = await fetch(url.toString(), {
        cache: "no-store",
        headers: {
          Authorization: `Bearer ${accessToken}`,
          Accept: "application/json",
        },
      });

      if (!response.ok) {
        const payload = (await response.json().catch(() => ({}))) as WeatherErrorResponse;
        throw new Error(payload.error?.message || "Failed to fetch weather");
      }

      const weather = (await response.json()) as WeatherApiResponse;

      // Only trust weather that matches the nursery selected in settings.
      if (weather.nurseryId !== trustedNursery.id) {
        throw new Error("Weather response nursery mismatch");
      }

      if (
        !coordinatesMatch(weather.location.lat, trustedNursery.latitude) ||
        !coordinatesMatch(weather.location.lon, trustedNursery.longitude)
      ) {
        throw new Error("Weather response location mismatch");
      }

      saveCachedWeather(nurseryId, weather);
      return weather;
    } catch (error) {
      lastError = error instanceof Error ? error : new Error("Failed to fetch weather");
    }
  }

  const cachedWeather = getCachedWeather(nurseryId);
  if (cachedWeather) {
    return cachedWeather;
  }

  try {
    const weather = await fetchWeatherDirectly(nurseryId);
    saveCachedWeather(nurseryId, weather);
    return weather;
  } catch (fallbackError) {
    throw new Error(
      fallbackError instanceof Error
        ? fallbackError.message
        : lastError?.message || "Failed to fetch weather",
    );
  }
}
