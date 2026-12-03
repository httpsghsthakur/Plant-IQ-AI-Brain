import { createClient, type SupabaseClient, type User } from "@supabase/supabase-js";

const WEATHER_CACHE_TTL_MS = 60 * 1000;
const WEATHER_API_BASE_URL = "https://api.open-meteo.com/v1/forecast";
const WEATHER_FORECAST_DAYS = 14;
const WEATHER_API_FORECAST_DAYS = 14;

type CachedWeatherRecord = {
  expiresAt: number;
  value: WeatherApiResponse;
};

type WeatherCacheEntry = {
  cache?: CachedWeatherRecord;
  pending?: Promise<WeatherApiResponse>;
};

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
    time?: string;
  };
  daily?: {
    time?: string[];
    temperature_2m_min?: number[];
    temperature_2m_max?: number[];
    precipitation_probability_max?: number[];
    weather_code?: number[];
  };
};

export type WeatherPoint = {
  date: string;
  temp_min: number;
  temp_max: number;
  rain_probability: number;
  condition: string;
  is_estimated?: boolean;
};

export type WeatherApiResponse = {
  nurseryId: string;
  nurseryName: string;
  location: {
    lat: number;
    lon: number;
  };
  current: {
    temperature: number;
    humidity: number;
    condition: string;
  };
  forecast: WeatherPoint[];
  meta: {
    source: "open-meteo" | "weatherapi";
    cached: boolean;
    generatedAt: string;
    cacheTtlMinutes: number;
    forecastDays: number;
    providerForecastDays: number;
    approximatedDays: number;
  };
};

export class WeatherRequestError extends Error {
  statusCode: number;
  code: string;
  retryable: boolean;

  constructor(statusCode: number, code: string, message: string, retryable = false) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.retryable = retryable;
  }
}

const weatherCache = new Map<string, WeatherCacheEntry>();

function getWeatherCacheKey(nursery: NurseryLocationRow): string {
  return `${nursery.id}:${nursery.latitude}:${nursery.longitude}`;
}

function getEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Missing required environment variable: ${name}`);
  }

  return value;
}

function createServerSupabaseClient(accessToken?: string): SupabaseClient {
  const url = getEnv("VITE_SUPABASE_URL");
  const anonKey = getEnv("VITE_SUPABASE_ANON_KEY");

  return createClient(url, anonKey, {
    auth: {
      persistSession: false,
      autoRefreshToken: false,
    },
    global: accessToken
      ? {
          headers: {
            Authorization: `Bearer ${accessToken}`,
          },
        }
      : undefined,
  });
}

function toWeatherCondition(text?: string): string {
  return text?.trim() || "Unknown";
}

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

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function round(value: number): number {
  return Math.round(value * 10) / 10;
}

function addDays(date: string, days: number): string {
  const next = new Date(`${date}T00:00:00Z`);
  next.setUTCDate(next.getUTCDate() + days);
  return next.toISOString().slice(0, 10);
}

function average(values: number[]): number {
  if (!values.length) {
    return 0;
  }

  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function buildExtendedForecast(forecast: WeatherPoint[]): WeatherPoint[] {
  return forecast.slice(0, WEATHER_FORECAST_DAYS).map((day) => ({
    ...day,
    is_estimated: false,
  }));
}

function normalizeWeatherResponse(
  nursery: NurseryLocationRow,
  payload: WeatherApiProviderResponse,
  cached: boolean,
): WeatherApiResponse {
  const current = payload.current;
  const daily = payload.daily;
  const dates = daily?.time ?? [];
  const minTemps = daily?.temperature_2m_min ?? [];
  const maxTemps = daily?.temperature_2m_max ?? [];
  const rainProbabilities = daily?.precipitation_probability_max ?? [];
  const weatherCodes = daily?.weather_code ?? [];

  const rowCount = Math.min(
    dates.length,
    minTemps.length,
    maxTemps.length,
    rainProbabilities.length,
    weatherCodes.length,
  );

  const baseForecast: WeatherPoint[] = [];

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

  const forecast = buildExtendedForecast(baseForecast);

  if (forecast.length === 0) {
    throw new WeatherRequestError(502, "WEATHER_EMPTY", "Weather provider returned an empty response", true);
  }

  return {
    nurseryId: nursery.id,
    nurseryName: nursery.name,
    location: {
      lat: nursery.latitude ?? 0,
      lon: nursery.longitude ?? 0,
    },
    current: {
      temperature: round(current?.temperature_2m ?? forecast[0].temp_max),
      humidity: round(current?.relative_humidity_2m ?? 0),
      condition: weatherCodeToCondition(current?.weather_code ?? weatherCodes[0]),
    },
    forecast,
    meta: {
      source: "open-meteo",
      cached,
      generatedAt: new Date().toISOString(),
      cacheTtlMinutes: WEATHER_CACHE_TTL_MS / 60000,
      forecastDays: forecast.length,
      providerForecastDays: baseForecast.length,
      approximatedDays: Math.max(0, WEATHER_FORECAST_DAYS - Math.min(baseForecast.length, WEATHER_FORECAST_DAYS)),
    },
  };
}

async function fetchWeatherFromProvider(nursery: NurseryLocationRow): Promise<WeatherApiResponse> {
  const url = new URL(WEATHER_API_BASE_URL);
  url.searchParams.set("latitude", String(nursery.latitude));
  url.searchParams.set("longitude", String(nursery.longitude));
  url.searchParams.set("forecast_days", String(WEATHER_API_FORECAST_DAYS));
  url.searchParams.set("timezone", "auto");
  url.searchParams.set("current", "temperature_2m,relative_humidity_2m,weather_code");
  url.searchParams.set("daily", "temperature_2m_min,temperature_2m_max,precipitation_probability_max,weather_code");

  let response: Response;

  try {
    response = await fetch(url.toString(), {
      headers: {
        Accept: "application/json",
      },
    });
  } catch (error) {
    throw new WeatherRequestError(502, "WEATHER_PROVIDER_UNREACHABLE", "Failed to reach weather provider", true);
  }

  if (!response.ok) {
    throw new WeatherRequestError(502, "WEATHER_PROVIDER_ERROR", "Weather provider request failed", true);
  }

  const payload = (await response.json()) as WeatherApiProviderResponse;
  return normalizeWeatherResponse(nursery, payload, false);
}

async function getAuthenticatedUser(accessToken: string): Promise<{ client: SupabaseClient; user: User }> {
  const client = createServerSupabaseClient(accessToken);
  const { data, error } = await client.auth.getUser(accessToken);

  if (error || !data.user) {
    throw new WeatherRequestError(401, "UNAUTHENTICATED", "Authentication required");
  }

  return { client, user: data.user };
}

async function getAuthorizedNursery(
  client: SupabaseClient,
  user: User,
  requestedNurseryId?: string,
): Promise<NurseryLocationRow> {
  const { data: profile, error: profileError } = await client
    .from("profiles")
    .select("id, role, nursery_id")
    .eq("id", user.id)
    .single<ProfileRow>();

  if (profileError || !profile) {
    throw new WeatherRequestError(403, "PROFILE_NOT_FOUND", "User profile not found");
  }

  const activeNurseryId = requestedNurseryId ?? profile.nursery_id;

  if (!activeNurseryId) {
    throw new WeatherRequestError(400, "NURSERY_REQUIRED", "Nursery not linked to authenticated user");
  }

  if (profile.role !== "super_admin" && profile.nursery_id !== activeNurseryId) {
    throw new WeatherRequestError(403, "NURSERY_ACCESS_DENIED", "Requested nursery does not belong to authenticated user");
  }

  const { data: nursery, error: nurseryError } = await client
    .from("nurseries")
    .select("id, name, latitude, longitude")
    .eq("id", activeNurseryId)
    .single<NurseryLocationRow>();

  if (nurseryError || !nursery) {
    throw new WeatherRequestError(404, "NURSERY_NOT_FOUND", "Nursery not found");
  }

  if (typeof nursery.latitude !== "number" || typeof nursery.longitude !== "number") {
    throw new WeatherRequestError(400, "NURSERY_LOCATION_MISSING", "Nursery location not configured");
  }

  return nursery;
}

export async function getWeatherForNursery(input: {
  accessToken: string;
  requestedNurseryId?: string;
  forceRefresh?: boolean;
}): Promise<WeatherApiResponse> {
  const { client, user } = await getAuthenticatedUser(input.accessToken);
  const nursery = await getAuthorizedNursery(client, user, input.requestedNurseryId);
  const cacheKey = getWeatherCacheKey(nursery);
  const now = Date.now();
  const cachedEntry = weatherCache.get(cacheKey);
  const shouldBypassCache = Boolean(input.forceRefresh);

  if (!shouldBypassCache && WEATHER_CACHE_TTL_MS > 0 && cachedEntry?.cache && cachedEntry.cache.expiresAt > now) {
    return {
      ...cachedEntry.cache.value,
      meta: {
        ...cachedEntry.cache.value.meta,
        cached: true,
      },
    };
  }

  if (!shouldBypassCache && cachedEntry?.pending) {
    return cachedEntry.pending;
  }

  if (shouldBypassCache) {
    weatherCache.delete(cacheKey);
  }

  const pending = fetchWeatherFromProvider(nursery)
    .then((value) => {
      if (WEATHER_CACHE_TTL_MS > 0) {
        weatherCache.set(cacheKey, {
          cache: {
            value,
            expiresAt: Date.now() + WEATHER_CACHE_TTL_MS,
          },
        });
      } else {
        weatherCache.delete(cacheKey);
      }

      return value;
    })
    .catch((error) => {
      weatherCache.delete(cacheKey);
      throw error;
    });

  weatherCache.set(cacheKey, {
    pending,
  });

  return pending;
}
