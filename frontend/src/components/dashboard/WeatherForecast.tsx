import React, { useEffect, useMemo, useState } from "react";
import { AlertCircle, CloudRain, Droplets, MapPin, RefreshCcw, Sun, Wind } from "lucide-react";
import { motion } from "motion/react";
import type { UserProfile } from "../../types";
import { cn } from "../../lib/utils";
import { fetchWeather, getCachedWeather } from "../../lib/weather";
import type { WeatherApiResponse } from "../../server/weather";

function formatDayLabel(date: string) {
  return new Date(`${date}T00:00:00`).toLocaleDateString("en-IN", {
    weekday: "short",
    day: "numeric",
    month: "short",
  });
}

function getConditionAccent(condition: string) {
  const value = condition.toLowerCase();

  if (value.includes("thunder")) {
    return "from-amber-200 via-orange-100 to-rose-100 text-amber-900 border-amber-200";
  }

  if (value.includes("rain") || value.includes("drizzle")) {
    return "from-sky-200 via-cyan-100 to-white text-sky-900 border-sky-200";
  }

  if (value.includes("cloud")) {
    return "from-zinc-200 via-zinc-100 to-white text-zinc-900 border-zinc-200";
  }

  return "from-emerald-200 via-lime-100 to-white text-emerald-900 border-emerald-200";
}

export default function WeatherForecast({ user }: { user: UserProfile }) {
  const [weather, setWeather] = useState<WeatherApiResponse | null>(null);
  const [loading, setLoading] = useState(Boolean(user.nurseryId));
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    if (!user.nurseryId) {
      setLoading(false);
      setError("Nursery location not configured");
      return;
    }

    const controller = new AbortController();
    const cachedWeather = getCachedWeather(user.nurseryId);

    if (cachedWeather) {
      setWeather(cachedWeather);
      setLoading(false);
    }

    async function loadWeather(signal: AbortSignal, useSoftRefresh: boolean) {
      if (signal.aborted) {
        return;
      }

      if (useSoftRefresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }
      setError(null);

      try {
        const data = await fetchWeather(user.nurseryId, { forceRefresh: useSoftRefresh || reloadKey > 0 });
        if (!signal.aborted) {
          setWeather(data);
        }
      } catch (fetchError) {
        if (!signal.aborted) {
          setError(fetchError instanceof Error ? fetchError.message : "Unable to load weather forecast");
        }
      } finally {
        if (!signal.aborted) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    }

    void loadWeather(controller.signal, Boolean(cachedWeather));

    return () => {
      controller.abort();
    };
  }, [user.nurseryId, reloadKey]);

  const todayHighlight = useMemo(() => weather?.forecast[0], [weather]);

  if (loading) {
    return (
      <section className="bg-white p-8 md:p-10 rounded-[3rem] border border-zinc-100 shadow-sm">
        <div className="animate-pulse space-y-6">
          <div className="h-6 w-44 bg-zinc-100 rounded-full" />
          <div className="grid grid-cols-1 lg:grid-cols-[1.1fr_1.9fr] gap-6">
            <div className="h-56 rounded-[2rem] bg-zinc-100" />
            <div className="h-56 rounded-[2rem] bg-zinc-100" />
          </div>
        </div>
      </section>
    );
  }

  if (error || !weather) {
    return (
      <section className="bg-white p-8 md:p-10 rounded-[3rem] border border-zinc-100 shadow-sm">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="flex items-start gap-4">
            <div className="w-14 h-14 rounded-2xl bg-red-50 text-red-600 flex items-center justify-center shrink-0">
              <AlertCircle className="w-6 h-6" />
            </div>
            <div>
              <p className="text-[10px] font-black uppercase tracking-[0.3em] text-red-500">Weather Unavailable</p>
              <h3 className="text-2xl font-bold text-zinc-900 font-serif mt-2">Forecast could not be loaded</h3>
              <p className="text-sm text-zinc-500 mt-2 max-w-2xl">
                {error || "Unable to load weather forecast right now. Please try again shortly."}
              </p>
            </div>
          </div>
          <button
            onClick={() => setReloadKey((value) => value + 1)}
            className="px-6 py-3 rounded-2xl bg-zinc-900 text-white font-bold text-sm inline-flex items-center gap-2 self-start"
          >
            <RefreshCcw className="w-4 h-4" />
            Retry
          </button>
        </div>
      </section>
    );
  }

  return (
    <section className="bg-white p-8 md:p-10 rounded-[3rem] border border-zinc-100 shadow-sm card-shadow">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
        <div>
          <p className="text-[10px] font-black uppercase tracking-[0.3em] text-sky-600">Nursery Weather</p>
          <h3 className="text-2xl md:text-3xl font-bold text-zinc-900 font-serif mt-2">Current conditions + 14-day forecast</h3>
          <div className="mt-3 flex flex-wrap items-center gap-3 text-xs font-bold text-zinc-500">
            <span className="inline-flex items-center gap-1.5">
              <MapPin className="w-3.5 h-3.5 text-emerald-600" />
              {weather.nurseryName}
            </span>
            <span>{weather.location.lat.toFixed(3)}, {weather.location.lon.toFixed(3)}</span>
            <span>{weather.meta.cached ? "Cached response" : "Live response"}</span>
            {refreshing && <span>Refreshing...</span>}
            <span>{weather.meta.providerForecastDays}d provider forecast</span>
            {weather.meta.approximatedDays > 0 && (
              <span>{weather.meta.approximatedDays} day{weather.meta.approximatedDays > 1 ? "s" : ""} estimated outlook</span>
            )}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[1fr_2fr] gap-6">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          className={cn(
            "rounded-[2rem] border p-6 md:p-7 bg-gradient-to-br shadow-sm",
            getConditionAccent(weather.current.condition),
          )}
        >
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-[10px] font-black uppercase tracking-[0.3em] opacity-70">Current Weather</p>
              <h4 className="text-5xl font-bold mt-4 font-serif">{Math.round(weather.current.temperature)}°C</h4>
              <p className="text-sm font-bold mt-3">{weather.current.condition}</p>
              {todayHighlight && (
                <p className="text-xs font-medium opacity-80 mt-2">
                  Today: {Math.round(todayHighlight.temp_min)}° / {Math.round(todayHighlight.temp_max)}°
                </p>
              )}
            </div>
            <div className="w-14 h-14 rounded-2xl bg-white/60 flex items-center justify-center shadow-sm">
              <Sun className="w-7 h-7" />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 mt-8">
            <div className="rounded-2xl bg-white/70 p-4">
              <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest opacity-70">
                <Droplets className="w-3.5 h-3.5" />
                Humidity
              </div>
              <p className="text-xl font-bold mt-3">{Math.round(weather.current.humidity)}%</p>
            </div>
            <div className="rounded-2xl bg-white/70 p-4">
              <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest opacity-70">
                <CloudRain className="w-3.5 h-3.5" />
                Rain
              </div>
              <p className="text-xl font-bold mt-3">{Math.round(todayHighlight?.rain_probability ?? 0)}%</p>
            </div>
            <div className="rounded-2xl bg-white/70 p-4">
              <div className="flex items-center gap-2 text-[10px] font-black uppercase tracking-widest opacity-70">
                <Wind className="w-3.5 h-3.5" />
                Horizon
              </div>
              <p className="text-xl font-bold mt-3">{weather.forecast.length}d</p>
            </div>
          </div>
        </motion.div>

        <div className="rounded-[2rem] border border-zinc-100 bg-zinc-50/80 p-4 md:p-5 overflow-hidden">
          <div className="flex items-center justify-between gap-4 px-2 pb-4">
            <div>
              <p className="text-sm font-bold text-zinc-900">14-day forecast</p>
              <p className="text-xs text-zinc-500">Provider-backed forecast only.</p>
            </div>
          </div>
          <div className="flex gap-4 overflow-x-auto pb-2 custom-scrollbar">
            {weather.forecast.map((day, index) => (
              <motion.article
                key={day.date}
                initial={{ opacity: 0, x: 12 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: Math.min(index * 0.03, 0.35) }}
                className={cn(
                  "min-w-[148px] sm:min-w-[160px] rounded-[1.75rem] border p-4 bg-white shadow-sm shrink-0",
                  index === 0 ? "border-emerald-200 ring-2 ring-emerald-100" : "border-zinc-100",
                  day.is_estimated ? "border-amber-200 bg-amber-50/60" : "",
                )}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-[10px] font-black uppercase tracking-widest text-zinc-400">
                      {index === 0 ? "Today" : `Day ${index + 1}`}
                    </p>
                    {day.is_estimated && (
                      <p className="text-[10px] font-black uppercase tracking-widest text-amber-600 mt-1">
                        Estimated
                      </p>
                    )}
                    <p className="text-sm font-bold text-zinc-900 mt-2">{formatDayLabel(day.date)}</p>
                  </div>
                  <div className="w-10 h-10 rounded-2xl bg-sky-50 text-sky-700 flex items-center justify-center">
                    <CloudRain className="w-4 h-4" />
                  </div>
                </div>

                <p className="text-xs font-medium text-zinc-500 mt-4 min-h-8">
                  {day.is_estimated ? `${day.condition} outlook` : day.condition}
                </p>
                <div className="mt-4 flex items-end gap-2">
                  <span className="text-2xl font-bold text-zinc-900 font-serif">{Math.round(day.temp_max)}°</span>
                  <span className="text-sm font-bold text-zinc-400 pb-0.5">{Math.round(day.temp_min)}°</span>
                </div>
                <div className="mt-4">
                  <div className="flex items-center justify-between text-[10px] font-black uppercase tracking-widest text-zinc-400">
                    <span>Rain chance</span>
                    <span>{Math.round(day.rain_probability)}%</span>
                  </div>
                  <div className="mt-2 h-2 rounded-full bg-zinc-100 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-sky-400 to-cyan-500"
                      style={{ width: `${Math.min(Math.max(day.rain_probability, 4), 100)}%` }}
                    />
                  </div>
                </div>
              </motion.article>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
