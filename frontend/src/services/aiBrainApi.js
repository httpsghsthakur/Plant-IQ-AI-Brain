import axios from "axios";
import { supabase } from "../lib/supabase";

const PROD_URL = "https://plant-iq-ai-brain.onrender.com/api";
const LOCAL_URL = "http://localhost:8000/api";

const AI_BRAIN_BASE_URL = window.location.hostname === "localhost" ? LOCAL_URL : PROD_URL;

let cachedNurseryContext = null;

function isBrowser() {
  return typeof window !== "undefined";
}

function readNurseryIdFromSession(session) {
  if (!session?.user) {
    return null;
  }

  const metadata = session.user.user_metadata ?? {};

  return (
    metadata.nursery_id ??
    metadata.nurseryId ??
    session.user.app_metadata?.nursery_id ??
    session.user.app_metadata?.nurseryId ??
    null
  );
}

async function resolveNurseryId(session) {
  const sessionNurseryId = readNurseryIdFromSession(session);
  if (sessionNurseryId) {
    cachedNurseryContext = {
      userId: session?.user?.id ?? null,
      nurseryId: sessionNurseryId,
    };

    return sessionNurseryId;
  }

  const userId = session?.user?.id;
  if (!userId) {
    return null;
  }

  if (cachedNurseryContext?.userId === userId && cachedNurseryContext?.nurseryId) {
    return cachedNurseryContext.nurseryId;
  }

  const { data, error } = await supabase
    .from("profiles")
    .select("nursery_id")
    .eq("id", userId)
    .single();

  if (error) {
    throw new Error(
      error.message || "Unable to resolve nursery context for the PlantIQ AI Brain request."
    );
  }

  const nurseryId = data?.nursery_id ?? null;

  cachedNurseryContext = {
    userId,
    nurseryId,
  };

  return nurseryId;
}

export async function getAiBrainRequestContext() {
  const {
    data: { session },
    error,
  } = await supabase.auth.getSession();

  if (error) {
    throw new Error(error.message || "Unable to read the current Supabase session.");
  }

  if (!session?.access_token) {
    throw new Error("You must be signed in before calling the PlantIQ AI Brain.");
  }

  const nurseryId = await resolveNurseryId(session);

  if (!nurseryId) {
    throw new Error("No nursery is linked to the current user, so the AI Brain request cannot be scoped.");
  }

  return {
    accessToken: session.access_token,
    nurseryId,
    userId: session.user.id,
  };
}

const aiBrainApi = axios.create({
  baseURL: AI_BRAIN_BASE_URL,
  timeout: 120000, // Increased timeout to 120 seconds to allow Render's free tier to spin up PyTorch models
});

async function tryAiBrainGet(paths, config = {}) {
  let lastError = null;

  for (const path of paths) {
    try {
      return await aiBrainApi.get(path, config);
    } catch (error) {
      lastError = error;

      if (error?.status && error.status !== 404) {
        throw error;
      }
    }
  }

  throw lastError ?? new Error("PlantIQ AI Brain request failed.");
}

aiBrainApi.interceptors.request.use(
  async (config) => {
    const context = await getAiBrainRequestContext();
    const params = new URLSearchParams();

    Object.entries(config.params ?? {}).forEach(([key, value]) => {
      if (value === undefined || value === null) {
        return;
      }

      if (Array.isArray(value)) {
        value.forEach((item) => params.append(key, String(item)));
        return;
      }

      params.set(key, String(value));
    });

    if (!params.has("nursery_id")) {
      params.set("nursery_id", context.nurseryId);
    }

    config.params = Object.fromEntries(params.entries());
    config.headers = {
      ...(config.headers ?? {}),
      Authorization: `Bearer ${context.accessToken}`,
    };

    return config;
  },
  (error) => Promise.reject(error)
);

aiBrainApi.interceptors.response.use(
  (response) => response,
  (error) => {
    const message =
      error?.response?.data?.detail ||
      error?.response?.data?.message ||
      error?.message ||
      "PlantIQ AI Brain request failed.";

    return Promise.reject(
      Object.assign(new Error(message), {
        status: error?.response?.status ?? null,
        data: error?.response?.data ?? null,
      })
    );
  }
);

export async function invalidateAiBrainContext() {
  cachedNurseryContext = null;

  if (isBrowser()) {
    return Promise.resolve();
  }
}

if (isBrowser()) {
  supabase.auth.onAuthStateChange(() => {
    cachedNurseryContext = null;
  });
}

export const aiBrainEndpoints = {
  dashboard: () => aiBrainApi.get("/ai/dashboard"),
  commandHero: () => aiBrainApi.get("/ai/command-hero"),
  digitalTwin: () => aiBrainApi.get("/ai/digital-twin"),
  diseaseIntelligence: () => aiBrainApi.get("/ai/disease-intelligence"),
  climate: () => aiBrainApi.get("/ai/climate"),
  irrigation: () => aiBrainApi.get("/ai/irrigation"),
  anomalies: () => aiBrainApi.get("/ai/anomalies"),
  yieldForecast: () => aiBrainApi.get("/ai/yield-forecast"),
  financials: () => aiBrainApi.get("/ai/financials"),
  workforce: () => aiBrainApi.get("/ai/workforce"),
  pricing: () => aiBrainApi.get("/ai/pricing"),
  actionPriority: () => aiBrainApi.get("/ai/action-priority"),
  executiveInsights: () => aiBrainApi.get("/ai/executive-insights"),
  modelObservability: () => aiBrainApi.get("/ai/model-observability"),
  environmentAnalysis: () => aiBrainApi.get("/ai/analyze/environment"),
  diseaseRisk: (zoneId, config = {}) =>
    aiBrainApi.get(`/ai/predict/disease-risk/${zoneId}`, config),
  diseaseVisionImage: (formData) => 
    aiBrainApi.post("/ai/vision/disease", formData, {
      headers: { "Content-Type": "multipart/form-data" },
    }),
  productionForecast: () => aiBrainApi.get("/ai/forecast/production"),
  financialAnalysis: () => aiBrainApi.get("/ai/analyze/financials"),
  workerBurnout: () =>
    tryAiBrainGet([
      "/ai/predict/worker-burnout",
      "/ai/predict/burnout",
      "/ai/analyze/workforce",
      "/ai/analyze/workers",
    ]),
  chat: async (query) => {
    const context = await getAiBrainRequestContext();
    return aiBrainApi.post("/ai/chat", { query, nursery_id: context.nurseryId });
  },
  createQrCode: (plantId) => aiBrainApi.post(`/qr/create-plant/${plantId}`),
  addQrAction: (plantId, action) => aiBrainApi.post(`/qr/add-action/${plantId}`, { action }),
};

export default aiBrainApi;
