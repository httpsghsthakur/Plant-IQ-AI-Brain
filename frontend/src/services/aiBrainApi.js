import axios from 'axios';
import { supabase, isSupabaseConfigured } from './supabase';

// Local PlantIQ AI Brain API (uses Vite proxy '/api' in dev unless overridden)
const AI_BRAIN_URL =
  (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_URL) ||
  (typeof process !== 'undefined' && process.env?.REACT_APP_API_URL) ||
  '/api';

const aiBrainApi = axios.create({
  baseURL: AI_BRAIN_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

/**
 * STRICT INTEGRATION RULES:
 * 1. Multi-Tenancy: Append nursery_id from session/storage to query params.
 * 2. Security: Append Supabase JWT to Authorization header.
 */
aiBrainApi.interceptors.request.use(
  async (config) => {
    const nursery_id = localStorage.getItem('plantiq_nursery_id');
    if (nursery_id) {
      config.params = {
        ...config.params,
        nursery_id,
      };
    }

    let token = localStorage.getItem('sb-token');
    if (!token && isSupabaseConfigured) {
      const { data } = await supabase.auth.getSession();
      token = data?.session?.access_token || null;
    }
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }

    return config;
  },
  (error) => Promise.reject(error)
);

export default aiBrainApi;

// --- API Methods ---

export const getHealthStatus = async () => {
  const response = await aiBrainApi.get('/health');
  return response.data;
};

export const getModelsStatus = async () => {
  const response = await aiBrainApi.get('/ai/models/status');
  return response.data;
};

export const getCurrentProfile = async () => {
  const response = await aiBrainApi.get('/auth/me');
  return response.data;
};

export const getDashboardSummary = async () => {
  const response = await aiBrainApi.get('/ai/dashboard');
  return response.data;
};

export const getEnvironmentalAnalytics = async () => {
  const response = await aiBrainApi.get('/ai/analyze/environment');
  return response.data;
};

export const getFinancialReport = async () => {
  const response = await aiBrainApi.get('/ai/analyze/financials');
  return response.data;
};

export const sendChatQuery = async (query) => {
  const nursery_id = localStorage.getItem('plantiq_nursery_id');
  const response = await aiBrainApi.post('/ai/chat', {
    query,
    nursery_id,
  });
  return response.data;
};

export const classifyPlantImage = async (file, crop = '') => {
  const formData = new FormData();
  formData.append('file', file);
  const params = {};
  if (crop) params.crop = crop;
  const response = await aiBrainApi.post('/ai/vision/disease', formData, {
    params,
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
};

export const getPlantTwin = async (nurseryId, plantId, asOf = '') => {
  const params = asOf ? { as_of: asOf } : {};
  const response = await aiBrainApi.get(`/nurseries/${nurseryId}/plants/${plantId}/digital-twin`, { params });
  return response.data;
};
