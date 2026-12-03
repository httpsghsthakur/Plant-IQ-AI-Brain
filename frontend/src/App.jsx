import React, { useEffect, useState } from 'react';
import { Activity, Leaf, Camera, LogIn, LogOut, ShieldCheck } from 'lucide-react';
import DashboardHome from './pages/DashboardHome';
import PlantDetails from './pages/PlantTracker';
import AdvisorChat from './components/AdvisorChat';
import { supabase, isSupabaseConfigured } from './services/supabase';
import {
  getHealthStatus,
  getModelsStatus,
  getCurrentProfile,
  classifyPlantImage,
  getPlantTwin,
} from './services/aiBrainApi';

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [backendStatus, setBackendStatus] = useState('checking');
  const [modelCount, setModelCount] = useState(0);
  const [session, setSession] = useState(null);
  const [profile, setProfile] = useState(null);
  const [nurseryId, setNurseryId] = useState(() => localStorage.getItem('plantiq_nursery_id') || '');
  const [plantId, setPlantId] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [authMsg, setAuthMsg] = useState('');
  const [visionFile, setVisionFile] = useState(null);
  const [visionCrop, setVisionCrop] = useState('');
  const [visionResult, setVisionResult] = useState(null);
  const [twinResult, setTwinResult] = useState(null);

  useEffect(() => {
    const checkBackend = async () => {
      try {
        const health = await getHealthStatus();
        setBackendStatus(health.status || 'healthy');
        const models = await getModelsStatus();
        const trained = Object.values(models.models || {}).filter((m) => m.trained).length;
        setModelCount(trained);
      } catch {
        setBackendStatus('offline');
      }
    };
    checkBackend();
  }, []);

  useEffect(() => {
    if (!isSupabaseConfigured) return;
    supabase.auth.getSession().then(({ data }) => {
      setSession(data?.session || null);
      if (data?.session?.access_token) {
        localStorage.setItem('sb-token', data.session.access_token);
        loadProfile();
      }
    });
    const { data: listener } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      setSession(nextSession);
      if (nextSession?.access_token) {
        localStorage.setItem('sb-token', nextSession.access_token);
        loadProfile();
      } else {
        localStorage.removeItem('sb-token');
        setProfile(null);
      }
    });
    return () => listener?.subscription?.unsubscribe();
  }, []);

  const loadProfile = async () => {
    try {
      const res = await getCurrentProfile();
      setProfile(res.user);
      if (res.user?.nursery_id) {
        setNurseryId(res.user.nursery_id);
        localStorage.setItem('plantiq_nursery_id', res.user.nursery_id);
      }
      setAuthMsg('');
    } catch (err) {
      setAuthMsg(err?.response?.data?.detail || 'Signed in, awaiting backend service key or profile.');
    }
  };

  const handleSignIn = async (e) => {
    e.preventDefault();
    setAuthMsg('');
    const { error } = await supabase.auth.signInWithPassword({ email, password });
    if (error) setAuthMsg(error.message);
  };

  const handleSignOut = async () => {
    await supabase.auth.signOut();
    localStorage.removeItem('sb-token');
    setProfile(null);
  };

  const handleVisionSubmit = async (e) => {
    e.preventDefault();
    if (!visionFile) return;
    try {
      const res = await classifyPlantImage(visionFile, visionCrop.trim());
      setVisionResult(res);
    } catch (err) {
      setVisionResult({ status: 'error', message: err?.response?.data?.detail || err.message });
    }
  };

  const handleTwinLookup = async () => {
    if (!nurseryId || !plantId) return;
    try {
      const res = await getPlantTwin(nurseryId, plantId);
      setTwinResult(res);
    } catch (err) {
      setTwinResult({ error: err?.response?.data?.detail || err.message });
    }
  };

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white border-b border-gray-200 px-6 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="bg-green-600 text-white p-2 rounded-xl">
            <Leaf size={20} />
          </div>
          <div>
            <h1 className="font-bold text-gray-900">PlantIQ AI Brain</h1>
            <p className="text-xs text-gray-500">
              Backend: <span className="font-semibold">{backendStatus}</span> · Local models: {modelCount}/8
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-2">
          <button
            onClick={() => setActiveTab('dashboard')}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium flex items-center gap-1.5 ${
              activeTab === 'dashboard' ? 'bg-green-600 text-white' : 'bg-gray-100 text-gray-700'
            }`}
          >
            <Activity size={16} /> Dashboard
          </button>
          <button
            onClick={() => setActiveTab('tracker')}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium flex items-center gap-1.5 ${
              activeTab === 'tracker' ? 'bg-green-600 text-white' : 'bg-gray-100 text-gray-700'
            }`}
          >
            <ShieldCheck size={16} /> Plant Twin
          </button>
          <button
            onClick={() => setActiveTab('vision')}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium flex items-center gap-1.5 ${
              activeTab === 'vision' ? 'bg-green-600 text-white' : 'bg-gray-100 text-gray-700'
            }`}
          >
            <Camera size={16} /> Vision
          </button>
        </nav>

        <div className="flex items-center gap-2">
          {session ? (
            <div className="flex items-center gap-3 text-xs">
              <span className="text-gray-700">
                {profile?.email || session.user?.email} ({profile?.role || 'signed in'})
              </span>
              <button
                onClick={handleSignOut}
                className="px-2.5 py-1.5 bg-gray-100 hover:bg-gray-200 rounded-lg font-medium flex items-center gap-1"
              >
                <LogOut size={14} /> Sign out
              </button>
            </div>
          ) : (
            <form onSubmit={handleSignIn} className="flex items-center gap-2">
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="Supabase email"
                className="border border-gray-200 rounded-lg px-2.5 py-1 text-xs"
              />
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Password"
                className="border border-gray-200 rounded-lg px-2.5 py-1 text-xs"
              />
              <button
                type="submit"
                className="px-3 py-1.5 bg-green-600 text-white rounded-lg text-xs font-medium flex items-center gap-1"
              >
                <LogIn size={14} /> Sign in
              </button>
            </form>
          )}
        </div>
      </header>

      {authMsg && (
        <div className="bg-amber-50 border-b border-amber-200 px-6 py-2 text-xs text-amber-800">
          {authMsg}
        </div>
      )}

      {activeTab === 'dashboard' && <DashboardHome />}

      {activeTab === 'tracker' && (
        <div className="max-w-5xl mx-auto p-6 space-y-6">
          <div className="bg-white rounded-2xl p-5 border border-gray-100 shadow-sm space-y-3">
            <h2 className="font-bold text-gray-900">Digital Twin & Plant Lookup</h2>
            <div className="flex flex-wrap gap-3">
              <input
                type="text"
                value={nurseryId}
                onChange={(e) => {
                  setNurseryId(e.target.value);
                  localStorage.setItem('plantiq_nursery_id', e.target.value);
                }}
                placeholder="Nursery UUID"
                className="border border-gray-200 rounded-lg px-3 py-2 text-sm flex-1 min-w-[220px]"
              />
              <input
                type="text"
                value={plantId}
                onChange={(e) => setPlantId(e.target.value)}
                placeholder="Plant UUID"
                className="border border-gray-200 rounded-lg px-3 py-2 text-sm flex-1 min-w-[220px]"
              />
              <button
                onClick={handleTwinLookup}
                className="px-4 py-2 bg-green-600 text-white rounded-lg text-sm font-medium"
              >
                Load Twin
              </button>
            </div>
            {twinResult && (
              <pre className="bg-gray-50 p-3 rounded-xl text-xs overflow-auto max-h-72">
                {JSON.stringify(twinResult, null, 2)}
              </pre>
            )}
          </div>
          {plantId && <PlantDetails plantId={plantId} onBack={() => setPlantId('')} />}
        </div>
      )}

      {activeTab === 'vision' && (
        <div className="max-w-3xl mx-auto p-6">
          <form onSubmit={handleVisionSubmit} className="bg-white rounded-2xl p-6 border border-gray-100 shadow-sm space-y-4">
            <h2 className="font-bold text-gray-900 text-lg">Local Plant Image Classifier</h2>
            <p className="text-sm text-gray-500">
              Runs locally against the configured from-scratch PlantIQ model bundle (`PLANTIQ_VISION_MODEL_DIR`), or abstains when no local bundle is selected.
            </p>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              onChange={(e) => setVisionFile(e.target.files?.[0] || null)}
              className="block text-sm"
            />
            <input
              type="text"
              value={visionCrop}
              onChange={(e) => setVisionCrop(e.target.value)}
              placeholder="Optional crop (e.g. Walnut, Apple)"
              className="border border-gray-200 rounded-lg px-3 py-2 text-sm w-full"
            />
            <button
              type="submit"
              disabled={!visionFile}
              className="px-4 py-2 bg-green-600 text-white rounded-lg text-sm font-medium disabled:opacity-40"
            >
              Analyze Image
            </button>
            {visionResult && (
              <pre className="bg-gray-50 p-3 rounded-xl text-xs overflow-auto max-h-80">
                {JSON.stringify(visionResult, null, 2)}
              </pre>
            )}
          </form>
        </div>
      )}

      <AdvisorChat />
    </div>
  );
}

export default App;
