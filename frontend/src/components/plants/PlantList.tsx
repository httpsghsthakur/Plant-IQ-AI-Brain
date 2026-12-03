import React, { useEffect, useState } from 'react';
import { supabase } from '../../lib/supabase';
import { Plant, PlantVariety, Zone } from '../../types';
import { useAuth } from '../auth/AuthGuard';
import { 
  Plus, 
  Search, 
  Filter, 
  MoreVertical, 
  QrCode, 
  History, 
  Trash2, 
  Edit2, 
  ChevronRight, 
  Sprout, 
  MapPin, 
  Calendar,
  AlertCircle,
  CheckCircle2,
  X
} from 'lucide-react';
import QRCode from 'qrcode';
import { format } from 'date-fns';

const PlantList: React.FC = () => {
  const { user } = useAuth();
  const [plants, setPlants] = useState<Plant[]>([]);
  const [varieties, setVarieties] = useState<PlantVariety[]>([]);
  const [zones, setZones] = useState<Zone[]>([]);
  const [loading, setLoading] = useState(true);
  const [showAddModal, setShowAddModal] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [filterStatus, setFilterStatus] = useState<string>('all');
  const [qrModalData, setQrModalData] = useState<{ code: string; url: string } | null>(null);

  const [newPlant, setNewPlant] = useState({
    varietyName: '',
    zoneName: '',
    status: 'active' as const,
    stage: 'seedling' as const,
    plantedDate: new Date().toISOString().split('T')[0],
    health: 'healthy' as const,
    price: 0,
    quantity: 1,
  });

  useEffect(() => {
    if (!user?.nurseryId) return;

    const fetchData = async () => {
      const [plantsRes, varietiesRes, zonesRes] = await Promise.all([
        supabase.from('plants').select(`
          *,
          varieties:plant_varieties (name),
          zones (name)
        `).eq('nursery_id', user.nurseryId),
        supabase.from('plant_varieties').select('*'),
        supabase.from('zones').select('*').eq('nursery_id', user.nurseryId)
      ]);

      if (plantsRes.data) {
        setPlants(plantsRes.data.map(p => ({
          id: p.id,
          nurseryId: p.nursery_id,
          zoneId: p.zone_id,
          varietyId: p.variety_id,
          qrCode: p.qr_code,
          plantCode: p.plant_code,
          status: p.status,
          stage: p.stage,
          plantedDate: p.planted_date,
          health: p.current_health,
          price: p.price,
          photoUrl: p.photo_url,
          varietyName: (p as any).varieties?.name,
          zoneName: (p as any).zones?.name
        })));
      }
      if (varietiesRes.data) setVarieties(varietiesRes.data as PlantVariety[]);
      if (zonesRes.data) setZones(zonesRes.data as Zone[]);
      setLoading(false);
    };

    fetchData();

    const plantsChannel = supabase.channel('plant_list_plants')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'plants', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchData())
      .subscribe();

    const varietiesChannel = supabase.channel('plant_list_varieties')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'plant_varieties' }, () => fetchData())
      .subscribe();

    const zonesChannel = supabase.channel('plant_list_zones')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'zones', filter: `nursery_id=eq.${user.nurseryId}` }, () => fetchData())
      .subscribe();

    return () => {
      supabase.removeChannel(plantsChannel);
      supabase.removeChannel(varietiesChannel);
      supabase.removeChannel(zonesChannel);
    };
  }, [user?.nurseryId]);

  const handleAddPlant = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!user?.nurseryId) return;

    try {
      // Find or create variety
      let varietyId = '';
      if (newPlant.varietyName) {
        const existingVariety = varieties.find(v => v.name.toLowerCase() === newPlant.varietyName.toLowerCase());
        if (existingVariety) {
          varietyId = existingVariety.id;
        } else {
          const { data: newV, error: vErr } = await supabase
            .from('plant_varieties')
            .insert({ name: newPlant.varietyName, category: 'General' })
            .select()
            .single();
          if (!vErr && newV) varietyId = newV.id;
        }
      }

      // Find or create zone
      let zoneId = '';
      if (newPlant.zoneName) {
        const existingZone = zones.find(z => z.name.toLowerCase() === newPlant.zoneName.toLowerCase());
        if (existingZone) {
          zoneId = existingZone.id;
        } else {
          const { data: newZ, error: zErr } = await supabase
            .from('zones')
            .insert({ name: newPlant.zoneName, nursery_id: user.nurseryId, type: 'open_field', capacity: 1000 })
            .select()
            .single();
          if (!zErr && newZ) zoneId = newZ.id;
        }
      }

      const plantsToInsert = [];
      const timestamp = Date.now();
      
      for (let i = 0; i < newPlant.quantity; i++) {
        const qrCode = `PLT-${timestamp}-${i}`;
        plantsToInsert.push({
          variety_id: varietyId || null,
          zone_id: zoneId || null,
          status: newPlant.status,
          stage: newPlant.stage,
          planted_date: newPlant.plantedDate,
          current_health: newPlant.health,
          price: newPlant.price,
          nursery_id: user.nurseryId,
          qr_code: qrCode,
          plant_code: qrCode,
          created_at: new Date().toISOString(),
        });
      }

      const { error } = await supabase.from('plants').insert(plantsToInsert);
      if (error) throw error;

      setShowAddModal(false);
      setNewPlant({
        varietyName: '',
        zoneName: '',
        status: 'active',
        stage: 'seedling',
        plantedDate: new Date().toISOString().split('T')[0],
        health: 'healthy',
        price: 0,
        quantity: 1,
      });
    } catch (error) {
      console.error('Error adding plants:', error);
    }
  };

  const generateQR = async (plant: Plant) => {
    try {
      const url = await QRCode.toDataURL(`${window.location.origin}/plant/${plant.id}`);
      setQrModalData({ code: plant.plantCode || plant.id, url });
    } catch (err) {
      console.error(err);
    }
  };

  const filteredPlants = plants.filter(plant => {
    const matchesSearch = (plant.plantCode?.toLowerCase() || "").includes(searchTerm.toLowerCase()) ||
                         (plant.varietyName?.toLowerCase() || "").includes(searchTerm.toLowerCase());
    const matchesStatus = filterStatus === 'all' || plant.status === filterStatus;
    return matchesSearch && matchesStatus;
  });

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'active': return 'bg-emerald-100 text-emerald-700';
      case 'sold': return 'bg-blue-100 text-blue-700';
      case 'dead': return 'bg-red-100 text-red-700';
      case 'transferred': return 'bg-amber-100 text-amber-700';
      default: return 'bg-slate-100 text-slate-700';
    }
  };

  return (
    <div className="p-8 space-y-8 bg-slate-50 min-h-full">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 tracking-tight">Plant Inventory</h1>
          <p className="text-slate-500 mt-1">Manage and track individual walnut plants across your nursery.</p>
        </div>
        <button
          onClick={() => setShowAddModal(true)}
          className="px-6 py-3 bg-emerald-600 text-white rounded-xl font-bold hover:bg-emerald-700 transition-all flex items-center gap-2 shadow-lg shadow-emerald-600/20"
        >
          <Plus className="w-5 h-5" />
          Add New Plant
        </button>
      </div>

      {/* Filters & Search */}
      <div className="bg-white p-4 rounded-2xl shadow-sm border border-slate-100 flex flex-col md:flex-row gap-4">
        <div className="relative flex-1">
          <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-slate-400" />
          <input
            type="text"
            placeholder="Search by ID or variety..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-12 pr-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 transition-all"
          />
        </div>
        <div className="flex gap-2">
          <select
            value={filterStatus}
            onChange={(e) => setFilterStatus(e.target.value)}
            className="px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:outline-none focus:ring-2 focus:ring-emerald-500/20 text-slate-600 font-medium"
          >
            <option value="all">All Status</option>
            <option value="active">Active</option>
            <option value="sold">Sold</option>
            <option value="dead">Dead</option>
            <option value="transferred">Transferred</option>
          </select>
          <button className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-slate-600 hover:bg-slate-100 transition-colors">
            <Filter className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Plant Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
        {filteredPlants.map((plant) => (
          <div key={plant.id} className="bg-white rounded-3xl shadow-sm border border-slate-100 overflow-hidden group hover:shadow-xl transition-all duration-300">
            <div className="aspect-square bg-slate-100 relative overflow-hidden">
              {plant.photoUrl ? (
                <img src={plant.photoUrl} alt={plant.plantCode} className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-500" />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-slate-300">
                  <Sprout className="w-16 h-16" />
                </div>
              )}
              <div className="absolute top-4 left-4">
                <span className={`px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider shadow-sm ${getStatusColor(plant.status)}`}>
                  {plant.status}
                </span>
              </div>
              <div className="absolute top-4 right-4 flex gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
                <button
                  onClick={() => generateQR(plant)}
                  className="p-2 bg-white/90 backdrop-blur rounded-lg text-slate-700 hover:text-emerald-600 shadow-sm"
                >
                  <QrCode className="w-4 h-4" />
                </button>
                <button className="p-2 bg-white/90 backdrop-blur rounded-lg text-slate-700 hover:text-blue-600 shadow-sm">
                  <Edit2 className="w-4 h-4" />
                </button>
              </div>
            </div>
            
            <div className="p-6 space-y-4">
              <div className="flex items-start justify-between">
                <div>
                  <h3 className="font-bold text-slate-900 text-lg">{plant.varietyName || 'Unknown Variety'}</h3>
                  <p className="text-xs font-bold text-emerald-600 mt-0.5">{plant.plantCode}</p>
                </div>
                <div className={`p-2 rounded-lg ${
                  plant.health === 'healthy' ? 'bg-emerald-50 text-emerald-600' : 
                  plant.health === 'diseased' ? 'bg-red-50 text-red-600' : 'bg-amber-50 text-amber-600'
                }`}>
                  {plant.health === 'healthy' ? <CheckCircle2 className="w-5 h-5" /> : <AlertCircle className="w-5 h-5" />}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4 text-xs font-medium text-slate-500">
                <div className="flex items-center gap-2">
                  <MapPin className="w-3.5 h-3.5" />
                  {zones.find(z => z.id === plant.zoneId)?.name || 'Unassigned'}
                </div>
                <div className="flex items-center gap-2">
                  <Calendar className="w-3.5 h-3.5" />
                  {format(new Date(plant.plantedDate), 'MMM d, yyyy')}
                </div>
              </div>

              <div className="pt-4 border-t border-slate-50 flex items-center justify-between">
                <div className="text-sm font-bold text-slate-900">
                  ₹{plant.price?.toLocaleString() || '0'}
                </div>
                <button className="text-xs font-bold text-emerald-600 flex items-center gap-1 hover:gap-2 transition-all">
                  View Timeline
                  <ChevronRight className="w-3 h-3" />
                </button>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Add Plant Modal */}
      {showAddModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm">
          <div className="bg-white rounded-[2.5rem] shadow-2xl w-full max-w-2xl overflow-hidden animate-in fade-in zoom-in duration-200 flex flex-col max-h-[90vh]">
            <div className="p-6 md:p-8 border-b border-slate-100 flex items-center justify-between bg-emerald-50/50 shrink-0">
              <div>
                <h2 className="text-xl md:text-2xl font-bold text-slate-900">Add New Plant</h2>
                <p className="text-xs md:text-sm text-slate-500 mt-1">Register a new walnut plant in the system.</p>
              </div>
              <button onClick={() => setShowAddModal(false)} className="p-2 md:p-3 hover:bg-white rounded-xl transition-colors">
                <X className="w-5 h-5 md:w-6 md:h-6 text-slate-400" />
              </button>
            </div>
            
            <div className="overflow-y-auto p-6 md:p-8">
              <form onSubmit={handleAddPlant} className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Variety</label>
                    <input
                      type="text"
                      list="varieties-list"
                      required
                      placeholder="Type variety name..."
                      value={newPlant.varietyName}
                      onChange={(e) => setNewPlant({...newPlant, varietyName: e.target.value})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                    <datalist id="varieties-list">
                      {varieties.map(v => <option key={v.id} value={v.name} />)}
                    </datalist>
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Number of Plants</label>
                    <input
                      type="number"
                      min="1"
                      max="100"
                      required
                      value={newPlant.quantity}
                      onChange={(e) => setNewPlant({...newPlant, quantity: Number(e.target.value)})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Zone</label>
                    <input
                      type="text"
                      list="zones-list"
                      required
                      placeholder="Type zone name..."
                      value={newPlant.zoneName}
                      onChange={(e) => setNewPlant({...newPlant, zoneName: e.target.value})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                    <datalist id="zones-list">
                      {zones.map(z => <option key={z.id} value={z.name} />)}
                    </datalist>
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Planted Date</label>
                    <input
                      type="date"
                      required
                      value={newPlant.plantedDate}
                      onChange={(e) => setNewPlant({...newPlant, plantedDate: e.target.value})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Status</label>
                    <select
                      value={newPlant.status}
                      onChange={(e) => setNewPlant({...newPlant, status: e.target.value as any})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    >
                      <option value="active">Active</option>
                      <option value="sold">Sold</option>
                      <option value="dead">Dead</option>
                      <option value="transferred">Transferred</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Growth Stage</label>
                    <select
                      value={newPlant.stage}
                      onChange={(e) => setNewPlant({...newPlant, stage: e.target.value as any})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    >
                      <option value="seedling">Seedling</option>
                      <option value="vegetative">Vegetative</option>
                      <option value="grafted">Grafted</option>
                      <option value="flowering">Flowering</option>
                      <option value="fruiting">Fruiting</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Health Status</label>
                    <select
                      value={newPlant.health}
                      onChange={(e) => setNewPlant({...newPlant, health: e.target.value as any})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    >
                      <option value="healthy">Healthy</option>
                      <option value="stressed">Stressed</option>
                      <option value="diseased">Diseased</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label className="text-sm font-bold text-slate-700">Price (₹)</label>
                    <input
                      type="number"
                      value={newPlant.price}
                      onChange={(e) => setNewPlant({...newPlant, price: Number(e.target.value)})}
                      className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-emerald-500/20"
                    />
                  </div>
                </div>

                <div className="pt-6 flex flex-col sm:flex-row gap-4 sticky bottom-0 bg-white pb-2 border-t border-slate-100 mt-6">
                  <button
                    type="button"
                    onClick={() => setShowAddModal(false)}
                    className="w-full sm:flex-1 py-4 bg-slate-100 text-slate-600 rounded-2xl font-bold hover:bg-slate-200 transition-all"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="w-full sm:flex-1 py-4 bg-emerald-600 text-white rounded-2xl font-bold hover:bg-emerald-700 transition-all shadow-lg shadow-emerald-600/20"
                  >
                    Register Plant
                  </button>
                </div>
              </form>
            </div>
          </div>
        </div>
      )}

      {/* QR Modal */}
      {qrModalData && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm">
          <div className="bg-white rounded-3xl shadow-2xl p-8 max-w-sm w-full text-center space-y-6 animate-in fade-in zoom-in duration-200">
            <div className="flex justify-between items-center mb-4">
              <h3 className="text-xl font-bold text-slate-900">Plant QR Code</h3>
              <button onClick={() => setQrModalData(null)} className="p-1 hover:bg-slate-100 rounded-lg">
                <X className="w-5 h-5 text-slate-400" />
              </button>
            </div>
            <div className="bg-slate-50 p-6 rounded-2xl border border-slate-100">
              <img src={qrModalData.url} alt="QR Code" className="w-full aspect-square" />
            </div>
            <div>
              <p className="text-sm font-bold text-emerald-600">{qrModalData.code}</p>
              <p className="text-xs text-slate-500 mt-1">Scan to view full traceability history</p>
            </div>
            <button
              onClick={() => {
                const link = document.createElement('a');
                link.download = `${qrModalData.code}-qr.png`;
                link.href = qrModalData.url;
                link.click();
              }}
              className="w-full py-3 bg-emerald-600 text-white rounded-xl font-bold hover:bg-emerald-700 transition-all"
            >
              Download QR
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default PlantList;
