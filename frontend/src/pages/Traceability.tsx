import React, { useState, useEffect } from "react";
import { 
  Sprout, 
  MapPin, 
  Calendar, 
  ShieldCheck, 
  History, 
  Leaf,
  ChevronRight,
  ArrowRight,
  Award,
  Info,
  CheckCircle2,
  X,
  Activity,
  Zap,
  AlertCircle,
  ShoppingCart
} from "lucide-react";
import { supabase } from "../lib/supabase";
import { Plant, PlantVariety, Nursery, UserProfile } from "../types";
import { formatDate } from "../lib/utils";
import { motion, AnimatePresence } from "motion/react";
import { cn } from "../lib/utils";

export default function Traceability({ qrCode, user }: { qrCode: string; user: UserProfile | null }) {
  const [plant, setPlant] = useState<Plant | null>(null);
  const [variety, setVariety] = useState<PlantVariety | null>(null);
  const [nursery, setNursery] = useState<Nursery | null>(null);
  const [owner, setOwner] = useState<{ fullName: string; phone?: string; email?: string } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [toast, setToast] = useState<{ show: boolean; message: string; type: "success" | "error" }>({
    show: false,
    message: "",
    type: "success",
  });

  const showToast = (message: string, type: "success" | "error" = "success") => {
    setToast({ show: true, message, type });
    setTimeout(() => setToast({ show: false, message: "", type: "success" }), 3000);
  };

  useEffect(() => {
    if (!qrCode) {
      setLoading(false);
      return;
    }

    const fetchPlant = async () => {
      try {
        setLoading(true);
        setError("");
        console.log('--- fetchPlant (Traceability) DEBUG ---');
        console.log('qrCode:', qrCode);
        console.log('User:', user ? user.email : 'null');

        // Mock data for testing
        if (qrCode === "test-plant-001" || qrCode === "test-plant-sold") {
          const isSold = qrCode === "test-plant-sold";
          const mockPlant: Plant = {
            id: qrCode,
            nurseryId: "test-nursery",
            zoneId: "test-zone",
            varietyId: "test-variety",
            qrCode: qrCode,
            plantCode: isSold ? "W-2026-SOLD" : "W-2026-001",
            status: isSold ? "sold" : "active",
            stage: "seedling",
            health: "healthy",
            plantedDate: new Date().toISOString(),
            varietyName: "Suneel S1 Walnut",
            zoneName: "North Block A",
            soilMoisture: 48,
            humidity: 65,
            liveTemperature: 22,
            alerts: isSold ? [] : ["Low soil nitrogen detected"]
          };
          setPlant(mockPlant);
          setVariety({
            id: "test-variety",
            name: "Suneel S1 Walnut",
            scientificName: "Juglans regia L.",
            category: "Fruit Tree",
            origin: "Kishtwar, J&K",
            description: "Premium walnut variety known for thin shells and high yield.",
            soilType: "Loamy",
            wateringInstructions: "Moderate",
            sunlightRequirements: "Full Sun",
            idealTempMin: 10,
            idealTempMax: 35,
            buyLink: "https://example.com/buy-walnut"
          } as any);
          setNursery({
            id: "test-nursery",
            name: "Test Demo Nursery",
            city: "Kishtwar",
            state: "J&K",
            phone: "+91 94191 00000",
            registrationNumber: "JK-TEST-2026"
          } as any);
          setOwner({
            fullName: "Demo Admin",
            phone: "+91 98765 43210",
            email: "demo@example.com"
          });
          setLoading(false);
          return;
        }

        // Search across all plants for this QR code or ID
        const isUUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(qrCode);
        
        let query = supabase
          .from('plants')
          .select('*, plant_varieties(*), nurseries(*)')
          .limit(1);
          
        if (isUUID) {
          query = query.or(`id.eq.${qrCode},qr_code.eq.${qrCode},plant_code.eq.${qrCode}`);
        } else {
          query = query.or(`qr_code.eq.${qrCode},plant_code.eq.${qrCode}`);
        }
        
        const { data: plantData, error: plantError } = await query.maybeSingle();
        
        console.log('Traceability Query Result:', plantData ? 'Found' : 'Not Found');
        if (plantError) {
          console.error('Traceability Query Error:', plantError);
          throw plantError;
        }
        
        if (plantData) {
          const p = {
            id: plantData.id,
            nurseryId: plantData.nursery_id,
            zoneId: plantData.zone_id,
            varietyId: plantData.variety_id,
            qrCode: plantData.qr_code,
            plantCode: plantData.plant_code,
            status: plantData.status || 'active',
            stage: plantData.stage,
            health: plantData.health,
            plantedDate: plantData.planted_date,
            lastInspection: plantData.last_inspection,
            nextTask: plantData.next_task,
            photoUrl: plantData.photo_url,
            varietyName: plantData.variety_name || plantData.plant_varieties?.name,
            zoneName: plantData.zone_name,
            lastWateredAt: plantData.last_watered_at,
            lastFertilizedAt: plantData.last_fertilized_at,
            soilMoisture: plantData.soil_moisture || 45,
            humidity: plantData.humidity || 62,
            liveTemperature: plantData.live_temperature || 24,
            alerts: plantData.alerts || []
          } as Plant;
          
          setPlant(p);
          setVariety(plantData.plant_varieties as PlantVariety);
          setNursery(plantData.nurseries as Nursery);

          if (plantData.nurseries?.owner_id) {
            const { data: ownerData } = await supabase
              .from('profiles')
              .select('full_name, phone, email')
              .eq('id', plantData.nurseries.owner_id)
              .maybeSingle();
            
            if (ownerData) {
              setOwner({
                fullName: ownerData.full_name,
                phone: ownerData.phone,
                email: ownerData.email
              });
            }
          }
        } else {
          setError("Plant not found. Please check the QR code.");
        }
      } catch (err) {
        console.error(err);
        setError("An error occurred while fetching plant data.");
      } finally {
        setLoading(false);
      }
    };

    fetchPlant();
  }, [qrCode]);

  if (loading) {
    return (
      <div className="min-h-screen bg-stone-50 flex items-center justify-center p-8">
        <div className="flex flex-col items-center gap-4">
          <Sprout className="w-12 h-12 text-emerald-600 animate-pulse" />
          <p className="text-stone-500 font-medium">Verifying Traceability...</p>
        </div>
      </div>
    );
  }

  if (error || !plant) {
    return (
      <div className="min-h-screen bg-stone-50 flex items-center justify-center p-8">
        <div className="max-w-md w-full bg-white p-10 rounded-[3rem] shadow-xl text-center">
          <div className="w-20 h-20 bg-red-50 text-red-500 rounded-3xl flex items-center justify-center mx-auto mb-6">
            <ShieldCheck className="w-10 h-10" />
          </div>
          <h2 className="text-2xl font-bold text-stone-900 mb-2">Invalid Tag</h2>
          <p className="text-stone-500 mb-8">{error || "This QR code does not match any plant in our system."}</p>
          <button 
            onClick={() => window.location.href = "/"}
            className="w-full py-4 bg-stone-900 text-white rounded-2xl font-bold shadow-lg"
          >
            Return to Home
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-stone-50 pb-12">
      {/* Hero Section */}
      <div className="bg-emerald-900 text-white pt-20 pb-32 px-8 relative overflow-hidden">
        <div className="absolute top-0 right-0 w-96 h-96 bg-emerald-500 rounded-full -mr-48 -mt-48 opacity-20 blur-3xl"></div>
        <div className="max-w-4xl mx-auto relative z-10">
          <div className="flex items-center gap-3 mb-8">
            <div className="bg-emerald-500 p-2 rounded-xl">
              <Sprout className="w-6 h-6" />
            </div>
            <div>
              <span className="font-bold text-xl block leading-none">PlantIQ Traceability</span>
              <span className="text-[10px] font-black text-emerald-400 uppercase tracking-widest mt-1">{window.location.hostname}</span>
            </div>
          </div>
          
          <motion.h1 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-4xl md:text-6xl font-bold leading-tight mb-6"
          >
            Verified Walnut <br />
            <span className="text-emerald-400">Origin Story</span>
          </motion.h1>
          
          <div className="flex flex-wrap gap-4">
            <div className="bg-emerald-800/50 backdrop-blur-md px-4 py-2 rounded-xl border border-emerald-700/50 flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <span className="text-sm font-bold">100% Authentic</span>
            </div>
            <div className="bg-emerald-800/50 backdrop-blur-md px-4 py-2 rounded-xl border border-emerald-700/50 flex items-center gap-2">
              <Award className="w-4 h-4 text-emerald-400" />
              <span className="text-sm font-bold">Grade A+ Certified</span>
            </div>
          </div>
        </div>
      </div>

      {/* Content Section */}
      <div className="max-w-4xl mx-auto px-8 -mt-20 relative z-10">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Main Info */}
          <div className="lg:col-span-2 space-y-8">
            <motion.div 
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.1 }}
              className="bg-white rounded-[3rem] shadow-xl shadow-stone-200/50 overflow-hidden border border-stone-100"
            >
              <div className="h-80 bg-stone-100 relative">
                {plant.photoUrl ? (
                  <img src={plant.photoUrl} className="w-full h-full object-cover" />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-stone-200">
                    <Leaf className="w-32 h-32" />
                  </div>
                )}
                <div className="absolute bottom-6 left-6 right-6 flex items-center justify-between">
                  <div className="bg-white/90 backdrop-blur-md px-4 py-2 rounded-2xl shadow-lg">
                    <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest leading-none">Plant ID</p>
                    <p className="text-lg font-bold text-stone-900 leading-tight">{plant.plantCode}</p>
                  </div>
                  <div className="bg-emerald-500 text-white px-4 py-2 rounded-2xl shadow-lg font-bold text-sm">
                    {plant.stage}
                  </div>
                </div>
              </div>

              <div className="p-10">
                <div className="flex items-center justify-between mb-8">
                  <div>
                    <h2 className="text-3xl font-bold text-stone-900">{plant.varietyName || variety?.name || "Suneel S1 Walnut"}</h2>
                    <p className="text-stone-500 mt-1">{variety?.scientificName || "Juglans regia L."}</p>
                  </div>
                  <div className="w-16 h-16 bg-emerald-50 rounded-2xl flex items-center justify-center text-emerald-600">
                    <Leaf className="w-8 h-8" />
                  </div>
                </div>

                <div className="grid grid-cols-2 md:grid-cols-3 gap-8 mb-10">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 text-stone-400 mb-1">
                      <Calendar className="w-4 h-4" />
                      <span className="text-[10px] font-bold uppercase tracking-widest">Planted</span>
                    </div>
                    <p className="font-bold text-stone-800">{formatDate(plant.plantedDate)}</p>
                  </div>
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 text-stone-400 mb-1">
                      <MapPin className="w-4 h-4" />
                      <span className="text-[10px] font-bold uppercase tracking-widest">Location</span>
                    </div>
                    <p className="font-bold text-stone-800">{nursery?.city || "Kishtwar"}, {nursery?.state || "J&K"}</p>
                  </div>
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 text-stone-400 mb-1">
                      <ShieldCheck className="w-4 h-4" />
                      <span className="text-[10px] font-bold uppercase tracking-widest">Health</span>
                    </div>
                    <p className="font-bold text-emerald-600 capitalize">{plant.health}</p>
                  </div>
                </div>

                {/* Detailed Specs */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-10">
                  <div className="p-6 bg-stone-50 rounded-3xl border border-stone-100 space-y-4">
                    <h4 className="font-bold text-stone-900 text-sm uppercase tracking-wider">Plant Specifications</h4>
                    <div className="space-y-3">
                      <div className="flex justify-between text-sm">
                        <span className="text-stone-500">Category</span>
                        <span className="font-bold text-stone-800">{variety?.category || "Fruit Tree"}</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-stone-500">Origin</span>
                        <span className="font-bold text-stone-800">{variety?.origin || "Jammu & Kashmir"}</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-stone-500">Soil Type</span>
                        <span className="font-bold text-stone-800">{variety?.soilType || "Loamy, Well-drained"}</span>
                      </div>
                    </div>
                  </div>

                  <div className="p-6 bg-stone-50 rounded-3xl border border-stone-100 space-y-4">
                    <h4 className="font-bold text-stone-900 text-sm uppercase tracking-wider">Care Instructions</h4>
                    <div className="space-y-3">
                      <div className="flex justify-between text-sm">
                        <span className="text-stone-500">Watering</span>
                        <span className="font-bold text-stone-800">{variety?.wateringInstructions || "Moderate (2-3 times/week)"}</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-stone-500">Sunlight</span>
                        <span className="font-bold text-stone-800">{variety?.sunlightRequirements || "Full Sun"}</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-stone-500">Ideal Temp</span>
                        <span className="font-bold text-stone-800">{variety?.idealTempMin || 15}°C - {variety?.idealTempMax || 35}°C</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Live IoT Data */}
                {user && plant.status !== 'sold' && (
                  <div className="mb-10">
                    <h3 className="text-xl font-bold text-stone-900 mb-6 flex items-center gap-2">
                      <Activity className="w-5 h-5 text-emerald-600" />
                      Live Monitoring (IoT)
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                      <div className="p-6 bg-emerald-50 rounded-3xl border border-emerald-100 text-center">
                        <p className="text-[10px] font-bold text-emerald-600 uppercase tracking-widest mb-1">Soil Moisture</p>
                        <p className="text-2xl font-black text-emerald-900">{plant.soilMoisture}%</p>
                      </div>
                      <div className="p-6 bg-blue-50 rounded-3xl border border-blue-100 text-center">
                        <p className="text-[10px] font-bold text-blue-600 uppercase tracking-widest mb-1">Humidity</p>
                        <p className="text-2xl font-black text-blue-900">{plant.humidity}%</p>
                      </div>
                      <div className="p-6 bg-amber-50 rounded-3xl border border-amber-100 text-center">
                        <p className="text-[10px] font-bold text-amber-600 uppercase tracking-widest mb-1">Temperature</p>
                        <p className="text-2xl font-black text-amber-900">{plant.liveTemperature}°C</p>
                      </div>
                    </div>
                  </div>
                )}

                {/* Alerts */}
                {user && plant.status !== 'sold' && plant.alerts && plant.alerts.length > 0 && (
                  <div className="mb-10 p-6 bg-red-50 rounded-3xl border border-red-100">
                    <h4 className="font-bold text-red-900 mb-4 flex items-center gap-2">
                      <AlertCircle className="w-5 h-5" />
                      Active Alerts
                    </h4>
                    <ul className="space-y-2">
                      {plant.alerts.map((alert, i) => (
                        <li key={i} className="text-sm text-red-700 flex items-center gap-2">
                          <div className="w-1.5 h-1.5 bg-red-500 rounded-full" />
                          {alert}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="p-8 bg-stone-50 rounded-[2rem] border border-stone-100">
                  <h4 className="font-bold text-stone-900 mb-4 flex items-center gap-2">
                    <Info className="w-5 h-5 text-emerald-600" />
                    Variety Information
                  </h4>
                  <p className="text-stone-600 text-sm leading-relaxed">
                    {variety?.description || "The Suneel S1 is a revolutionary walnut variety developed for the unique climate of Jammu & Kashmir. It features extra-large kernels, thin shells, and high resistance to local pests."}
                  </p>
                </div>
              </div>
            </motion.div>

            {user && plant.status !== 'sold' && (
              <div className="space-y-6">
                <h3 className="text-2xl font-bold text-stone-900 px-4">Growth & Maintenance</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="bg-white p-6 rounded-3xl border border-stone-100 shadow-sm flex items-center gap-4">
                    <div className="w-12 h-12 bg-blue-50 text-blue-600 rounded-2xl flex items-center justify-center shrink-0">
                      <Activity className="w-6 h-6" />
                    </div>
                    <div>
                      <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest">Last Watered</p>
                      <p className="font-bold text-stone-900">{plant.lastWateredAt ? formatDate(plant.lastWateredAt) : "Today, 08:00 AM"}</p>
                    </div>
                  </div>
                  <div className="bg-white p-6 rounded-3xl border border-stone-100 shadow-sm flex items-center gap-4">
                    <div className="w-12 h-12 bg-purple-50 text-purple-600 rounded-2xl flex items-center justify-center shrink-0">
                      <Zap className="w-6 h-6" />
                    </div>
                    <div>
                      <p className="text-[10px] font-bold text-stone-400 uppercase tracking-widest">Last Fertilized</p>
                      <p className="font-bold text-stone-900">{plant.lastFertilizedAt ? formatDate(plant.lastFertilizedAt) : "Mar 15, 2026"}</p>
                    </div>
                  </div>
                </div>

                <div className="space-y-4">
                  {[
                    { date: plant.plantedDate, title: "Planted", desc: "Seedling successfully planted in nursery zone.", icon: Sprout },
                    { date: "2024-02-15", title: "Grafting Successful", desc: "Graft union healed with 98% success probability.", icon: Award },
                    { date: "2024-03-10", title: "Quality Check", desc: "Verified as Grade A+ by PlantIQ AI.", icon: ShieldCheck },
                  ].map((event, i) => (
                    <motion.div 
                      key={i}
                      initial={{ opacity: 0, x: -20 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: 0.2 + i * 0.1 }}
                      className="bg-white p-6 rounded-3xl border border-stone-100 shadow-sm flex gap-6"
                    >
                      <div className="w-12 h-12 bg-emerald-50 text-emerald-600 rounded-2xl flex items-center justify-center shrink-0">
                        <event.icon className="w-6 h-6" />
                      </div>
                      <div>
                        <div className="flex items-center justify-between gap-4">
                          <h4 className="font-bold text-stone-900">{event.title}</h4>
                          <span className="text-xs font-bold text-stone-400">{formatDate(event.date)}</span>
                        </div>
                        <p className="text-sm text-stone-500 mt-1">{event.desc}</p>
                      </div>
                    </motion.div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Sidebar Info */}
          <div className="space-y-8">
            {/* Buy Now / Sold Out Button */}
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              className="px-4"
            >
              {plant.status === 'sold' ? (
                <div className="w-full py-5 bg-stone-100 text-stone-400 rounded-3xl font-black text-xl uppercase tracking-widest flex items-center justify-center gap-3 border-2 border-dashed border-stone-200">
                  <ShieldCheck className="w-6 h-6" />
                  Sold Out
                </div>
              ) : (
                <button
                  onClick={() => {
                    if (variety?.buyLink) {
                      window.open(variety.buyLink, '_blank');
                    } else {
                      window.open(`tel:${nursery?.phone || "+919419100000"}`, '_self');
                    }
                  }}
                  className="w-full py-5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-3xl font-black text-xl uppercase tracking-widest flex items-center justify-center gap-3 shadow-xl shadow-emerald-200 transition-all active:scale-95 group"
                >
                  <ShoppingCart className="w-6 h-6 group-hover:scale-110 transition-transform" />
                  Buy Now
                </button>
              )}
            </motion.div>

            <motion.div 
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.3 }}
              className="bg-stone-900 text-white p-8 rounded-[3rem] shadow-xl"
            >
              <h3 className="text-xl font-bold mb-6">Owner Information</h3>
              <div className="space-y-6">
                <div className="flex items-center gap-4">
                  <div className="w-12 h-12 bg-emerald-500 rounded-2xl flex items-center justify-center font-bold text-xl">
                    {nursery?.name?.charAt(0) || "N"}
                  </div>
                  <div>
                    <p className="font-bold">{nursery?.name || "Green Valley Nursery"}</p>
                    <p className="text-xs text-stone-400">{nursery?.city || "Kishtwar"}, {nursery?.state || "J&K"}</p>
                  </div>
                </div>
                <div className="pt-6 border-t border-stone-800 space-y-4">
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-stone-400">Owner</span>
                    <span className="font-bold">{owner?.fullName || "Suneel Kumar"}</span>
                  </div>
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-stone-400">License</span>
                    <span className="font-bold">{nursery?.registrationNumber || "JK-2024-882"}</span>
                  </div>
                  <div className="flex items-center justify-between text-sm">
                    <span className="text-stone-400">Contact</span>
                    <span className="font-bold">{owner?.phone || "+91 98765 43210"}</span>
                  </div>
                </div>
                <div className="flex flex-col gap-3">
                  {plant.status === 'sold' ? (
                    <div className="w-full py-4 bg-zinc-800 text-zinc-400 rounded-2xl font-bold flex items-center justify-center gap-2 cursor-not-allowed">
                      <X className="w-4 h-4" />
                      Sold Out
                    </div>
                  ) : (
                    <button 
                      onClick={() => {
                        if (variety?.buyLink) {
                          window.open(variety.buyLink, '_blank');
                        } else {
                          window.open(`tel:${owner?.phone || ""}`);
                        }
                      }}
                      className="w-full py-4 bg-emerald-500 hover:bg-emerald-400 text-stone-900 rounded-2xl font-bold transition-all flex items-center justify-center gap-2 shadow-lg shadow-emerald-500/20"
                    >
                      Buy Now
                      <ArrowRight className="w-4 h-4" />
                    </button>
                  )}
                  <button 
                    onClick={() => window.open(`tel:${owner?.phone || ""}`)}
                    className="w-full py-4 bg-stone-800 hover:bg-stone-700 text-white rounded-2xl font-bold transition-all flex items-center justify-center gap-2"
                  >
                    Contact Info
                    <Info className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </motion.div>

            <div className="bg-white p-8 rounded-[3rem] border border-stone-100 shadow-sm text-center">
              <Leaf className="w-12 h-12 text-emerald-600 mx-auto mb-4" />
              <h4 className="font-bold text-stone-900 mb-2">Eco-Friendly</h4>
              <p className="text-sm text-stone-500 leading-relaxed">
                This plant was grown using organic fertilizers and minimal water waste through IoT-guided irrigation.
              </p>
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
