import React, { useState, useRef } from "react";
import { Camera, Upload, ScanSearch, ShieldAlert, CheckCircle2 } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { aiBrainEndpoints } from "../../services/aiBrainApi";

export default function ComputerVisionLab() {
  const [image, setImage] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setImage(URL.createObjectURL(file));
      setResult(null);
    }
  };

  const handleScan = async () => {
    if (!image || !selectedFile) return;
    setIsScanning(true);
    
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const response = await aiBrainEndpoints.diseaseVisionImage(formData);
      
      const data = response.data.data || response.data;
      const rawConf = data.confidence_score || 0;
      const confPct = rawConf > 1 ? rawConf : rawConf * 100;
      const isHealthy = data.is_healthy || data.primary_diagnosis?.toLowerCase().includes("healthy");
      
      // Derive severity from confidence and health status
      let severity = "Low";
      if (isHealthy) severity = "Healthy";
      else if (confPct > 85) severity = "Critical";
      else if (confPct > 60) severity = "High";
      else if (confPct > 40) severity = "Moderate";
      
      setResult({
        disease: data.primary_diagnosis || "Unknown",
        severity,
        isHealthy,
        confidence: `${confPct.toFixed(1)}%`,
        cause: isHealthy 
          ? "No disease detected — plant appears healthy"
          : `${data.crop_type || "Unknown"} — ${data.primary_diagnosis || "pathogen detected"}`,
        treatment: data.treatment_recommendation || "No specific treatment recommended.",
        recovery: isHealthy 
          ? "Plant is healthy — continue regular care"
          : confPct > 80 ? "Immediate treatment recommended" : "Monitor and treat if symptoms worsen",
        bbox: data.bounding_box || { top: "25%", left: "25%", width: "50%", height: "50%" },
        model: data.model || "CNN",
        numClasses: data.num_classes,
      });
    } catch (error) {
      console.error("Vision Analysis Error:", error);
      setResult({
        disease: "Analysis Failed",
        severity: "N/A",
        confidence: "0%",
        cause: "Could not connect to AI Brain",
        treatment: "Please ensure the backend server is running and try again.",
        recovery: "N/A",
      });
    } finally {
      setIsScanning(false);
    }
  };

  return (
    <div className="rounded-[2.5rem] border border-white/10 bg-black/40 p-6 backdrop-blur-xl md:p-8">
      <div className="mb-6 flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-purple-500/20">
          <Camera className="h-5 w-5 text-purple-400" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-white">Computer Vision Lab</h3>
          <p className="text-sm text-zinc-400">CNN-powered leaf analysis with bounding boxes.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
        <div className="space-y-4">
          <input type="file" ref={fileRef} onChange={handleUpload} accept="image/*" className="hidden" />
          
          <div 
            onClick={() => !image && fileRef.current?.click()}
            className="relative flex h-64 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-2xl border-2 border-dashed border-white/20 bg-white/5 transition-all hover:bg-white/10"
          >
            {image ? (
              <>
                <img src={image} alt="Uploaded Leaf" className="h-full w-full object-cover opacity-80" />
                <AnimatePresence>
                  {isScanning && (
                    <motion.div 
                      initial={{ top: 0 }}
                      animate={{ top: "100%" }}
                      transition={{ duration: 1.5, repeat: Infinity, ease: "linear" }}
                      className="absolute left-0 right-0 h-1 bg-purple-500 shadow-[0_0_20px_#a855f7]"
                    />
                  )}
                </AnimatePresence>
                {result && (
                  <motion.div 
                    initial={{ opacity: 0, scale: 0.8 }} animate={{ opacity: 1, scale: 1 }}
                    className={`absolute border-2 transition-all duration-500 ${
                      result.isHealthy 
                        ? "border-emerald-500 bg-emerald-500/20" 
                        : "border-red-500 bg-red-500/20"
                    }`}
                    style={{
                      top: result.bbox?.top || "25%",
                      left: result.bbox?.left || "25%",
                      width: result.bbox?.width || "50%",
                      height: result.bbox?.height || "50%",
                    }}
                  >
                    <div className={`absolute -top-6 left-0 px-2 py-0.5 text-[10px] font-bold text-white whitespace-nowrap ${
                      result.isHealthy ? "bg-emerald-500" : "bg-red-500"
                    }`}>
                      {result.disease} ({result.confidence})
                    </div>
                  </motion.div>
                )}
              </>
            ) : (
              <div className="text-center">
                <Upload className="mx-auto mb-3 h-8 w-8 text-zinc-500" />
                <p className="text-sm font-semibold text-white">Upload Plant Image</p>
                <p className="text-xs text-zinc-400">JPG, PNG up to 10MB</p>
              </div>
            )}
          </div>

          <div className="flex gap-4">
            <button 
              onClick={() => fileRef.current?.click()}
              className="flex-1 rounded-xl bg-white/10 py-3 text-sm font-bold text-white transition hover:bg-white/20"
            >
              Change Image
            </button>
            <button 
              onClick={handleScan}
              disabled={!image || isScanning}
              className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-purple-600 py-3 text-sm font-bold text-white transition hover:bg-purple-500 disabled:opacity-50"
            >
              <ScanSearch className="h-4 w-4" />
              {isScanning ? "Scanning Neural Net..." : "Run Analysis"}
            </button>
          </div>
        </div>

        <div className="rounded-2xl border border-white/10 bg-white/5 p-6">
          <p className="mb-4 text-xs font-bold uppercase tracking-widest text-zinc-500">Analysis Results</p>
          {result ? (
            <div className="space-y-4">
              <div className={`flex items-start gap-4 rounded-xl p-4 border ${
                result.isHealthy 
                  ? "bg-emerald-500/10 border-emerald-500/20" 
                  : "bg-red-500/10 border-red-500/20"
              }`}>
                {result.isHealthy ? (
                  <CheckCircle2 className="mt-1 h-5 w-5 text-emerald-500" />
                ) : (
                  <ShieldAlert className="mt-1 h-5 w-5 text-red-500" />
                )}
                <div>
                  <h4 className="font-bold text-white">{result.disease} Detected</h4>
                  <p className={`text-xs ${result.isHealthy ? "text-emerald-400" : "text-red-400"}`}>
                    Severity: {result.severity} | Confidence: {result.confidence}
                  </p>
                </div>
              </div>
              <div className="grid gap-3 text-sm">
                <div className="rounded-lg bg-black/40 p-3">
                  <span className="block text-[10px] uppercase text-zinc-500">Diagnosis</span>
                  <span className="font-medium text-zinc-200">{result.cause}</span>
                </div>
                <div className="rounded-lg bg-black/40 p-3">
                  <span className="block text-[10px] uppercase text-zinc-500">Recommended Treatment</span>
                  <span className="font-medium text-emerald-400">{result.treatment}</span>
                </div>
                <div className="flex items-center gap-2 rounded-lg bg-black/40 p-3">
                  <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                  <span className="font-medium text-zinc-200">{result.recovery}</span>
                </div>
                {result.model && (
                  <div className="rounded-lg bg-black/40 p-3">
                    <span className="block text-[10px] uppercase text-zinc-500">Model</span>
                    <span className="font-medium text-purple-400">{result.model} ({result.numClasses} classes)</span>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex h-[200px] items-center justify-center text-center text-sm text-zinc-500">
              Upload an image and run analysis to see model predictions, confidence scores, and action plans.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
