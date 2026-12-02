import { useState, useRef, useEffect, useCallback } from "react";
import { Upload, Play, Cpu, Sliders, CheckCircle, RefreshCw } from "lucide-react";
import "./App.css";

const DEFAULT_API_BASE = (() => {
  if (typeof window !== "undefined") {
    const paramApi = new URLSearchParams(window.location.search).get("api");
    if (paramApi) {
      const cleaned = paramApi.replace(/\/+$/, "");
      window.localStorage.setItem("terrainvision_api_url", cleaned);
      return cleaned;
    }
    const saved = window.localStorage.getItem("terrainvision_api_url");
    if (saved) return saved.replace(/\/+$/, "");
  }
  return (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");
})();

function App() {
  const [apiBase, setApiBase] = useState(DEFAULT_API_BASE);
  const [apiInput, setApiInput] = useState(DEFAULT_API_BASE);
  const [showApiConfig, setShowApiConfig] = useState(false);
  const [activeTab, setActiveTab] = useState("image"); // 'image' or 'video'
  const [isProcessing, setIsProcessing] = useState(false);
  const [maskOpacity, setMaskOpacity] = useState(100); // Overlay Opacity Slider
  const [apiStatus, setApiStatus] = useState("checking"); // 'checking' | 'connected' | 'offline'
  const [runtimeInfo, setRuntimeInfo] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);
  
  // ⚡ SEPARATE STATES FOR IMAGE AND VIDEO
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [imageOutput, setImageOutput] = useState(null);
  const [imageLatency, setImageLatency] = useState("---");
  const [imageFps, setImageFps] = useState("---");

  const [videoFile, setVideoFile] = useState(null);
  const [videoPreview, setVideoPreview] = useState(null);
  const [videoOutput, setVideoOutput] = useState(null);
  const [videoLatency, setVideoLatency] = useState("---");
  const [videoFps, setVideoFps] = useState("---");

  const fileInputRef = useRef(null);

  const checkApiStatus = useCallback(async (targetBase = apiBase) => {
    setApiStatus("checking");
    try {
      const res = await fetch(`${targetBase}/runtime-info`);
      if (!res.ok) throw new Error("Runtime info unavailable");
      const data = await res.json();
      setRuntimeInfo(data);
      setApiStatus("connected");
    } catch {
      setApiStatus("offline");
    }
  }, [apiBase]);

  const applyApiBase = (e) => {
    e.preventDefault();
    const cleaned = (apiInput || "http://localhost:8000").trim().replace(/\/+$/, "");
    window.localStorage.setItem("terrainvision_api_url", cleaned);
    setApiBase(cleaned);
    setApiInput(cleaned);
    setShowApiConfig(false);
    checkApiStatus(cleaned);
  };

  useEffect(() => {
    let active = true;
    fetch(`${apiBase}/runtime-info`)
      .then((res) => {
        if (!res.ok) throw new Error("Runtime info unavailable");
        return res.json();
      })
      .then((data) => {
        if (!active) return;
        setRuntimeInfo(data);
        setApiStatus("connected");
      })
      .catch(() => {
        if (active) setApiStatus("offline");
      });
    return () => {
      active = false;
    };
  }, [apiBase]);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setErrorMsg(null);

    if (activeTab === "image") {
      setImageFile(file);
      setImagePreview(URL.createObjectURL(file));
      setImageOutput(null);
    } else {
      setVideoFile(file);
      setVideoPreview(URL.createObjectURL(file));
      setVideoOutput(null);
    }
  };

  const runPipeline = async () => {
    const currentFile = activeTab === "image" ? imageFile : videoFile;
    if (!currentFile) return;

    setIsProcessing(true);
    setErrorMsg(null);
    const startTime = performance.now();
    const formData = new FormData();
    formData.append("file", currentFile);

    const endpoint = activeTab === "image" ? "/predict-image" : "/predict-video";

    try {
      const response = await fetch(`${apiBase}${endpoint}`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const detail = await response.text();
        throw new Error(detail || "Pipeline Execution Failed");
      }

      const endTime = performance.now();
      const totalTimeMs = Math.max(1, Math.round(endTime - startTime));

      if (activeTab === "image") {
        const serverInferMs = response.headers.get("X-Inference-Ms");
        const blob = await response.blob();
        const resultUrl = URL.createObjectURL(blob);
        setImageOutput(resultUrl);
        setImageLatency(serverInferMs ? `${serverInferMs}ms (E2E ${totalTimeMs}ms)` : `${totalTimeMs}ms`);
        setImageFps((1000 / totalTimeMs).toFixed(2));
        setApiStatus("connected");
      } else {
        const data = await response.json();
        setVideoOutput(data.filename);
        setVideoLatency(`${totalTimeMs}ms`);
        setVideoFps("30.0 (Rendered)");
        setApiStatus("connected");
      }
    } catch (error) {
      console.error(error);
      setErrorMsg(`Pipeline error: ${error.message || "Unable to reach backend API"}`);
    } finally {
      setIsProcessing(false);
    }
  };
  
  return (
    <div className="min-h-screen bg-[#09090b] text-[#fafafa] font-sans antialiased selection:bg-indigo-500/30 selection:text-indigo-200">
      <div className="absolute inset-0 bg-[linear-gradient(to_right,#1f1f23_1px,transparent_1px),linear-gradient(to_bottom,#1f1f23_1px,transparent_1px)] bg-[size:4rem_4rem] [mask-image:radial-gradient(ellipse_60%_50%_at_50%_0%,#000_70%,transparent_100%)] opacity-25 pointer-events-none" />

      {/* Navbar */}
      <header className="border-b border-[#27272a] bg-[#09090b]/80 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-indigo-600 to-violet-500 flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <Cpu className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight bg-gradient-to-r from-white via-zinc-200 to-zinc-400 bg-clip-text text-transparent">TerrainVision</h1>
              <p className="text-[11px] text-zinc-500 font-medium">Adaptive Edge Semantic Pipeline v4.1</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => checkApiStatus()}
              title={`API Base: ${apiBase} (click to refresh)`}
              className={`flex items-center gap-2 px-3 h-8 rounded-full border text-xs font-semibold transition-colors ${
                apiStatus === "connected"
                  ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400"
                  : apiStatus === "checking"
                  ? "bg-amber-500/10 border-amber-500/20 text-amber-300"
                  : "bg-rose-500/10 border-rose-500/20 text-rose-400"
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  apiStatus === "connected"
                    ? "bg-emerald-400 animate-pulse"
                    : apiStatus === "checking"
                    ? "bg-amber-400 animate-pulse"
                    : "bg-rose-400"
                }`}
              />
              {apiStatus === "connected"
                ? `API Connected · ${runtimeInfo?.runtime_backend || "auto"} (${runtimeInfo?.provider || "CPU"})`
                : apiStatus === "checking"
                ? "Connecting API..."
                : "API Offline (Retry)"}
            </button>
            <button
              type="button"
              onClick={() => setShowApiConfig((v) => !v)}
              className="px-2.5 h-8 rounded-full border border-[#27272a] bg-[#121214] hover:border-zinc-600 text-[11px] font-medium text-zinc-300 transition-colors"
            >
              Endpoint
            </button>
          </div>
        </div>
        {showApiConfig && (
          <form onSubmit={applyApiBase} className="max-w-7xl mx-auto px-6 pb-3 flex items-center gap-2">
            <input
              type="url"
              value={apiInput}
              onChange={(e) => setApiInput(e.target.value)}
              placeholder="https://terrainvision-api.onrender.com"
              className="flex-1 h-8 px-3 rounded-lg bg-[#161619] border border-[#27272a] text-xs text-zinc-200 focus:outline-none focus:border-indigo-500"
            />
            <button
              type="submit"
              className="px-3 h-8 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white transition-colors"
            >
              Connect
            </button>
          </form>
        )}
      </header>

      {/* Main Container */}
      <main className="max-w-7xl mx-auto px-6 py-8 grid grid-cols-1 lg:grid-cols-12 gap-6 relative">
        
        {/* LEFT COLUMN */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          
          {/* Source Data Box */}
          <div className="rounded-2xl border border-[#27272a] bg-[#121214] p-5 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-sm font-semibold text-zinc-300 tracking-wide flex items-center gap-2">
                <Sliders className="w-4 h-4 text-indigo-400" /> Source Data
              </h2>
              <div className="flex bg-[#1c1c1f] p-0.5 rounded-lg border border-[#27272a]">
                <button 
                  onClick={() => setActiveTab("image")}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition-all ${activeTab === "image" ? "bg-indigo-600 text-white shadow-sm" : "text-zinc-400 hover:text-zinc-200"}`}
                >
                  Image
                </button>
                <button 
                  onClick={() => setActiveTab("video")}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition-all ${activeTab === "video" ? "bg-indigo-600 text-white shadow-sm" : "text-zinc-400 hover:text-zinc-200"}`}
                >
                  Video
                </button>
              </div>
            </div>

            <div 
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed rounded-xl p-8 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all duration-200 border-[#27272a] hover:border-zinc-700 bg-[#161619]/40 hover:bg-[#161619]"
            >
              <input 
                type="file" 
                ref={fileInputRef} 
                onChange={handleFileChange} 
                accept={activeTab === "image" ? "image/*" : "video/*"} 
                className="hidden" 
              />
              
              {((activeTab === "image" && !imagePreview) || (activeTab === "video" && !videoPreview)) ? (
                <>
                  <div className="w-11 h-11 rounded-xl bg-[#1c1c1f] flex items-center justify-center border border-[#27272a]">
                    <Upload className="w-5 h-5 text-zinc-400" />
                  </div>
                  <div className="text-center">
                    <p className="text-xs font-medium text-zinc-300">Click or drag asset file</p>
                    <p className="text-[10px] text-zinc-500 mt-0.5">{activeTab === "image" ? "Images up to 10MB" : "Videos up to 50MB"}</p>
                  </div>
                </>
              ) : (
                <div className="w-full text-center">
                  <CheckCircle className="w-6 h-6 text-emerald-400 mx-auto mb-1" />
                  <p className="text-xs font-semibold text-zinc-300 truncate max-w-[200px] mx-auto">
                    {activeTab === "image" ? imageFile?.name : videoFile?.name}
                  </p>
                  <p className="text-[10px] text-zinc-500 mt-0.5">Asset saved securely in memory</p>
                </div>
              )}
            </div>

            <button
              onClick={runPipeline}
              disabled={isProcessing || (activeTab === "image" ? !imageFile : !videoFile)}
              className={`w-full mt-4 h-11 rounded-xl font-medium text-xs tracking-wide flex items-center justify-center gap-2 transition-all ${isProcessing ? 'bg-indigo-600/50 text-indigo-200 cursor-wait' : 'bg-white text-black hover:bg-zinc-200 active:scale-[0.98]'}`}
            >
              {isProcessing ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  Processing Pipeline...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-current" />
                  Run Segmentation
                </>
              )}
            </button>
            {errorMsg && (
              <p className="mt-2.5 text-[11px] text-rose-400 bg-rose-500/10 border border-rose-500/20 rounded-lg px-3 py-2 break-words">
                {errorMsg}
              </p>
            )}
          </div>

          {/* 🎚️ LIVE OPACITY SLIDER PANEL */}
          <div className="rounded-2xl border border-[#27272a] bg-[#121214] p-5 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold text-zinc-300 tracking-wide block">AI Mask Overlap Transparency</span>
              <span className="text-xs font-bold text-indigo-400 bg-indigo-500/10 px-2 py-0.5 rounded border border-indigo-500/20">{maskOpacity}%</span>
            </div>
            <input 
              type="range" 
              min="0" 
              max="100" 
              value={maskOpacity} 
              onChange={(e) => setMaskOpacity(Number(e.target.value))}
              className="w-full h-1.5 bg-[#161619] rounded-lg appearance-none cursor-pointer accent-indigo-500 border border-[#27272a]"
            />
            <div className="flex justify-between text-[10px] text-zinc-500 font-medium mt-2">
              <span>Original View</span>
              <span>Solid AI Mask</span>
            </div>
          </div>

          {/* Telemetry Panel */}
          <div className="rounded-2xl border border-[#27272a] bg-[#121214] p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-zinc-300 tracking-wide mb-4 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-violet-400" /> Pipeline Telemetry
            </h2>
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-[#161619] border border-[#27272a] rounded-xl p-3.5">
                <span className="text-[10px] uppercase tracking-wider font-semibold text-zinc-500 block">Latency</span>
                <span className="text-base font-bold text-zinc-200 block mt-1 tracking-tight">
                  {activeTab === "image" ? imageLatency : videoLatency}
                </span>
              </div>
              <div className="bg-[#161619] border border-[#27272a] rounded-xl p-3.5">
                <span className="text-[10px] uppercase tracking-wider font-semibold text-zinc-500 block">Compute FPS</span>
                <span className="text-base font-bold text-zinc-200 block mt-1 tracking-tight">
                  {activeTab === "image" ? imageFps : videoFps}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN */}
        <div className="lg:col-span-8 flex flex-col h-full">
          <div className="rounded-2xl border border-[#27272a] bg-[#121214] p-5 flex flex-col flex-grow min-h-[500px] shadow-sm">
            <h2 className="text-sm font-semibold text-zinc-300 tracking-wide mb-4 flex items-center gap-2">
              <Sliders className="w-4 h-4 text-emerald-400" /> Output Overlay Workspace
            </h2>
            
            <div className="relative flex-grow bg-[#161619] border border-[#27272a] rounded-xl overflow-hidden flex items-center justify-center min-h-[400px]">
              
              {/* --- IMAGE VIEWPORT --- */}
              <div className={`relative w-full h-full flex items-center justify-center p-2 ${activeTab === "image" ? "" : "hidden"}`}>
                {!imagePreview && <p className="text-xs text-zinc-600">Awaiting image target setup...</p>}
                
                {/* Original Layer (Bottom) */}
                {imagePreview && (
                  <img src={imagePreview} className="absolute max-w-full max-h-[440px] object-contain opacity-50" />
                )}
                {/* AI Mask Layer (Top - Controlled by Slider) */}
                {imageOutput && (
                  <img src={imageOutput} style={{ opacity: maskOpacity / 100 }} className="absolute max-w-full max-h-[440px] object-contain transition-opacity duration-200" />
                )}
              </div>

              {/* --- VIDEO VIEWPORT --- */}
              <div className={`relative w-full h-full flex items-center justify-center p-2 ${activeTab === "video" ? "" : "hidden"}`}>
                {!videoPreview && <p className="text-xs text-zinc-600">Awaiting video target setup...</p>}
                
                {/* Original Video Layer (Bottom) */}
                {videoPreview && !videoOutput && (
                  <video src={videoPreview} controls className="absolute max-w-full max-h-[440px] object-contain opacity-50" />
                )}
                
                {/* ⚡ Segmented Video Layer (Static Route Source Added Here) ⚡ */}
                {videoOutput && (
                  <video 
                    key={videoOutput}
                    controls 
                    autoPlay 
                    loop 
                    muted 
                    playsInline
                    style={{ opacity: maskOpacity / 100 }}
                    className="absolute max-w-full max-h-[440px] object-contain border border-indigo-500/20 rounded-lg shadow-2xl transition-opacity duration-200"
                  >
                    <source src={`${apiBase}/static/${videoOutput}`} type="video/mp4" />
                  </video>
                )}
              </div>

              {isProcessing && (
                <div className="absolute inset-0 bg-black/70 backdrop-blur-[1px] flex flex-col items-center justify-center gap-2 z-20">
                  <div className="h-6 w-6 border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
                  <span className="text-[11px] font-medium tracking-wider text-zinc-400 uppercase">Executing pipeline calculations...</span>
                </div>
              )}
            </div>

            {/* --- 🎨 COLOR LEGEND --- */}
            <div className="mt-4 pt-4 border-t border-[#1c1c1f]">
              <p className="text-[10px] font-bold uppercase tracking-wider text-zinc-500 text-center mb-2.5">Neural Network Label Mapping Matrix</p>
              <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#87CEEB]" /> Sky</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#8B4513]" /> Ground/Dirt</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#228B22]" /> Vegetation</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#FF0000]" /> Severe Obstacles</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#808080]" /> Fixed Boulders</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#FFFF00]" /> Rocks / Rough Gravel</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#FFA500]" /> Debris / Loose Sand</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#FF1493]" /> Safe Main Driving Path</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#000000] border border-zinc-700" /> Unclassified / Shadows</div>
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-400"><span className="w-2.5 h-2.5 rounded bg-[#FFFFFF] border border-zinc-700" /> Reserved Boundary</div>
              </div>
            </div>

          </div>
        </div>
      </main>
    </div>
  );
}

export default App;