import React, { useState } from 'react';
import { UploadCloud, Zap, Sliders, Activity, Image as ImageIcon, Box, CheckCircle2 } from 'lucide-react';

function App() {
  const [image, setImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [loading, setLoading] = useState(false);
  const [maskUrl, setMaskUrl] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [opacity, setOpacity] = useState(60);
  const [stats, setStats] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setImage(file);
      setPreviewUrl(URL.createObjectURL(file));
      setMaskUrl('');
      setStats(null);
    }
  };

  const handleDrag = (e) => {
    e.preventDefault(); e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") setDragActive(true);
    else if (e.type === "dragleave") setDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault(); e.stopPropagation(); setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setImage(file);
      setPreviewUrl(URL.createObjectURL(file));
      setMaskUrl('');
      setStats(null);
    }
  };

  const triggerInference = async () => {
    if (!image) return;
    setLoading(true);
    const startTime = performance.now();
    
    const formData = new FormData();
    formData.append('file', image);

    try {
      const response = await fetch('http://localhost:8000/predict-image', {
        method: 'POST',
        body: formData,
      });
      if (!response.ok) throw new Error("Inference Failed");

      const blob = await response.blob();
      setMaskUrl(URL.createObjectURL(blob));
      
      const endTime = performance.now();
      const duration = (endTime - startTime).toFixed(0);
      setStats({
        latency: `${duration}ms`,
        fps: (1000 / duration).toFixed(1),
      });
    } catch (error) {
      console.error(error);
      alert("Inference failed. Check if FastAPI is running!");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-100 font-sans p-6 md:p-12 relative overflow-hidden">
      {/* Animated Dot Background */}
      <div className="absolute inset-0 bg-dot-pattern pointer-events-none" />
      
      {/* Subtle Top Gradient Glow */}
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[300px] bg-indigo-500/10 blur-[120px] pointer-events-none rounded-full" />

      <div className="max-w-6xl mx-auto relative z-10">
        
        {/* Sleek Header */}
        <header className="flex justify-between items-center mb-10">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <Box className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-tight text-zinc-100">TerrainVision</h1>
              <p className="text-sm text-zinc-500 font-medium">U-Net Semantic Pipeline</p>
            </div>
          </div>
          <div className="flex items-center gap-2 bg-zinc-900/50 border border-zinc-800 px-3 py-1.5 rounded-full backdrop-blur-md">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <span className="text-xs font-medium text-zinc-300">API Connected</span>
          </div>
        </header>

        {/* Bento Grid Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          
          {/* LEFT SIDE: Controls & Metrics (Spans 4 cols) */}
          <div className="lg:col-span-4 flex flex-col gap-6">
            
            {/* Input Card */}
            <div className="bento-card p-6 flex flex-col h-full">
              <h2 className="text-sm font-semibold text-zinc-100 mb-4 flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-zinc-400" /> Source Data
              </h2>
              
              <div 
                onDragEnter={handleDrag} onDragOver={handleDrag} onDragLeave={handleDrag} onDrop={handleDrop}
                onClick={() => document.getElementById('file-input').click()}
                className={`flex-grow border border-dashed rounded-xl p-6 text-center cursor-pointer transition-all duration-200 flex flex-col items-center justify-center ${
                  dragActive ? 'border-indigo-500 bg-indigo-500/5' : 'border-zinc-700 hover:border-zinc-500 hover:bg-zinc-800/30'
                }`}
              >
                <input type="file" id="file-input" accept="image/*" className="hidden" onChange={handleFileChange} />
                <UploadCloud className="w-8 h-8 text-zinc-500 mb-3" />
                <span className="text-sm font-medium text-zinc-200 max-w-full truncate px-2">
                  {image ? image.name : 'Upload Image'}
                </span>
                <span className="text-xs text-zinc-500 mt-1">PNG, JPG up to 10MB</span>
              </div>

              <button
                onClick={triggerInference} disabled={!image || loading}
                className="w-full mt-6 bg-zinc-100 hover:bg-white disabled:bg-zinc-800 disabled:text-zinc-500 text-zinc-900 text-sm font-semibold py-3 px-4 rounded-xl transition-all duration-200 flex items-center justify-center gap-2"
              >
                {loading ? (
                  <><Activity className="w-4 h-4 animate-spin" /> Processing...</>
                ) : (
                  <><Zap className="w-4 h-4" /> Run Segmentation</>
                )}
              </button>
            </div>

            {/* Metrics Card (Clean Data view) */}
            <div className="bento-card p-6">
              <h2 className="text-sm font-semibold text-zinc-100 mb-4 flex items-center gap-2">
                <Activity className="w-4 h-4 text-zinc-400" /> Pipeline Telemetry
              </h2>
              <div className="grid grid-cols-2 gap-4">
                <div className="bg-zinc-900/50 rounded-lg p-3 border border-zinc-800/50">
                  <p className="text-xs text-zinc-500 mb-1">Latency</p>
                  <p className="text-lg font-semibold text-zinc-100">{stats ? stats.latency : '--'}</p>
                </div>
                <div className="bg-zinc-900/50 rounded-lg p-3 border border-zinc-800/50">
                  <p className="text-xs text-zinc-500 mb-1">Compute FPS</p>
                  <p className="text-lg font-semibold text-zinc-100">{stats ? stats.fps : '--'}</p>
                </div>
                <div className="bg-zinc-900/50 rounded-lg p-3 border border-zinc-800/50 col-span-2 flex justify-between items-center">
                  <div>
                    <p className="text-xs text-zinc-500 mb-1">Engine</p>
                    <p className="text-sm font-medium text-zinc-100">DINOv2 + U-Net</p>
                  </div>
                  <div className="h-2 w-2 rounded-full bg-indigo-500 shadow-[0_0_8px_#6366f1]"></div>
                </div>
              </div>
            </div>
          </div>

          {/* RIGHT SIDE: Main Viewer (Spans 8 cols) */}
          <div className="lg:col-span-8 bento-card p-6 flex flex-col min-h-[500px]">
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
                <Box className="w-4 h-4 text-zinc-400" /> Output Overlay
              </h2>
              
              {/* Sleek Minimal Slider */}
              {maskUrl && (
                <div className="flex items-center gap-3 bg-zinc-900/50 border border-zinc-800 px-3 py-1.5 rounded-lg">
                  <Sliders className="w-3.5 h-3.5 text-zinc-500" />
                  <input 
                    type="range" min="0" max="100" value={opacity} onChange={(e) => setOpacity(e.target.value)}
                    className="w-24 accent-indigo-500 h-1 bg-zinc-700 rounded-lg appearance-none cursor-pointer"
                  />
                  <span className="text-xs font-medium text-zinc-400 w-8 text-right">{opacity}%</span>
                </div>
              )}
            </div>

            {/* Image Port */}
            <div className="flex-grow bg-[#050505] rounded-xl border border-zinc-800/80 relative overflow-hidden flex items-center justify-center p-2">
              {previewUrl ? (
                <div className="relative w-full h-full flex items-center justify-center">
                  <img src={previewUrl} alt="Base" className="max-h-full max-w-full object-contain rounded" />
                  
                  {maskUrl && (
                    <img 
                      src={maskUrl} alt="Mask" 
                      style={{ opacity: opacity / 100 }}
                      className="absolute inset-0 mx-auto my-auto max-h-full max-w-full object-contain rounded pointer-events-none transition-opacity duration-150 mix-blend-screen"
                    />
                  )}
                  
                  {loading && (
                    <div className="absolute inset-0 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center gap-4">
                      <div className="w-8 h-8 border-[3px] border-indigo-500/30 border-t-indigo-500 rounded-full animate-spin" />
                      <span className="text-xs font-medium text-zinc-300 tracking-wide">Inferencing...</span>
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-center text-zinc-600 flex flex-col items-center gap-2">
                  <ImageIcon className="w-8 h-8 opacity-20 mb-2" />
                  <p className="text-sm font-medium">Workspace empty</p>
                  <p className="text-xs">Upload an image to start segmentation</p>
                </div>
              )}
            </div>

            {/* Minimalist Legend */}
            <div className="mt-5 pt-4 border-t border-zinc-800/60 flex flex-wrap gap-4 text-xs font-medium text-zinc-400 justify-center">
              <div className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[rgb(139,69,19)]" /> Ground</div>
              <div className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[rgb(255,0,0)]" /> Obstacle</div>
              <div className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[rgb(34,139,34)]" /> Vegetation</div>
              <div className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[rgb(128,128,128)]" /> Rocks</div>
              <div className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-[rgb(135,206,235)]" /> Sky</div>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}

export default App;