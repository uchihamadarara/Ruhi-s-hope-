import React, { useState, useEffect, useRef } from 'react';
import { MicOff, AlertCircle, Loader2, Volume2, Info } from 'lucide-react';
import { GoogleGenAI, Modality } from '@google/genai';

function base64ToArrayBuffer(base64: string) {
  const binaryString = window.atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

function floatTo16BitPCMBase64(float32Array: Float32Array): string {
  const pcm16 = new Int16Array(float32Array.length);
  for (let i = 0; i < float32Array.length; i++) {
    const s = Math.max(-1, Math.min(1, float32Array[i]));
    pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
  }
  const bytes = new Uint8Array(pcm16.buffer);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return window.btoa(binary);
}

class AudioPlayer {
  private ctx: AudioContext | null = null;
  private nextStartTime: number = 0;

  init() {
    this.ctx = new AudioContext({ sampleRate: 24000 });
  }

  playChunk(base64data: string) {
    if (!this.ctx) return;
    
    const buffer = base64ToArrayBuffer(base64data);
    const pcm16 = new Int16Array(buffer);
    const audioBuffer = this.ctx.createBuffer(1, pcm16.length, 24000);
    const channelData = audioBuffer.getChannelData(0);
    for (let i = 0; i < pcm16.length; i++) {
      channelData[i] = pcm16[i] / 0x8000;
    }

    if (this.nextStartTime < this.ctx.currentTime) {
      this.nextStartTime = this.ctx.currentTime + 0.05;
    }

    const source = this.ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this.ctx.destination);
    source.start(this.nextStartTime);
    this.nextStartTime += audioBuffer.duration;
  }

  stop() {
    this.nextStartTime = 0;
    if (this.ctx) {
       this.ctx.close();
       this.ctx = null;
    }
  }

  interrupt() {
    this.nextStartTime = 0;
    if (this.ctx) {
       this.ctx.close();
       this.ctx = new AudioContext({ sampleRate: 24000 });
    }
  }
}

class AudioRecorder {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private gainNode: GainNode | null = null;

  async start(onAudioData: (base64: string) => void) {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, sampleRate: 16000 } });
    this.audioCtx = new AudioContext({ sampleRate: 16000 });
    this.source = this.audioCtx.createMediaStreamSource(this.stream);
    
    this.processor = this.audioCtx.createScriptProcessor(4096, 1, 1);
    this.processor.onaudioprocess = (e) => {
      const channelData = e.inputBuffer.getChannelData(0);
      const base64Str = floatTo16BitPCMBase64(channelData);
      onAudioData(base64Str);
    };

    // To prevent local echo, we route through a muted gain node
    this.gainNode = this.audioCtx.createGain();
    this.gainNode.gain.value = 0;

    this.source.connect(this.processor);
    this.processor.connect(this.gainNode); 
    this.gainNode.connect(this.audioCtx.destination);
  }

  stop() {
    if (this.processor) {
      this.processor.disconnect();
      this.processor.onaudioprocess = null;
    }
    if (this.source) {
      this.source.disconnect();
    }
    if (this.gainNode) {
      this.gainNode.disconnect();
    }
    if (this.audioCtx) {
      this.audioCtx.close();
    }
    if (this.stream) {
      this.stream.getTracks().forEach(t => t.stop());
    }
    this.processor = null;
    this.source = null;
    this.gainNode = null;
    this.audioCtx = null;
    this.stream = null;
  }
}

export default function App() {
  const [isConnected, setIsConnected] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const aiRef = useRef<GoogleGenAI | null>(null);
  const sessionPromRef = useRef<Promise<any> | null>(null);
  const playerRef = useRef<AudioPlayer>(new AudioPlayer());
  const recorderRef = useRef<AudioRecorder>(new AudioRecorder());

  useEffect(() => {
    try {
      const key = import.meta.env.VITE_GEMINI_API_KEY || process.env.GEMINI_API_KEY;
      if (!key) throw new Error("Missing GEMINI_API_KEY");
      aiRef.current = new GoogleGenAI({ apiKey: key });
    } catch(err: any) {
      setError(err.message || 'SDK Initialization failed');
    }
    return () => {
      handleDisconnect();
    };
  }, []);

  const handleConnect = async () => {
    setError(null);
    setIsConnecting(true);

    try {
      if (!aiRef.current) throw new Error("AI Client not initialized");

      playerRef.current.init();

      sessionPromRef.current = aiRef.current.live.connect({
        model: "gemini-3.1-flash-live-preview",
        callbacks: {
          onopen: async () => {
            try {
              setIsConnecting(false);
              setIsConnected(true);
              
              await recorderRef.current.start((base64Data) => {
                 sessionPromRef.current?.then((session: any) => {
                    session.sendRealtimeInput({
                       audio: { data: base64Data, mimeType: 'audio/pcm;rate=16000' }
                    });
                 }).catch(() => {});
              });
            } catch (err: any) {
              setError("Microphone access denied or unavailable.");
              setIsConnecting(false);
              handleDisconnect();
            }
          },
          onmessage: async (message: any) => {
             const base64Audio = message.serverContent?.modelTurn?.parts?.[0]?.inlineData?.data;
             if (base64Audio) {
                 playerRef.current.playChunk(base64Audio);
             }
             if (message.serverContent?.interrupted) {
                 playerRef.current.interrupt();
             }
          },
          onerror: (err: any) => {
             console.error("Live API Error", err);
             setError("Live API Connection Error");
             setIsConnecting(false);
             setIsConnected(false);
             handleDisconnect();
          },
          onclose: () => {
             setIsConnected(false);
             handleDisconnect();
          }
        },
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: "Zephyr" } },
          },
          systemInstruction: "You are a helpful and very concise voice assistant. Introduce yourself briefly when saying hello. Keep responses under a few sentences unless asked otherwise.",
        }
      });
    } catch(err: any) {
      console.error(err);
      setError(err.message || "Failed to connect.");
      setIsConnecting(false);
    }
  };

  const handleDisconnect = () => {
    recorderRef.current.stop();
    playerRef.current.stop();
    
    if (sessionPromRef.current) {
        sessionPromRef.current.then((session: any) => {
            if (session && session.close) session.close();
        }).catch(()=> {});
        sessionPromRef.current = null;
    }
    
    setIsConnected(false);
    setIsConnecting(false);
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-50 p-6 flex flex-col items-center justify-center space-y-12 font-sans">
      <div className="max-w-2xl text-center space-y-4">
        <h1 className="text-4xl font-semibold tracking-tight text-white mb-2">
          Gemini Live Voice App
        </h1>
        <p className="text-neutral-400 text-lg leading-relaxed">
          Real-time, bidirectional voice chat using the fastest multimodal model: <code className="text-blue-400 bg-neutral-900 px-2 py-1 rounded border border-neutral-800 text-sm">gemini-3.1-flash-live-preview</code>.
        </p>
      </div>

      <div className="relative group w-full max-w-sm shrink-0">
        <div className={`absolute -inset-1 rounded-3xl blur-md opacity-25 transition duration-1000 ${isConnected ? 'bg-blue-600 animate-pulse' : 'bg-neutral-800'}`}></div>
        <div className="relative bg-neutral-900 rounded-3xl p-8 flex flex-col items-center justify-center border border-neutral-800 shadow-2xl space-y-8">
           
           <div className={`w-36 h-36 rounded-full flex items-center justify-center transition-all duration-500 shadow-[0_0_40px_rgba(0,0,0,0.5)] ${isConnected ? 'bg-blue-500/20 shadow-[0_0_60px_rgba(59,130,246,0.4)]' : 'bg-neutral-800/80'}`}>
              {isConnecting ? (
                 <Loader2 className="w-10 h-10 text-neutral-400 animate-spin" />
              ) : isConnected ? (
                 <Volume2 className="w-12 h-12 text-blue-400 animate-pulse" />
              ) : (
                 <MicOff className="w-12 h-12 text-neutral-600" />
              )}
           </div>
           
           <div className="text-center pb-2">
             <h2 className="text-xl font-medium text-white tracking-wide">
                {isConnecting ? 'Connecting...' : isConnected ? 'Live Connection Active' : 'Idle'}
             </h2>
             <p className="text-sm text-neutral-500 mt-2">
                {isConnected ? 'Start talking clearly into your microphone.' : 'Press connect to start the session.'}
             </p>
           </div>
           
           {error && (
             <div className="bg-red-500/10 border border-red-500/20 text-red-400 text-sm p-3 rounded-lg flex items-start w-full">
               <AlertCircle className="w-4 h-4 mr-2 mt-0.5 flex-shrink-0" />
               <span className="flex-1">{error}</span>
             </div>
           )}

           <button
             onClick={isConnected ? handleDisconnect : handleConnect}
             disabled={isConnecting}
             className={`w-full py-4 px-6 rounded-xl font-semibold tracking-wide transition-all ${
               isConnecting ? 'bg-neutral-800 text-neutral-500 cursor-not-allowed' :
               isConnected ? 'bg-red-500/10 text-red-500 hover:bg-red-500/20 hover:text-red-400' :
               'bg-white text-black hover:bg-neutral-200'
             }`}
           >
             {isConnecting ? 'Connecting' : isConnected ? 'Disconnect' : 'Connect'}
           </button>
        </div>
      </div>
      
      <div className="max-w-2xl w-full bg-neutral-900 border border-neutral-800 rounded-2xl p-6 text-sm text-neutral-300 shadow-xl">
         <div className="flex items-center space-x-2 text-white font-medium mb-5 border-b border-neutral-800 pb-3">
           <Info className="w-5 h-5 text-blue-400" />
           <h3 className="text-lg">Which Gemini model is best?</h3>
         </div>
         <ul className="space-y-5">
           <li>
              <strong className="text-blue-300 text-base">Fastest for Conversational Voice:</strong> <code className="text-neutral-400 text-xs ml-1">gemini-3.1-flash-live-preview</code>
              <p className="text-neutral-500 mt-1.5 leading-relaxed">This is the Live API. It is optimized for lowest-possible latency handling native audio/video streams and real-time interruption.</p>
           </li>
           <li>
              <strong className="text-emerald-300 text-base">Fastest for Text & Tasks:</strong> <code className="text-neutral-400 text-xs ml-1">gemini-3.1-flash-lite</code>
              <p className="text-neutral-500 mt-1.5 leading-relaxed">The lightest weight, fastest model for quick responses, summarization, and large-scale fast processing.</p>
           </li>
           <li>
              <strong className="text-purple-300 text-base">Best for Reasoning & Coding:</strong> <code className="text-neutral-400 text-xs ml-1">gemini-3.1-pro-preview</code>
              <p className="text-neutral-500 mt-1.5 leading-relaxed">The most capable model. Perfect for complex instructions, deep analysis, coding tasks, and multi-step advanced reasoning.</p>
           </li>
         </ul>
      </div>
    </div>
  );
}
