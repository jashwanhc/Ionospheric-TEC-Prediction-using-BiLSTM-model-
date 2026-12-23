import React, { useState } from 'react';
import JSZip from 'jszip';
import { Download } from 'lucide-react';
import { ArchitectureSchematic } from './components/ArchitectureSchematic';
import { CliGuide } from './components/CliGuide';
import { CodeWorkbench } from './components/CodeWorkbench';
import { SimulationLab } from './components/SimulationLab';
import { PROJECT_FILES } from './data/projectFiles';

const SPEC_ITEMS = [
  {
    label: 'Framework',
    value: 'PyTorch',
    detail: '2× BiLSTM (64 / 32) + ReLU head',
  },
  {
    label: 'Input Tensor',
    value: '24 × 8',
    detail: 'TEC, Kp, Dst, F10.7 + cyclic time',
  },
  {
    label: 'Chronological Split',
    value: '70 / 15 / 15%',
    detail: 'Train-only scaler · zero shuffling',
  },
  {
    label: 'L1 Delay Scale',
    value: '0.162 m',
    detail: 'Zenith range delay per 1 TECU',
  },
];

export default function App() {
  const [downloading, setDownloading] = useState(false);

  const handleDownloadZip = async () => {
    setDownloading(true);
    try {
      const zip = new JSZip();
      for (const file of PROJECT_FILES) {
        zip.file(file.path, file.content);
      }
      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'tec_bilstm_pytorch.zip';
      link.click();
      URL.revokeObjectURL(url);
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200">
        <div className="max-w-[1240px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#overview"
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            TEC BiLSTM
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            <a href="#overview" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Overview
            </a>
            <a href="#simulation" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Simulation Lab
            </a>
            <a href="#files" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Source Files
            </a>
            <a href="#cli" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              CLI Guide
            </a>
          </nav>

          <button
            type="button"
            onClick={handleDownloadZip}
            disabled={downloading}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-60 rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            {downloading ? 'Packaging…' : 'Download ZIP'}
          </button>
        </div>
      </header>

      <main className="max-w-[1240px] mx-auto px-6 py-10 space-y-14">
        {/* Hero & Architecture */}
        <section id="overview" className="scroll-mt-20 space-y-6">
          <div className="max-w-3xl">
            <p className="text-xs font-mono text-slate-500 mb-2">
              GNSS & Space-Weather Forecasting · PyTorch · Default site 28.6°N, 77.2°E
            </p>
            <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 leading-[1.15]">
              Ionospheric TEC Forecasting with Stacked Bidirectional LSTM
            </h1>
            <p className="text-[15px] text-slate-600 leading-relaxed mt-3 max-w-[68ch]">
              A complete, runnable Python pipeline ingesting IGS IONEX vertical TEC maps and
              NASA OMNI2 hourly space-weather indices (<span className="font-mono text-slate-800">Kp</span>,{' '}
              <span className="font-mono text-slate-800">Dst</span>,{' '}
              <span className="font-mono text-slate-800">F10.7</span>) with a physics-based
              SYNTHETIC fallback, strict train-only scaling, geomagnetic condition splits,
              baseline comparisons, unit tests, and real-time inference.
            </p>
          </div>

          <ArchitectureSchematic />

          <div className="grid grid-cols-2 lg:grid-cols-4 border border-slate-200 bg-white rounded-lg divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
            {SPEC_ITEMS.map((item) => (
              <div key={item.label} className="p-5">
                <div className="text-xs text-slate-500">{item.label}</div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {item.value}
                </div>
                <div className="text-xs text-slate-500 mt-1">{item.detail}</div>
              </div>
            ))}
          </div>
        </section>

        <SimulationLab />
        <CodeWorkbench />
        <CliGuide />
      </main>

      <footer className="border-t border-slate-200 bg-white mt-14">
        <div className="max-w-[1240px] mx-auto px-6 py-6 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>Ionospheric TEC BiLSTM Project · PyTorch implementation under tec_bilstm/</span>
          <a href="#overview" className="hover:text-slate-900 transition-colors">
            Back to top
          </a>
        </div>
      </footer>
    </div>
  );
}
