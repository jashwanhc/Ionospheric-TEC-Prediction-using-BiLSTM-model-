import React from 'react';

interface LayerNode {
  title: string;
  spec: string;
  shape: string;
  accent?: boolean;
}

const LAYERS: LayerNode[] = [
  {
    title: 'Input Window',
    spec: 'TEC, Kp, Dst, F10.7 + sin/cos',
    shape: '(B, 24, 8)',
  },
  {
    title: 'BiLSTM Layer 1',
    spec: '64 units / dir · seq',
    shape: '(B, 24, 128)',
    accent: true,
  },
  {
    title: 'Dropout',
    spec: 'p = 0.20',
    shape: '(B, 24, 128)',
  },
  {
    title: 'BiLSTM Layer 2',
    spec: '32 units / dir · last',
    shape: '(B, 64)',
    accent: true,
  },
  {
    title: 'Dropout',
    spec: 'p = 0.20',
    shape: '(B, 64)',
  },
  {
    title: 'Dense + ReLU',
    spec: '32 hidden units',
    shape: '(B, 32)',
  },
  {
    title: 'Linear Head',
    spec: '+1h, +3h, +6h TECU',
    shape: '(B, 3)',
    accent: true,
  },
];

export const ArchitectureSchematic: React.FC = () => {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5 overflow-x-auto">
      <div className="flex items-baseline justify-between gap-4 mb-4">
        <h2 className="text-sm font-semibold text-slate-900">
          Model Architecture & Tensor Flow
        </h2>
        <span className="text-xs font-mono text-slate-500 whitespace-nowrap">
          Adam (lr=1e-3) · MSE · Batch 64 · EarlyStop p=10
        </span>
      </div>

      <svg
        viewBox="0 0 1060 128"
        className="w-full min-w-[780px] h-auto"
        role="img"
        aria-label="BiLSTM architecture tensor flow from input window (B, 24, 8) to linear multi-horizon head (B, 3)"
      >
        <defs>
          <marker
            id="arrowHead"
            markerWidth="8"
            markerHeight="8"
            refX="7"
            refY="4"
            orient="auto"
          >
            <path d="M0,1 L7,4 L0,7 Z" fill="#64748b" />
          </marker>
        </defs>

        {LAYERS.map((layer, index) => {
          const width = index === 0 ? 156 : 128;
          const x = index === 0 ? 4 : 180 + (index - 1) * 147;
          const y = 20;
          const height = 84;
          const nextX = index === 0 ? 180 : 180 + index * 147;

          return (
            <g key={layer.title + index}>
              <rect
                x={x}
                y={y}
                width={width}
                height={height}
                rx="6"
                fill={layer.accent ? '#eff6ff' : '#f8fafc'}
                stroke={layer.accent ? '#1d4ed8' : '#cbd5e1'}
                strokeWidth={layer.accent ? 1.5 : 1}
              />
              <text
                x={x + width / 2}
                y={y + 27}
                textAnchor="middle"
                fill={layer.accent ? '#1e3a8a' : '#0f172a'}
                fontSize="12"
                fontWeight="600"
                fontFamily="Plus Jakarta Sans, sans-serif"
              >
                {layer.title}
              </text>
              <text
                x={x + width / 2}
                y={y + 47}
                textAnchor="middle"
                fill="#475569"
                fontSize="9.8"
                fontFamily="Plus Jakarta Sans, sans-serif"
              >
                {layer.spec}
              </text>
              <text
                x={x + width / 2}
                y={y + 68}
                textAnchor="middle"
                fill="#1d4ed8"
                fontSize="10.5"
                fontWeight="500"
                fontFamily="IBM Plex Mono, monospace"
              >
                {layer.shape}
              </text>

              {index < LAYERS.length - 1 && (
                <line
                  x1={x + width + 2}
                  y1={y + height / 2}
                  x2={nextX - 4}
                  y2={y + height / 2}
                  stroke="#64748b"
                  strokeWidth="1.25"
                  markerEnd="url(#arrowHead)"
                />
              )}
            </g>
          );
        })}
      </svg>

      <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600">
        <span>Comparison baselines:</span>
        <span className="font-mono text-slate-800">Unidirectional LSTM (identical params)</span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span className="font-mono text-slate-800">Persistence (last observed)</span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span className="font-mono text-slate-800">Causal 27-day same-hour Climatology</span>
      </div>
    </div>
  );
};
