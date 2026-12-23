import React, { useMemo, useState } from 'react';
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { RefreshCw } from 'lucide-react';
import {
  type GeomagneticCondition,
  type SimPoint,
  runSyntheticSimulation,
} from '../lib/tecSimulator';

const PRESET_SITES = [
  { label: 'New Delhi', lat: 28.6, lon: 77.2 },
  { label: 'Bengaluru', lat: 13.0, lon: 77.6 },
  { label: 'Boulder', lat: 40.0, lon: -105.3 },
  { label: 'Tromso', lat: 69.6, lon: 18.9 },
];

const formatNum = (val: number, digits = 2): string =>
  Number.isFinite(val) ? val.toFixed(digits) : '—';

interface ConditionTooltipProps {
  active?: boolean;
  payload?: Array<{ payload: SimPoint }>;
}

const ScatterTooltip: React.FC<ConditionTooltipProps> = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div className="bg-white border border-slate-300 rounded px-3 py-2 text-xs font-mono shadow-sm">
      <div className="font-semibold text-slate-900 mb-1">
        {p.label} · {p.condition}
      </div>
      <div className="text-slate-700">Obs TEC: {p.observedTec.toFixed(2)} TECU</div>
      <div className="text-slate-700">Clim-27d: {p.climatologyPred.toFixed(2)} TECU</div>
      <div className="text-slate-700">Persist: {p.persistencePred.toFixed(2)} TECU</div>
      <div className="text-slate-500 mt-1">
        Kp {p.kp.toFixed(2)} · Dst {p.dst.toFixed(0)} nT
      </div>
    </div>
  );
};

export const SimulationLab: React.FC = () => {
  const [latitude, setLatitude] = useState(28.6);
  const [longitude, setLongitude] = useState(77.2);
  const [f107Base, setF107Base] = useState(165);
  const [stormPeakDst, setStormPeakDst] = useState(-145);
  const [horizonHours, setHorizonHours] = useState<1 | 3 | 6>(3);
  const [seed, setSeed] = useState(42);
  const [regimeView, setRegimeView] = useState<'storm' | 'quiet'>('storm');

  const sim = useMemo(
    () =>
      runSyntheticSimulation({
        latitude,
        longitude,
        f107Base,
        stormPeakDst,
        horizonHours,
        seed,
      }),
    [latitude, longitude, f107Base, stormPeakDst, horizonHours, seed],
  );

  const activeSlice = regimeView === 'storm' ? sim.stormSlice : sim.quietSlice;

  const scatterByCondition = useMemo(() => {
    const groups: Record<GeomagneticCondition, SimPoint[]> = {
      Quiet: [],
      Moderate: [],
      Disturbed: [],
    };
    for (const pt of sim.scatterSample) {
      groups[pt.condition].push(pt);
    }
    return groups;
  }, [sim.scatterSample]);

  const scatterDomain = useMemo(() => {
    const values = sim.scatterSample.flatMap((p) => [p.observedTec, p.climatologyPred]);
    const lo = Math.max(0, Math.floor(Math.min(...values) * 0.9));
    const hi = Math.ceil(Math.max(...values) * 1.05);
    return [lo, hi] as [number, number];
  }, [sim.scatterSample]);

  return (
    <section id="simulation" className="scroll-mt-20">
      <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
        <div>
          <p className="text-xs font-mono text-amber-700 mb-1">
            SYNTHETIC generator preview · Mirrors data_download.py fallback
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
            Interactive Ionospheric & Baseline Simulator
          </h2>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg">
          {([1, 3, 6] as const).map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => setHorizonHours(h)}
              className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                horizonHours === h
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              +{h}h horizon
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left Control Rail */}
        <div className="lg:col-span-3 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div>
            <div className="text-xs font-medium text-slate-700 mb-2">Site Presets</div>
            <div className="grid grid-cols-2 gap-1.5">
              {PRESET_SITES.map((site) => {
                const isActive =
                  Math.abs(latitude - site.lat) < 0.2 && Math.abs(longitude - site.lon) < 0.2;
                return (
                  <button
                    key={site.label}
                    type="button"
                    onClick={() => {
                      setLatitude(site.lat);
                      setLongitude(site.lon);
                    }}
                    className={`px-2.5 py-2 text-xs font-medium rounded border text-left transition-colors whitespace-nowrap truncate cursor-pointer ${
                      isActive
                        ? 'bg-blue-50 border-blue-600 text-blue-800'
                        : 'bg-slate-50 border-slate-200 text-slate-700 hover:border-slate-300'
                    }`}
                  >
                    {site.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-4 pt-3 border-t border-slate-100">
            <label className="block">
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Latitude</span>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {latitude.toFixed(1)}°
                </span>
              </div>
              <input
                type="range"
                min={-75}
                max={75}
                step={0.5}
                value={latitude}
                onChange={(e) => setLatitude(Number(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </label>

            <label className="block">
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Longitude</span>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {longitude.toFixed(1)}°
                </span>
              </div>
              <input
                type="range"
                min={-180}
                max={180}
                step={0.5}
                value={longitude}
                onChange={(e) => setLongitude(Number(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </label>

            <label className="block">
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Solar Flux F10.7</span>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  {f107Base} sfu
                </span>
              </div>
              <input
                type="range"
                min={70}
                max={240}
                step={5}
                value={f107Base}
                onChange={(e) => setF107Base(Number(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </label>

            <label className="block">
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Storm Peak Dst</span>
                <span className="font-mono font-medium text-amber-700 tabular-nums">
                  {stormPeakDst} nT
                </span>
              </div>
              <input
                type="range"
                min={-240}
                max={-30}
                step={5}
                value={stormPeakDst}
                onChange={(e) => setStormPeakDst(Number(e.target.value))}
                className="w-full accent-amber-700 cursor-pointer"
              />
            </label>
          </div>

          <div className="pt-3 border-t border-slate-100 space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-500">Eval samples</span>
              <span className="font-mono tabular-nums text-slate-800">{sim.points.length} h</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Quiet / Mod / Dist</span>
              <span className="font-mono tabular-nums text-slate-800">
                {sim.summary.quietHours} / {sim.summary.moderateHours} / {sim.summary.stormHours}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Peak TEC / Min Dst</span>
              <span className="font-mono tabular-nums text-slate-800">
                {sim.summary.peakTec.toFixed(1)} TECU · {sim.summary.minDst.toFixed(0)} nT
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setSeed((s) => s + 17)}
            className="w-full flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            New random seed ({seed})
          </button>

          <p className="text-[11px] leading-relaxed text-slate-500">
            This live view computes exact metrics for the Persistence and causal 27-day
            Climatology baselines on SYNTHETIC data. Run <span className="font-mono">main.py</span>{' '}
            in Python to train the PyTorch BiLSTM and UniLSTM models.
          </p>
        </div>

        {/* Main Visualization Stage */}
        <div className="lg:col-span-9 space-y-5 min-w-0">
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {regimeView === 'storm'
                    ? 'Disturbed Storm Episode (+' + horizonHours + 'h) — SYNTHETIC'
                    : 'Quiet Geomagnetic Period (+' + horizonHours + 'h) — SYNTHETIC'}
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Site {latitude.toFixed(1)}°N, {longitude.toFixed(1)}°E · Solid: observed synthetic TEC ·
                  Blue dashed: Climatology-27d · Slate dotted: Persistence
                </p>
              </div>
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setRegimeView('storm')}
                  className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    regimeView === 'storm'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Storm Window
                </button>
                <button
                  type="button"
                  onClick={() => setRegimeView('quiet')}
                  className={`px-3 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    regimeView === 'quiet'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Quiet Window
                </button>
              </div>
            </div>

            <div className="h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={activeSlice} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 11, fill: '#64748b', fontFamily: 'IBM Plex Mono' }}
                    minTickGap={34}
                  />
                  <YAxis
                    tick={{ fontSize: 11, fill: '#64748b', fontFamily: 'IBM Plex Mono' }}
                    width={46}
                    unit=""
                    label={{
                      value: 'TECU',
                      angle: -90,
                      position: 'insideLeft',
                      style: { fontSize: 11, fill: '#64748b' },
                    }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      borderColor: '#cbd5e1',
                      fontSize: 12,
                      fontFamily: 'IBM Plex Mono',
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="observedTec"
                    name="Observed TEC"
                    stroke="#0f172a"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="climatologyPred"
                    name="Climatology-27d"
                    stroke="#1d4ed8"
                    strokeWidth={1.6}
                    strokeDasharray="5 3"
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="persistencePred"
                    name="Persistence"
                    stroke="#64748b"
                    strokeWidth={1.4}
                    strokeDasharray="2 3"
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="h-[130px] w-full mt-3 pt-3 border-t border-slate-100">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={activeSlice} margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="#f1f5f9" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 10, fill: '#94a3b8', fontFamily: 'IBM Plex Mono' }}
                    minTickGap={34}
                  />
                  <YAxis
                    yAxisId="dst"
                    tick={{ fontSize: 10, fill: '#b45309', fontFamily: 'IBM Plex Mono' }}
                    width={46}
                    domain={[Math.min(-60, stormPeakDst - 15), 20]}
                  />
                  <YAxis
                    yAxisId="kp"
                    orientation="right"
                    tick={{ fontSize: 10, fill: '#b91c1c', fontFamily: 'IBM Plex Mono' }}
                    width={32}
                    domain={[0, 9.5]}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      borderColor: '#cbd5e1',
                      fontSize: 11,
                      fontFamily: 'IBM Plex Mono',
                    }}
                  />
                  <ReferenceLine yAxisId="dst" y={-50} stroke="#b45309" strokeDasharray="4 4" strokeOpacity={0.6} />
                  <ReferenceLine yAxisId="kp" y={5} stroke="#b91c1c" strokeDasharray="2 3" strokeOpacity={0.6} />
                  <Bar
                    yAxisId="kp"
                    dataKey="kp"
                    name="Max Kp"
                    fill="#dc2626"
                    fillOpacity={0.28}
                    isAnimationActive={false}
                  />
                  <Line
                    yAxisId="dst"
                    type="monotone"
                    dataKey="dst"
                    name="Min Dst (nT)"
                    stroke="#b45309"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Lower Row: Scatter + Condition Metrics */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex items-baseline justify-between gap-2 mb-3">
                <h3 className="text-sm font-semibold text-slate-900">
                  Climatology vs Observed (1:1)
                </h3>
                <span className="text-[11px] font-mono text-slate-500">+{horizonHours}h · SYNTHETIC</span>
              </div>
              <div className="h-[230px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 12, bottom: 10, left: 0 }}>
                    <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="observedTec"
                      name="Observed"
                      domain={scatterDomain}
                      tick={{ fontSize: 10, fill: '#64748b', fontFamily: 'IBM Plex Mono' }}
                      unit=""
                    />
                    <YAxis
                      type="number"
                      dataKey="climatologyPred"
                      name="Climatology"
                      domain={scatterDomain}
                      tick={{ fontSize: 10, fill: '#64748b', fontFamily: 'IBM Plex Mono' }}
                      width={40}
                    />
                    <ZAxis range={[22, 22]} />
                    <Tooltip content={<ScatterTooltip />} />
                    <Scatter
                      name="Quiet"
                      data={scatterByCondition.Quiet}
                      fill="#0284c7"
                      fillOpacity={0.5}
                      isAnimationActive={false}
                    />
                    <Scatter
                      name="Moderate"
                      data={scatterByCondition.Moderate}
                      fill="#64748b"
                      fillOpacity={0.6}
                      isAnimationActive={false}
                    />
                    <Scatter
                      name="Disturbed"
                      data={scatterByCondition.Disturbed}
                      fill="#dc2626"
                      fillOpacity={0.85}
                      isAnimationActive={false}
                    />
                    <ReferenceLine
                      segment={[
                        { x: scatterDomain[0], y: scatterDomain[0] },
                        { x: scatterDomain[1], y: scatterDomain[1] },
                      ]}
                      stroke="#0f172a"
                      strokeWidth={1.25}
                      strokeDasharray="4 4"
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              <div className="flex items-center gap-4 text-[11px] font-mono text-slate-600 mt-1">
                <span className="text-sky-700">Quiet</span>
                <span className="text-slate-600">Moderate</span>
                <span className="text-red-700">Disturbed</span>
                <span className="text-slate-900 ml-auto">Dashed: 1:1 line</span>
              </div>
            </div>

            <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-5 overflow-x-auto">
              <div className="flex items-baseline justify-between gap-2 mb-3">
                <h3 className="text-sm font-semibold text-slate-900">
                  Baseline Condition Breakdown (+{horizonHours}h)
                </h3>
                <span className="text-[11px] font-mono text-slate-500">
                  MAPE excludes TEC &lt; 1.0 · L1 = 0.162 m/TECU
                </span>
              </div>
              <table className="w-full text-xs font-mono tabular-nums border-collapse min-w-[460px]">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 text-left">
                    <th className="py-2 pr-3 font-medium font-sans">Condition / Model</th>
                    <th className="py-2 px-2 text-right font-medium">N</th>
                    <th className="py-2 px-2 text-right font-medium">RMSE</th>
                    <th className="py-2 px-2 text-right font-medium">MAE</th>
                    <th className="py-2 px-2 text-right font-medium">MAPE</th>
                    <th className="py-2 px-2 text-right font-medium">r</th>
                    <th className="py-2 pl-2 text-right font-medium">L1 err</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sim.metrics.map((row) => (
                    <React.Fragment key={row.condition}>
                      <tr className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-sans text-slate-900 font-medium">
                          {row.condition} · <span className="text-slate-500 font-normal">Clim-27d</span>
                        </td>
                        <td className="py-2 px-2 text-right text-slate-600">{row.n}</td>
                        <td className="py-2 px-2 text-right text-blue-800 font-medium">
                          {formatNum(row.climatologyRmse)}
                        </td>
                        <td className="py-2 px-2 text-right text-slate-700">
                          {formatNum(row.climatologyMae)}
                        </td>
                        <td className="py-2 px-2 text-right text-slate-700">
                          {formatNum(row.climatologyMape, 1)}%
                        </td>
                        <td className="py-2 px-2 text-right text-slate-700">
                          {formatNum(row.climatologyR, 3)}
                        </td>
                        <td className="py-2 pl-2 text-right text-slate-600">
                          {formatNum(row.climatologyL1ErrorM)} m
                        </td>
                      </tr>
                      <tr className="hover:bg-slate-50 text-slate-500">
                        <td className="py-1.5 pr-3 font-sans pl-3">Persistence</td>
                        <td className="py-1.5 px-2 text-right">{row.n}</td>
                        <td className="py-1.5 px-2 text-right">{formatNum(row.persistenceRmse)}</td>
                        <td className="py-1.5 px-2 text-right">{formatNum(row.persistenceMae)}</td>
                        <td className="py-1.5 px-2 text-right">{formatNum(row.persistenceMape, 1)}%</td>
                        <td className="py-1.5 px-2 text-right">{formatNum(row.persistenceR, 3)}</td>
                        <td className="py-1.5 pl-2 text-right">{formatNum(row.persistenceL1ErrorM)} m</td>
                      </tr>
                    </React.Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
