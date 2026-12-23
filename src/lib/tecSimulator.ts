export type GeomagneticCondition = 'Quiet' | 'Moderate' | 'Disturbed';

export interface SimPoint {
  hourIndex: number;
  label: string;
  dayOffset: number;
  utcHour: number;
  observedTec: number;
  persistencePred: number;
  climatologyPred: number;
  kp: number;
  dst: number;
  f107: number;
  condition: GeomagneticCondition;
  isStormWindow: boolean;
}

export interface ConditionMetrics {
  condition: 'All' | GeomagneticCondition;
  n: number;
  persistenceRmse: number;
  persistenceMae: number;
  persistenceMape: number;
  persistenceR: number;
  persistenceL1ErrorM: number;
  climatologyRmse: number;
  climatologyMae: number;
  climatologyMape: number;
  climatologyR: number;
  climatologyL1ErrorM: number;
}

export interface SimulationParams {
  latitude: number;
  longitude: number;
  f107Base: number;
  stormPeakDst: number; // Negative value, e.g. -145 nT
  horizonHours: 1 | 3 | 6;
  seed: number;
}

export interface SimulationResult {
  points: SimPoint[];
  stormSlice: SimPoint[];
  quietSlice: SimPoint[];
  scatterSample: SimPoint[];
  metrics: ConditionMetrics[];
  summary: {
    stormHours: number;
    quietHours: number;
    moderateHours: number;
    peakTec: number;
    minDst: number;
    maxKp: number;
  };
}

/** Deterministic PRNG (Mulberry32) so sliders and seed updates are reproducible. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rand: () => number): number {
  const u = Math.max(1e-7, rand());
  const v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function classifyWindow(kpWindow: number[], dstWindow: number[]): GeomagneticCondition {
  const maxKp = Math.max(...kpWindow);
  const minDst = Math.min(...dstWindow);
  if (maxKp >= 5.0 || minDst <= -50.0) return 'Disturbed';
  if (maxKp < 3.0 && minDst > -30.0) return 'Quiet';
  return 'Moderate';
}

function computeStats(
  yTrue: number[],
  yPred: number[],
  minTecForMape = 1.0,
): { rmse: number; mae: number; mape: number; r: number } {
  const n = yTrue.length;
  if (n === 0) return { rmse: NaN, mae: NaN, mape: NaN, r: NaN };

  let sumSq = 0;
  let sumAbs = 0;
  let sumApe = 0;
  let nMape = 0;
  let meanT = 0;
  let meanP = 0;

  for (let i = 0; i < n; i++) {
    const e = yPred[i] - yTrue[i];
    sumSq += e * e;
    sumAbs += Math.abs(e);
    if (Math.abs(yTrue[i]) >= minTecForMape) {
      sumApe += Math.abs(e / yTrue[i]);
      nMape++;
    }
    meanT += yTrue[i];
    meanP += yPred[i];
  }
  meanT /= n;
  meanP /= n;

  let cov = 0;
  let varT = 0;
  let varP = 0;
  for (let i = 0; i < n; i++) {
    const dt = yTrue[i] - meanT;
    const dp = yPred[i] - meanP;
    cov += dt * dp;
    varT += dt * dt;
    varP += dp * dp;
  }

  const r = varT > 1e-12 && varP > 1e-12 ? cov / Math.sqrt(varT * varP) : NaN;
  return {
    rmse: Math.sqrt(sumSq / n),
    mae: sumAbs / n,
    mape: nMape > 0 ? (sumApe / nMape) * 100 : NaN,
    r,
  };
}

/**
 * Generates a 35-day hourly SYNTHETIC series mirroring `tec_bilstm/data_download.py`,
 * holding out the final 10 days (days 25..34) with a quiet stretch and a geomagnetic
 * storm episode, and computes real Persistence & 27-day causal Climatology metrics.
 */
export function runSyntheticSimulation(params: SimulationParams): SimulationResult {
  const { latitude, longitude, f107Base, stormPeakDst, horizonHours, seed } = params;
  const rand = mulberry32(seed);
  const totalDays = 38;
  const totalHours = totalDays * 24;
  const evalStart = 28 * 24; // 28-day warm-up for causal 27-day same-hour climatology

  const absLat = Math.abs(latitude);
  const latFactor = 0.55 + 0.72 * Math.exp(-Math.pow((absLat - 18.0) / 22.0, 2));
  const doy = 131; // Mid-May (equinox-adjacent, similar to May 2024 storm season)
  const hemiSign = latitude >= 0 ? 1.0 : -1.0;
  const seasonal =
    1.0 +
    0.18 * Math.cos((4.0 * Math.PI * (doy - 80.0)) / 365.25) +
    0.08 * hemiSign * Math.cos((2.0 * Math.PI * (doy - 172.0)) / 365.25);

  const f107Arr = new Array<number>(totalHours);
  const kpArr = new Array<number>(totalHours);
  const dstArr = new Array<number>(totalHours);
  const tecArr = new Array<number>(totalHours);
  const stormResponse = new Array<number>(totalHours).fill(0);

  let arF107 = 0;
  for (let t = 0; t < totalHours; t++) {
    const day = t / 24.0;
    arF107 = 0.96 * arF107 + gaussianNoise(rand) * 1.4;
    const f107 = Math.max(65, Math.min(290, f107Base + 12 * Math.sin((2 * Math.PI * day) / 27) + arF107));
    f107Arr[t] = f107;
    kpArr[t] = Math.max(0.3, Math.min(3.5, 1.3 + 0.005 * (f107 - 70) + gaussianNoise(rand) * 0.45));
    dstArr[t] = Math.max(-28, Math.min(18, -7 - 0.03 * (f107 - 70) + gaussianNoise(rand) * 4.5));
  }

  // Inject one primary geomagnetic storm in the evaluation window (starting on day 34, hour 6)
  const stormStart = 34 * 24 + 6;
  const mainDur = 11;
  const recTau = 26;
  const absPeakDst = Math.abs(stormPeakDst);
  const peakKp = Math.min(9.0, Math.max(5.0, 5.0 + 2.8 * (absPeakDst / 220)));

  for (let k = 0; k < mainDur; k++) {
    const idx = stormStart + k;
    if (idx >= totalHours) break;
    const frac = (k + 1) / mainDur;
    dstArr[idx] = Math.min(dstArr[idx], stormPeakDst * Math.pow(frac, 0.8));
    kpArr[idx] = Math.max(kpArr[idx], 3.0 + (peakKp - 3.0) * frac);
    stormResponse[idx] += 0.35 * absPeakDst * Math.sin(Math.PI * frac);
  }
  for (let k = mainDur; k < 96; k++) {
    const idx = stormStart + k;
    if (idx >= totalHours) break;
    const dt = k - mainDur;
    dstArr[idx] = Math.min(dstArr[idx], stormPeakDst * Math.exp(-dt / recTau));
    kpArr[idx] = Math.max(kpArr[idx], 1.5 + (peakKp - 1.5) * Math.exp(-dt / (recTau * 0.55)));
    stormResponse[idx] +=
      0.28 * absPeakDst * Math.exp(-dt / 14.0) -
      0.14 * absPeakDst * Math.exp(-dt / (recTau * 0.8));
  }

  // Quantize Kp to thirds (GFZ/OMNI convention) and compute vertical TEC
  let arTec = 0;
  for (let t = 0; t < totalHours; t++) {
    kpArr[t] = Math.max(0, Math.min(9, Math.round(kpArr[t] * 3) / 3));
    const utcHour = t % 24;
    const localHour = (utcHour + longitude / 15.0 + 240) % 24;
    const fluxFactor = 0.42 + 0.0082 * f107Arr[t];
    const diurnalRaw =
      0.52 +
      0.44 * Math.cos((2 * Math.PI * (localHour - 14.0)) / 24.0) +
      0.11 * Math.cos((4 * Math.PI * (localHour - 13.0)) / 24.0);
    const diurnal = Math.max(0.06, Math.min(1.25, diurnalRaw));

    const innovScale = 0.65 + 0.35 * Math.max(0, kpArr[t] - 2.0);
    arTec = 0.78 * arTec + gaussianNoise(rand) * innovScale;
    const baseTec = 38.0 * latFactor * fluxFactor * seasonal * diurnal;
    tecArr[t] = Math.max(0.8, Math.min(165, baseTec + 0.32 * stormResponse[t] * (0.45 + diurnal) + arTec));
  }

  // Build evaluation points starting at evalStart with strict causal 27-day same-target-hour climatology
  const points: SimPoint[] = [];
  for (let origin = evalStart; origin < totalHours - horizonHours; origin++) {
    const target = origin + horizonHours;
    const kpWindow = kpArr.slice(origin + 1, target + 1);
    const dstWindow = dstArr.slice(origin + 1, target + 1);

    let climSum = 0;
    for (let d = 1; d <= 27; d++) {
      climSum += tecArr[target - d * 24];
    }
    const climPred = climSum / 27.0;
    const persPred = tecArr[origin];
    const dayNum = Math.floor(target / 24) - 27;
    const utcHour = target % 24;
    const condition = classifyWindow(kpWindow, dstWindow);

    points.push({
      hourIndex: target - evalStart,
      label: `D${dayNum} ${String(utcHour).padStart(2, '0')}Z`,
      dayOffset: dayNum,
      utcHour,
      observedTec: Number(tecArr[target].toFixed(2)),
      persistencePred: Number(persPred.toFixed(2)),
      climatologyPred: Number(climPred.toFixed(2)),
      kp: Number(Math.max(...kpWindow).toFixed(2)),
      dst: Number(Math.min(...dstWindow).toFixed(1)),
      f107: Number(f107Arr[target].toFixed(1)),
      condition,
      isStormWindow: target >= stormStart - 12 && target <= stormStart + 72,
    });
  }

  const quietSlice = points.slice(0, 96);
  const stormStartInEval = Math.max(0, stormStart - 24 - evalStart - horizonHours);
  const stormSlice = points.slice(stormStartInEval, stormStartInEval + 96);

  const conditionOrder: Array<'All' | GeomagneticCondition> = ['All', 'Quiet', 'Moderate', 'Disturbed'];
  const metrics: ConditionMetrics[] = conditionOrder.map((cond) => {
    const subset = cond === 'All' ? points : points.filter((p) => p.condition === cond);
    const yTrue = subset.map((p) => p.observedTec);
    const pers = computeStats(yTrue, subset.map((p) => p.persistencePred));
    const clim = computeStats(yTrue, subset.map((p) => p.climatologyPred));
    return {
      condition: cond,
      n: subset.length,
      persistenceRmse: pers.rmse,
      persistenceMae: pers.mae,
      persistenceMape: pers.mape,
      persistenceR: pers.r,
      persistenceL1ErrorM: pers.rmse * 0.162,
      climatologyRmse: clim.rmse,
      climatologyMae: clim.mae,
      climatologyMape: clim.mape,
      climatologyR: clim.r,
      climatologyL1ErrorM: clim.rmse * 0.162,
    };
  });

  return {
    points,
    stormSlice,
    quietSlice,
    scatterSample: points.filter((_, idx) => idx % 2 === 0 || points[idx].condition === 'Disturbed'),
    metrics,
    summary: {
      stormHours: points.filter((p) => p.condition === 'Disturbed').length,
      quietHours: points.filter((p) => p.condition === 'Quiet').length,
      moderateHours: points.filter((p) => p.condition === 'Moderate').length,
      peakTec: Math.max(...points.map((p) => p.observedTec)),
      minDst: Math.min(...points.map((p) => p.dst)),
      maxKp: Math.max(...points.map((p) => p.kp)),
    },
  };
}
