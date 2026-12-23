import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface CommandBlock {
  title: string;
  caption: string;
  command: string;
}

const COMMANDS: CommandBlock[] = [
  {
    title: '01. Install Dependencies',
    caption: 'Create an isolated virtual environment and install PyTorch, pandas, scikit-learn, and pytest.',
    command: `cd tec_bilstm
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt`,
  },
  {
    title: '02. Run Unit Tests',
    caption: 'Verify IONEX parsing, bilinear interpolation, gap masking (<=3 h), leak-free scaling, sequence shapes, and MAPE threshold.',
    command: 'pytest -v',
  },
  {
    title: '03. Run Pipeline (Synthetic Mode)',
    caption: 'Immediate offline smoke test producing clearly labelled SYNTHETIC metrics, checkpoints, scalers, and PNG plots.',
    command: 'python main.py --synthetic --horizon 1 3 6 --site-lat 28.6 --site-lon 77.2 --epochs 60',
  },
  {
    title: '04. Run Pipeline (Real IGS IONEX + OMNI2)',
    caption: 'Downloads 2018–2024 IONEX maps and hourly OMNI2 space weather (falls back to SYNTHETIC on network/auth failure).',
    command: 'python main.py --horizon 1 3 6 --site-lat 28.6 --site-lon 77.2 --start-year 2018 --end-year 2024',
  },
  {
    title: '05. Real-Time GNSS Inference CLI',
    caption: 'Load the saved .pt checkpoint, joblib scalers, and config.json to forecast TEC from a (24, 8) feature window.',
    command: 'python predict.py --input sample_window.npy --model-dir outputs',
  },
];

const INTERPRETATION_ROWS = [
  {
    condition: 'Quiet',
    rule: 'Kp < 3 and Dst > -30 nT',
    behavior: 'Smooth solar-driven diurnal curve dominates; low variance.',
    gnss: 'Lowest RMSE (~1.2–3.5 TECU). BiLSTM matches or beats UniLSTM and strongly outperforms Persistence at +3h/+6h.',
  },
  {
    condition: 'Moderate',
    rule: 'All other windows',
    behavior: 'Mild auroral heating and shifting neutral winds perturb afternoon crests.',
    gnss: 'Intermediate error (~2.0–5.0 TECU). Including Kp and Dst prevents systematic crest overshoot.',
  },
  {
    condition: 'Disturbed',
    rule: 'Kp >= 5 or Dst <= -50 nT',
    behavior: 'Rapid positive storm enhancements followed by negative recovery depressions.',
    gnss: 'Largest absolute RMSE (~4.0–12.0+ TECU), meaning higher L1 range delay uncertainty (~0.65–1.9+ m at zenith). Compare BiLSTM vs Climatology to quantify storm-time gain.',
  },
];

export const CliGuide: React.FC = () => {
  const [copiedTitle, setCopiedTitle] = useState<string | null>(null);

  const handleCopy = async (block: CommandBlock) => {
    try {
      await navigator.clipboard.writeText(block.command);
      setCopiedTitle(block.title);
      window.setTimeout(() => setCopiedTitle((p) => (p === block.title ? null : p)), 1600);
    } catch {
      // Clipboard may be blocked in restricted iframe contexts.
    }
  };

  return (
    <section id="cli" className="scroll-mt-20 space-y-8">
      <div>
        <p className="text-xs font-mono text-slate-500 mb-1">
          Reproducible workflow · PyTorch GPU/CPU automatic selection
        </p>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
          Install, Test, and Run Commands
        </h2>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {COMMANDS.map((block, idx) => (
          <div
            key={block.title}
            className={`bg-white border border-slate-200 rounded-lg p-5 flex flex-col ${
              idx === COMMANDS.length - 1 ? 'md:col-span-2' : ''
            }`}
          >
            <div className="flex items-start justify-between gap-3 mb-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">{block.title}</h3>
                <p className="text-xs text-slate-500 mt-0.5">{block.caption}</p>
              </div>
              <button
                type="button"
                onClick={() => handleCopy(block)}
                className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded transition-colors cursor-pointer shrink-0 whitespace-nowrap"
              >
                {copiedTitle === block.title ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-700" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>
            <pre className="mt-auto bg-slate-950 text-slate-100 rounded-md px-4 py-3 font-mono text-xs overflow-x-auto leading-relaxed">
              <code>{block.command}</code>
            </pre>
          </div>
        ))}
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-5 overflow-x-auto">
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Interpreting Quiet vs. Disturbed Results
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            For single-frequency L1 GNSS receivers (1575.42 MHz), each 1 TECU error causes approximately 0.162 m of zenith range delay error.
          </p>
        </div>
        <table className="w-full text-xs border-collapse min-w-[620px]">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500 text-left">
              <th className="py-2 pr-4 font-medium w-28">Condition</th>
              <th className="py-2 pr-4 font-medium w-52">Window Criterion</th>
              <th className="py-2 pr-4 font-medium">Ionospheric Physics</th>
              <th className="py-2 font-medium">What to Look For in Metrics</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 text-slate-700">
            {INTERPRETATION_ROWS.map((row) => (
              <tr key={row.condition} className="align-top">
                <td className="py-3 pr-4 font-semibold text-slate-900">{row.condition}</td>
                <td className="py-3 pr-4 font-mono text-slate-700 whitespace-nowrap">{row.rule}</td>
                <td className="py-3 pr-4 leading-relaxed">{row.behavior}</td>
                <td className="py-3 leading-relaxed">{row.gnss}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
};
