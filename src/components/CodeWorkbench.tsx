import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileCode, FileText } from 'lucide-react';
import { PROJECT_FILES, type ProjectFileEntry } from '../data/projectFiles';

function downloadSingleFile(file: ProjectFileEntry): void {
  const blob = new Blob([file.content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = file.name;
  anchor.click();
  URL.revokeObjectURL(url);
}

export const CodeWorkbench: React.FC = () => {
  const [selectedPath, setSelectedPath] = useState(PROJECT_FILES[0].path);
  const [copiedPath, setCopiedPath] = useState<string | null>(null);

  const activeFile = useMemo(
    () => PROJECT_FILES.find((f) => f.path === selectedPath) ?? PROJECT_FILES[0],
    [selectedPath],
  );

  const lines = useMemo(() => activeFile.content.replace(/\n$/, '').split('\n'), [activeFile]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopiedPath(activeFile.path);
      window.setTimeout(() => setCopiedPath((prev) => (prev === activeFile.path ? null : prev)), 1800);
    } catch {
      // Clipboard API may be restricted in some sandboxed contexts.
    }
  };

  return (
    <section id="files" className="scroll-mt-20">
      <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
        <div>
          <p className="text-xs font-mono text-slate-500 mb-1">
            {PROJECT_FILES.length} files · {PROJECT_FILES.reduce((acc, f) => acc + f.lines, 0)} lines · Verified Python 3.11 syntax
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
            Complete Project Source Code
          </h2>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 bg-white border border-slate-200 rounded-lg overflow-hidden">
        {/* File Tree */}
        <aside className="lg:col-span-3 border-b lg:border-b-0 lg:border-r border-slate-200 bg-slate-50/70">
          <div className="px-4 py-3 border-b border-slate-200 text-xs font-mono text-slate-500">
            tec_bilstm/
          </div>
          <nav className="divide-y divide-slate-100 max-h-[560px] overflow-y-auto" aria-label="Project source files">
            {PROJECT_FILES.map((file) => {
              const isSelected = file.path === activeFile.path;
              const isTest = file.folder === 'tests';
              return (
                <button
                  key={file.path}
                  type="button"
                  onClick={() => setSelectedPath(file.path)}
                  className={`w-full text-left px-4 py-2.5 transition-colors cursor-pointer flex items-start gap-2.5 ${
                    isSelected ? 'bg-blue-50/90 text-blue-950' : 'text-slate-700 hover:bg-slate-100/80'
                  }`}
                >
                  {file.language === 'python' ? (
                    <FileCode
                      className={`w-4 h-4 mt-0.5 shrink-0 ${
                        isSelected ? 'text-blue-700' : 'text-slate-400'
                      }`}
                    />
                  ) : (
                    <FileText
                      className={`w-4 h-4 mt-0.5 shrink-0 ${
                        isSelected ? 'text-blue-700' : 'text-slate-400'
                      }`}
                    />
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-mono text-xs font-medium truncate">
                        {isTest ? `tests/${file.name}` : file.name}
                      </span>
                      <span className="font-mono text-[10px] text-slate-400 shrink-0 tabular-nums">
                        {file.lines}L
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-500 truncate mt-0.5">{file.role}</p>
                  </div>
                </button>
              );
            })}
          </nav>
        </aside>

        {/* Code Viewer */}
        <div className="lg:col-span-9 min-w-0 flex flex-col">
          <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 bg-white">
            <div className="min-w-0">
              <div className="font-mono text-xs font-semibold text-slate-900 truncate">
                {activeFile.path}
              </div>
              <div className="text-xs text-slate-500 mt-0.5 truncate">{activeFile.role}</div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                {copiedPath === activeFile.path ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-700" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy file
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => downloadSingleFile(activeFile)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
            </div>
          </div>

          <div className="max-h-[560px] overflow-auto bg-slate-950 text-slate-100">
            <table className="w-full border-collapse font-mono text-xs leading-6">
              <tbody>
                {lines.map((line, idx) => (
                  <tr key={idx} className="hover:bg-slate-900/70">
                    <td className="select-none text-right align-top pl-4 pr-3 text-slate-500 tabular-nums w-12">
                      {idx + 1}
                    </td>
                    <td className="pr-5 whitespace-pre text-slate-100">{line || ' '}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
};
