import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import {
  Upload, Loader2, CheckCircle, XCircle, Download,
  FlaskConical, Brain, MapPin,
} from 'lucide-react'
import { api } from '../services/api'
import type { InspectionResult, PipelineResult } from '../types'

type Phase = 'idle' | 'running-dip' | 'running-ml' | 'done'

export default function Inspection() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [pipeline, setPipeline] = useState<PipelineResult | null>(null)
  const [result, setResult] = useState<InspectionResult | null>(null)
  const [phase, setPhase] = useState<Phase>('idle')
  const [error, setError] = useState<string | null>(null)
  const [model, setModel] = useState('both')

  const onDrop = useCallback((accepted: File[]) => {
    const f = accepted[0]
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setPipeline(null)
    setResult(null)
    setPhase('idle')
    setError(null)
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/jpeg': [], 'image/png': [] },
    maxFiles: 1,
  })

  const runInspection = async () => {
    if (!file) return
    setError(null)
    setPipeline(null)
    setResult(null)

    // ── Step 1: DIP Pipeline ─────────────────────────────────────────────
    setPhase('running-dip')
    try {
      const pipeRes = await api.dipPipeline(file)
      setPipeline(pipeRes)
    } catch (e: unknown) {
      setError(`DIP pipeline failed: ${e instanceof Error ? e.message : String(e)}`)
      setPhase('idle')
      return
    }

    // ── Step 2: ML Classification + Localization ─────────────────────────
    setPhase('running-ml')
    try {
      const mlRes = await api.inspect(file, model)
      setResult(mlRes)
    } catch (e: unknown) {
      // ML failure is non-fatal — DIP results are still shown
      setError(`ML classification: ${e instanceof Error ? e.message : String(e)} (DIP results above are still valid)`)
    } finally {
      setPhase('done')
    }
  }

  const isDefective = result?.final_classification === 'defective'

  const download = (b64: string, name: string) => {
    const a = document.createElement('a')
    a.href = `data:image/png;base64,${b64}`
    a.download = `${name}.png`
    a.click()
  }

  return (
    <div className="p-8 max-w-6xl">
      <h2 className="text-2xl font-bold text-slate-800 mb-1">Product Inspection</h2>
      <p className="text-slate-500 mb-6">
        Upload a surface image — the system runs the full DIP pipeline first, then ML classification.
      </p>

      {/* Upload row */}
      <div className="flex gap-4 items-start mb-8">
        <div
          {...getRootProps()}
          className={`border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-colors w-64 flex-shrink-0 ${
            isDragActive ? 'border-blue-400 bg-blue-50' : 'border-slate-300 bg-white hover:border-blue-300'
          }`}
        >
          <input {...getInputProps()} />
          <Upload size={28} className="mx-auto text-slate-400 mb-2" />
          <p className="text-sm text-slate-600">{file ? file.name : 'Drop JPG/PNG or click'}</p>
        </div>

        {preview && (
          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden w-36 flex-shrink-0">
            <p className="text-xs text-slate-400 px-2 py-1 border-b">Original</p>
            <img src={preview} alt="uploaded" className="w-full object-contain max-h-28" />
          </div>
        )}

        <div className="flex flex-col gap-3 pt-1">
          <select
            value={model}
            onChange={e => setModel(e.target.value)}
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm bg-white w-44"
          >
            <option value="both">Both models</option>
            <option value="svm">SVM only</option>
            <option value="rf">Random Forest only</option>
          </select>
          <button
            onClick={runInspection}
            disabled={!file || phase === 'running-dip' || phase === 'running-ml'}
            className="flex items-center gap-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white px-5 py-2.5 rounded-lg text-sm font-medium transition-colors"
          >
            {(phase === 'running-dip' || phase === 'running-ml') && <Loader2 size={16} className="animate-spin" />}
            Run Full Inspection
          </button>
        </div>

        {/* Phase indicators */}
        {phase !== 'idle' && (
          <div className="flex flex-col gap-2 ml-auto text-xs">
            <PhaseStep
              icon={<FlaskConical size={12} />}
              label="DIP Pipeline"
              state={phase === 'running-dip' ? 'running' : pipeline ? 'done' : 'pending'}
              note={pipeline ? `${pipeline.total_time_ms} ms` : ''}
            />
            <PhaseStep
              icon={<Brain size={12} />}
              label="ML Classification"
              state={phase === 'running-ml' ? 'running' : result ? 'done' : phase === 'done' && !result ? 'error' : 'pending'}
            />
          </div>
        )}
      </div>

      {error && (
        <p className="text-amber-700 text-sm bg-amber-50 border border-amber-200 rounded-lg px-4 py-2 mb-6">{error}</p>
      )}

      {/* ── SECTION 1: DIP Pipeline Results ─────────────────────────────── */}
      {pipeline && (
        <Section
          icon={<FlaskConical size={16} />}
          title="Digital Image Processing Pipeline"
          subtitle={`7 stages · ${pipeline.total_time_ms} ms total`}
          accent="blue"
        >
          {/* Stage summary grid */}
          <div className="grid grid-cols-7 gap-1 mb-4">
            {pipeline.stages.map((s, i) => (
              <div key={i} className="text-center">
                <div className="text-xs font-semibold text-slate-500 mb-1">S{s.stage_number}</div>
                <img
                  src={`data:image/png;base64,${s.primary_output}`}
                  alt={s.stage_name}
                  className="w-full rounded border border-slate-200 aspect-square object-cover"
                  title={s.stage_name}
                />
                <p className="text-xs text-slate-400 mt-0.5 truncate">{s.stage_name}</p>
                <p className="text-xs text-slate-300 font-mono">{s.total_time_ms}ms</p>
              </div>
            ))}
          </div>

          {/* Detailed stage rows — Stage 2 (all filters), Stage 4 (all edges), Stage 5 (all thresholds) */}
          <DIPStageDetail pipeline={pipeline} />
        </Section>
      )}

      {/* ── SECTION 2: ML Classification ────────────────────────────────── */}
      {(phase === 'running-ml' || result) && (
        <Section
          icon={<Brain size={16} />}
          title="Machine Learning Classification"
          subtitle="HOG features → SVM and Random Forest"
          accent="indigo"
        >
          {phase === 'running-ml' && !result && (
            <div className="flex items-center gap-2 text-sm text-slate-500">
              <Loader2 size={16} className="animate-spin" /> Running classifiers…
            </div>
          )}
          {result && (
            <div className="space-y-3">
              <p className="text-xs text-slate-400 italic">
                Note: HOG features are extracted from the original image (not the processed DIP output)
                to match the training distribution. The DIP pipeline demonstrates processing concepts
                independently of classification.
              </p>
              <div className={`rounded-xl border p-4 ${isDefective ? 'border-red-300 bg-red-50' : 'border-green-300 bg-green-50'}`}>
                <div className="flex items-center gap-3 mb-3">
                  {isDefective
                    ? <XCircle size={22} className="text-red-500" />
                    : <CheckCircle size={22} className="text-green-500" />
                  }
                  <div>
                    <p className="text-xs text-slate-500 uppercase tracking-wide">Final Classification</p>
                    <p className={`text-lg font-bold ${isDefective ? 'text-red-700' : 'text-green-700'}`}>
                      {result.final_classification.toUpperCase()}
                    </p>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <ModelCard label="SVM" pred={result.svm_prediction} score={result.svm_score} scoreLabel="decision fn" />
                  <ModelCard label="Random Forest" pred={result.rf_prediction} score={result.rf_score} scoreLabel="defective prob" />
                </div>
                {!result.models_agree && (
                  <p className="text-xs text-amber-600 mt-2">⚠ Models disagree — conservative rule applied (defective wins)</p>
                )}
              </div>
            </div>
          )}
        </Section>
      )}

      {/* ── SECTION 3: Defect Localization ──────────────────────────────── */}
      {result && isDefective && (
        <Section
          icon={<MapPin size={16} />}
          title="Defect Localization"
          subtitle={`Classical OpenCV pipeline · ${result.num_regions} candidate region(s) detected`}
          accent="rose"
        >
          <p className="text-xs text-slate-400 italic mb-3">
            Candidate regions are identified using thresholding, morphological operations, and contour extraction
            on the original image. These are DIP-based candidates — not guaranteed ground-truth defect locations.
          </p>
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="flex items-center justify-between px-3 py-2 border-b border-slate-100">
                <p className="text-xs text-slate-500">Defect Overlay</p>
                <button onClick={() => download(result.overlay_image, 'overlay')} className="text-slate-300 hover:text-slate-500">
                  <Download size={12} />
                </button>
              </div>
              <img src={`data:image/png;base64,${result.overlay_image}`} alt="overlay" className="w-full object-contain max-h-56" />
            </div>
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="flex items-center justify-between px-3 py-2 border-b border-slate-100">
                <p className="text-xs text-slate-500">Candidate Mask</p>
                <button onClick={() => download(result.candidate_mask, 'mask')} className="text-slate-300 hover:text-slate-500">
                  <Download size={12} />
                </button>
              </div>
              <img src={`data:image/png;base64,${result.candidate_mask}`} alt="mask" className="w-full object-contain max-h-56" />
            </div>
          </div>
          {result.bounding_boxes.length > 0 && (
            <div className="mt-3 bg-slate-50 rounded-lg p-3">
              <p className="text-xs font-semibold text-slate-500 mb-2">Bounding Boxes</p>
              <div className="flex flex-wrap gap-2">
                {result.bounding_boxes.map((bb, i) => (
                  <span key={i} className="text-xs bg-white border border-slate-200 rounded px-2 py-1 font-mono">
                    #{i+1} ({bb.x},{bb.y}) {bb.width}×{bb.height} area={bb.area}
                  </span>
                ))}
              </div>
            </div>
          )}
        </Section>
      )}
    </div>
  )
}

// ── Sub-components ──────────────────────────────────────────────────────────

function Section({ icon, title, subtitle, accent, children }: {
  icon: React.ReactNode; title: string; subtitle: string; accent: string; children: React.ReactNode
}) {
  const accents: Record<string, string> = {
    blue: 'border-blue-200 bg-blue-50/40',
    indigo: 'border-indigo-200 bg-indigo-50/40',
    rose: 'border-rose-200 bg-rose-50/40',
  }
  return (
    <div className={`rounded-xl border ${accents[accent] ?? 'border-slate-200 bg-white'} p-6 mb-6`}>
      <div className="flex items-center gap-2 mb-4">
        <span className="text-slate-600">{icon}</span>
        <div>
          <p className="font-semibold text-slate-800">{title}</p>
          <p className="text-xs text-slate-500">{subtitle}</p>
        </div>
      </div>
      {children}
    </div>
  )
}

function PhaseStep({ icon, label, state, note }: { icon: React.ReactNode; label: string; state: 'pending' | 'running' | 'done' | 'error'; note?: string }) {
  const colors = { pending: 'text-slate-400', running: 'text-blue-500', done: 'text-green-600', error: 'text-amber-500' }
  const dots = { pending: '○', running: '◉', done: '✓', error: '!' }
  return (
    <div className={`flex items-center gap-2 ${colors[state]}`}>
      {state === 'running' ? <Loader2 size={12} className="animate-spin" /> : <span>{dots[state]}</span>}
      <span>{label}</span>
      {icon}
      {note && <span className="text-slate-400 font-mono text-xs">{note}</span>}
    </div>
  )
}

function ModelCard({ label, pred, score, scoreLabel }: { label: string; pred: string; score: number | null; scoreLabel: string }) {
  const isDefective = pred === 'defective'
  return (
    <div className="bg-white rounded-lg border border-slate-200 px-3 py-2">
      <p className="text-xs text-slate-400">{label}</p>
      <p className={`font-semibold ${isDefective ? 'text-red-600' : 'text-green-600'}`}>{pred}</p>
      {score !== null && (
        <p className="text-xs text-slate-400">{scoreLabel}: {score.toFixed(3)}</p>
      )}
    </div>
  )
}

function DIPStageDetail({ pipeline }: { pipeline: PipelineResult }) {
  // Show the multi-output stages in a compact comparison view
  const multiOpStages = pipeline.stages.filter(s => s.operations.length > 1)
  if (multiOpStages.length === 0) return null

  return (
    <div className="space-y-4 mt-4 pt-4 border-t border-slate-200">
      <p className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Operation Comparisons</p>
      {multiOpStages.map((stage, i) => (
        <div key={i} className="bg-white rounded-xl border border-slate-200 overflow-hidden">
          <p className="text-xs font-semibold text-slate-600 px-4 py-2 border-b border-slate-100 bg-slate-50">
            Stage {stage.stage_number}: {stage.stage_name} — {stage.operations.length} operations
          </p>
          <div className="p-3 grid gap-2" style={{ gridTemplateColumns: `repeat(${Math.min(stage.operations.length, 4)}, 1fr)` }}>
            {stage.operations.map((op, oi) => (
              <div key={oi} className="text-center">
                <img
                  src={`data:image/png;base64,${op.output_image}`}
                  alt={op.display_name}
                  className="w-full rounded border border-slate-100 object-contain max-h-20"
                />
                <p className="text-xs text-slate-500 mt-1 leading-tight">{op.display_name}</p>
                <p className="text-xs text-slate-300 font-mono">{op.timing_ms}ms</p>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}
