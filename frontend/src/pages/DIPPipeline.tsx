import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import {
  Upload, Loader2, ChevronDown, ChevronUp, Download,
  ChevronLeft, ChevronRight, Play, RotateCcw,
} from 'lucide-react'
import { api } from '../services/api'
import type { PipelineResult, PipelineStage, OperationResult } from '../types'

const STAGE_COLORS = [
  'bg-blue-50 border-blue-200',
  'bg-indigo-50 border-indigo-200',
  'bg-violet-50 border-violet-200',
  'bg-purple-50 border-purple-200',
  'bg-fuchsia-50 border-fuchsia-200',
  'bg-pink-50 border-pink-200',
  'bg-rose-50 border-rose-200',
]

const STAGE_BADGE = [
  'bg-blue-600',
  'bg-indigo-600',
  'bg-violet-600',
  'bg-purple-600',
  'bg-fuchsia-600',
  'bg-pink-600',
  'bg-rose-600',
]

export default function DIPPipeline() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<PipelineResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeStage, setActiveStage] = useState(0)
  const [expanded, setExpanded] = useState<Record<number, boolean>>({})

  const onDrop = useCallback((accepted: File[]) => {
    const f = accepted[0]
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError(null)
    setActiveStage(0)
    setExpanded({})
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/jpeg': [], 'image/png': [] },
    maxFiles: 1,
  })

  const runPipeline = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.dipPipeline(file)
      setResult(res)
      setActiveStage(0)
      setExpanded({ 0: true })
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Pipeline failed')
    } finally {
      setLoading(false)
    }
  }

  const reset = () => {
    setResult(null)
    setFile(null)
    setPreview(null)
    setError(null)
    setActiveStage(0)
    setExpanded({})
  }

  const toggleExpand = (i: number) =>
    setExpanded(prev => ({ ...prev, [i]: !prev[i] }))

  const downloadImage = (b64: string, name: string) => {
    const a = document.createElement('a')
    a.href = `data:image/png;base64,${b64}`
    a.download = `${name}.png`
    a.click()
  }

  return (
    <div className="p-8">
      <h2 className="text-2xl font-bold text-slate-800 mb-1">DIP Processing Pipeline</h2>
      <p className="text-slate-500 mb-6">
        Sequential 7-stage Digital Image Processing workflow — every stage executes real OpenCV operations on your image.
      </p>

      {/* Upload + controls */}
      <div className="flex gap-4 items-start mb-8">
        <div
          {...getRootProps()}
          className={`border-2 border-dashed rounded-xl p-5 text-center cursor-pointer transition-colors w-64 flex-shrink-0 ${
            isDragActive ? 'border-blue-400 bg-blue-50' : 'border-slate-300 bg-white hover:border-blue-300'
          }`}
        >
          <input {...getInputProps()} />
          <Upload size={24} className="mx-auto text-slate-400 mb-2" />
          <p className="text-sm text-slate-600">{file ? file.name : 'Drop JPG/PNG or click'}</p>
        </div>

        {preview && (
          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden w-32 flex-shrink-0">
            <p className="text-xs text-slate-400 px-2 py-1 border-b">Original</p>
            <img src={preview} alt="original" className="w-full object-contain max-h-24" />
          </div>
        )}

        <div className="flex gap-3 items-center pt-1">
          <button
            onClick={runPipeline}
            disabled={!file || loading}
            className="flex items-center gap-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white px-5 py-2.5 rounded-lg text-sm font-medium transition-colors"
          >
            {loading ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
            Run Pipeline
          </button>
          {result && (
            <button
              onClick={reset}
              className="flex items-center gap-2 border border-slate-300 hover:border-slate-400 text-slate-600 px-4 py-2.5 rounded-lg text-sm transition-colors"
            >
              <RotateCcw size={16} />
              Reset
            </button>
          )}
        </div>

        {result && (
          <div className="ml-auto bg-slate-800 text-slate-100 px-4 py-2 rounded-lg text-sm">
            Total: <span className="font-mono font-bold">{result.total_time_ms} ms</span>
          </div>
        )}
      </div>

      {error && <p className="text-red-600 text-sm bg-red-50 border border-red-200 rounded-lg px-4 py-2 mb-6">{error}</p>}

      {/* Stage navigator */}
      {result && (
        <>
          <div className="flex gap-2 mb-6 flex-wrap">
            {result.stages.map((s, i) => (
              <button
                key={i}
                onClick={() => { setActiveStage(i); setExpanded(prev => ({ ...prev, [i]: true })) }}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors border ${
                  activeStage === i
                    ? `${STAGE_BADGE[i]} text-white border-transparent`
                    : 'bg-white text-slate-600 border-slate-200 hover:border-slate-300'
                }`}
              >
                <span className={`w-4 h-4 rounded-full text-white text-xs flex items-center justify-center ${activeStage === i ? 'bg-white/30' : STAGE_BADGE[i]}`}>
                  {s.stage_number}
                </span>
                {s.stage_name}
              </button>
            ))}
          </div>

          {/* All stages */}
          <div className="space-y-4">
            {result.stages.map((stage, si) => (
              <StageCard
                key={si}
                stage={stage}
                index={si}
                isActive={activeStage === si}
                isExpanded={!!expanded[si]}
                colorClass={STAGE_COLORS[si]}
                badgeClass={STAGE_BADGE[si]}
                onToggle={() => toggleExpand(si)}
                onNavigate={(dir) => {
                  const next = si + dir
                  if (next >= 0 && next < result.stages.length) {
                    setActiveStage(next)
                    setExpanded(prev => ({ ...prev, [next]: true }))
                  }
                }}
                isFirst={si === 0}
                isLast={si === result.stages.length - 1}
                onDownload={downloadImage}
              />
            ))}
          </div>
        </>
      )}
    </div>
  )
}

function StageCard({
  stage, index, isActive, isExpanded, colorClass, badgeClass,
  onToggle, onNavigate, isFirst, isLast, onDownload,
}: {
  stage: PipelineStage
  index: number
  isActive: boolean
  isExpanded: boolean
  colorClass: string
  badgeClass: string
  onToggle: () => void
  onNavigate: (dir: 1 | -1) => void
  isFirst: boolean
  isLast: boolean
  onDownload: (b64: string, name: string) => void
}) {
  return (
    <div className={`rounded-xl border ${colorClass} ${isActive ? 'ring-2 ring-blue-400 ring-offset-1' : ''} transition-all`}>
      {/* Header */}
      <div
        className="flex items-center gap-3 px-5 py-3 cursor-pointer"
        onClick={onToggle}
      >
        <span className={`w-7 h-7 rounded-full ${badgeClass} text-white text-xs font-bold flex items-center justify-center flex-shrink-0`}>
          {stage.stage_number}
        </span>
        <div className="flex-1 min-w-0">
          <p className="font-semibold text-slate-800 text-sm">{stage.stage_name}</p>
          <p className="text-xs text-slate-500 truncate">{stage.stage_description}</p>
        </div>
        <div className="flex items-center gap-3 ml-auto flex-shrink-0">
          <span className="text-xs text-slate-400 font-mono">{stage.total_time_ms} ms</span>
          <span className="text-xs text-slate-400">{stage.operations.length} op{stage.operations.length !== 1 ? 's' : ''}</span>
          {isExpanded ? <ChevronUp size={16} className="text-slate-400" /> : <ChevronDown size={16} className="text-slate-400" />}
        </div>
      </div>

      {/* Expanded body */}
      {isExpanded && (
        <div className="px-5 pb-5 border-t border-white/60">
          {/* Input / Primary output row */}
          <div className="flex gap-4 mt-4 mb-5">
            <ImageThumb
              label="Stage Input"
              b64={stage.input_image}
              onDownload={() => onDownload(stage.input_image, `stage${stage.stage_number}_input`)}
            />
            <div className="flex items-center text-slate-300 text-lg">→</div>
            <ImageThumb
              label="Primary Output (→ next stage)"
              b64={stage.primary_output}
              highlight
              onDownload={() => onDownload(stage.primary_output, `stage${stage.stage_number}_output`)}
            />
          </div>

          {/* Operation grid */}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-4">
            {stage.operations.map((op, oi) => (
              <OperationCard
                key={oi}
                op={op}
                onDownload={() => onDownload(op.output_image, `stage${stage.stage_number}_${op.name}`)}
              />
            ))}
          </div>

          {/* Nav */}
          <div className="flex gap-2 mt-4">
            {!isFirst && (
              <button
                onClick={() => onNavigate(-1)}
                className="flex items-center gap-1 text-xs text-slate-500 hover:text-slate-700 border border-slate-200 hover:border-slate-300 px-3 py-1.5 rounded-lg transition-colors"
              >
                <ChevronLeft size={12} /> Previous stage
              </button>
            )}
            {!isLast && (
              <button
                onClick={() => onNavigate(1)}
                className="flex items-center gap-1 text-xs text-slate-500 hover:text-slate-700 border border-slate-200 hover:border-slate-300 px-3 py-1.5 rounded-lg transition-colors ml-auto"
              >
                Next stage <ChevronRight size={12} />
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function ImageThumb({ label, b64, highlight, onDownload }: { label: string; b64: string; highlight?: boolean; onDownload: () => void }) {
  return (
    <div className={`bg-white rounded-lg border ${highlight ? 'border-blue-300 shadow-sm' : 'border-slate-200'} overflow-hidden w-36 flex-shrink-0`}>
      <div className="flex items-center justify-between px-2 py-1 border-b border-slate-100">
        <p className="text-xs text-slate-500 truncate">{label}</p>
        <button onClick={onDownload} className="text-slate-300 hover:text-slate-500 flex-shrink-0">
          <Download size={10} />
        </button>
      </div>
      <img src={`data:image/png;base64,${b64}`} alt={label} className="w-full object-contain max-h-24" />
    </div>
  )
}

function OperationCard({ op, onDownload }: { op: OperationResult; onDownload: () => void }) {
  const [showInfo, setShowInfo] = useState(false)
  return (
    <div className="bg-white rounded-lg border border-slate-200 overflow-hidden">
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-slate-100">
        <p className="text-xs font-medium text-slate-700 truncate">{op.display_name}</p>
        <div className="flex gap-1 flex-shrink-0">
          <button onClick={() => setShowInfo(v => !v)} className="text-slate-300 hover:text-slate-500">
            <ChevronDown size={10} />
          </button>
          <button onClick={onDownload} className="text-slate-300 hover:text-slate-500">
            <Download size={10} />
          </button>
        </div>
      </div>
      <img
        src={`data:image/png;base64,${op.output_image}`}
        alt={op.display_name}
        className="w-full object-contain max-h-28"
      />
      {showInfo && (
        <div className="px-3 py-2 border-t border-slate-100 bg-slate-50">
          <p className="text-xs text-slate-600 leading-relaxed">{op.explanation}</p>
          <p className="text-xs text-slate-400 mt-1 font-mono">{op.timing_ms} ms</p>
        </div>
      )}
    </div>
  )
}
