import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { Upload, Loader2 } from 'lucide-react'
import { api } from '../services/api'

const OPERATIONS = [
  { group: 'Preprocessing', ops: ['grayscale', 'mean_filter', 'gaussian_filter', 'median_filter'] },
  { group: 'Enhancement', ops: ['histogram_eq', 'clahe'] },
  { group: 'Edge Detection', ops: ['sobel', 'prewitt', 'laplacian', 'canny'] },
  { group: 'Thresholding', ops: ['binary_threshold', 'otsu_threshold', 'adaptive_threshold'] },
  { group: 'Morphology', ops: ['erosion', 'dilation', 'opening', 'closing'] },
]

const PARAM_DEFAULTS: Record<string, Record<string, number>> = {
  gaussian_filter: { kernel_size: 5 },
  median_filter: { kernel_size: 5 },
  clahe: { clip_limit: 2.0 },
  canny: { threshold1: 50, threshold2: 150 },
  binary_threshold: { threshold: 127 },
  erosion: { kernel_size: 3, iterations: 1 },
  dilation: { kernel_size: 3, iterations: 1 },
  opening: { kernel_size: 3 },
  closing: { kernel_size: 3 },
}

export default function DIPLab() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [operation, setOperation] = useState('grayscale')
  const [params, setParams] = useState<Record<string, number>>({})
  const [result, setResult] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const onDrop = useCallback((accepted: File[]) => {
    const f = accepted[0]
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setError(null)
  }, [])

  const { getRootProps, getInputProps } = useDropzone({ onDrop, accept: { 'image/jpeg': [], 'image/png': [] }, maxFiles: 1 })

  const selectOp = (op: string) => {
    setOperation(op)
    setParams(PARAM_DEFAULTS[op] ?? {})
    setResult(null)
  }

  const apply = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.dipProcess(file, operation, params)
      setResult(res.processed_image)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Processing failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="p-8">
      <h2 className="text-2xl font-bold text-slate-800 mb-1">DIP Laboratory</h2>
      <p className="text-slate-500 mb-8">Experiment with image-processing operations</p>

      <div className="grid grid-cols-3 gap-6">
        {/* Op selector */}
        <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-4">
          <div {...getRootProps()} className="border-2 border-dashed border-slate-300 rounded-lg p-4 text-center cursor-pointer hover:border-blue-300">
            <input {...getInputProps()} />
            <Upload size={20} className="mx-auto text-slate-400 mb-1" />
            <p className="text-xs text-slate-500">Upload image</p>
          </div>

          {OPERATIONS.map(({ group, ops }) => (
            <div key={group}>
              <p className="text-xs font-semibold text-slate-400 uppercase tracking-wide mb-1">{group}</p>
              {ops.map(op => (
                <button
                  key={op}
                  onClick={() => selectOp(op)}
                  className={`block w-full text-left px-3 py-1.5 rounded text-sm mb-0.5 transition-colors ${
                    operation === op ? 'bg-blue-600 text-white' : 'hover:bg-slate-100 text-slate-600'
                  }`}
                >
                  {op.replace(/_/g, ' ')}
                </button>
              ))}
            </div>
          ))}
        </div>

        {/* Original */}
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <p className="text-xs font-medium text-slate-500 px-4 py-2 border-b border-slate-100">Original</p>
            {preview
              ? <img src={preview} alt="original" className="w-full object-contain max-h-72" />
              : <div className="h-72 flex items-center justify-center text-slate-300 text-sm">No image</div>
            }
          </div>

          {/* Params */}
          {Object.keys(params).length > 0 && (
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <p className="text-xs font-semibold text-slate-500 mb-3">Parameters</p>
              {Object.entries(params).map(([k, v]) => (
                <div key={k} className="flex items-center gap-3 mb-2">
                  <label className="text-xs text-slate-500 w-32">{k.replace(/_/g, ' ')}</label>
                  <input
                    type="number"
                    value={v}
                    onChange={e => setParams(p => ({ ...p, [k]: parseFloat(e.target.value) }))}
                    className="border border-slate-300 rounded px-2 py-1 text-sm w-24"
                  />
                </div>
              ))}
            </div>
          )}

          <button
            onClick={apply}
            disabled={!file || loading}
            className="w-full flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white py-2 rounded-lg text-sm font-medium transition-colors"
          >
            {loading && <Loader2 size={16} className="animate-spin" />}
            Apply: {operation.replace(/_/g, ' ')}
          </button>
          {error && <p className="text-red-600 text-xs">{error}</p>}
        </div>

        {/* Result */}
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <p className="text-xs font-medium text-slate-500 px-4 py-2 border-b border-slate-100">Result — {operation.replace(/_/g, ' ')}</p>
          {result
            ? <img src={`data:image/png;base64,${result}`} alt="result" className="w-full object-contain max-h-72" />
            : <div className="h-72 flex items-center justify-center text-slate-300 text-sm">Apply an operation</div>
          }
        </div>
      </div>
    </div>
  )
}
