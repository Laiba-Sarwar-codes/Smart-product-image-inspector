import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { HealthStatus } from '../types'

export default function Overview() {
  const [health, setHealth] = useState<HealthStatus | null>(null)

  useEffect(() => {
    api.health().then(setHealth).catch(() => null)
  }, [])

  return (
    <div className="p-8">
      <h2 className="text-2xl font-bold text-slate-800 mb-1">Overview</h2>
      <p className="text-slate-500 mb-8">Industrial surface defect classification and localization</p>

      {/* Status cards */}
      <div className="grid grid-cols-3 gap-4 mb-8">
        <Card label="Backend" value={health ? health.status : '—'} ok={health?.status === 'ok'} />
        <Card label="SVM Model" value={health?.svm_ready ? 'Loaded' : 'Not trained'} ok={health?.svm_ready} />
        <Card label="Random Forest" value={health?.rf_ready ? 'Loaded' : 'Not trained'} ok={health?.rf_ready} />
      </div>

      {/* Dataset info */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 mb-6">
        <h3 className="font-semibold text-slate-700 mb-3">Dataset — KolektorSDD</h3>
        <div className="grid grid-cols-3 gap-6 text-sm">
          <Stat label="Total images" value="399 (verify on download)" />
          <Stat label="Normal" value="347 (verify on download)" />
          <Stat label="Defective" value="52 (verify on download)" />
        </div>
        <p className="text-xs text-slate-400 mt-4">
          Statistics above are from the dataset description and must be verified against the downloaded archive before training.
        </p>
      </div>

      {/* Pipeline summary */}
      <div className="bg-white rounded-xl border border-slate-200 p-6">
        <h3 className="font-semibold text-slate-700 mb-3">Processing Pipeline</h3>
        <ol className="text-sm text-slate-600 space-y-1 list-decimal list-inside">
          <li>Upload industrial surface image</li>
          <li>Preprocess (grayscale, filtering, CLAHE)</li>
          <li>Extract HOG features</li>
          <li>Classify with SVM and Random Forest</li>
          <li>If defective → run localization pipeline</li>
          <li>Return candidate mask, contours, bounding boxes</li>
          <li>Visualize all stages in the dashboard</li>
        </ol>
      </div>
    </div>
  )
}

function Card({ label, value, ok }: { label: string; value: string; ok?: boolean }) {
  return (
    <div className="bg-white rounded-xl border border-slate-200 p-5">
      <p className="text-xs text-slate-400 uppercase tracking-wide mb-1">{label}</p>
      <p className={`text-lg font-semibold ${ok ? 'text-green-600' : 'text-slate-400'}`}>{value}</p>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-slate-400 text-xs uppercase tracking-wide mb-0.5">{label}</p>
      <p className="font-medium text-slate-700">{value}</p>
    </div>
  )
}
