import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { ModelMetrics } from '../types'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

export default function Evaluation() {
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.metrics().then(setMetrics).catch(e => setError(e.message))
  }, [])

  if (error) return <div className="p-8 text-red-600">{error}</div>
  if (!metrics) return <div className="p-8 text-slate-400">Loading metrics… (models must be trained first)</div>

  const chartData = [
    { name: 'Accuracy', SVM: metrics.svm.accuracy, RF: metrics.random_forest.accuracy },
    { name: 'Precision', SVM: metrics.svm.precision, RF: metrics.random_forest.precision },
    { name: 'Recall', SVM: metrics.svm.recall, RF: metrics.random_forest.recall },
    { name: 'F1', SVM: metrics.svm.f1_score, RF: metrics.random_forest.f1_score },
    { name: 'Def. Recall', SVM: metrics.svm.defective_recall, RF: metrics.random_forest.defective_recall },
  ]

  return (
    <div className="p-8">
      <h2 className="text-2xl font-bold text-slate-800 mb-1">Model Evaluation</h2>
      <p className="text-slate-500 mb-8">Classification performance on held-out test data</p>

      <div className="bg-white border border-slate-200 rounded-xl p-6 mb-6">
        <h3 className="font-semibold text-slate-700 mb-4">Metric Comparison</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="name" tick={{ fontSize: 12 }} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
            <Tooltip formatter={(v: number) => v.toFixed(3)} />
            <Legend />
            <Bar dataKey="SVM" fill="#3b82f6" />
            <Bar dataKey="RF" fill="#10b981" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-2 gap-6">
        <MetricsCard title="SVM" m={metrics.svm} />
        <MetricsCard title="Random Forest" m={metrics.random_forest} />
      </div>

      {metrics.localization && (
        <div className="mt-6 bg-white border border-slate-200 rounded-xl p-6">
          <h3 className="font-semibold text-slate-700 mb-2">
            Localization Evaluation
            {metrics.localization.evaluation_split && (
              <span className="ml-2 text-xs font-normal text-slate-400">(split: {metrics.localization.evaluation_split})</span>
            )}
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Pixel-level comparison of predicted candidate mask vs KolektorSDD2 ground-truth masks.
            High recall with low precision indicates over-segmentation (most pixels flagged as defect).
          </p>
          <div className="mb-4">
            <p className="text-xs font-semibold text-slate-600 mb-2 uppercase tracking-wide">Defective images</p>
            <div className="grid grid-cols-3 gap-3 text-sm">
              <Stat label="Mean IoU" value={metrics.localization.mean_iou.toFixed(3)} />
              <Stat label="Median IoU" value={metrics.localization.median_iou?.toFixed(3) ?? '—'} />
              <Stat label="Mean Dice" value={metrics.localization.mean_dice.toFixed(3)} />
              <Stat label="Precision" value={metrics.localization.mean_precision?.toFixed(3) ?? '—'} />
              <Stat label="Recall" value={metrics.localization.mean_recall?.toFixed(3) ?? '—'} />
              <Stat label="F1" value={metrics.localization.mean_f1?.toFixed(3) ?? '—'} />
              <Stat label="FP pixel rate" value={metrics.localization.mean_fp_rate?.toFixed(3) ?? '—'} />
              <Stat label="FN pixel rate" value={metrics.localization.mean_fn_rate?.toFixed(3) ?? '—'} />
              <Stat label="Defective evaluated" value={String(metrics.localization.defective_samples ?? metrics.localization.evaluated_samples)} />
            </div>
          </div>
          {metrics.localization.normal_samples_checked != null && (
            <div>
              <p className="text-xs font-semibold text-slate-600 mb-2 uppercase tracking-wide">Normal image false-positive check</p>
              <div className="grid grid-cols-3 gap-3 text-sm">
                <Stat label="Normal checked" value={String(metrics.localization.normal_samples_checked)} />
                <Stat label="FP &gt;1% pixels" value={String(metrics.localization.normal_fp_flagged ?? '—')} />
                <Stat label="FP rate avg" value={metrics.localization.mean_fp_rate?.toFixed(3) ?? '—'} />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function MetricsCard({ title, m }: { title: string; m: ModelMetrics['svm'] }) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5">
      <h3 className="font-semibold text-slate-700 mb-3">{title}</h3>
      <div className="grid grid-cols-2 gap-3 text-sm mb-4">
        <Stat label="Accuracy" value={m.accuracy.toFixed(3)} />
        <Stat label="Precision" value={m.precision.toFixed(3)} />
        <Stat label="Recall" value={m.recall.toFixed(3)} />
        <Stat label="F1-score" value={m.f1_score.toFixed(3)} />
        <Stat label="Defective recall" value={m.defective_recall.toFixed(3)} />
      </div>
      <ConfusionMatrix matrix={m.confusion_matrix} />
    </div>
  )
}

function ConfusionMatrix({ matrix }: { matrix: number[][] }) {
  const labels = ['Normal', 'Defective']
  return (
    <div>
      <p className="text-xs text-slate-400 mb-2">Confusion Matrix</p>
      <table className="text-xs border-collapse">
        <thead>
          <tr>
            <th className="p-1 text-slate-400"></th>
            {labels.map(l => <th key={l} className="p-1 text-slate-500">Pred {l}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <td className="p-1 text-slate-500">True {labels[i]}</td>
              {row.map((v, j) => (
                <td key={j} className={`p-1 text-center font-medium ${i === j ? 'bg-blue-100 text-blue-700' : 'bg-slate-50 text-slate-600'}`}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-slate-400 text-xs">{label}</p>
      <p className="font-semibold text-slate-700">{value}</p>
    </div>
  )
}
