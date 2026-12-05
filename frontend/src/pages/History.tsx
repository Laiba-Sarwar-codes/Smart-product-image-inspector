import { useEffect, useState } from 'react'
import { Download } from 'lucide-react'
import { api } from '../services/api'
import type { HistoryRecord } from '../types'

export default function History() {
  const [records, setRecords] = useState<HistoryRecord[]>([])
  const [search, setSearch] = useState('')
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.history().then(setRecords).catch(e => setError(e.message))
  }, [])

  const filtered = records.filter(r =>
    r.filename.toLowerCase().includes(search.toLowerCase()) ||
    r.final_classification.includes(search.toLowerCase())
  )

  return (
    <div className="p-8">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-2xl font-bold text-slate-800 mb-1">Inspection History</h2>
          <p className="text-slate-500">{records.length} inspection(s) recorded</p>
        </div>
        <a
          href={api.exportHistory()}
          download
          className="flex items-center gap-2 border border-slate-300 hover:border-blue-400 text-slate-600 hover:text-blue-600 px-4 py-2 rounded-lg text-sm transition-colors"
        >
          <Download size={16} />
          Export CSV
        </a>
      </div>

      {error && <p className="text-red-600 text-sm mb-4">{error}</p>}

      <div className="mb-4">
        <input
          type="text"
          placeholder="Search by filename or classification…"
          value={search}
          onChange={e => setSearch(e.target.value)}
          className="border border-slate-300 rounded-lg px-4 py-2 text-sm w-80 bg-white"
        />
      </div>

      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-slate-500 text-xs uppercase tracking-wide">
            <tr>
              <th className="px-4 py-3 text-left">ID</th>
              <th className="px-4 py-3 text-left">Filename</th>
              <th className="px-4 py-3 text-left">Timestamp</th>
              <th className="px-4 py-3 text-left">SVM</th>
              <th className="px-4 py-3 text-left">RF</th>
              <th className="px-4 py-3 text-left">Result</th>
              <th className="px-4 py-3 text-left">Localization</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {filtered.length === 0 && (
              <tr>
                <td colSpan={7} className="px-4 py-8 text-center text-slate-400">No records found</td>
              </tr>
            )}
            {filtered.map(r => (
              <tr key={r.id} className="hover:bg-slate-50">
                <td className="px-4 py-3 text-slate-400 font-mono text-xs">{r.id.slice(0, 8)}</td>
                <td className="px-4 py-3 text-slate-700">{r.filename}</td>
                <td className="px-4 py-3 text-slate-500 text-xs">{new Date(r.timestamp).toLocaleString()}</td>
                <td className="px-4 py-3">
                  <Badge value={r.svm_prediction} />
                </td>
                <td className="px-4 py-3">
                  <Badge value={r.rf_prediction} />
                </td>
                <td className="px-4 py-3">
                  <Badge value={r.final_classification} bold />
                </td>
                <td className="px-4 py-3 text-slate-500 text-xs">{r.localization_run ? 'Yes' : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function Badge({ value, bold }: { value: string; bold?: boolean }) {
  const isDefective = value === 'defective'
  return (
    <span className={`inline-block px-2 py-0.5 rounded text-xs ${bold ? 'font-semibold' : ''} ${
      isDefective ? 'bg-red-100 text-red-700' : 'bg-green-100 text-green-700'
    }`}>
      {value}
    </span>
  )
}
