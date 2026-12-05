import axios from 'axios'
import type {
  InspectionResult,
  DIPResult,
  PipelineResult,
  ModelMetrics,
  HistoryRecord,
  HealthStatus,
} from '../types'

const BASE_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

const client = axios.create({ baseURL: BASE_URL })

export const api = {
  health: (): Promise<HealthStatus> =>
    client.get('/api/health').then(r => r.data),

  inspect: (file: File, model?: string): Promise<InspectionResult> => {
    const form = new FormData()
    form.append('file', file)
    if (model) form.append('model', model)
    return client.post('/api/inspect', form).then(r => r.data)
  },

  dipProcess: (file: File, operation: string, params?: Record<string, unknown>): Promise<DIPResult> => {
    const form = new FormData()
    form.append('file', file)
    form.append('operation', operation)
    if (params) form.append('params', JSON.stringify(params))
    return client.post('/api/dip/process', form).then(r => r.data)
  },

  dipPipeline: (file: File): Promise<PipelineResult> => {
    const form = new FormData()
    form.append('file', file)
    return client.post('/api/dip/pipeline', form).then(r => r.data)
  },

  metrics: (): Promise<ModelMetrics> =>
    client.get('/api/metrics').then(r => r.data),

  history: (): Promise<HistoryRecord[]> =>
    client.get('/api/history').then(r => r.data),

  exportHistory: (): string =>
    `${BASE_URL}/api/history/export`,
}
