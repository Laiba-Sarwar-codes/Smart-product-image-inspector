import { BrowserRouter, Routes, Route } from 'react-router-dom'
import MainLayout from './layouts/MainLayout'
import Overview from './pages/Overview'
import DIPPipeline from './pages/DIPPipeline'
import Inspection from './pages/Inspection'
import DIPLab from './pages/DIPLab'
import Evaluation from './pages/Evaluation'
import History from './pages/History'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<MainLayout />}>
          <Route index element={<Overview />} />
          <Route path="pipeline" element={<DIPPipeline />} />
          <Route path="inspect" element={<Inspection />} />
          <Route path="dip-lab" element={<DIPLab />} />
          <Route path="evaluation" element={<Evaluation />} />
          <Route path="history" element={<History />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
