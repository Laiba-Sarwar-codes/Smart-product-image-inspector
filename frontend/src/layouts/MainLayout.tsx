import { NavLink, Outlet } from 'react-router-dom'
import { Activity, Layers, Search, FlaskConical, BarChart2, Clock } from 'lucide-react'

const NAV = [
  { to: '/', label: 'Overview', icon: Activity },
  { to: '/pipeline', label: 'DIP Pipeline', icon: Layers, primary: true },
  { to: '/inspect', label: 'Full Inspection', icon: Search },
  { to: '/dip-lab', label: 'DIP Lab', icon: FlaskConical },
  { to: '/evaluation', label: 'Evaluation', icon: BarChart2 },
  { to: '/history', label: 'History', icon: Clock },
]

export default function MainLayout() {
  return (
    <div className="flex min-h-screen">
      {/* Sidebar */}
      <aside className="w-56 bg-slate-900 text-slate-100 flex flex-col">
        <div className="px-5 py-6 border-b border-slate-700">
          <p className="text-xs font-semibold text-slate-400 uppercase tracking-widest">DIP Project</p>
          <h1 className="text-sm font-bold mt-1 leading-tight">Smart Product<br/>Image Inspector</h1>
        </div>
        <nav className="flex-1 py-4">
          {NAV.map(({ to, label, icon: Icon, primary }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 px-5 py-2.5 text-sm transition-colors ${
                  isActive
                    ? 'bg-blue-600 text-white'
                    : primary
                    ? 'text-slate-200 hover:text-white hover:bg-slate-800 font-medium'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800'
                }`
              }
            >
              <Icon size={16} />
              {label}
              {primary && (
                <span className="ml-auto text-xs bg-blue-500/40 text-blue-200 px-1.5 py-0.5 rounded">primary</span>
              )}
            </NavLink>
          ))}
        </nav>
        <div className="px-5 py-4 border-t border-slate-700 text-xs text-slate-500">
          KolektorSDD · v1.0
        </div>
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-auto bg-slate-50">
        <Outlet />
      </main>
    </div>
  )
}
