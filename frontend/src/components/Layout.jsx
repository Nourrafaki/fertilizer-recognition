import { NavLink, Outlet } from 'react-router-dom'
import { ScanSearch, History, BarChart3, Leaf } from 'lucide-react'

const navItems = [
  { to: '/', label: 'Prédiction', icon: ScanSearch, end: true },
  { to: '/history', label: 'Historique', icon: History },
  { to: '/statistics', label: 'Statistiques', icon: BarChart3 },
]

export default function Layout() {
  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-slate-200 bg-white sticky top-0 z-10">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-9 h-9 rounded-lg bg-emerald-600 flex items-center justify-center">
              <Leaf className="w-5 h-5 text-white" strokeWidth={2.5} />
            </div>
            <div>
              <h1 className="text-base font-semibold text-slate-900 leading-tight">
                Fertilizer Recognition
              </h1>
              <p className="text-xs text-slate-500 leading-tight">Reconnaissance d'engrais NPK par IA — Stage OCP</p>
            </div>
          </div>
          <nav className="flex gap-1">
            {navItems.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `flex items-center gap-1.5 px-3 py-2 rounded-md text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-emerald-50 text-emerald-700'
                      : 'text-slate-600 hover:bg-slate-100'
                  }`
                }
              >
                <Icon className="w-4 h-4" />
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-5xl mx-auto w-full px-6 py-8">
        <Outlet />
      </main>

      <footer className="border-t border-slate-200 py-4">
        <p className="text-center text-xs text-slate-400">
          YOLOv8n · FastAPI · SQLite — Projet de stage OCP
        </p>
      </footer>
    </div>
  )
}
