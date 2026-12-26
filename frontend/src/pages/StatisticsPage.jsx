import { useEffect, useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts'
import { Loader2, AlertTriangle, ListChecks, CheckCircle2, Percent, Timer } from 'lucide-react'
import { getStatistics } from '../api/client'

// Une seule série → une seule couleur (slot catégoriel 1) pour toutes les barres.
const SERIES_COLOR = '#2a78d6'

function StatTile({ icon: Icon, label, value, accent }) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4 flex items-center gap-3">
      <div className={`w-10 h-10 rounded-lg flex items-center justify-center shrink-0 ${accent}`}>
        <Icon className="w-5 h-5" />
      </div>
      <div>
        <p className="text-xs text-slate-400">{label}</p>
        <p className="text-lg font-semibold text-slate-900">{value}</p>
      </div>
    </div>
  )
}

function CustomTooltip({ active, payload }) {
  if (!active || !payload?.length) return null
  const { name, value } = payload[0].payload
  return (
    <div className="bg-white border border-slate-200 rounded-lg shadow-sm px-3 py-2 text-sm">
      <p className="font-medium text-slate-900">{name}</p>
      <p className="text-slate-500">{value} prédiction{value > 1 ? 's' : ''}</p>
    </div>
  )
}

export default function StatisticsPage() {
  const [stats, setStats] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    getStatistics()
      .then(setStats)
      .catch(() => setError('Impossible de charger les statistiques. Vérifie que le serveur backend est démarré.'))
  }, [])

  if (error) {
    return (
      <div className="flex items-start gap-2 bg-red-50 border border-red-200 text-red-700 text-sm rounded-lg px-4 py-3">
        <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
        <span>{error}</span>
      </div>
    )
  }

  if (!stats) {
    return (
      <div className="flex items-center justify-center gap-2 text-slate-400 py-16">
        <Loader2 className="w-5 h-5 animate-spin" />
        Chargement…
      </div>
    )
  }

  const chartData = Object.entries(stats.class_distribution)
    .sort((a, b) => b[1] - a[1])
    .map(([name, value]) => ({ name, value }))

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">Statistiques globales</h2>
        <p className="text-sm text-slate-500 mt-1">Vue d'ensemble de toutes les prédictions effectuées.</p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <StatTile
          icon={ListChecks}
          label="Total prédictions"
          value={stats.total_predictions}
          accent="bg-blue-50 text-blue-600"
        />
        <StatTile
          icon={CheckCircle2}
          label="Succès"
          value={`${stats.success_count} / ${stats.total_predictions}`}
          accent="bg-emerald-50 text-emerald-600"
        />
        <StatTile
          icon={Percent}
          label="Confiance moyenne"
          value={`${(stats.avg_confidence * 100).toFixed(1)} %`}
          accent="bg-amber-50 text-amber-600"
        />
        <StatTile
          icon={Timer}
          label="Temps moyen"
          value={`${stats.avg_processing_ms.toFixed(0)} ms`}
          accent="bg-violet-50 text-violet-600"
        />
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-slate-800 mb-4">Répartition par formule NPK</h3>
        {chartData.length === 0 ? (
          <p className="text-sm text-slate-400 py-8 text-center">Aucune donnée pour le moment.</p>
        ) : (
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={chartData} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
              <CartesianGrid vertical={false} stroke="#e1e0d9" />
              <XAxis
                dataKey="name"
                tick={{ fill: '#898781', fontSize: 12 }}
                axisLine={{ stroke: '#c3c2b7' }}
                tickLine={false}
              />
              <YAxis
                allowDecimals={false}
                tick={{ fill: '#898781', fontSize: 12 }}
                axisLine={false}
                tickLine={false}
                width={28}
              />
              <Tooltip cursor={{ fill: 'rgba(0,0,0,0.03)' }} content={<CustomTooltip />} />
              <Bar dataKey="value" fill={SERIES_COLOR} radius={[4, 4, 0, 0]} maxBarSize={56} />
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  )
}
