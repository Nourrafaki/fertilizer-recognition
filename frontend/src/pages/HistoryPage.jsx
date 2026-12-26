import { useEffect, useState } from 'react'
import { Trash2, Loader2, Inbox, AlertTriangle } from 'lucide-react'
import { getHistory, deletePrediction, annotatedImageUrl } from '../api/client'

export default function HistoryPage() {
  const [items, setItems] = useState(null)
  const [error, setError] = useState(null)
  const [deletingId, setDeletingId] = useState(null)

  const load = async () => {
    try {
      const data = await getHistory(100)
      setItems(data)
    } catch {
      setError('Impossible de charger l\'historique. Vérifie que le serveur backend est démarré.')
    }
  }

  useEffect(() => { load() }, [])

  const onDelete = async (id) => {
    setDeletingId(id)
    try {
      await deletePrediction(id)
      setItems((prev) => prev.filter((p) => p.id !== id))
    } catch {
      setError('Échec de la suppression.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">Historique des prédictions</h2>
        <p className="text-sm text-slate-500 mt-1">Toutes les analyses effectuées, les plus récentes en premier.</p>
      </div>

      {error && (
        <div className="flex items-start gap-2 bg-red-50 border border-red-200 text-red-700 text-sm rounded-lg px-4 py-3">
          <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {items === null && !error && (
        <div className="flex items-center justify-center gap-2 text-slate-400 py-16">
          <Loader2 className="w-5 h-5 animate-spin" />
          Chargement…
        </div>
      )}

      {items?.length === 0 && (
        <div className="flex flex-col items-center justify-center gap-2 text-slate-400 py-16 border border-dashed border-slate-200 rounded-xl">
          <Inbox className="w-8 h-8" />
          <p className="text-sm">Aucune prédiction pour le moment.</p>
        </div>
      )}

      {items?.length > 0 && (
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {items.map((item) => (
            <div key={item.id} className="bg-white border border-slate-200 rounded-xl overflow-hidden flex flex-col">
              <img
                src={annotatedImageUrl(item.annotated_image_path)}
                alt={item.filename}
                className="w-full h-40 object-cover bg-slate-50"
              />
              <div className="p-3 flex-1 flex flex-col gap-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-emerald-700 text-sm">{item.fertilizer_type}</span>
                  <span className={`text-xs px-1.5 py-0.5 rounded ${
                    item.status === 'success' ? 'bg-emerald-50 text-emerald-600' : 'bg-red-50 text-red-600'
                  }`}>
                    {item.status}
                  </span>
                </div>
                <p className="text-xs text-slate-400 truncate" title={item.filename}>{item.filename}</p>
                <div className="flex items-center justify-between text-xs text-slate-500 mt-1">
                  <span>{(item.confidence * 100).toFixed(1)} % confiance</span>
                  <span>{new Date(item.prediction_date).toLocaleString('fr-FR')}</span>
                </div>
                <button
                  onClick={() => onDelete(item.id)}
                  disabled={deletingId === item.id}
                  className="mt-2 flex items-center justify-center gap-1.5 text-xs font-medium text-red-600 hover:bg-red-50 rounded-md py-1.5 transition-colors disabled:opacity-50"
                >
                  {deletingId === item.id ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Trash2 className="w-3.5 h-3.5" />
                  )}
                  Supprimer
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
