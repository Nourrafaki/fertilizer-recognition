import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
})

/** Construit l'URL publique d'une image annotée à partir du chemin renvoyé par l'API. */
export function annotatedImageUrl(path) {
  if (!path) return null
  const filename = path.split(/[\\/]/).pop()
  return `/api/outputs/${filename}`
}

export async function predictImage(file) {
  const formData = new FormData()
  formData.append('file', file)
  const { data } = await api.post('/predict', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function getHistory(limit = 50) {
  const { data } = await api.get('/history', { params: { limit } })
  return data
}

export async function deletePrediction(id) {
  const { data } = await api.delete(`/history/${id}`)
  return data
}

export async function getStatistics() {
  const { data } = await api.get('/statistics')
  return data
}

export default api
