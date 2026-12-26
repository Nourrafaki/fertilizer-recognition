import { useCallback, useEffect, useRef, useState } from 'react'
import { UploadCloud, Camera, Loader2, AlertTriangle, Clock, Percent, Tag, RotateCcw, ImageUp, Aperture } from 'lucide-react'
import { predictImage, annotatedImageUrl } from '../api/client'

export default function PredictPage() {
  const [mode, setMode] = useState('upload') // 'upload' | 'camera'
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [cameraReady, setCameraReady] = useState(false)
  const inputRef = useRef(null)
  const videoRef = useRef(null)
  const streamRef = useRef(null)

  const handleFile = useCallback((f) => {
    if (!f) return
    setError(null)
    setResult(null)
    setFile(f)
    setPreview(URL.createObjectURL(f))
  }, [])

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    setCameraReady(false)
  }, [])

  const startCamera = useCallback(async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraReady(true)
    } catch {
      setError("Impossible d'accéder à la caméra. Vérifie les autorisations du navigateur.")
      setMode('upload')
    }
  }, [])

  useEffect(() => {
    if (mode === 'camera' && !file) {
      startCamera()
    } else {
      stopCamera()
    }
    return stopCamera
  }, [mode, file, startCamera, stopCamera])

  const capturePhoto = () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext('2d').drawImage(video, 0, 0)
    canvas.toBlob((blob) => {
      if (!blob) return
      const captured = new File([blob], `capture-${Date.now()}.jpg`, { type: 'image/jpeg' })
      stopCamera()
      handleFile(captured)
    }, 'image/jpeg', 0.92)
  }

  const onDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    handleFile(e.dataTransfer.files?.[0])
  }

  const onSubmit = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const data = await predictImage(file)
      setResult(data)
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        'Erreur lors de la prédiction. Vérifie que le serveur backend est démarré.'
      )
    } finally {
      setLoading(false)
    }
  }

  const reset = () => {
    setFile(null)
    setPreview(null)
    setResult(null)
    setError(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">Analyser une image d'engrais</h2>
        <p className="text-sm text-slate-500 mt-1">
          Importe une photo ou prends-en une directement pour identifier automatiquement sa formule.
        </p>
      </div>

      {!result && !file && (
        <div className="flex gap-1 bg-slate-100 rounded-lg p-1 w-fit">
          <button
            onClick={() => setMode('upload')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
              mode === 'upload' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            <ImageUp className="w-4 h-4" />
            Importer
          </button>
          <button
            onClick={() => setMode('camera')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
              mode === 'camera' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            <Camera className="w-4 h-4" />
            Prendre une photo
          </button>
        </div>
      )}

      {!result && mode === 'upload' && (
        <div
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={`relative rounded-xl border-2 border-dashed cursor-pointer transition-colors overflow-hidden ${
            dragOver ? 'border-emerald-500 bg-emerald-50' : 'border-slate-300 bg-white hover:border-emerald-400'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
          {preview ? (
            <img src={preview} alt="aperçu" className="w-full max-h-96 object-contain bg-slate-50" />
          ) : (
            <div className="flex flex-col items-center justify-center gap-3 py-16 text-slate-500">
              <UploadCloud className="w-10 h-10" />
              <div className="text-sm">
                <span className="font-medium text-emerald-600">Clique pour choisir</span> ou glisse une image ici
              </div>
              <p className="text-xs text-slate-400">JPG, PNG, WEBP — 10 Mo max</p>
            </div>
          )}
        </div>
      )}

      {!result && mode === 'camera' && !file && (
        <div className="space-y-3">
          <div className="relative rounded-xl overflow-hidden bg-slate-900 aspect-video flex items-center justify-center">
            <video ref={videoRef} className="w-full h-full object-cover" muted playsInline />
            {!cameraReady && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-slate-300 text-sm">
                <Loader2 className="w-6 h-6 animate-spin" />
                Ouverture de la caméra…
              </div>
            )}
          </div>
          <button
            onClick={capturePhoto}
            disabled={!cameraReady}
            className="flex items-center gap-2 justify-center w-full bg-emerald-600 hover:bg-emerald-700 disabled:opacity-60 text-white text-sm font-medium px-4 py-2.5 rounded-lg transition-colors"
          >
            <Aperture className="w-4 h-4" />
            Capturer la photo
          </button>
        </div>
      )}

      {file && !result && (
        <div className="flex gap-3">
          <button
            onClick={onSubmit}
            disabled={loading}
            className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-700 disabled:opacity-60 text-white text-sm font-medium px-4 py-2.5 rounded-lg transition-colors"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <UploadCloud className="w-4 h-4" />}
            {loading ? 'Analyse en cours…' : 'Analyser l\'image'}
          </button>
          <button
            onClick={reset}
            disabled={loading}
            className="text-sm font-medium px-4 py-2.5 rounded-lg text-slate-600 hover:bg-slate-100 transition-colors"
          >
            Annuler
          </button>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 bg-red-50 border border-red-200 text-red-700 text-sm rounded-lg px-4 py-3">
          <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <img
            src={annotatedImageUrl(result.image_annotee)}
            alt="résultat annoté"
            className="w-full max-h-[28rem] object-contain bg-slate-50"
          />
          <div className="p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Tag className="w-4 h-4 text-emerald-600" />
                <span className="text-xs uppercase tracking-wide text-slate-400">Formule NPK détectée</span>
              </div>
              <span className="text-2xl font-bold text-emerald-700">{result.type_engrais}</span>
            </div>

            <div className="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100">
              <div className="flex items-center gap-2">
                <Percent className="w-4 h-4 text-slate-400" />
                <div>
                  <p className="text-xs text-slate-400">Confiance</p>
                  <p className="text-sm font-medium text-slate-800">
                    {(result.confiance * 100).toFixed(1)} %
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-slate-400" />
                <div>
                  <p className="text-xs text-slate-400">Temps d'inférence</p>
                  <p className="text-sm font-medium text-slate-800">
                    {result.processing_time_ms?.toFixed(0)} ms
                  </p>
                </div>
              </div>
            </div>

            <button
              onClick={reset}
              className="flex items-center gap-2 text-sm font-medium text-emerald-700 hover:text-emerald-800 pt-2"
            >
              <RotateCcw className="w-4 h-4" />
              Analyser une autre image
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
