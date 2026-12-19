import { ChangeEvent, useEffect, useMemo, useState } from 'react'

type ModelName = 'artst' | 'whisper'
type ModelInfo = { name: ModelName; model_id: string | null; status: string; detail?: string | null }
type Result = { model: ModelName; model_id: string; transcript: string; duration_seconds: number; decoding: string }
type CompareResult = { duration_seconds: number; results: Result[] }

const apiBase = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '')

function readableModel(name: ModelName) {
  return name === 'artst' ? 'ArTST v2 — Egyptian fine-tuned' : 'Whisper-small — Egyptian fine-tuned'
}

async function apiError(response: Response) {
  const payload = await response.json().catch(() => ({}))
  return payload.detail || `Request failed (${response.status})`
}

export default function App() {
  const [models, setModels] = useState<ModelInfo[]>([])
  const [selectedModel, setSelectedModel] = useState<ModelName>('artst')
  const [compare, setCompare] = useState(false)
  const [audio, setAudio] = useState<File | null>(null)
  const [results, setResults] = useState<Result[]>([])
  const [status, setStatus] = useState('Checking available models…')
  const [isSubmitting, setIsSubmitting] = useState(false)

  const whisperReady = useMemo(
    () => models.find((model) => model.name === 'whisper')?.status === 'ready',
    [models],
  )

  useEffect(() => {
    void fetch(`${apiBase}/models`)
      .then(async (response) => {
        if (!response.ok) throw new Error(await apiError(response))
        return response.json() as Promise<ModelInfo[]>
      })
      .then((availableModels) => {
        setModels(availableModels)
        const artst = availableModels.find((model) => model.name === 'artst')
        setStatus(artst?.status === 'ready' ? 'ArTST is ready.' : 'Backend is starting ArTST…')
      })
      .catch(() => setStatus('Backend is unavailable. Start the FastAPI service and try again.'))
  }, [])

  const chooseAudio = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null
    setAudio(file)
    setResults([])
    if (file) setStatus(`${file.name} selected.`)
  }

  const submit = async () => {
    if (!audio) {
      setStatus('Choose an audio file first.')
      return
    }
    if (compare && !whisperReady) {
      setStatus('Whisper is not integrated yet, so comparison is unavailable.')
      return
    }
    setIsSubmitting(true)
    setResults([])
    setStatus('Transcribing Egyptian Arabic…')
    const form = new FormData()
    form.append('audio', audio)
    if (!compare) form.append('model', selectedModel)
    try {
      const response = await fetch(`${apiBase}/${compare ? 'compare' : 'transcribe'}`, { method: 'POST', body: form })
      if (!response.ok) throw new Error(await apiError(response))
      const payload: Result | CompareResult = await response.json()
      setResults('results' in payload ? payload.results : [payload])
      setStatus('Transcription complete.')
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Transcription failed.')
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <main className="shell">
      <header>
        <p className="eyebrow">Unified deployment</p>
        <h1>Egyptian Arabic ASR</h1>
        <p>Upload speech, select a model, and receive an Arabic transcription.</p>
      </header>

      <section className="panel controls" aria-label="Transcription controls">
        <label className="upload">
          <span>Audio file</span>
          <input type="file" accept="audio/*,.webm" onChange={chooseAudio} />
          <strong>{audio?.name || 'Choose WAV, MP3, FLAC, OGG, M4A, or WebM'}</strong>
        </label>

        <fieldset>
          <legend>Model</legend>
          {(['artst', 'whisper'] as ModelName[]).map((name) => {
            const model = models.find((item) => item.name === name)
            const ready = model?.status === 'ready'
            return (
              <label className="choice" key={name}>
                <input
                  type="radio"
                  name="model"
                  value={name}
                  checked={selectedModel === name}
                  disabled={!ready}
                  onChange={() => setSelectedModel(name)}
                />
                <span>{readableModel(name)}</span>
                <small>{ready ? 'Ready' : model?.detail || 'Not configured'}</small>
              </label>
            )
          })}
        </fieldset>

        <label className="compare">
          <input type="checkbox" checked={compare} disabled={!whisperReady} onChange={(event) => setCompare(event.target.checked)} />
          Compare both models on this audio
        </label>

        <button type="button" onClick={submit} disabled={!audio || isSubmitting}>
          {isSubmitting ? 'Transcribing…' : compare ? 'Compare models' : 'Transcribe'}
        </button>
        <p className="status" role="status">{status}</p>
      </section>

      {results.length > 0 && (
        <section className="results" aria-live="polite">
          {results.map((result) => (
            <article className="panel result" key={result.model}>
              <div className="result-heading">
                <div>
                  <p className="eyebrow">{readableModel(result.model)}</p>
                  <span>{result.duration_seconds.toFixed(1)} seconds · {result.decoding}</span>
                </div>
                <button type="button" className="copy" onClick={() => void navigator.clipboard.writeText(result.transcript)}>Copy</button>
              </div>
              <p className="arabic" dir="rtl" lang="ar">{result.transcript || 'No transcription was produced.'}</p>
            </article>
          ))}
        </section>
      )}
    </main>
  )
}
