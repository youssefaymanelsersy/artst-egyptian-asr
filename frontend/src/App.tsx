import { ChangeEvent, useEffect, useMemo, useRef, useState } from 'react'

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

function recordingExtension(mimeType: string) {
  if (mimeType.includes('mp4')) return 'm4a'
  if (mimeType.includes('ogg')) return 'ogg'
  return 'webm'
}

export default function App() {
  const [models, setModels] = useState<ModelInfo[]>([])
  const [selectedModel, setSelectedModel] = useState<ModelName>('artst')
  const [compare, setCompare] = useState(false)
  const [audio, setAudio] = useState<File | null>(null)
  const [results, setResults] = useState<Result[]>([])
  const [status, setStatus] = useState('Checking available models…')
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<Blob[]>([])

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

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
  }, [])

  const chooseAudio = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null
    setAudio(file)
    setResults([])
    if (file) setStatus(`${file.name} selected.`)
  }

  const startRecording = async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setStatus('Audio recording is not supported by this browser. Please choose an audio file instead.')
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      const supportedTypes = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus',
        'audio/mp4',
      ]
      const mimeType = supportedTypes.find((type) => MediaRecorder.isTypeSupported(type))
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
      chunksRef.current = []
      recorderRef.current = recorder
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunksRef.current.push(event.data)
      }
      recorder.onerror = () => {
        setStatus('Recording failed. Please try again or choose an audio file.')
        setIsRecording(false)
        stream.getTracks().forEach((track) => track.stop())
        streamRef.current = null
      }
      recorder.onstop = () => {
        const actualMimeType = recorder.mimeType || mimeType || 'audio/webm'
        const blob = new Blob(chunksRef.current, { type: actualMimeType })
        const file = new File([blob], `recording-${Date.now()}.${recordingExtension(actualMimeType)}`, {
          type: actualMimeType,
        })
        stream.getTracks().forEach((track) => track.stop())
        streamRef.current = null
        recorderRef.current = null
        setIsRecording(false)
        if (file.size === 0) {
          setStatus('No audio was captured. Please record again.')
          return
        }
        setAudio(file)
        setResults([])
        setStatus(`Recording ready: ${file.name}`)
      }
      recorder.start()
      setAudio(null)
      setResults([])
      setIsRecording(true)
      setStatus('Recording… click Stop recording when finished.')
    } catch (error) {
      setStatus(
        error instanceof Error && error.name === 'NotAllowedError'
          ? 'Microphone permission was denied. Allow microphone access or choose an audio file.'
          : 'Could not access the microphone. Please check your device settings or choose an audio file.',
      )
    }
  }

  const stopRecording = () => {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
  }

  const submit = async () => {
    if (!audio) {
      setStatus('Record or choose an audio file first.')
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
        <p>Record or upload speech, select a model, and receive an Arabic transcription.</p>
      </header>

      <section className="panel controls" aria-label="Transcription controls">
        <div className="recording">
          <span className="input-heading">Record audio</span>
          <div className="recording-actions">
            <button type="button" className="record-button" onClick={startRecording} disabled={isRecording || isSubmitting}>
              <span className="record-dot" aria-hidden="true" />
              Start recording
            </button>
            <button type="button" className="stop-button" onClick={stopRecording} disabled={!isRecording || isSubmitting}>
              Stop recording
            </button>
          </div>
          <small className="input-hint">Your browser will ask for microphone permission.</small>
        </div>

        <div className="input-divider"><span>or upload a file</span></div>

        <label className="upload">
          <span>Audio file</span>
          <input type="file" accept="audio/*,.webm" onChange={chooseAudio} disabled={isRecording || isSubmitting} />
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

        <button type="button" onClick={submit} disabled={!audio || isRecording || isSubmitting}>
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
