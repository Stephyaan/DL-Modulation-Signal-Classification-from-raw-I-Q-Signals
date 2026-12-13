'use client'

import { useState } from 'react'
import { Navbar } from '@/components/Navbar'
import { Upload, Waves, CheckCircle, AlertCircle, Loader2, ArrowRight } from 'lucide-react'
import Link from 'next/link'

// Full 11-class list matching backend/config/label_config.py
const CLASS_NAMES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

interface PredictionResult {
  modulation: string | null
  confidence: number
  probabilities: Record<string, number>
  snr_estimate: number | null
  num_windows: number
  error: string | null
  is_demo?: boolean
  demo_note?: string
}

export default function PredictPage() {
  const [file, setFile] = useState<File | null>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [dragActive, setDragActive] = useState(false)

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') setDragActive(true)
    else if (e.type === 'dragleave') setDragActive(false)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    if (e.dataTransfer.files?.[0]) processFile(e.dataTransfer.files[0])
  }

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) processFile(e.target.files[0])
  }

  const processFile = async (selectedFile: File) => {
    setFile(selectedFile)
    setIsLoading(true)
    setResult(null)

    try {
      const fd = new FormData()
      fd.append('file', selectedFile)

      const res = await fetch('/api/predict', { method: 'POST', body: fd })
      const data: PredictionResult = await res.json()

      // Ensure all 11 classes appear in probabilities
      const probs: Record<string, number> = { ...data.probabilities }
      CLASS_NAMES.forEach(cls => { if (!(cls in probs)) probs[cls] = 0 })

      setResult({ ...data, probabilities: probs })
    } catch (err) {
      setResult({
        modulation: null,
        confidence: 0,
        probabilities: Object.fromEntries(CLASS_NAMES.map(c => [c, 0])),
        snr_estimate: null,
        num_windows: 0,
        error: err instanceof Error ? err.message : 'Network error',
      })
    } finally {
      setIsLoading(false)
    }
  }

  const confidenceColor = (conf: number) => {
    if (conf >= 0.85) return 'text-emerald-400'
    if (conf >= 0.60) return 'text-amber-400'
    return 'text-rose-400'
  }

  const reset = () => {
    setFile(null)
    setResult(null)
  }

  // Sort probabilities descending
  const sortedProbs = result?.probabilities
    ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])
    : []

  return (
    <main className="min-h-screen bg-background">
      <Navbar />

      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="mb-8 flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
          <div>
            <h1 className="text-4xl font-bold text-foreground mb-2">Signal Prediction</h1>
            <p className="text-lg text-muted-foreground">
              Upload a signal file for real-time modulation classification via{' '}
              <code className="font-mono text-xs bg-primary/10 px-1 py-0.5 rounded text-primary">best_model.pt</code>
            </p>
          </div>
          <Link
            href="/test"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-primary/40 text-primary text-sm font-medium hover:bg-primary/10 transition-colors shrink-0"
          >
            Test all 11 modulations
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Upload Section */}
          <div>
            <div
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
              className={`relative rounded-xl border-2 border-dashed p-12 text-center transition-all ${
                dragActive
                  ? 'border-primary bg-primary/5'
                  : 'border-border bg-secondary hover:border-primary'
              }`}
            >
              <Waves className="w-16 h-16 text-muted-foreground mx-auto mb-4" />
              <h3 className="text-xl font-semibold text-foreground mb-2">
                {file ? 'File Selected' : 'Upload Signal File'}
              </h3>
              <p className="text-sm text-muted-foreground mb-6">
                {file ? file.name : 'Drop a CSV, NPY, or WAV file here'}
              </p>

              {isLoading && (
                <div className="mb-6">
                  <div className="inline-flex items-center gap-2 text-primary">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span className="text-sm font-medium">Classifying signal…</span>
                  </div>
                </div>
              )}

              <input
                type="file"
                onChange={handleChange}
                className="hidden"
                id="file-input"
                accept=".csv,.npy,.wav"
              />
              <label
                htmlFor="file-input"
                className="inline-flex items-center justify-center px-8 py-2 rounded-lg bg-primary text-primary-foreground font-medium cursor-pointer hover:bg-primary/90 transition-colors"
              >
                Choose File
              </label>
            </div>

            {/* File Info */}
            {file && (
              <div className="mt-6 rounded-lg border border-border bg-card p-4">
                <p className="text-sm text-muted-foreground mb-2">File Information</p>
                <div className="space-y-1 text-sm">
                  <p className="text-foreground"><span className="font-medium">Name:</span> {file.name}</p>
                  <p className="text-foreground"><span className="font-medium">Size:</span> {(file.size / 1024).toFixed(2)} KB</p>
                  <p className="text-foreground"><span className="font-medium">Type:</span> {file.type || 'text/csv'}</p>
                </div>
              </div>
            )}

            {/* Info cards */}
            <div className="mt-6 space-y-4">
              <div className="rounded-lg border border-border bg-card p-4">
                <h4 className="font-semibold text-foreground mb-3 flex items-center gap-2">
                  <CheckCircle className="w-5 h-5 text-emerald-500" />
                  All 11 Supported Types
                </h4>
                <div className="grid grid-cols-2 gap-1">
                  {CLASS_NAMES.map(cls => (
                    <span key={cls} className="text-xs text-muted-foreground">• {cls}</span>
                  ))}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-secondary p-4">
                <h4 className="font-semibold text-foreground mb-3 flex items-center gap-2">
                  <AlertCircle className="w-5 h-5 text-amber-500" />
                  Requirements
                </h4>
                <ul className="space-y-1 text-sm text-muted-foreground">
                  <li>✓ CSV: <code className="font-mono text-xs">I,Q</code> header, one sample per row</li>
                  <li>✓ NPY: shape (N, 2)</li>
                  <li>✓ WAV: audio file</li>
                  <li>✓ Min 100 samples recommended</li>
                  <li>✓ Max 500 MB file size</li>
                </ul>
              </div>
            </div>
          </div>

          {/* Results Section */}
          <div>
            {!file && (
              <div className="rounded-lg border border-border bg-card p-12 text-center h-full flex items-center justify-center">
                <div>
                  <Upload className="w-12 h-12 text-muted-foreground mx-auto mb-4 opacity-50" />
                  <p className="text-lg text-muted-foreground">Upload a file to see predictions</p>
                </div>
              </div>
            )}

            {file && isLoading && (
              <div className="rounded-lg border border-border bg-card p-12 text-center h-full flex items-center justify-center">
                <div>
                  <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-primary/10 mb-4">
                    <div className="w-8 h-8 rounded-full border-2 border-primary border-t-transparent animate-spin" />
                  </div>
                  <p className="text-lg font-semibold text-foreground mb-2">Analyzing Signal</p>
                  <p className="text-sm text-muted-foreground">Running inference on best_model.pt…</p>
                </div>
              </div>
            )}

            {file && result && !isLoading && (
              <div className="space-y-6">
                {/* Demo banner */}
                {result.is_demo && (
                  <div className="rounded-lg border border-amber-700 bg-amber-950/40 p-3 text-xs text-amber-300">
                    <span className="font-bold">Demo mode</span> — backend not running.{' '}
                    Start with: <code className="font-mono">uvicorn main:app --reload</code>
                  </div>
                )}

                {/* Error state */}
                {result.error && (
                  <div className="rounded-lg border border-rose-700 bg-rose-950/40 p-4 flex gap-3">
                    <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
                    <p className="text-sm text-rose-300">{result.error}</p>
                  </div>
                )}

                {/* Main prediction card */}
                {result.modulation && (
                  <>
                    <div className="rounded-xl border border-border bg-gradient-to-br from-primary/10 to-accent/10 p-8">
                      <p className="text-sm text-muted-foreground mb-2 uppercase tracking-wide">Predicted Modulation</p>
                      <h2 className="text-5xl font-bold text-primary mb-4">{result.modulation}</h2>

                      <div className="space-y-4">
                        {/* Confidence bar */}
                        <div>
                          <div className="flex items-center justify-between mb-2">
                            <p className="text-sm font-medium text-foreground">Confidence</p>
                            <span className={`text-2xl font-bold ${confidenceColor(result.confidence)}`}>
                              {(result.confidence * 100).toFixed(2)}%
                            </span>
                          </div>
                          <div className="w-full h-3 rounded-full bg-secondary overflow-hidden">
                            <div
                              className="h-full bg-gradient-to-r from-primary to-accent transition-all"
                              style={{ width: `${result.confidence * 100}%` }}
                            />
                          </div>
                        </div>

                        {/* SNR */}
                        {result.snr_estimate !== null && (
                          <div>
                            <p className="text-sm font-medium text-foreground mb-1">SNR Estimate</p>
                            <p className="text-2xl font-bold text-accent">{result.snr_estimate.toFixed(2)} dB</p>
                          </div>
                        )}

                        {/* Windows */}
                        {result.num_windows > 0 && (
                          <div>
                            <p className="text-sm font-medium text-foreground mb-1">Windows Processed</p>
                            <p className="text-lg font-semibold text-muted-foreground">{result.num_windows}</p>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Full probability distribution — all 11 classes */}
                    <div className="rounded-lg border border-border bg-card p-6">
                      <h4 className="font-semibold text-foreground mb-4">
                        Probability Distribution — All 11 Classes
                      </h4>
                      <div className="space-y-3">
                        {sortedProbs.map(([cls, prob]) => (
                          <div key={cls}>
                            <div className="flex items-center justify-between mb-1">
                              <span className={`text-sm font-medium ${cls === result.modulation ? 'text-primary font-bold' : 'text-foreground'}`}>
                                {cls}
                              </span>
                              <span className={`text-sm font-semibold ${cls === result.modulation ? 'text-primary' : 'text-muted-foreground'}`}>
                                {(prob * 100).toFixed(2)}%
                              </span>
                            </div>
                            <div className="w-full h-2 rounded-full bg-secondary overflow-hidden">
                              <div
                                className={`h-full rounded-full ${cls === result.modulation ? 'bg-primary' : 'bg-accent/40'}`}
                                style={{ width: `${Math.max(prob * 100, 0.4)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    {/* Actions */}
                    <div className="grid grid-cols-2 gap-4">
                      <button
                        onClick={reset}
                        className="py-2 rounded-lg border border-border text-foreground font-medium hover:bg-secondary transition-colors"
                      >
                        Predict Another
                      </button>
                      <Link
                        href="/test"
                        className="py-2 rounded-lg bg-primary text-primary-foreground font-medium hover:bg-primary/90 transition-colors text-center"
                      >
                        Test All 11 Types
                      </Link>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </main>
  )
}
