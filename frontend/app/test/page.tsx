'use client'

import { useState, useRef } from 'react'
import { Navbar } from '@/components/Navbar'
import {
  Upload, CheckCircle2, AlertCircle, Radio, BarChart2, Loader2, X, ChevronDown, ChevronUp
} from 'lucide-react'

// ─── Types ───────────────────────────────────────────────────────────────────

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

interface ModEntry {
  name: string
  filename: string
  description: string
  file: File | null
  result: PredictionResult | null
  loading: boolean
  expanded: boolean
}

// ─── Constants ───────────────────────────────────────────────────────────────

const ALL_MODULATIONS: Omit<ModEntry, 'file' | 'result' | 'loading' | 'expanded'>[] = [
  { name: '8PSK',   filename: '8psk_test.csv',   description: '8 phase states — 3 bits per symbol' },
  { name: 'AM-DSB', filename: 'am_dsb_test.csv', description: 'Double-sideband amplitude modulation' },
  { name: 'AM-SSB', filename: 'am_ssb_test.csv', description: 'Single-sideband amplitude modulation' },
  { name: 'BPSK',   filename: 'bpsk_test.csv',   description: 'Binary Phase Shift Keying — 2 phase states' },
  { name: 'CPFSK',  filename: 'cpfsk_test.csv',  description: 'Continuous-phase frequency shift keying' },
  { name: 'GFSK',   filename: 'gfsk_test.csv',   description: 'Gaussian-filtered frequency shift keying' },
  { name: 'PAM4',   filename: 'pam4_test.csv',   description: '4-level pulse amplitude modulation' },
  { name: 'QAM16',  filename: 'qam16_test.csv',  description: '16-point quadrature amplitude constellation' },
  { name: 'QAM64',  filename: 'qam64_test.csv',  description: '64-point quadrature amplitude constellation' },
  { name: 'QPSK',   filename: 'qpsk_test.csv',   description: 'Quadrature Phase Shift Keying — 4 phase states' },
  { name: 'WBFM',   filename: 'wbfm_test.csv',   description: 'Wideband frequency modulation' },
]

const CLASS_NAMES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

// ─── Helpers ─────────────────────────────────────────────────────────────────

function confidenceLabel(c: number) {
  if (c >= 0.85) return { label: 'High', cls: 'text-emerald-400' }
  if (c >= 0.60) return { label: 'Medium', cls: 'text-amber-400' }
  return { label: 'Low', cls: 'text-rose-400' }
}

function MatchBadge({ expected, predicted }: { expected: string; predicted: string | null }) {
  if (!predicted) return null
  return expected === predicted
    ? <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold bg-emerald-900/60 text-emerald-300 border border-emerald-700">
        <CheckCircle2 className="w-3 h-3" /> Match
      </span>
    : <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold bg-amber-900/60 text-amber-300 border border-amber-700">
        <AlertCircle className="w-3 h-3" /> Mismatch
      </span>
}

// ─── ProbabilityBar ──────────────────────────────────────────────────────────

function ProbabilityBar({ label, prob, isTop }: { label: string; prob: number; isTop: boolean }) {
  const pct = (prob * 100).toFixed(2)
  const width = Math.max(prob * 100, 0.4)
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className={`w-14 font-mono text-right shrink-0 ${isTop ? 'text-primary font-bold' : 'text-muted-foreground'}`}>
        {label}
      </span>
      <div className="flex-1 h-2 rounded-full bg-secondary overflow-hidden">
        <div
          className={`h-full rounded-full transition-all ${isTop ? 'bg-primary' : 'bg-accent/50'}`}
          style={{ width: `${width}%` }}
        />
      </div>
      <span className={`w-14 text-right font-semibold ${isTop ? 'text-primary' : 'text-muted-foreground'}`}>
        {pct}%
      </span>
    </div>
  )
}

// ─── ResultPanel ─────────────────────────────────────────────────────────────

function ResultPanel({ entry }: { entry: ModEntry }) {
  const { result, name } = entry
  if (!result) return null

  if (result.error) {
    return (
      <div className="rounded-lg border border-rose-700 bg-rose-950/40 p-4 flex gap-3">
        <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
        <p className="text-sm text-rose-300">{result.error}</p>
      </div>
    )
  }

  if (!result.modulation) return null

  const conf = confidenceLabel(result.confidence)
  const isMatch = result.modulation === name

  const sortedProbs = CLASS_NAMES
    .map(cls => ({ cls, prob: result.probabilities[cls] ?? 0 }))
    .sort((a, b) => b.prob - a.prob)

  return (
    <div className="space-y-4">
      {result.is_demo && (
        <div className="rounded-lg border border-amber-700 bg-amber-950/40 p-3 text-xs text-amber-300">
          <span className="font-bold">Demo mode</span> — backend not running. Start with:{' '}
          <code className="font-mono">uvicorn main:app --reload</code>
        </div>
      )}

      {/* Summary grid */}
      <div className="rounded-xl border border-border bg-secondary/30 p-4 grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
        <div>
          <p className="text-muted-foreground text-xs mb-1">Expected Modulation</p>
          <p className="font-bold text-foreground text-base">{name}</p>
        </div>
        <div>
          <p className="text-muted-foreground text-xs mb-1">Model Prediction</p>
          <p className={`font-bold text-base ${isMatch ? 'text-emerald-400' : 'text-amber-400'}`}>
            {result.modulation}
          </p>
        </div>
        <div>
          <p className="text-muted-foreground text-xs mb-1">Confidence</p>
          <p className={`font-bold text-base ${conf.cls}`}>
            {(result.confidence * 100).toFixed(2)}%
          </p>
          <p className={`text-xs ${conf.cls}`}>{conf.label}</p>
        </div>
        <div className="space-y-1">
          {result.snr_estimate !== null && (
            <div>
              <p className="text-muted-foreground text-xs">SNR Estimate</p>
              <p className="font-semibold text-foreground">{result.snr_estimate.toFixed(2)} dB</p>
            </div>
          )}
          {result.num_windows > 0 && (
            <div>
              <p className="text-muted-foreground text-xs">Windows Processed</p>
              <p className="font-semibold text-foreground">{result.num_windows}</p>
            </div>
          )}
        </div>
      </div>

      {/* Match badge + note */}
      <div className="flex items-center gap-2 flex-wrap">
        <MatchBadge expected={name} predicted={result.modulation} />
        {!isMatch && (
          <span className="text-xs text-muted-foreground">
            Model predicted <strong className="text-amber-400">{result.modulation}</strong> for this {name} signal (not overridden)
          </span>
        )}
      </div>

      {/* Confidence bar */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <p className="text-xs text-muted-foreground uppercase tracking-wide">Confidence</p>
          <span className={`text-xs font-bold ${conf.cls}`}>{(result.confidence * 100).toFixed(2)}%</span>
        </div>
        <div className="w-full h-2.5 rounded-full bg-secondary overflow-hidden">
          <div
            className="h-full rounded-full bg-gradient-to-r from-primary to-accent transition-all"
            style={{ width: `${result.confidence * 100}%` }}
          />
        </div>
      </div>

      {/* Probability distribution */}
      <div className="rounded-xl border border-border bg-card p-4">
        <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide mb-3">
          Probability Distribution — All 11 Classes
        </p>
        <div className="space-y-2">
          {sortedProbs.map(({ cls, prob }) => (
            <ProbabilityBar
              key={cls}
              label={cls}
              prob={prob}
              isTop={cls === result.modulation}
            />
          ))}
        </div>
      </div>
    </div>
  )
}

// ─── ModulationRow ────────────────────────────────────────────────────────────

interface RowProps {
  entry: ModEntry
  onFileSelect: (file: File) => void
  onToggle: () => void
}

function ModulationRow({ entry, onFileSelect, onToggle }: RowProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const { name, description, file, result, loading, expanded } = entry

  const hasResult = !!result && !result.error
  const hasError = !!result?.error
  const isMatch = hasResult && result.modulation === name

  return (
    <div className={`rounded-xl border transition-all ${
      hasError   ? 'border-rose-700/60 bg-rose-950/10' :
      hasResult && !isMatch ? 'border-amber-700/50 bg-amber-950/10' :
      hasResult   ? 'border-emerald-700/50 bg-emerald-950/10' :
      'border-border bg-card'
    }`}>
      {/* Header row */}
      <div className="flex items-center gap-3 p-4">
        {/* Modulation badge */}
        <div className="shrink-0 w-[5.5rem] flex items-center justify-center rounded-lg py-2.5 bg-primary/10 border border-primary/30">
          <span className="text-sm font-bold text-primary">{name}</span>
        </div>

        {/* Description */}
        <div className="flex-1 min-w-0">
          <p className="text-xs text-muted-foreground truncate hidden sm:block">{description}</p>
          {file && (
            <p className="text-xs text-foreground/60 truncate mt-0.5 hidden sm:block">{file.name}</p>
          )}
        </div>

        {/* Status + quick preview */}
        {loading && <Loader2 className="w-5 h-5 text-primary animate-spin shrink-0" />}
        {!loading && hasResult && (
          <div className="shrink-0 text-right hidden md:block">
            <p className={`text-xs font-bold ${isMatch ? 'text-emerald-400' : 'text-amber-400'}`}>
              {result.modulation}
            </p>
            <p className="text-xs text-muted-foreground">{(result.confidence * 100).toFixed(1)}%</p>
          </div>
        )}
        {!loading && hasError && <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />}

        {/* Upload button */}
        <button
          id={`upload-btn-${name.replace(/[^a-z0-9]/gi, '-').toLowerCase()}`}
          onClick={() => inputRef.current?.click()}
          disabled={loading}
          className="shrink-0 inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-primary text-primary-foreground text-xs font-semibold hover:bg-primary/90 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
        >
          <Upload className="w-3.5 h-3.5" />
          {file ? 'Change CSV' : 'Upload CSV'}
        </button>

        {/* Expand toggle */}
        {result && (
          <button
            onClick={onToggle}
            className="shrink-0 p-2 rounded-lg hover:bg-secondary transition-colors text-muted-foreground"
            aria-label={expanded ? 'Collapse' : 'Expand'}
          >
            {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        )}

        <input
          ref={inputRef}
          type="file"
          accept=".csv"
          className="hidden"
          id={`file-input-${name.replace(/[^a-z0-9]/gi, '-').toLowerCase()}`}
          onChange={e => {
            if (e.target.files?.[0]) onFileSelect(e.target.files[0])
            e.target.value = ''
          }}
        />
      </div>

      {/* Expanded results */}
      {expanded && result && (
        <div className="px-4 pb-4 border-t border-border/50 pt-4">
          <ResultPanel entry={entry} />
        </div>
      )}
    </div>
  )
}

// ─── Page ─────────────────────────────────────────────────────────────────────

export default function TestPage() {
  const [entries, setEntries] = useState<ModEntry[]>(
    ALL_MODULATIONS.map(m => ({ ...m, file: null, result: null, loading: false, expanded: false }))
  )

  const update = (index: number, patch: Partial<ModEntry>) =>
    setEntries(prev => prev.map((e, i) => (i === index ? { ...e, ...patch } : e)))

  const handleFile = async (index: number, file: File) => {
    update(index, { file, loading: true, result: null, expanded: false })

    try {
      const fd = new FormData()
      fd.append('file', file)

      const res = await fetch('/api/predict', { method: 'POST', body: fd })
      const data: PredictionResult = await res.json()

      // Ensure all 11 classes present in probabilities (fill missing with 0)
      const probs: Record<string, number> = { ...data.probabilities }
      CLASS_NAMES.forEach(cls => { if (!(cls in probs)) probs[cls] = 0 })

      update(index, { loading: false, result: { ...data, probabilities: probs }, expanded: true })
    } catch (err) {
      update(index, {
        loading: false,
        result: {
          modulation: null,
          confidence: 0,
          probabilities: Object.fromEntries(CLASS_NAMES.map(c => [c, 0])),
          snr_estimate: null,
          num_windows: 0,
          error: err instanceof Error ? err.message : 'Network error contacting /api/predict',
        },
        expanded: true,
      })
    }
  }

  const toggleExpanded = (index: number) =>
    update(index, { expanded: !entries[index].expanded })

  const clearAll = () =>
    setEntries(prev =>
      prev.map(e => ({ ...e, file: null, result: null, loading: false, expanded: false }))
    )

  const tested = entries.filter(e => e.result && !e.result.error).length
  const matched = entries.filter(e => e.result && !e.result.error && e.result.modulation === e.name).length

  return (
    <main className="min-h-screen bg-background">
      <Navbar />

      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-10">

        {/* Page header */}
        <div className="mb-8 flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-primary/10 border border-primary/30 text-primary text-xs font-semibold mb-3">
              <Radio className="w-3.5 h-3.5" />
              Model Test Suite
            </div>
            <h1 className="text-3xl sm:text-4xl font-bold text-foreground">
              Modulation Test Samples
            </h1>
            <p className="text-muted-foreground mt-2 max-w-2xl">
              Upload CSV files for each modulation type and see what{' '}
              <code className="font-mono text-primary text-xs bg-primary/10 px-1 py-0.5 rounded">
                best_model.pt
              </code>{' '}
              actually predicts. Predictions are <strong>never</strong> assumed from filenames.
            </p>
          </div>

          {tested > 0 && (
            <div className="flex gap-5 shrink-0 rounded-xl border border-border bg-card px-5 py-3">
              <div className="text-center">
                <p className="text-2xl font-bold text-foreground">{tested}</p>
                <p className="text-xs text-muted-foreground">Tested</p>
              </div>
              <div className="text-center">
                <p className="text-2xl font-bold text-emerald-400">{matched}</p>
                <p className="text-xs text-muted-foreground">Matched</p>
              </div>
              <div className="text-center">
                <p className="text-2xl font-bold text-amber-400">{tested - matched}</p>
                <p className="text-xs text-muted-foreground">Mismatch</p>
              </div>
            </div>
          )}
        </div>

        {/* Info banner */}
        <div className="mb-6 rounded-xl border border-border bg-secondary/40 p-4 flex gap-3 text-sm">
          <BarChart2 className="w-5 h-5 text-primary shrink-0 mt-0.5" />
          <div className="text-muted-foreground leading-relaxed">
            <strong className="text-foreground">How it works:</strong>{' '}
            Each upload hits{' '}
            <code className="font-mono text-xs bg-primary/10 px-1 rounded">/api/predict</code>{' '}
            → Python FastAPI → <code className="font-mono text-xs bg-primary/10 px-1 rounded">best_model.pt</code>.
            The model returns raw probabilities for all 11 classes.
            CSV must have an <code className="font-mono text-xs bg-primary/10 px-1 rounded">I,Q</code> header with one IQ sample per row.
          </div>
        </div>

        {/* Pre-generated CSV downloads */}
        <div className="mb-6 rounded-xl border border-border bg-card p-4">
          <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wide mb-3">
            Download pre-generated test CSVs (5000 IQ samples each)
          </p>
          <div className="flex flex-wrap gap-2">
            {ALL_MODULATIONS.map(m => (
              <a
                key={m.name}
                href={`/test_samples/${m.filename}`}
                download
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border border-border text-xs text-muted-foreground hover:text-primary hover:border-primary transition-colors"
              >
                <Upload className="w-3 h-3" />
                {m.filename}
              </a>
            ))}
          </div>
        </div>

        {/* Modulation rows */}
        <div className="space-y-3">
          {entries.map((entry, i) => (
            <ModulationRow
              key={entry.name}
              entry={entry}
              onFileSelect={file => handleFile(i, file)}
              onToggle={() => toggleExpanded(i)}
            />
          ))}
        </div>

        {/* Clear all */}
        {tested > 0 && (
          <div className="mt-6 flex justify-end">
            <button
              onClick={clearAll}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-border text-sm text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
            >
              <X className="w-4 h-4" />
              Clear All Results
            </button>
          </div>
        )}

        {/* Legend */}
        <div className="mt-8 rounded-xl border border-border bg-card/50 p-4 text-xs text-muted-foreground">
          <p className="font-semibold text-foreground mb-2">Legend</p>
          <div className="flex flex-wrap gap-4 mb-2">
            <span className="flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4 text-emerald-400" /> Prediction matches expected class
            </span>
            <span className="flex items-center gap-1.5">
              <AlertCircle className="w-4 h-4 text-amber-400" /> Prediction differs from expected class
            </span>
            <span className="flex items-center gap-1.5">
              <Loader2 className="w-4 h-4 text-primary" /> Running inference
            </span>
          </div>
          <p>
            A mismatch is not an error — it means the trained model classified the uploaded signal
            differently from its filename. This is expected behaviour at low SNR or with out-of-distribution data.
            The prediction always comes from <code className="font-mono text-xs bg-primary/10 px-1 rounded">best_model.pt</code>.
          </p>
        </div>

      </div>
    </main>
  )
}
