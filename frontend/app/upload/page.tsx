'use client'

import { useState } from 'react'
import Link from 'next/link'
import { Navbar } from '@/components/Navbar'
import { Upload, CheckCircle, AlertCircle, FileJson, Trash2, Check, Info } from 'lucide-react'

interface UploadedFile {
  name: string
  size: number
  uploadedAt: string
  type: 'csv' | 'npy' | 'wav'
  columns?: string[]
}

const MODULATION_CLASSES = [
  { name: 'AM-DSB', checked: false },
  { name: 'AM-SSB', checked: false },
  { name: 'BPSK', checked: true },
  { name: 'QPSK', checked: true },
  { name: '8PSK', checked: false },
  { name: 'QAM16', checked: false },
  { name: 'QAM64', checked: false },
  { name: 'CPFSK', checked: false },
  { name: 'GFSK', checked: false },
  { name: 'PAM4', checked: false },
  { name: 'WBFM', checked: false },
]

export default function UploadPage() {
  const [uploadedFile, setUploadedFile] = useState<UploadedFile | null>(null)
  const [dragActive, setDragActive] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [modulationClasses, setModulationClasses] = useState(MODULATION_CLASSES)
  const [error, setError] = useState<string | null>(null)

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const isValidFileType = (fileName: string): 'csv' | 'npy' | 'wav' | null => {
    if (fileName.endsWith('.csv')) return 'csv'
    if (fileName.endsWith('.npy')) return 'npy'
    if (fileName.endsWith('.wav')) return 'wav'
    return null
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)

    const newFiles = Array.from(e.dataTransfer.files)
    if (newFiles.length > 0) {
      processFile(newFiles[0])
    }
  }

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0])
    }
  }

  const processFile = (file: File) => {
    setError(null)
    const fileType = isValidFileType(file.name)

    if (!fileType) {
      setError('Please upload a CSV, NPY, or WAV file')
      return
    }

    if (file.size > 500 * 1024 * 1024) {
      setError('File size exceeds 500MB limit')
      return
    }

    // Parse CSV to get columns
    if (fileType === 'csv') {
      const reader = new FileReader()
      reader.onload = (e) => {
        const text = e.target?.result as string
        const firstLine = text.split('\n')[0]
        const columns = firstLine.split(',').map(col => col.trim())
        
        // Validate I/Q columns
        const hasIQ = columns.some(col => col.toLowerCase().includes('i')) &&
                      columns.some(col => col.toLowerCase().includes('q'))
        
        if (!hasIQ) {
          setError('CSV must contain "I" and "Q" columns for IQ samples')
          return
        }

        const newUploadedFile: UploadedFile = {
          name: file.name,
          size: file.size,
          uploadedAt: new Date().toLocaleString(),
          type: fileType,
          columns: columns
        }
        setUploadedFile(newUploadedFile)
        simulateUploadProgress()
      }
      reader.readAsText(file)
    } else {
      // For NPY and WAV files, just validate and process
      const newUploadedFile: UploadedFile = {
        name: file.name,
        size: file.size,
        uploadedAt: new Date().toLocaleString(),
        type: fileType
      }
      setUploadedFile(newUploadedFile)
      simulateUploadProgress()
    }
  }

  const simulateUploadProgress = () => {
    let progress = 0
    const interval = setInterval(() => {
      progress += Math.random() * 30
      if (progress > 100) {
        progress = 100
        clearInterval(interval)
      }
      setUploadProgress(progress)
    }, 200)
  }

  const removeFile = () => {
    setUploadedFile(null)
    setUploadProgress(0)
    setError(null)
  }

  const formatFileSize = (bytes: number) => {
    if (bytes === 0) return '0 Bytes'
    const k = 1024
    const sizes = ['Bytes', 'KB', 'MB', 'GB']
    const i = Math.floor(Math.log(bytes) / Math.log(k))
    return Math.round((bytes / Math.pow(k, i)) * 100) / 100 + ' ' + sizes[i]
  }

  const toggleModulationClass = (index: number) => {
    const updated = [...modulationClasses]
    updated[index].checked = !updated[index].checked
    setModulationClasses(updated)
  }

  const selectedClasses = modulationClasses.filter((m) => m.checked)

  return (
    <main className="min-h-screen bg-background">
      <Navbar />

      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="mb-8">
          <h1 className="text-4xl font-bold text-foreground mb-2">Upload Signal Dataset</h1>
          <p className="text-lg text-muted-foreground">Import your signal data in CSV, NumPy, or WAV format</p>
        </div>

        <div className="space-y-8">
          {/* Upload Section */}
          <div>
            {/* Drop Zone */}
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
              <Upload className="w-12 h-12 text-muted-foreground mx-auto mb-4" />
              <h3 className="text-lg font-semibold text-foreground mb-2">
                Drop signal file here or click to select
              </h3>
              <p className="text-sm text-muted-foreground mb-6">
                CSV (with I/Q columns), NumPy (.npy), or WAV audio format
              </p>
              <input
                type="file"
                onChange={handleChange}
                className="hidden"
                id="file-input"
                accept=".csv,.npy,.wav"
              />
              <label
                htmlFor="file-input"
                className="inline-flex items-center justify-center px-6 py-2 rounded-lg bg-primary text-primary-foreground font-medium cursor-pointer hover:bg-primary/90 transition-colors"
              >
                Select File
              </label>
            </div>

            {/* Error Message */}
            {error && (
              <div className="mt-4 rounded-lg border border-red-200 bg-red-50 dark:bg-red-950 dark:border-red-800 p-4 flex gap-3">
                <AlertCircle className="w-5 h-5 text-red-600 dark:text-red-400 flex-shrink-0 mt-0.5" />
                <div>
                  <p className="font-medium text-red-900 dark:text-red-100">{error}</p>
                </div>
              </div>
            )}

            {/* File Upload Status */}
            {uploadedFile && (
              <div className="mt-8 rounded-lg border border-border bg-card p-6">
                <div className="flex items-start justify-between mb-6">
                  <div className="flex-1">
                    {uploadProgress === 100 ? (
                      <p className="text-sm text-green-600 dark:text-green-400 font-medium flex items-center gap-2 mb-2">
                        <CheckCircle className="w-4 h-4" />
                        Signal File Loaded Successfully
                      </p>
                    ) : (
                      <p className="text-sm text-blue-600 dark:text-blue-400 font-medium flex items-center gap-2 mb-2">
                        <CheckCircle className="w-4 h-4" />
                        Processing...
                      </p>
                    )}
                    <p className="text-xl font-semibold text-foreground">{uploadedFile.name}</p>
                    <p className="text-sm text-muted-foreground mt-2">
                      Format: <span className="font-medium">{uploadedFile.type.toUpperCase()}</span> • {formatFileSize(uploadedFile.size)}
                    </p>
                    {uploadedFile.columns && (
                      <p className="text-sm text-muted-foreground mt-1">
                        Columns: {uploadedFile.columns.join(', ')}
                      </p>
                    )}
                  </div>
                  <button
                    onClick={removeFile}
                    className="p-2 text-muted-foreground hover:text-destructive transition-colors flex-shrink-0"
                  >
                    <Trash2 className="w-5 h-5" />
                  </button>
                </div>

                {uploadProgress < 100 && (
                  <div className="mb-4">
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-xs font-medium text-muted-foreground">Upload Progress</span>
                      <span className="text-xs text-muted-foreground">{Math.round(uploadProgress)}%</span>
                    </div>
                    <div className="w-full h-2 rounded-full bg-border overflow-hidden">
                      <div
                        className="h-full bg-primary transition-all"
                        style={{ width: `${uploadProgress}%` }}
                      ></div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Modulation Classes Selection */}
          {uploadedFile && uploadProgress === 100 && (
            <div className="rounded-lg border border-border bg-card p-8">
              <h2 className="text-2xl font-bold text-foreground mb-6">Available Modulation Classes</h2>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
                {modulationClasses.map((modClass, index) => (
                  <button
                    key={modClass.name}
                    onClick={() => toggleModulationClass(index)}
                    className={`flex items-center gap-3 p-4 rounded-lg border-2 transition-all ${
                      modClass.checked
                        ? 'border-primary bg-primary/10'
                        : 'border-border bg-secondary hover:border-primary'
                    }`}
                  >
                    <div
                      className={`w-5 h-5 rounded border-2 flex items-center justify-center transition-all ${
                        modClass.checked
                          ? 'border-primary bg-primary'
                          : 'border-border'
                      }`}
                    >
                      {modClass.checked && <Check className="w-3 h-3 text-white" />}
                    </div>
                    <span className={`font-medium ${modClass.checked ? 'text-foreground' : 'text-muted-foreground'}`}>
                      {modClass.name}
                    </span>
                  </button>
                ))}
              </div>

              <div className="flex gap-4">
                <button
                  onClick={removeFile}
                  className="flex-1 px-6 py-3 rounded-lg border border-border text-foreground font-medium hover:bg-secondary transition-colors"
                >
                  Upload Different File
                </button>
                <Link
                  href="/training"
                  className="flex-1 px-6 py-3 rounded-lg bg-primary text-primary-foreground font-medium hover:bg-primary/90 transition-colors text-center"
                >
                  Continue to Preprocessing
                </Link>
              </div>
            </div>
          )}

          {/* File Requirements Info */}
          {!uploadedFile && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Supported Formats */}
              <div className="rounded-lg border border-border bg-card p-6">
                <h4 className="font-semibold text-foreground mb-4 flex items-center gap-2">
                  <Info className="w-5 h-5 text-primary" />
                  Supported Formats
                </h4>
                <div className="space-y-4">
                  <div>
                    <p className="font-medium text-foreground">CSV Format</p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Comma-separated values with I and Q columns representing IQ samples
                    </p>
                  </div>
                  <div>
                    <p className="font-medium text-foreground">NumPy (.npy)</p>
                    <p className="text-xs text-muted-foreground mt-1">
                      NumPy array format with shape (N, 2) for IQ samples
                    </p>
                  </div>
                  <div>
                    <p className="font-medium text-foreground">WAV Audio</p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Audio file format that will be processed as signal data
                    </p>
                  </div>
                </div>
              </div>

              {/* Requirements */}
              <div className="rounded-lg border border-border bg-card p-6">
                <h4 className="font-semibold text-foreground mb-4">Requirements</h4>
                <ul className="space-y-2 text-sm text-muted-foreground">
                  <li className="flex gap-2">
                    <span className="text-primary font-bold">•</span>
                    <span>File size limit: 500MB</span>
                  </li>
                  <li className="flex gap-2">
                    <span className="text-primary font-bold">•</span>
                    <span>CSV: I and Q columns required</span>
                  </li>
                  <li className="flex gap-2">
                    <span className="text-primary font-bold">•</span>
                    <span>Complex IQ or labeled signal data</span>
                  </li>
                  <li className="flex gap-2">
                    <span className="text-primary font-bold">•</span>
                    <span>Minimum 100 samples recommended</span>
                  </li>
                  <li className="flex gap-2">
                    <span className="text-primary font-bold">•</span>
                    <span>Consistent sampling rate</span>
                  </li>
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>
    </main>
  )
}
