'use client';

import React, { useState, useRef } from 'react';
import { Upload, File, X } from 'lucide-react';

interface FileUploadProps {
  onFileSelect: (file: File) => void;
  isLoading: boolean;
}

export function FileUpload({ onFileSelect, isLoading }: FileUploadProps) {
  const [isDragActive, setIsDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDragEnter = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);

    const files = e.dataTransfer.files;
    if (files.length > 0) {
      const file = files[0];
      if (isSupportedFormat(file)) {
        setSelectedFile(file);
        onFileSelect(file);
      } else {
        alert('Unsupported file format. Please upload CSV, NPY, or WAV files.');
      }
    }
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.currentTarget.files;
    if (files && files.length > 0) {
      const file = files[0];
      if (isSupportedFormat(file)) {
        setSelectedFile(file);
        onFileSelect(file);
      } else {
        alert('Unsupported file format. Please upload CSV, NPY, or WAV files.');
      }
    }
  };

  const isSupportedFormat = (file: File): boolean => {
    const supportedExtensions = ['.csv', '.npy', '.wav'];
    const fileName = file.name.toLowerCase();
    return supportedExtensions.some(ext => fileName.endsWith(ext));
  };

  const clearSelection = () => {
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="w-full">
      <div
        onDragEnter={handleDragEnter}
        onDragLeave={handleDragLeave}
        onDragOver={handleDragOver}
        onDrop={handleDrop}
        className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-all ${
          isDragActive
            ? 'border-blue-500 bg-blue-50 dark:bg-blue-950'
            : 'border-gray-300 dark:border-gray-600 bg-gray-50 dark:bg-gray-900 hover:border-gray-400 dark:hover:border-gray-500'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.npy,.wav"
          onChange={handleFileInput}
          className="hidden"
          disabled={isLoading}
        />

        <button
          onClick={() => fileInputRef.current?.click()}
          disabled={isLoading}
          className="inline-block"
        >
          <Upload className="w-12 h-12 mx-auto mb-3 text-gray-400 dark:text-gray-500" />
        </button>

        <p className="text-lg font-semibold text-gray-700 dark:text-gray-300 mb-2">
          {selectedFile ? selectedFile.name : 'Drag and drop your signal file'}
        </p>
        <p className="text-sm text-gray-500 dark:text-gray-400 mb-3">
          or click to browse
        </p>
        <p className="text-xs text-gray-400 dark:text-gray-500">
          Supported formats: CSV (I,Q columns), NPY (numpy array), WAV (audio)
        </p>
      </div>

      {selectedFile && (
        <div className="mt-4 flex items-center justify-between bg-white dark:bg-gray-800 p-3 rounded-lg border border-gray-200 dark:border-gray-700">
          <div className="flex items-center gap-2">
            <File className="w-5 h-5 text-gray-600 dark:text-gray-400" />
            <div className="text-sm">
              <p className="font-medium text-gray-700 dark:text-gray-300">{selectedFile.name}</p>
              <p className="text-xs text-gray-500 dark:text-gray-400">
                {(selectedFile.size / 1024).toFixed(2)} KB
              </p>
            </div>
          </div>
          {!isLoading && (
            <button
              onClick={clearSelection}
              className="p-1 hover:bg-gray-100 dark:hover:bg-gray-700 rounded"
            >
              <X className="w-5 h-5 text-gray-500" />
            </button>
          )}
        </div>
      )}
    </div>
  );
}
