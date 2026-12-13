'use client';

import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell } from 'recharts';
import { AlertCircle, CheckCircle2, Radio } from 'lucide-react';

interface PredictionResult {
  modulation: string | null;
  confidence: number;
  probabilities: Record<string, number>;
  snr_estimate: number | null;
  num_windows: number;
  error: string | null;
  is_demo?: boolean;
  demo_note?: string;
}

interface PredictionCardProps {
  result: PredictionResult | null;
  isLoading: boolean;
}

export function PredictionCard({ result, isLoading }: PredictionCardProps) {
  if (!result && !isLoading) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <p className="text-gray-500 dark:text-gray-400 text-center">
          Upload a signal file to get predictions
        </p>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <div className="animate-pulse flex gap-3">
          <div className="rounded-full w-4 h-4 bg-blue-500"></div>
          <div className="flex-1 space-y-2">
            <div className="h-2 bg-gray-300 dark:bg-gray-600 rounded w-3/4"></div>
            <div className="h-2 bg-gray-300 dark:bg-gray-600 rounded w-1/2"></div>
          </div>
        </div>
        <p className="text-sm text-gray-500 dark:text-gray-400 mt-3">Processing signal...</p>
      </div>
    );
  }

  if (result?.error) {
    return (
      <div className="bg-red-50 dark:bg-red-950 rounded-lg border border-red-200 dark:border-red-800 p-6">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-6 h-6 text-red-600 dark:text-red-400 flex-shrink-0 mt-0.5" />
          <div>
            <h3 className="font-semibold text-red-900 dark:text-red-200">Prediction Error</h3>
            <p className="text-sm text-red-700 dark:text-red-300 mt-1">{result.error}</p>
          </div>
        </div>
      </div>
    );
  }

  if (!result || !result.modulation) {
    return null;
  }

  const confidencePercentage = (result.confidence * 100).toFixed(1);
  const chartData = Object.entries(result.probabilities)
    .map(([modulation, prob]) => ({
      modulation,
      probability: parseFloat((prob * 100).toFixed(1))
    }))
    .sort((a, b) => b.probability - a.probability);

  const colors = [
    '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
    '#ec4899', '#14b8a6', '#f97316', '#6366f1', '#06b6d4', '#84cc16'
  ];

  return (
    <div className="space-y-6">
      {/* Demo Mode Banner */}
      {result.is_demo && (
        <div className="bg-amber-50 dark:bg-amber-950 rounded-lg border border-amber-200 dark:border-amber-800 p-4 flex items-start gap-3">
          <div className="text-amber-700 dark:text-amber-200 flex-1">
            <p className="text-sm font-semibold mb-1">Demo Mode Active</p>
            <p className="text-xs">This is a simulated prediction. Start the Python backend to get real predictions from actual signal samples.</p>
            {result.demo_note && <p className="text-xs mt-2 opacity-75">{result.demo_note}</p>}
          </div>
        </div>
      )}

      {/* Main Result Card */}
      <div className={`rounded-lg border p-8 ${result.is_demo ? 'bg-gradient-to-br from-blue-50 to-blue-100 dark:from-blue-950/50 dark:to-blue-900/50 border-blue-200 dark:border-blue-800/50' : 'bg-gradient-to-br from-blue-50 to-blue-100 dark:from-blue-950 dark:to-blue-900 border-blue-200 dark:border-blue-800'}`}>
        <div className="flex items-start justify-between">
          <div>
            <p className="text-sm font-medium text-blue-600 dark:text-blue-400 mb-2">{result.is_demo ? 'Demo Prediction' : 'Detected Modulation'}</p>
            <h2 className="text-4xl font-bold text-blue-900 dark:text-blue-100 mb-4">{result.modulation}</h2>
            
            <div className="space-y-2">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm font-medium text-blue-800 dark:text-blue-300">Confidence</span>
                  <span className="text-lg font-bold text-blue-900 dark:text-blue-100">{confidencePercentage}%</span>
                </div>
                <div className="w-full bg-blue-200 dark:bg-blue-800 rounded-full h-3">
                  <div
                    className="bg-gradient-to-r from-blue-500 to-blue-600 h-3 rounded-full transition-all"
                    style={{ width: `${result.confidence * 100}%` }}
                  ></div>
                </div>
              </div>
              
              {result.snr_estimate !== null && (
                <p className="text-sm text-blue-700 dark:text-blue-300 mt-4">
                  <span className="font-medium">SNR Estimate:</span> {result.snr_estimate.toFixed(2)} dB
                </p>
              )}
              {result.num_windows && (
                <p className="text-sm text-blue-700 dark:text-blue-300">
                  <span className="font-medium">Windows Processed:</span> {result.num_windows}
                </p>
              )}
            </div>
          </div>
          <div className="flex-shrink-0">
            <Radio className="w-16 h-16 text-blue-600 dark:text-blue-400 opacity-30" />
          </div>
        </div>
      </div>

      {/* Confidence Distribution Chart */}
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">Class Probabilities</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="modulation" angle={-45} textAnchor="end" height={100} />
            <YAxis label={{ value: 'Probability (%)', angle: -90, position: 'insideLeft' }} />
            <Tooltip 
              formatter={(value) => `${value.toFixed(2)}%`}
              contentStyle={{ 
                backgroundColor: '#111827',
                border: '1px solid #374151',
                borderRadius: '0.5rem',
                color: '#f3f4f6'
              }}
            />
            <Bar dataKey="probability" fill="#3b82f6" radius={[4, 4, 0, 0]}>
              {chartData.map((entry, index) => (
                <Cell 
                  key={`cell-${index}`} 
                  fill={entry.modulation === result.modulation ? '#10b981' : colors[index % colors.length]}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Top 5 Predictions */}
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">Top Predictions</h3>
        <div className="space-y-3">
          {chartData.slice(0, 5).map((item, index) => (
            <div key={item.modulation} className="flex items-center gap-3">
              <div className="flex-shrink-0 w-6 h-6 rounded-full bg-gray-200 dark:bg-gray-700 flex items-center justify-center">
                <span className="text-sm font-bold text-gray-700 dark:text-gray-300">{index + 1}</span>
              </div>
              <div className="flex-1">
                <div className="flex justify-between items-center mb-1">
                  <span className="font-medium text-gray-800 dark:text-gray-200">{item.modulation}</span>
                  <span className="text-sm font-semibold text-gray-700 dark:text-gray-300">{item.probability.toFixed(2)}%</span>
                </div>
                <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
                  <div
                    className="bg-blue-500 h-2 rounded-full transition-all"
                    style={{ width: `${item.probability}%` }}
                  ></div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
