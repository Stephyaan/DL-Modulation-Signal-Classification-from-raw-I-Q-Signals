'use client';

import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

interface TrainingHistory {
  train_loss: number[];
  train_acc: number[];
  val_loss: number[];
  val_acc: number[];
}

interface TrainingMetricsProps {
  history: TrainingHistory | null;
  testAccuracy?: number;
}

export function TrainingMetrics({ history, testAccuracy }: TrainingMetricsProps) {
  if (!history) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <p className="text-gray-500 dark:text-gray-400">No training history available</p>
      </div>
    );
  }

  // Prepare data for charts
  const chartData = history.train_loss.map((_, idx) => ({
    epoch: idx + 1,
    trainLoss: history.train_loss[idx],
    valLoss: history.val_loss[idx],
    trainAcc: (history.train_acc[idx] * 100).toFixed(2),
    valAcc: (history.val_acc[idx] * 100).toFixed(2)
  }));

  const finalTrainAcc = (history.train_acc[history.train_acc.length - 1] * 100).toFixed(2);
  const finalValAcc = (history.val_acc[history.val_acc.length - 1] * 100).toFixed(2);
  const finalTrainLoss = history.train_loss[history.train_loss.length - 1].toFixed(4);
  const finalValLoss = history.val_loss[history.val_loss.length - 1].toFixed(4);

  return (
    <div className="space-y-6">
      {/* Summary Stats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-blue-50 dark:bg-blue-950 rounded-lg border border-blue-200 dark:border-blue-800 p-4">
          <p className="text-xs font-medium text-blue-600 dark:text-blue-400 mb-1">Training Accuracy</p>
          <p className="text-2xl font-bold text-blue-900 dark:text-blue-100">{finalTrainAcc}%</p>
        </div>
        <div className="bg-green-50 dark:bg-green-950 rounded-lg border border-green-200 dark:border-green-800 p-4">
          <p className="text-xs font-medium text-green-600 dark:text-green-400 mb-1">Validation Accuracy</p>
          <p className="text-2xl font-bold text-green-900 dark:text-green-100">{finalValAcc}%</p>
        </div>
        <div className="bg-purple-50 dark:bg-purple-950 rounded-lg border border-purple-200 dark:border-purple-800 p-4">
          <p className="text-xs font-medium text-purple-600 dark:text-purple-400 mb-1">Training Loss</p>
          <p className="text-2xl font-bold text-purple-900 dark:text-purple-100">{finalTrainLoss}</p>
        </div>
        <div className="bg-orange-50 dark:bg-orange-950 rounded-lg border border-orange-200 dark:border-orange-800 p-4">
          <p className="text-xs font-medium text-orange-600 dark:text-orange-400 mb-1">Validation Loss</p>
          <p className="text-2xl font-bold text-orange-900 dark:text-orange-100">{finalValLoss}</p>
        </div>
      </div>

      {testAccuracy !== undefined && (
        <div className="bg-gradient-to-r from-blue-50 to-cyan-50 dark:from-blue-950 dark:to-cyan-950 rounded-lg border border-blue-200 dark:border-blue-800 p-4">
          <p className="text-sm font-medium text-blue-600 dark:text-blue-400 mb-1">Test Set Accuracy</p>
          <p className="text-3xl font-bold text-blue-900 dark:text-blue-100">{(testAccuracy * 100).toFixed(2)}%</p>
        </div>
      )}

      {/* Loss Chart */}
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">Training & Validation Loss</h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis
              dataKey="epoch"
              label={{ value: 'Epoch', position: 'insideBottomRight', offset: -10 }}
            />
            <YAxis label={{ value: 'Loss', angle: -90, position: 'insideLeft' }} />
            <Tooltip
              contentStyle={{
                backgroundColor: '#111827',
                border: '1px solid #374151',
                borderRadius: '0.5rem',
                color: '#f3f4f6'
              }}
            />
            <Legend />
            <Line
              type="monotone"
              dataKey="trainLoss"
              stroke="#3b82f6"
              dot={false}
              isAnimationActive={false}
              name="Training Loss"
              strokeWidth={2}
            />
            <Line
              type="monotone"
              dataKey="valLoss"
              stroke="#ef4444"
              dot={false}
              isAnimationActive={false}
              name="Validation Loss"
              strokeWidth={2}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Accuracy Chart */}
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">Training & Validation Accuracy</h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis
              dataKey="epoch"
              label={{ value: 'Epoch', position: 'insideBottomRight', offset: -10 }}
            />
            <YAxis
              label={{ value: 'Accuracy (%)', angle: -90, position: 'insideLeft' }}
              domain={[0, 100]}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#111827',
                border: '1px solid #374151',
                borderRadius: '0.5rem',
                color: '#f3f4f6'
              }}
              formatter={(value) => `${value}%`}
            />
            <Legend />
            <Line
              type="monotone"
              dataKey="trainAcc"
              stroke="#10b981"
              dot={false}
              isAnimationActive={false}
              name="Training Accuracy"
              strokeWidth={2}
            />
            <Line
              type="monotone"
              dataKey="valAcc"
              stroke="#06b6d4"
              dot={false}
              isAnimationActive={false}
              name="Validation Accuracy"
              strokeWidth={2}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
