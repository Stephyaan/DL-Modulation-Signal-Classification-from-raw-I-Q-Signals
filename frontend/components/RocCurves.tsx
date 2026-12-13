'use client';

import React, { useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

interface RocCurveData {
  class_idx: number;
  fpr: number[];
  tpr: number[];
  auc: number;
}

interface RocCurvesProps {
  rocData: RocCurveData[];
  classNames: string[];
}

export function RocCurves({ rocData, classNames }: RocCurvesProps) {
  const [selectedClasses, setSelectedClasses] = useState<Set<number>>(
    new Set(rocData.slice(0, 3).map(d => d.class_idx))
  );

  if (!rocData || rocData.length === 0) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <p className="text-gray-500 dark:text-gray-400">No ROC curve data available</p>
      </div>
    );
  }

  const colors = [
    '#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6',
    '#ec4899', '#14b8a6', '#f97316', '#6366f1', '#06b6d4', '#84cc16'
  ];

  // Prepare data for the chart
  const chartData = [];
  const maxPoints = Math.max(...rocData.map(d => d.fpr.length));

  for (let i = 0; i < maxPoints; i++) {
    const point: any = {};
    rocData.forEach(curve => {
      if (i < curve.fpr.length) {
        const key = `tpr_${curve.class_idx}`;
        point[key] = curve.tpr[i];
        const fprKey = `fpr_${curve.class_idx}`;
        if (!point.fpr) point.fpr = curve.fpr[i];
      }
    });
    chartData.push(point);
  }

  const toggleClass = (classIdx: number) => {
    const newSelected = new Set(selectedClasses);
    if (newSelected.has(classIdx)) {
      newSelected.delete(classIdx);
    } else {
      newSelected.add(classIdx);
    }
    setSelectedClasses(newSelected);
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
      <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">ROC Curves (One-vs-Rest)</h3>

      {/* Class selector */}
      <div className="mb-6 flex flex-wrap gap-2">
        {rocData.map(curve => (
          <button
            key={curve.class_idx}
            onClick={() => toggleClass(curve.class_idx)}
            className={`px-3 py-1 rounded-full text-sm font-medium transition-colors ${
              selectedClasses.has(curve.class_idx)
                ? 'bg-blue-100 dark:bg-blue-900 text-blue-900 dark:text-blue-100 border border-blue-300 dark:border-blue-700'
                : 'bg-gray-100 dark:bg-gray-700 text-gray-700 dark:text-gray-300 border border-gray-300 dark:border-gray-600'
            }`}
          >
            {classNames[curve.class_idx]} (AUC: {curve.auc.toFixed(3)})
          </button>
        ))}
      </div>

      {/* Chart */}
      <ResponsiveContainer width="100%" height={400}>
        <LineChart data={chartData}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="fpr"
            label={{ value: 'False Positive Rate', position: 'insideBottomRight', offset: -10 }}
            type="number"
            domain={[0, 1]}
          />
          <YAxis
            label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft' }}
            domain={[0, 1]}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: '#111827',
              border: '1px solid #374151',
              borderRadius: '0.5rem',
              color: '#f3f4f6'
            }}
          />

          {/* Diagonal reference line */}
          <Line
            type="monotone"
            dataKey="fpr"
            stroke="#9ca3af"
            strokeDasharray="5 5"
            dot={false}
            isAnimationActive={false}
          />

          {/* ROC curves */}
          {rocData.map((curve, idx) => (
            selectedClasses.has(curve.class_idx) && (
              <Line
                key={curve.class_idx}
                type="monotone"
                dataKey={`tpr_${curve.class_idx}`}
                stroke={colors[curve.class_idx % colors.length]}
                dot={false}
                isAnimationActive={false}
                name={classNames[curve.class_idx]}
                strokeWidth={2}
              />
            )
          ))}
        </LineChart>
      </ResponsiveContainer>

      <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
        {rocData
          .filter(curve => selectedClasses.has(curve.class_idx))
          .map(curve => (
            <div
              key={curve.class_idx}
              className="bg-gray-50 dark:bg-gray-700 rounded-lg p-3"
            >
              <p className="text-sm font-medium text-gray-900 dark:text-gray-100">
                {classNames[curve.class_idx]}
              </p>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                AUC: <span className="font-bold">{curve.auc.toFixed(4)}</span>
              </p>
            </div>
          ))}
      </div>
    </div>
  );
}
