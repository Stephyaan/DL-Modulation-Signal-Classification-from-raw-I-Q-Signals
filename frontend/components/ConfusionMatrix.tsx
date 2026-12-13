'use client';

import React from 'react';

interface ConfusionMatrixProps {
  matrix: number[][];
  classNames: string[];
  title?: string;
}

export function ConfusionMatrix({ matrix, classNames, title = 'Confusion Matrix' }: ConfusionMatrixProps) {
  if (!matrix || matrix.length === 0) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
        <p className="text-gray-500 dark:text-gray-400">No confusion matrix data available</p>
      </div>
    );
  }

  // Normalize matrix for color mapping
  const maxValue = Math.max(...matrix.flat());
  
  // Create cell grid
  const cellSize = 50;
  const labelWidth = 120;
  const labelHeight = 30;

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 p-6">
      <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100 mb-4">{title}</h3>
      
      <div className="overflow-x-auto">
        <svg
          width={labelWidth + classNames.length * cellSize + 40}
          height={labelHeight + classNames.length * cellSize + 40}
          className="mx-auto"
        >
          {/* Title */}
          <text
            x={labelWidth + (classNames.length * cellSize) / 2}
            y={20}
            textAnchor="middle"
            className="text-xs font-medium fill-gray-700 dark:fill-gray-300"
          >
            Predicted
          </text>

          {/* Y-axis label */}
          <text
            x={15}
            y={labelHeight + (classNames.length * cellSize) / 2}
            textAnchor="middle"
            className="text-xs font-medium fill-gray-700 dark:fill-gray-300"
            transform={`rotate(-90, 15, ${labelHeight + (classNames.length * cellSize) / 2})`}
          >
            Actual
          </text>

          {/* Column headers (predicted classes) */}
          {classNames.map((className, colIdx) => (
            <text
              key={`col-${colIdx}`}
              x={labelWidth + colIdx * cellSize + cellSize / 2}
              y={labelHeight - 10}
              textAnchor="middle"
              className="text-xs fill-gray-600 dark:fill-gray-400"
            >
              {className}
            </text>
          ))}

          {/* Row headers (actual classes) and matrix cells */}
          {matrix.map((row, rowIdx) => (
            <React.Fragment key={`row-${rowIdx}`}>
              {/* Row label */}
              <text
                x={labelWidth - 10}
                y={labelHeight + rowIdx * cellSize + cellSize / 2 + 4}
                textAnchor="end"
                className="text-xs fill-gray-600 dark:fill-gray-400"
              >
                {classNames[rowIdx]}
              </text>

              {/* Cells */}
              {row.map((value, colIdx) => {
                const normalized = value / maxValue;
                const hue = normalized > 0.7 ? 120 : normalized > 0.4 ? 40 : 0; // Green to yellow to red
                const saturation = normalized * 100;
                const lightness = 100 - normalized * 50;
                
                return (
                  <g key={`cell-${rowIdx}-${colIdx}`}>
                    <rect
                      x={labelWidth + colIdx * cellSize + 2}
                      y={labelHeight + rowIdx * cellSize + 2}
                      width={cellSize - 4}
                      height={cellSize - 4}
                      fill={`hsl(${hue}, ${saturation}%, ${lightness}%)`}
                      stroke="#e5e7eb"
                      strokeWidth="1"
                      rx="2"
                    />
                    <text
                      x={labelWidth + colIdx * cellSize + cellSize / 2}
                      y={labelHeight + rowIdx * cellSize + cellSize / 2 + 4}
                      textAnchor="middle"
                      className={`text-xs font-bold ${
                        normalized > 0.5 ? 'fill-white' : 'fill-gray-900 dark:fill-gray-900'
                      }`}
                    >
                      {value}
                    </text>
                  </g>
                );
              })}
            </React.Fragment>
          ))}
        </svg>
      </div>

      <div className="mt-6 text-xs text-gray-500 dark:text-gray-400">
        <p>Diagonal elements represent correct predictions. Off-diagonal elements show misclassifications.</p>
      </div>
    </div>
  );
}
