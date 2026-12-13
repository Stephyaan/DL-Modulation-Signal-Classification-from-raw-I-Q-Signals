import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';

export async function GET() {
  try {
    // Try to read metrics from backend
    const BACKEND_URL = process.env.BACKEND_URL || 'http://localhost:8000';
    
    try {
      const response = await fetch(`${BACKEND_URL}/api/training-metrics`);
      if (response.ok) {
        const data = await response.json();
        return NextResponse.json(data);
      }
    } catch (error) {
      console.log('[INFO] Backend metrics endpoint not available, trying local file');
    }

    // Fallback: try to read from local metrics file
    const candidatePaths = [
      path.join(process.cwd(), '..', 'backend', 'metrics.json'),
      path.join(process.cwd(), 'backend', 'metrics.json'),
    ];
    const metricsPath = candidatePaths.find(p => fs.existsSync(p));
    
    if (metricsPath && fs.existsSync(metricsPath)) {
      const metricsContent = fs.readFileSync(metricsPath, 'utf-8');
      const metrics = JSON.parse(metricsContent);
      return NextResponse.json(metrics);
    }

    return NextResponse.json(
      { error: 'Metrics not available. Run training script first.' },
      { status: 404 }
    );
  } catch (error) {
    console.error('[ERROR] Metrics API error:', error);
    return NextResponse.json(
      { error: 'Failed to load metrics' },
      { status: 500 }
    );
  }
}
