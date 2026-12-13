import { NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_URL || 'http://localhost:8000';

export async function GET() {
  try {
    // Try to get dataset status from backend
    const response = await fetch(`${BACKEND_URL}/api/dataset-status`, {
      signal: AbortSignal.timeout(5000),
    });

    if (response.ok) {
      const data = await response.json();
      return NextResponse.json(data);
    }
  } catch (error) {
    console.log('[INFO] Backend dataset status unavailable');
  }

  // Return default status
  return NextResponse.json(
    {
      radioml_available: false,
      dataset_path: 'backend/data/radioml/RML2016.10a_dict.pkl',
      fallback_available: true,
      message: 'Backend not responding - returning default status',
      error: 'Backend connection failed'
    },
    { status: 503 }
  );
}
