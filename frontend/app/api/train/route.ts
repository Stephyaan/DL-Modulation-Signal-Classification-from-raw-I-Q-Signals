import { NextRequest, NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_URL || 'http://localhost:8000';

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const { config } = body;

    if (!config) {
      return NextResponse.json(
        { error: 'Training configuration required' },
        { status: 400 }
      );
    }

    try {
      const response = await fetch(`${BACKEND_URL}/api/train`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(config),
        signal: AbortSignal.timeout(600000), // 10 minute timeout for training
      });

      if (response.ok) {
        const data = await response.json();
        return NextResponse.json(data, { status: response.status });
      } else {
        const errorData = await response.json().catch(() => ({}));
        return NextResponse.json(
          { error: errorData.error || 'Training failed' },
          { status: response.status }
        );
      }
    } catch (backendError) {
      console.error('[ERROR] Backend training request failed:', backendError);
      return NextResponse.json(
        { error: 'Backend not available. Please ensure the Python backend is running.' },
        { status: 503 }
      );
    }
  } catch (error) {
    console.error('[ERROR] Training API error:', error);
    return NextResponse.json(
      { error: `Training request failed: ${error instanceof Error ? error.message : 'Unknown error'}` },
      { status: 500 }
    );
  }
}

export async function GET() {
  try {
    // Check dataset status
    const response = await fetch(`${BACKEND_URL}/api/dataset-status`, {
      signal: AbortSignal.timeout(5000),
    });

    if (response.ok) {
      const data = await response.json();
      return NextResponse.json(data);
    }
  } catch (error) {
    console.log('[INFO] Dataset status check failed');
  }

  // Return default status if backend unavailable
  return NextResponse.json({
    radioml_available: false,
    dataset_path: 'backend/data/radioml/RML2016.10a_dict.pkl',
    fallback_available: true,
    message: 'Backend not available'
  });
}
