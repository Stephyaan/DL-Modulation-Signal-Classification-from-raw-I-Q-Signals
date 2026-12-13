import { NextRequest, NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_URL || 'http://localhost:8000';
// Matches the 11-class label mapping in backend/config/label_config.py (alphabetical)
const CLASS_NAMES = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM'];

// Demo prediction when backend is unavailable
function generateDemoPrediction() {
  // Pick a random modulation type
  const randomIdx = Math.floor(Math.random() * CLASS_NAMES.length);
  const predicted = CLASS_NAMES[randomIdx];
  
  // Generate realistic probabilities
  const probabilities: Record<string, number> = {};
  const confidences: number[] = [];
  
  CLASS_NAMES.forEach((className, idx) => {
    if (idx === randomIdx) {
      // Predicted class gets highest confidence (70-95%)
      probabilities[className] = 0.70 + Math.random() * 0.25;
    } else {
      // Other classes get lower confidence
      probabilities[className] = Math.random() * 0.15;
    }
    confidences.push(probabilities[className]);
  });
  
  // Normalize probabilities
  const sum = Object.values(probabilities).reduce((a, b) => a + b, 0);
  Object.keys(probabilities).forEach(key => {
    probabilities[key] = probabilities[key] / sum;
  });
  
  const confidence = Math.round(probabilities[predicted] * 100);
  
  return {
    modulation: predicted,
    confidence,
    probabilities,
    snr_estimate: Math.round((Math.random() * 50 - 20) * 10) / 10,
    num_windows: Math.floor(Math.random() * 20 + 5),
    error: null,
    is_demo: true
  };
}

export async function POST(request: NextRequest) {
  try {
    const formData = await request.formData();
    const file = formData.get('file') as File;

    if (!file) {
      return NextResponse.json(
        { error: 'No file provided' },
        { status: 400 }
      );
    }

    // Try to connect to Python backend first
    try {
      const backendFormData = new FormData();
      backendFormData.append('file', file);

      const response = await fetch(`${BACKEND_URL}/api/predict`, {
        method: 'POST',
        body: backendFormData,
        signal: AbortSignal.timeout(5000), // 5 second timeout
      });

      if (response.ok) {
        const data = await response.json();
        return NextResponse.json(data, {
          status: response.status,
          headers: {
            'Access-Control-Allow-Origin': '*',
          }
        });
      }
    } catch (backendError) {
      console.log('[INFO] Backend not available, using demo mode');
    }

    // Fallback: Use demo prediction
    const demoPrediction = generateDemoPrediction();
    return NextResponse.json(
      {
        ...demoPrediction,
        demo_note: 'Demo prediction (backend not running). To use actual predictions, start the backend with: uvicorn main:app --reload'
      },
      { status: 200 }
    );
  } catch (error) {
    console.error('[ERROR] Prediction API error:', error);
    return NextResponse.json(
      {
        modulation: null,
        confidence: 0,
        probabilities: {},
        snr_estimate: null,
        num_windows: 0,
        error: `Error processing file: ${error instanceof Error ? error.message : 'Unknown error'}`
      },
      { status: 500 }
    );
  }
}
