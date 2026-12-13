import { NextResponse } from 'next/server';

const BACKEND_URL = process.env.BACKEND_URL || 'http://localhost:8000';

export async function GET() {
  try {
    const response = await fetch(`${BACKEND_URL}/api/model-info`);
    const data = await response.json();
    return NextResponse.json(data);
  } catch (error) {
    console.error('[ERROR] Model info API error:', error);
    return NextResponse.json(
      {
        model_name: 'ModulationCNN',
        num_classes: 11,
        input_shape: [128, 2],
        classes: [
          'BPSK', 'QPSK', '8PSK', 'BFSK', 'CPFSK',
          'PAM4', '16QAM', '64QAM', 'GFSK', 'AM-SSB-SC', 'AM-DSB-WC'
        ],
        snr_range: [-20, 30],
        error: 'Backend not available'
      },
      { status: 503 }
    );
  }
}
