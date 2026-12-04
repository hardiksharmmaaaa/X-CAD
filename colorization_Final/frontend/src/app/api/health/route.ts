import { NextResponse } from 'next/server'

const API_BASE = process.env.API_BASE_URL || 'http://127.0.0.1:8000'

export async function GET() {
  try {
    const response = await fetch(`${API_BASE}/health`, {
      cache: 'no-store',
      headers: {
        'Content-Type': 'application/json',
      },
    })

    if (!response.ok) {
      return NextResponse.json(
        { status: 'unhealthy', device: 'unknown' },
        { status: response.status }
      )
    }

    const data = await response.json()
    return NextResponse.json(data)
  } catch (error) {
    return NextResponse.json(
      { status: 'error', device: 'unknown', error: 'Failed to connect to backend' },
      { status: 503 }
    )
  }
}