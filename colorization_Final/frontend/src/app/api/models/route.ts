import { NextResponse } from 'next/server'

const API_BASE = process.env.API_BASE_URL || 'http://127.0.0.1:8000'

export async function GET() {
  try {
    const response = await fetch(`${API_BASE}/models`, {
      cache: 'no-store',
      headers: {
        'Content-Type': 'application/json',
      },
    })

    if (!response.ok) {
      return NextResponse.json(
        { models: {}, default: 'pretrained' },
        { status: response.status }
      )
    }

    const data = await response.json()
    return NextResponse.json(data)
  } catch (error) {
    return NextResponse.json(
      { models: {}, default: 'pretrained', error: 'Failed to connect to backend' },
      { status: 503 }
    )
  }
}