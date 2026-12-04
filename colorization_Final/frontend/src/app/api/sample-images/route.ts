import { NextResponse } from 'next/server'

const API_BASE = process.env.API_BASE_URL || 'http://127.0.0.1:8000'

export async function GET() {
  try {
    const response = await fetch(`${API_BASE}/sample-images`, {
      cache: 'no-store',
      headers: {
        'Content-Type': 'application/json',
      },
    })

    if (!response.ok) {
      return NextResponse.json(
        { ct: [], xray: [] },
        { status: response.status }
      )
    }

    const data = await response.json()
    for (const group of ['ct', 'xray']) {
      data[group] = (data[group] || []).map((sample: { image: string; mask?: string }) => ({
        ...sample,
        image: `${(process.env.NEXT_PUBLIC_API_URL || '/api').replace(/\/$/, '')}${sample.image}`,
        mask: sample.mask ? `${(process.env.NEXT_PUBLIC_API_URL || '/api').replace(/\/$/, '')}${sample.mask}` : undefined,
      }))
    }
    return NextResponse.json(data)
  } catch (error) {
    return NextResponse.json(
      { ct: [], xray: [], error: 'Failed to connect to backend' },
      { status: 503 }
    )
  }
}
