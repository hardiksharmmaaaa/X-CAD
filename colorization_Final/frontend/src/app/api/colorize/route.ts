import { NextResponse } from 'next/server'

const API_BASE = process.env.API_BASE_URL || 'http://127.0.0.1:8000'

export async function POST(request: Request) {
  try {
    const formData = await request.formData()
    
    // Forward the form data to the backend
    const response = await fetch(`${API_BASE}/colorize`, {
      method: 'POST',
      body: formData,
    })

    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: 'Colorization failed' }))
      return NextResponse.json(error, { status: response.status })
    }

    const data = await response.json()
    return NextResponse.json(data)
  } catch (error) {
    return NextResponse.json(
      { detail: 'Failed to connect to backend' },
      { status: 503 }
    )
  }
}