import { NextResponse } from 'next/server'

const API_BASE = process.env.API_BASE_URL || 'http://127.0.0.1:8000'

export async function GET(
  request: Request,
  { params }: { params: Promise<{ type: string; filename: string }> }
) {
  try {
    const { type, filename } = await params
    
    // Validate type
    if (!['ct', 'wrench', 'xray', 'mask'].includes(type)) {
      return NextResponse.json({ error: 'Invalid image type' }, { status: 400 })
    }

    // Validate filename (prevent path traversal)
    if (filename.includes('..') || filename.includes('/') || filename.includes('\\')) {
      return NextResponse.json({ error: 'Invalid filename' }, { status: 400 })
    }

    const response = await fetch(`${API_BASE}/sample-image/${type}/${encodeURIComponent(filename)}`, {
      cache: 'no-store',
    })

    if (!response.ok) {
      return NextResponse.json({ error: 'Image not found' }, { status: 404 })
    }

    const blob = await response.blob()
    const headers = new Headers()
    headers.set('Content-Type', response.headers.get('Content-Type') || 'image/png')
    headers.set('Cache-Control', 'public, max-age=3600')
    
    return new NextResponse(blob, { headers })
  } catch (error) {
    return NextResponse.json({ error: 'Failed to fetch image' }, { status: 503 })
  }
}
