// Public HTTPS backend URL for browser uploads on Vercel. Local development
// falls back to Next.js's proxy without requiring another environment variable.
export const PUBLIC_API_BASE = (process.env.NEXT_PUBLIC_API_URL || '').replace(/\/$/, '')

export function backendUrl(path: string, localPath = `/api/backend${path}`): string {
  return PUBLIC_API_BASE ? `${PUBLIC_API_BASE}${path}` : localPath
}
