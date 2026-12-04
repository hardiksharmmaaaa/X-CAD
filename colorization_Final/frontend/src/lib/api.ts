import { PUBLIC_API_BASE } from './backend-url'
const API_BASE = PUBLIC_API_BASE || '/api/backend'

export interface ModelInfo {
  threat?: string
  recommended?: boolean
  sha256?: string
  seed?: number
  best_epoch?: number
  name: string
  description: string
  checkpoint: string
  available: boolean
}

export interface ModelsResponse {
  models: Record<string, ModelInfo>
  default: string
}

export interface ColorizeResponse {
  success: boolean
  message: string
  colorized_image?: string
  metadata?: Record<string, unknown>
}

export interface SampleImage {
  threat?: 'knife' | 'wrench'
  id: string
  image: string
  mask?: string
}

export interface SampleImagesResponse {
  ct: SampleImage[]
  xray: SampleImage[]
}

export interface HealthResponse {
  status: string
  device: string
}

export interface RootResponse {
  name: string
  version: string
  status: string
  device: string
  model_loaded: boolean
}

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Unknown error' }))
    throw new ApiError(response.status, error.detail || `HTTP ${response.status}`)
  }
  return response.json()
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/health`)
  return handleResponse(response)
}

export async function getRoot(): Promise<RootResponse> {
  const response = await fetch(`${API_BASE}/`)
  return handleResponse(response)
}

export async function getModels(): Promise<ModelsResponse> {
  const response = await fetch(`${API_BASE}/models`)
  return handleResponse(response)
}

export async function getSampleImages(): Promise<SampleImagesResponse> {
  const response = await fetch(`${API_BASE}/sample-images`)
  return handleResponse(response)
}

export async function colorizeImage(
  imageFile: File,
  maskFile: File | null,
  modelType: string,
  useAutoMask: boolean
): Promise<ColorizeResponse> {
  const formData = new FormData()
  formData.append('image', imageFile)
  if (maskFile) formData.append('mask', maskFile)
  formData.append('model_type', modelType)
  formData.append('use_auto_mask', useAutoMask.toString())

  const response = await fetch(`${API_BASE}/colorize`, {
    method: 'POST',
    body: formData,
  })
  return handleResponse(response)
}

export async function colorizeImageFile(
  imageFile: File,
  maskFile: File | null,
  modelType: string,
  useAutoMask: boolean
): Promise<Blob> {
  const formData = new FormData()
  formData.append('image', imageFile)
  if (maskFile) formData.append('mask', maskFile)
  formData.append('model_type', modelType)
  formData.append('use_auto_mask', useAutoMask.toString())

  const response = await fetch(`${API_BASE}/colorize/file`, {
    method: 'POST',
    body: formData,
  })
  
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Unknown error' }))
    throw new ApiError(response.status, error.detail || `HTTP ${response.status}`)
  }
  
  return response.blob()
}

export async function getSampleImage(type: 'ct' | 'xray' | 'mask', filename: string): Promise<Blob> {
  const response = await fetch(`${API_BASE}/sample-image/${type}/${filename}`)
  if (!response.ok) {
    throw new ApiError(response.status, 'Image not found')
  }
  return response.blob()
}

export { ApiError }
