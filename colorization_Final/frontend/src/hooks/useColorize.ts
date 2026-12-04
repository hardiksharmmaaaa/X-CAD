'use client'

import { useState, useCallback, useEffect } from 'react'
import { backendUrl } from '@/lib/backend-url'

export function useModels() {
  const { data, loading, error, refetch } = useApi<ModelsResponse>('/api/models')
  return { models: data?.models || {}, defaultModel: data?.default || 'pretrained', loading, error, refetch }
}

export function useSampleImages() {
  const { data, loading, error, refetch } = useApi<SampleImagesResponse>('/api/sample-images')
  return { samples: data || { ct: [], xray: [] }, loading, error, refetch }
}

export function useColorize() {
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [result, setResult] = useState<ColorizeResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const colorize = useCallback(async (
    imageFile: File,
    maskFile: File | null,
    modelType: string,
    useAutoMask: boolean
  ) => {
    setLoading(true)
    setProgress(0)
    setError(null)
    setResult(null)

    let progressInterval: ReturnType<typeof setInterval> | undefined
    try {
      // Indeterminate progress while waiting for inference.
      progressInterval = setInterval(() => {
        setProgress(prev => Math.min(prev + 10, 90))
      }, 100)

      const response = await fetch(backendUrl('/colorize', '/api/colorize'), {
        method: 'POST',
        body: (() => {
          const formData = new FormData()
          formData.append('image', imageFile)
          if (maskFile) formData.append('mask', maskFile)
          formData.append('model_type', modelType)
          formData.append('use_auto_mask', useAutoMask.toString())
          return formData
        })(),
      })

      clearInterval(progressInterval)
      setProgress(100)

      if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: 'Colorization failed' }))
        throw new Error(error.detail || 'Colorization failed')
      }

      const data = await response.json()
      setResult(data)
      return data
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Colorization failed'
      setError(message)
      throw err
    } finally {
      clearInterval(progressInterval)
      setLoading(false)
      setProgress(0)
    }
  }, [])

  const reset = useCallback(() => {
    setResult(null)
    setError(null)
    setLoading(false)
    setProgress(0)
  }, [])

  return { colorize, loading, progress, result, error, reset }
}

export function useColorizeFile() {
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const colorize = useCallback(async (
    imageFile: File,
    maskFile: File | null,
    modelType: string,
    useAutoMask: boolean
  ) => {
    setLoading(true)
    setError(null)

    try {
      const formData = new FormData()
      formData.append('image', imageFile)
      if (maskFile) formData.append('mask', maskFile)
      formData.append('model_type', modelType)
      formData.append('use_auto_mask', useAutoMask.toString())

      const response = await fetch(backendUrl('/colorize/file'), {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: 'Colorization failed' }))
        throw new Error(error.detail || 'Colorization failed')
      }

      const blob = await response.blob()
      return blob
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Colorization failed'
      setError(message)
      throw err
    } finally {
      setLoading(false)
    }
  }, [])

  return { colorize, loading, error }
}

// Generic API hook
function useApi<T>(url: string) {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchData = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const response = await fetch(url)
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }
      const json = await response.json()
      setData(json)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch')
    } finally {
      setLoading(false)
    }
  }, [url])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  return { data, loading, error, refetch: fetchData }
}

// Type imports
import type { ModelsResponse, SampleImagesResponse, ColorizeResponse } from '@/lib/api'
