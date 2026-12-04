'use client'

import { useState, useCallback, useRef, useEffect, DragEvent, ChangeEvent } from 'react'
import { cn } from '@/lib/utils'
import { Upload, X, CheckCircle, AlertCircle, FileImage, Image as ImageIcon } from 'lucide-react'
import { Button } from './ui/Button'
import { Card } from './ui/Card'

interface FileUploadProps {
  accept?: string
  maxSize?: number // in MB
  multiple?: boolean
  onFilesChange: (files: File[]) => void
  value?: File[]
  label?: string
  description?: string
  showPreview?: boolean
  className?: string
}

export function FileUpload({
  accept = 'image/*',
  maxSize = 50,
  multiple = false,
  onFilesChange,
  value = [],
  label = 'Upload Image',
  description = `Drag & drop or click to select (max ${maxSize}MB)`,
  showPreview = true,
  className,
}: FileUploadProps) {
  const [dragActive, setDragActive] = useState(false)
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [previews, setPreviews] = useState<string[]>([])
  useEffect(() => {
    const urls = value.map(file => URL.createObjectURL(file))
    setPreviews(urls)
    return () => urls.forEach(url => URL.revokeObjectURL(url))
  }, [value])
  const fileInputRef = useRef<HTMLInputElement>(null)

  const validateFile = useCallback((file: File): string | null => {
    if (maxSize && file.size > maxSize * 1024 * 1024) {
      return `File size exceeds ${maxSize}MB limit`
    }
    const allowed = accept.split(',').map(value => value.trim())
    if (accept && !allowed.some(value => value.startsWith('.')
      ? file.name.toLowerCase().endsWith(value.toLowerCase())
      : value.endsWith('/*') ? file.type.startsWith(value.slice(0, -1)) : file.type === value)) {
      return 'Invalid file type'
    }
    return null
  }, [accept, maxSize])

  const handleFiles = useCallback((files: FileList | File[]) => {
    const fileArray = Array.from(files)
    const newErrors: Record<string, string> = {}
    const validFiles: File[] = []

    for (const file of fileArray) {
      const error = validateFile(file)
      if (error) {
        newErrors[file.name] = error
      } else {
        validFiles.push(file)
      }
    }

    setErrors(newErrors)
    if (validFiles.length > 0) {
      const newValue = multiple ? [...value, ...validFiles] : validFiles
      onFilesChange(newValue.slice(0, multiple ? undefined : 1))
    }
  }, [validateFile, multiple, onFilesChange, value])

  const handleDrag = useCallback((e: DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }, [])

  const handleDrop = useCallback((e: DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    if (e.dataTransfer.files.length > 0) {
      handleFiles(e.dataTransfer.files)
    }
  }, [handleFiles])

  const handleChange = useCallback((e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFiles(e.target.files)
    }
  }, [handleFiles])

  const removeFile = useCallback((index: number) => {
    const newValue = value.filter((_, i) => i !== index)
    onFilesChange(newValue)
  }, [value, onFilesChange])

  const clearErrors = useCallback((fileName: string) => {
    setErrors(prev => {
      const next = { ...prev }
      delete next[fileName]
      return next
    })
  }, [])

  return (
    <Card variant="outlined" className={cn('relative', className)}>
      <div
        className={cn(
          'border-2 border-dashed rounded-xl p-8 text-center transition-all duration-300 cursor-pointer',
          dragActive
            ? 'border-primary-500 bg-primary-500/10'
            : 'border-slate-300 hover:border-primary-500/50'
        )}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === 'Enter' && fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept={accept}
          multiple={multiple}
          onChange={handleChange}
          className="sr-only"
          aria-label={label}
        />

        <div className="flex flex-col items-center gap-4">
          <div className={cn(
            'p-4 rounded-2xl transition-colors',
            dragActive ? 'bg-primary-500/20 text-primary-700' : 'bg-slate-100 text-slate-600'
          )}>
            <Upload className="w-10 h-10" strokeWidth={1.5} />
          </div>

          <div>
            <p className="text-lg font-medium text-slate-900">{label}</p>
            <p className="text-sm text-slate-600 mt-1">{description}</p>
          </div>

          {value.length > 0 && (
            <div className="mt-4 w-full max-w-md">
              <p className="text-sm font-medium text-slate-700 mb-2">
                {value.length} file{value.length !== 1 ? 's' : ''} selected
              </p>
            </div>
          )}
        </div>
      </div>

      {showPreview && value.length > 0 && (
        <div className="mt-6 space-y-3" role="list" aria-label="Selected files">
          {value.map((file, index) => {
            const error = errors[file.name]
            const isImage = file.type.startsWith('image/')
            
            return (
              <div
                key={`${file.name}-${index}`}
                className={cn(
                  'flex items-center gap-4 p-4 rounded-xl bg-slate-100/50 border transition-colors',
                  error ? 'border-red-500/30' : 'border-slate-200'
                )}
                role="listitem"
              >
                {isImage && (
                  <div className="relative w-16 h-16 flex-shrink-0 rounded-lg overflow-hidden bg-slate-50">
                    <img
                      src={previews[index]}
                      alt={file.name}
                      className="w-full h-full object-cover"
                    />
                  </div>
                )}
                {!isImage && (
                  <div className="w-16 h-16 flex-shrink-0 rounded-lg bg-slate-50 flex items-center justify-center">
                    <FileImage className="w-8 h-8 text-slate-600" />
                  </div>
                )}

                <div className="flex-1 min-w-0">
                  <p className="font-medium text-slate-900 truncate">{file.name}</p>
                  <p className="text-sm text-slate-600">
                    {(file.size / 1024 / 1024).toFixed(2)} MB · {file.type || 'Unknown type'}
                  </p>
                  {error && (
                    <p className="text-sm text-red-700 mt-1 flex items-center gap-1">
                      <AlertCircle className="w-3.5 h-3.5" />
                      {error}
                    </p>
                  )}
                </div>

                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => removeFile(index)}
                  aria-label={`Remove ${file.name}`}
                  className="text-red-700 hover:text-red-700"
                >
                  <X className="w-4 h-4" />
                </Button>
              </div>
            )
          })}
        </div>
      )}

      {(errors && Object.keys(errors).length > 0) && (
        <div className="mt-4 p-4 rounded-xl bg-red-500/10 border border-red-500/30" role="alert">
          <div className="flex items-center gap-2 text-red-700 mb-2">
            <AlertCircle className="w-5 h-5" />
            <span className="font-medium">Some files have errors</span>
          </div>
          <ul className="text-sm text-red-700 space-y-1">
            {Object.entries(errors).map(([fileName, error]) => (
              <li key={fileName} className="flex items-center gap-2">
                <span className="font-mono text-xs bg-slate-50 px-2 py-0.5 rounded">{fileName}</span>
                <span>{error}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  )
}