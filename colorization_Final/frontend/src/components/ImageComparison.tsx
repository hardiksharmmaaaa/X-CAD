'use client'

import { useRef, useState, useEffect, MouseEvent as ReactMouseEvent, TouchEvent as ReactTouchEvent } from 'react'
import { cn } from '@/lib/utils'
import { ChevronLeft, ChevronRight, Expand, Download, RotateCcw } from 'lucide-react'
import { Button } from './ui/Button'

interface ImageComparisonProps {
  beforeSrc: string
  afterSrc: string
  beforeLabel?: string
  afterLabel?: string
  showLabels?: boolean
  showDownload?: boolean
  onDownload?: () => void
  onReset?: () => void
  className?: string
}

export function ImageComparison({
  beforeSrc,
  afterSrc,
  beforeLabel = 'Original',
  afterLabel = 'Colorized',
  showLabels = true,
  showDownload = true,
  onDownload,
  onReset,
  className,
}: ImageComparisonProps) {
  const [position, setPosition] = useState(50)
  const [isDragging, setIsDragging] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)
  const [loaded, setLoaded] = useState({ before: false, after: false })

  const handleMouseDown = (e: ReactMouseEvent | ReactTouchEvent) => {
    setIsDragging(true)
    updatePosition(e)
  }

  const handleMouseMove = (e: MouseEvent | TouchEvent) => {
    if (isDragging) {
      updatePosition(e)
    }
  }

  const handleMouseUp = () => {
    setIsDragging(false)
  }

  const updatePosition = (e: MouseEvent | TouchEvent | ReactMouseEvent | ReactTouchEvent) => {
    const container = containerRef.current
    if (!container) return

    const rect = container.getBoundingClientRect()
    const clientX = 'touches' in e ? e.touches[0].clientX : e.clientX
    const x = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
    setPosition(x * 100)
  }

  useEffect(() => {
    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)
    window.addEventListener('touchmove', handleMouseMove, { passive: true })
    window.addEventListener('touchend', handleMouseUp)
    return () => {
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
      window.removeEventListener('touchmove', handleMouseMove)
      window.removeEventListener('touchend', handleMouseUp)
    }
  }, [isDragging])

  const handleImageLoad = (side: 'before' | 'after') => {
    setLoaded(prev => ({ ...prev, [side]: true }))
  }

  return (
    <div className={cn('relative w-full', className)}>
      <div
        ref={containerRef}
        className="relative aspect-video w-full rounded-2xl overflow-hidden bg-slate-50"
        role="img"
        aria-label={`${beforeLabel} vs ${afterLabel} comparison`}
      >
        {/* Before Image */}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          aria-hidden="true"
        >
          <img
            src={beforeSrc}
            alt={beforeLabel}
            className="w-full h-full object-contain transition-opacity duration-300"
            style={{ opacity: loaded.before ? 1 : 0 }}
            onLoad={() => handleImageLoad('before')}
          />
          {showLabels && (
            <div className="absolute top-4 left-4 glass px-3 py-1.5 rounded-xl text-sm font-medium text-slate-900">
              {beforeLabel}
            </div>
          )}
        </div>

        {/* After Image */}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 0 0 ${position}%)` }}
          aria-hidden="true"
        >
          <img
            src={afterSrc}
            alt={afterLabel}
            className="w-full h-full object-contain transition-opacity duration-300"
            style={{ opacity: loaded.after ? 1 : 0 }}
            onLoad={() => handleImageLoad('after')}
          />
          {showLabels && (
            <div className="absolute top-4 right-4 glass px-3 py-1.5 rounded-xl text-sm font-medium text-slate-900">
              {afterLabel}
            </div>
          )}
        </div>

        {/* Divider */}
        <div
          className="absolute top-0 bottom-0 w-px bg-slate-500/60 pointer-events-none"
          style={{ left: `${position}%` }}
          aria-hidden="true"
        />

        {/* Handle */}
        <button
          className={cn(
            'absolute top-0 bottom-0 w-2 -translate-x-1/2 z-10 flex items-center justify-center',
            'bg-white/90 backdrop-blur-sm rounded-full hover:bg-white transition-colors',
            'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-2 focus:ring-offset-slate-50',
            isDragging && 'bg-slate-500/60 w-3'
          )}
          style={{ left: `${position}%` }}
          onKeyDown={event => {
            if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
              event.preventDefault()
              setPosition(value => Math.max(0, Math.min(100, value + (event.key === 'ArrowLeft' ? -5 : 5))))
            }
          }}
          onMouseDown={handleMouseDown}
          onTouchStart={handleMouseDown}
          aria-label="Adjust comparison slider"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(position)}
          role="slider"
          tabIndex={0}
        >
          <div className="flex flex-col items-center gap-1 text-slate-800">
            <ChevronLeft className="w-4 h-4" />
            <ChevronRight className="w-4 h-4" />
          </div>
        </button>

        {/* Loading overlay */}
        {(!loaded.before || !loaded.after) && (
          <div className="absolute inset-0 flex items-center justify-center glass pointer-events-none">
            <div className="animate-spin rounded-full h-8 w-8 border-2 border-primary-500 border-t-transparent" />
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="flex items-center justify-between mt-4 gap-4">
        <div className="flex items-center gap-3">
          <span className="text-sm text-slate-600 w-24 text-right">{beforeLabel}</span>
          <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden relative">
            <div
              className="absolute top-0 left-0 h-full bg-gradient-to-r from-primary-500 to-primary-600 rounded-full"
              style={{ width: `${position}%` }}
            />
          </div>
          <span className="text-sm text-slate-600 w-24">{afterLabel}</span>
        </div>

        <div className="flex items-center gap-2">
          {onReset && (
            <Button
              variant="ghost"
              size="sm"
              icon={<RotateCcw className="w-4 h-4" />}
              onClick={onReset}
              aria-label="Reset to center"
            >
              Reset
            </Button>
          )}
          {showDownload && onDownload && (
            <Button
              variant="outline"
              size="sm"
              icon={<Download className="w-4 h-4" />}
              onClick={onDownload}
              aria-label="Download colorized image"
            >
              Download
            </Button>
          )}
          <Button
            variant="ghost"
            size="sm"
            icon={<Expand className="w-4 h-4" />}
            onClick={() => window.open(afterSrc, '_blank')}
            aria-label="View full size"
          >
            Expand
          </Button>
        </div>
      </div>
    </div>
  )
}