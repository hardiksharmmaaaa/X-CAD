'use client'

import { useState, useCallback } from 'react'
import { cn } from '@/lib/utils'
import { Image, Check, X, Loader2 } from 'lucide-react'
import { Button } from './ui/Button'
import { Card } from './ui/Card'

interface SampleImage {
  id: string
  image: string
  mask?: string
}

interface SampleGalleryProps {
  samples: SampleImage[]
  title: string
  onSelect: (sample: SampleImage) => void
  selectedId?: string
  loading?: boolean
  className?: string
}

export function SampleGallery({
  samples,
  title,
  onSelect,
  selectedId,
  loading = false,
  className,
}: SampleGalleryProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null)

  return (
    <Card variant="glass" padding="lg" className={className}>
      <div className="flex items-center justify-between mb-6">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">{title}</h3>
          <p className="text-sm text-slate-600 mt-1">
            {samples.length} sample{samples.length !== 1 ? 's' : ''} available
          </p>
        </div>
        {loading && (
          <Loader2 className="w-5 h-5 text-primary-700 animate-spin" />
        )}
      </div>

      <div
        className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-3"
        role="listbox"
        aria-label={title}
      >
        {samples.map((sample) => {
          const isSelected = selectedId === sample.id
          return (
            <button
              key={sample.id}
              onClick={() => onSelect(sample)}
              onMouseEnter={() => setHoveredId(sample.id)}
              onMouseLeave={() => setHoveredId(null)}
              className={cn(
                'relative group rounded-xl overflow-hidden bg-slate-50 border transition-all duration-300',
                'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-2 focus:ring-offset-slate-50',
                isSelected
                  ? 'border-primary-500 ring-2 ring-primary-500/50 scale-[1.02] z-10'
                  : 'border-slate-200 hover:border-primary-500/50'
              )}
              role="option"
              aria-selected={isSelected}
              aria-label={`${sample.id} ${isSelected ? '(selected)' : ''}`}
              disabled={loading}
            >
              <div className="aspect-square relative overflow-hidden">
                <img
                  src={sample.image}
                  alt={sample.id}
                  className="w-full h-full object-cover transition-transform duration-500 group-hover:scale-105"
                  loading="lazy"
                />
                
                {/* Selection overlay */}
                {isSelected && (
                  <div className="absolute inset-0 bg-primary-500/20 flex items-center justify-center">
                    <div className="bg-primary-700 text-white p-2 rounded-full">
                      <Check className="w-5 h-5" />
                    </div>
                  </div>
                )}

                {/* Hover overlay */}
                {!isSelected && hoveredId === sample.id && (
                  <div className="absolute inset-0 bg-slate-50/50 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity">
                    <span className="px-4 py-2 bg-primary-700 text-white rounded-lg">
                      Select
                    </span>
                  </div>
                )}

                {/* Mask indicator */}
                {sample.mask && (
                  <div className="absolute bottom-2 right-2 glass px-2 py-1 rounded-full text-xs flex items-center gap-1">
                    <Image className="w-3 h-3" />
                    <span>Mask</span>
                  </div>
                )}
              </div>

              <div className="p-3">
                <p className="text-sm font-medium text-slate-900 truncate">{sample.id}</p>
                <p className="text-xs text-slate-600">Click to use</p>
              </div>
            </button>
          )
        })}
      </div>

      {samples.length === 0 && (
        <div className="text-center py-12 text-slate-600">
          <Image className="w-12 h-12 mx-auto mb-4 opacity-30" />
          <p>No samples available</p>
        </div>
      )}
    </Card>
  )
}