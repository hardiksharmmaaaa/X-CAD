'use client'

import { ReactNode } from 'react'
import { cn } from '@/lib/utils'

interface BadgeProps {
  children: ReactNode
  variant?: 'success' | 'warning' | 'info' | 'outline' | 'danger'
  className?: string
}

export function Badge({ children, variant = 'outline', className }: BadgeProps) {
  const variants = {
    success: 'bg-green-500/10 text-green-700 border-green-500/30',
    warning: 'bg-yellow-500/10 text-yellow-700 border-yellow-500/30',
    info: 'bg-primary-500/10 text-primary-700 border-primary-500/30',
    danger: 'bg-red-500/10 text-red-700 border-red-500/30',
    outline: 'bg-slate-100 text-slate-700 border-slate-300',
  }

  return (
    <span className={cn(
      'inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border',
      variants[variant],
      className
    )}>
      {children}
    </span>
  )
}