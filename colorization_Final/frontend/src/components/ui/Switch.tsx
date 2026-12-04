'use client'

import { cn } from '@/lib/utils'

interface SwitchProps {
  checked: boolean
  onCheckedChange: (checked: boolean) => void
  disabled?: boolean
  id?: string
}

export function Switch({ checked, onCheckedChange, disabled, id }: SwitchProps) {
  return (
    <button id={id} type="button" role="switch" aria-checked={checked} disabled={disabled}
      onClick={() => onCheckedChange(!checked)}
      className={cn('relative h-6 w-11 rounded-full transition-colors focus:ring-2 focus:ring-primary-400 disabled:opacity-50', checked ? 'bg-primary-700' : 'bg-slate-300')}>
      <span className={cn('absolute top-1 h-4 w-4 rounded-full bg-white transition-all', checked ? 'left-6' : 'left-1')} />
    </button>
  )
}
