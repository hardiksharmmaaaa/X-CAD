'use client'

interface SelectProps {
  id?: string
  value: string
  onValueChange: (value: string) => void
  options: { value: string; label: string; disabled?: boolean }[]
  placeholder?: string
  disabled?: boolean
}

export function Select({ id, value, onValueChange, options, placeholder, disabled }: SelectProps) {
  return (
    <select id={id} aria-label={placeholder || 'Select option'} value={value}
      onChange={event => onValueChange(event.target.value)} disabled={disabled}
      className="w-full rounded-xl border border-slate-300 bg-white px-4 py-3 text-slate-900 focus:ring-2 focus:ring-primary-500 disabled:opacity-50">
      {!options.length && <option value="">{placeholder}</option>}
      {options.map(option => <option key={option.value} value={option.value} disabled={option.disabled}>{option.label}</option>)}
    </select>
  )
}
