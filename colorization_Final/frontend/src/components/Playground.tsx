'use client'

import { useState, useCallback, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { cn } from '@/lib/utils'
import { backendUrl } from '@/lib/backend-url'
import { 
  Zap, 
  Brain, 
  Settings, 
  Download, 
  RefreshCw,
  RotateCcw, 
  Info, 
  AlertTriangle,
  Sparkles,
  Eye,
  EyeOff
} from 'lucide-react'
import { Button } from './ui/Button'
import { Card } from './ui/Card'
import { Badge } from './ui/Badge'
import { FileUpload } from './FileUpload'
import { ImageComparison } from './ImageComparison'
import { SampleGallery } from './SampleGallery'
import { Select } from './ui/Select'
import { Switch } from './ui/Switch'
import { Label } from './ui/Label'
import type { ModelsResponse, SampleImagesResponse } from '@/lib/api'

interface PlaygroundProps {
  initialModels?: ModelsResponse['models']
  initialSamples?: SampleImagesResponse
  apiHealthy?: boolean
}

export function Playground({
  initialModels = {},
  initialSamples = { ct: [], xray: [] },
  apiHealthy = true,
}: PlaygroundProps) {
  // State
  const models = initialModels
  const samples = initialSamples
  const [selectedModel, setSelectedModel] = useState('pocket_knife_fresh_42')
  const [useAutoMask, setUseAutoMask] = useState(true)
  const [inputFiles, setInputFiles] = useState<File[]>([])
  const [maskFiles, setMaskFiles] = useState<File[]>([])
  const [selectedSample, setSelectedSample] = useState<{ type: 'ct' | 'xray'; sample: any } | null>(null)
  const [result, setResult] = useState<{ image: string; metadata?: any } | null>(null)
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [selectedThreat, setSelectedThreat] = useState('knife')
  const [activeTab, setActiveTab] = useState<'upload' | 'samples'>('upload')
  const [showComparison, setShowComparison] = useState(false)
  const [showMask, setShowMask] = useState(false)

  // Computed
  const modelOptions = Object.entries(models).filter(([, model]) => !model.threat || model.threat === selectedThreat).map(([key, model]) => ({
    value: key,
    label: model.name,
    description: model.description,
    disabled: !model.available,
  }))

  const defaultModel = Object.entries(models).find(([, model]) =>
    model.threat === selectedThreat && model.recommended && model.available)?.[0]

  useEffect(() => {
    if (defaultModel) {
      setSelectedModel(defaultModel)
      setResult(null)
      setError(null)
    }
  }, [defaultModel])

  const handleColorize = useCallback(async () => {
    if (inputFiles.length === 0 && !selectedSample) {
      setError('Please upload an image or select a sample')
      return
    }

    setLoading(true)
    setProgress(0)
    setError(null)
    setResult(null)

    let progressInterval: ReturnType<typeof setInterval> | undefined
    try {
      // Indeterminate progress while waiting for inference.
      progressInterval = setInterval(() => {
        setProgress(prev => Math.min(prev + 15, 85))
      }, 200)

      let imageFile: File
      let maskFile: File | null = null

      if (selectedSample) {
        // Fetch sample image
        const imgResponse = await fetch(selectedSample.sample.image)
        if (!imgResponse.ok) throw new Error('Could not load the selected sample')
        const imgBlob = await imgResponse.blob()
        imageFile = new File([imgBlob], `${selectedSample.sample.id}.png`, { type: 'image/png' })

        if (selectedSample.sample.mask) {
          const maskResponse = await fetch(selectedSample.sample.mask)
          if (!maskResponse.ok) throw new Error('Could not load the sample mask')
          const maskBlob = await maskResponse.blob()
          maskFile = new File([maskBlob], `${selectedSample.sample.id}_mask.png`, { type: 'image/png' })
        }
      } else {
        imageFile = inputFiles[0]
        maskFile = maskFiles[0] || null
      }

      const formData = new FormData()
      formData.append('image', imageFile)
      if (maskFile) formData.append('mask', maskFile)
      formData.append('model_type', selectedModel)
      formData.append('threat', selectedThreat)
      formData.append('use_auto_mask', useAutoMask.toString())

      const response = await fetch(backendUrl('/colorize', '/api/colorize'), {
        method: 'POST',
        body: formData,
      })

      clearInterval(progressInterval)
      setProgress(90)

      if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: 'Colorization failed' }))
        throw new Error(err.detail || 'Colorization failed')
      }

      const data = await response.json()
      setProgress(100)

      if (data.colorized_image) {
        setResult({
          image: `data:image/png;base64,${data.colorized_image}`,
          metadata: data.metadata,
        })
      } else {
        throw new Error('No result returned')
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Colorization failed')
    } finally {
      clearInterval(progressInterval)
      setLoading(false)
      setTimeout(() => setProgress(0), 500)
    }
  }, [inputFiles, maskFiles, selectedSample, selectedModel, useAutoMask, selectedThreat])

  const handleDownload = useCallback(() => {
    if (!result) return
    const link = document.createElement('a')
    link.href = result.image
    link.download = `colorized_${selectedModel}_${Date.now()}.png`
    link.click()
  }, [result, selectedModel])

  const handleReset = useCallback(() => {
    setResult(null)
    setError(null)
    setInputFiles([])
    setMaskFiles([])
    setSelectedSample(null)
  }, [])

  const handleSampleSelect = useCallback((sample: any, type: 'ct' | 'xray') => {
    setResult(null)
    setError(null)
    setSelectedSample({ type, sample })
    setInputFiles([])
    setMaskFiles([])
  }, [])

  const handleFileUpload = useCallback((files: File[]) => {
    setResult(null)
    setError(null)
    setInputFiles(files)
    setSelectedSample(null)
  }, [])

  const handleMaskUpload = useCallback((files: File[]) => {
    setResult(null)
    setError(null)
    setMaskFiles(files)
  }, [])

  const [uploadPreview, setUploadPreview] = useState<string | null>(null)
  useEffect(() => {
    if (!inputFiles[0]) { setUploadPreview(null); return }
    const url = URL.createObjectURL(inputFiles[0])
    setUploadPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [inputFiles])
  const currentInputSrc = selectedSample?.sample.image || uploadPreview

  return (
    <div className="w-full max-w-7xl mx-auto space-y-8">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="text-center space-y-4"
      >
        <div className="flex items-center justify-center gap-3">
          <div className="p-3 bg-gradient-to-br from-primary-500/20 to-primary-600/20 rounded-2xl">
            <Zap className="w-8 h-8 text-primary-700" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-slate-900">Playground</h1>
            <p className="text-slate-600">Upload an image or pick a sample to colorize threats in real-time</p>
          </div>
        </div>
        
        <div className="flex items-center justify-center gap-4 flex-wrap">
          <Badge variant={apiHealthy ? 'success' : 'warning'}>
            {apiHealthy ? <span className="flex items-center gap-1"><span className="w-2 h-2 bg-green-500 rounded-full animate-pulse" /> API Connected</span> : 'API Disconnected'}
          </Badge>
          <Badge variant="info">
            <Brain className="w-3.5 h-3.5" /> RegionUNet Model
          </Badge>
          <Badge variant="outline">
            <Settings className="w-3.5 h-3.5" /> {models[selectedModel]?.name || selectedModel}
          </Badge>
        </div>
      </motion.div>

      {/* Main Content */}
      <div className="grid lg:grid-cols-12 gap-6">
        {/* Left Panel - Controls */}
        <motion.div
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
          className="lg:col-span-5 space-y-6"
        >
          {/* Model Selection */}
          <Card variant="glass" padding="lg">
            <div className="flex items-center gap-2 mb-4">
              <Brain className="w-5 h-5 text-primary-700" />
              <h3 className="text-lg font-semibold text-slate-900">Model</h3>
            </div>
                <div className="space-y-2 mb-5">
                  <Label htmlFor="sample-threat">Threat</Label>
                  <Select
                    id="sample-threat"
                    value={selectedThreat}
                    onValueChange={threat => {
                      setSelectedThreat(threat)
                      setSelectedSample(null)
                      setResult(null)
                      setError(null)
                    }}
                    options={[
                      { value: 'knife', label: 'Knife' },
                      { value: 'wrench', label: 'Wrench' },
                    ]}
                    placeholder="Select threat"
                    disabled={loading}
                  />
                </div>
            <Select
              value={selectedModel}
              onValueChange={model => { setSelectedModel(model); setResult(null); setError(null) }}
              options={modelOptions}
              placeholder="Select model"
              disabled={loading}
            />
            <p className="text-sm text-slate-600 mt-3">
              {models[selectedModel]?.description || 'Select a model to see description'}
            </p>
          </Card>

          {/* Settings */}
          <Card variant="glass" padding="lg">
            <div className="flex items-center gap-2 mb-4">
              <Settings className="w-5 h-5 text-primary-700" />
              <h3 className="text-lg font-semibold text-slate-900">Settings</h3>
            </div>
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <Label htmlFor="auto-mask">Auto Mask</Label>
                  <p className="text-sm text-slate-600">Automatically detect threat region</p>
                </div>
                <Switch
                  id="auto-mask"
                  checked={useAutoMask}
                  onCheckedChange={value => { setUseAutoMask(value); setResult(null) }}
                  disabled={loading}
                />
              </div>
              <div className="flex items-center justify-between">
                <div>
                  <Label htmlFor="show-comparison">Show Comparison</Label>
                  <p className="text-sm text-slate-600">Side-by-side before/after slider</p>
                </div>
                <Switch
                  id="show-comparison"
                  checked={showComparison}
                  onCheckedChange={setShowComparison}
                />
              </div>
            </div>
          </Card>

          {/* Input Source Tabs */}
          <Card variant="glass" padding="lg">
            <div className="flex items-center gap-2 mb-4">
              <Sparkles className="w-5 h-5 text-primary-700" />
              <h3 className="text-lg font-semibold text-slate-900">Input Source</h3>
            </div>
            
            <div className="flex gap-2 mb-4" role="tablist">
              <button
                role="tab"
                aria-selected={activeTab === 'upload'}
                onClick={() => setActiveTab('upload')}
                className={cn(
                  'flex-1 py-2 px-4 rounded-xl text-sm font-medium transition-all',
                  activeTab === 'upload'
                    ? 'bg-primary-500/20 text-primary-700 border border-primary-500/30'
                    : 'text-slate-600 hover:text-slate-800 hover:bg-slate-100'
                )}
              >
                Upload
              </button>
              <button
                role="tab"
                aria-selected={activeTab === 'samples'}
                onClick={() => setActiveTab('samples')}
                className={cn(
                  'flex-1 py-2 px-4 rounded-xl text-sm font-medium transition-all',
                  activeTab === 'samples'
                    ? 'bg-primary-500/20 text-primary-700 border border-primary-500/30'
                    : 'text-slate-600 hover:text-slate-800 hover:bg-slate-100'
                )}
              >
                Samples
              </button>
            </div>

            {activeTab === 'upload' && (
              <div className="space-y-4">
                <FileUpload
                  label="Upload CT/X-Ray Image"
                  description="PNG, JPG up to 50MB"
                  accept="image/*"
                  maxSize={50}
                  onFilesChange={handleFileUpload}
                  value={inputFiles}
                />
                {!useAutoMask && (
                  <FileUpload
                    label="Upload Mask (Optional)"
                    description="Binary mask 0/255, same dimensions"
                    accept="image/png"
                    maxSize={10}
                    onFilesChange={handleMaskUpload}
                    value={maskFiles}
                  />
                )}
              </div>
            )}

            {activeTab === 'samples' && (
              <div className="space-y-6">
                <p className="text-sm text-dark-400">
                  {selectedThreat === 'wrench'
                    ? 'Selected for blue appearance with wrench_transfer_42.'
                    : 'Selected for clear blue blades with pocket_knife_fresh_42.'} Results vary with viewing angle.
                </p>
                <SampleGallery
                  title={selectedThreat === 'wrench' ? 'Wrench - curated blue views' : 'Pocketknife - curated blue blade views'}
                  samples={samples.ct.filter(sample => (sample.threat || 'knife') === selectedThreat)}
                  onSelect={(sample) => handleSampleSelect(sample, 'ct')}
                  selectedId={selectedSample?.type === 'ct' ? selectedSample.sample.id : undefined}
                  loading={loading}
                />

              </div>
            )}
          </Card>

          {/* Action Buttons */}
          <div className="flex gap-3">
            <Button
              size="xl"
              fullWidth
              onClick={handleColorize}
              disabled={loading || !apiHealthy || !models[selectedModel]?.available || (!inputFiles.length && !selectedSample)}
              className="flex-1"
              loading={loading}
            >
              <Zap className="w-5 h-5" />
              {loading ? `Processing ${progress}%` : 'Colorize'}
            </Button>
            <Button
              size="xl"
              variant="outline"
              fullWidth
              onClick={handleReset}
              disabled={loading}
            >
              <RefreshCw className="w-5 h-5" />
              Reset
            </Button>
          </div>

          {error && (
            <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 flex items-start gap-3" role="alert">
              <AlertTriangle className="w-5 h-5 text-red-700 mt-0.5 flex-shrink-0" />
              <div>
                <p className="font-medium text-red-700">Error</p>
                <p className="text-sm text-red-700 mt-1">{error}</p>
              </div>
            </div>
          )}
        </motion.div>

        {/* Right Panel - Results */}
        <motion.div
          initial={{ opacity: 0, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.2 }}
          className="lg:col-span-7 space-y-6"
        >
          <AnimatePresence mode="wait">
            {result && currentInputSrc ? (
              <motion.div
                key="result"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                transition={{ duration: 0.3 }}
              >
                <p className="mb-3 text-sm text-slate-700" role="status">
                  Result generated with <strong className="text-primary-700">{result.metadata?.model}</strong>
                  {result.metadata?.checkpoint_sha256 && <span className="block text-xs text-slate-600">Verified weights: {result.metadata.checkpoint_sha256.slice(0, 12)}...</span>}
                </p>
                {showComparison ? (
                  <Card variant="elevated" padding="lg">
                    <div className="flex items-center justify-between mb-6">
                      <div className="flex items-center gap-2">
                        <Sparkles className="w-5 h-5 text-primary-700" />
                        <h3 className="text-lg font-semibold text-slate-900">Comparison</h3>
                      </div>
                      <div className="flex items-center gap-2">
                        <Button
                          variant="ghost"
                          size="sm"
                          icon={<Eye className="w-4 h-4" />}
                          onClick={() => setShowMask(!showMask)}
                          aria-label={showMask ? 'Hide mask' : 'Show mask'}
                        >
                          {showMask ? 'Hide Mask' : 'Show Mask'}
                        </Button>
                        <Button
                          variant="outline"
                          size="sm"
                          icon={<Download className="w-4 h-4" />}
                          onClick={handleDownload}
                        >
                          Download
                        </Button>
                      </div>
                    </div>
                    <ImageComparison
                      beforeSrc={showMask && selectedSample?.sample.mask 
                        ? selectedSample.sample.mask 
                        : currentInputSrc}
                      afterSrc={result.image}
                      beforeLabel={showMask ? 'Mask' : 'Original'}
                      afterLabel="Colorized"
                      onDownload={handleDownload}
                      onReset={() => setShowComparison(false)}
                    />
                    {result.metadata && (
                      <details className="mt-6 group">
                        <summary className="flex items-center gap-2 text-slate-600 hover:text-slate-800 cursor-pointer">
                          <Info className="w-4 h-4" />
                          <span className="font-medium">Model Details</span>
                          <span className="ml-auto text-xs text-slate-600">Click to expand</span>
                        </summary>
                        <div className="mt-4 p-4 bg-slate-50/50 rounded-xl text-sm font-mono text-slate-700">
                          <pre>{JSON.stringify(result.metadata, null, 2)}</pre>
                        </div>
                      </details>
                    )}
                  </Card>
                ) : (
                  <Card variant="elevated" padding="lg">
                    <div className="flex items-center justify-between mb-6">
                      <div className="flex items-center gap-2">
                        <Sparkles className="w-5 h-5 text-primary-700" />
                        <h3 className="text-lg font-semibold text-slate-900">Result</h3>
                      </div>
                      <div className="flex items-center gap-2">
                        <Button
                          variant="outline"
                          size="sm"
                          icon={<Download className="w-4 h-4" />}
                          onClick={handleDownload}
                        >
                          Download
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          icon={<RotateCcw className="w-4 h-4" />}
                          onClick={() => setShowComparison(true)}
                        >
                          Compare
                        </Button>
                      </div>
                    </div>
                    <div className="aspect-video rounded-xl overflow-hidden bg-slate-50 relative">
                      <img
                        src={result.image}
                        alt="Colorized result"
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </Card>
                )}
              </motion.div>
            ) : (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="aspect-video rounded-2xl bg-slate-50/50 border border-slate-200/50 flex flex-col items-center justify-center"
              >
                <div className="p-4 bg-gradient-to-br from-primary-500/20 to-primary-600/20 rounded-2xl mb-6">
                  <Zap className="w-16 h-16 text-primary-700/50" />
                </div>
                <h3 className="text-xl font-semibold text-slate-900 mb-2">Ready to Colorize</h3>
                <p className="text-slate-600 text-center max-w-md mb-6">
                  Upload a CT projection or X-ray image, or select a sample from the gallery. 
                  Choose your model and press Colorize to see the AI-powered threat colorization.
                </p>
                <div className="flex flex-wrap items-center justify-center gap-4 text-sm text-slate-600">
                  <span className="flex items-center gap-1"><Brain className="w-4 h-4" /> RegionUNet</span>
                  <span className="flex items-center gap-1"><Zap className="w-4 h-4" /> Real-time</span>
                  <span className="flex items-center gap-1"><Sparkles className="w-4 h-4" /> AI-powered</span>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </div>
  )
}
