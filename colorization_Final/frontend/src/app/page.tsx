'use client'

import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { LandingPage } from '@/components/LandingPage'
import { Playground } from '@/components/Playground'
import type { ModelsResponse, SampleImagesResponse } from '@/lib/api'

export default function HomePage() {
  const [models, setModels] = useState<ModelsResponse['models']>({})
  const [samples, setSamples] = useState<SampleImagesResponse>({ ct: [], xray: [] })
  const [apiHealthy, setApiHealthy] = useState(false)
  const [loading, setLoading] = useState(true)
  const [showPlayground, setShowPlayground] = useState(false)

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [healthRes, modelsRes, samplesRes] = await Promise.all([
          fetch('/api/health').catch(() => null),
          fetch('/api/models').catch(() => null),
          fetch('/api/sample-images').catch(() => null),
        ])

        if (healthRes?.ok) {
          const health = await healthRes.json()
          setApiHealthy(health.status === 'healthy')
        }

        if (modelsRes?.ok) {
          const modelsData = await modelsRes.json()
          setModels(modelsData.models || {})
        }

        if (samplesRes?.ok) {
          const samplesData = await samplesRes.json()
          setSamples(samplesData)
        }
      } catch (error) {
        console.error('Failed to fetch initial data:', error)
      } finally {
        setLoading(false)
      }
    }

    fetchData()
  }, [])

  const handleScrollToPlayground = () => {
    setShowPlayground(true)
    // Smooth scroll to playground section
    setTimeout(() => {
      document.getElementById('playground-section')?.scrollIntoView({ behavior: 'smooth' })
    }, 100)
  }

  return (
    <div className="min-h-screen">
      {/* Loading Screen */}
      <AnimatePresence mode="wait">
        {loading && (
          <motion.div
            key="loading"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.3 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-50"
          >
            <div className="text-center space-y-6">
              <motion.div
                animate={{ scale: [1, 1.1, 1] }}
                transition={{ duration: 1.5, repeat: Infinity }}
                className="inline-flex p-4 bg-gradient-to-br from-primary-500/20 to-primary-600/20 rounded-2xl"
              >
                <svg className="w-12 h-12 text-primary-700 animate-spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <circle cx="12" cy="12" r="10" strokeOpacity="0.25" />
                  <path d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                </svg>
              </motion.div>
              <p className="text-slate-600">Initializing X-CAD...</p>
              <div className="w-48 mx-auto h-1.5 bg-slate-100 rounded-full overflow-hidden">
                <motion.div
                  animate={{ width: ['0%', '100%'] }}
                  transition={{ duration: 1.5, ease: 'easeInOut' }}
                  className="h-full bg-gradient-to-r from-primary-500 to-primary-600"
                />
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Content */}
      <AnimatePresence mode="wait">
        {!loading && (
          <motion.div
            key="content"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.5 }}
            className="relative"
          >
            <LandingPage onLaunchPlayground={handleScrollToPlayground} />
            
            {/* Playground Section */}
            <motion.section
              id="playground-section"
              initial={{ opacity: 0, y: 30 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, margin: '-100px' }}
              transition={{ duration: 0.6 }}
              className="py-20 px-6 bg-gradient-to-b from-slate-50 via-slate-50/30 to-slate-50"
            >
              <div className="max-w-7xl mx-auto">
                <Playground
                  initialModels={models}
                  initialSamples={samples}
                  apiHealthy={apiHealthy}
                />
              </div>
            </motion.section>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}