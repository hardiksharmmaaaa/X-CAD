'use client'

import { motion } from 'framer-motion'
import { cn } from '@/lib/utils'
import { 
  Zap, 
  Brain, 
  Shield, 
  Eye, 
  ArrowRight, 
  Github, 
  Twitter,
  ChevronDown,
  Sparkles,
  Cpu,
  Layers,
  Target,
  BarChart2,
} from 'lucide-react'
import { Button } from './ui/Button'
import { Card } from './ui/Card'

export function LandingPage({ onLaunchPlayground }: { onLaunchPlayground: () => void }) {
  const scrollToPlayground = () => {
    onLaunchPlayground()
  }

  const features = [
    {
      icon: Brain,
      title: 'RegionUNet Architecture',
      description: 'Custom U-Net with dual-input channels (luminance + binary mask) for precise threat region colorization',
    },
    {
      icon: Zap,
      title: 'Real-time Inference',
      description: 'Optimized PyTorch model with CUDA acceleration for sub-second colorization on modern GPUs',
    },
    {
      icon: Shield,
      title: 'Validated Models',
      description: 'STCray pretrained + fine-tuned checkpoints with audited metrics on held-out X-ray data',
    },
    {
      icon: Target,
      title: 'Lab Color Space',
      description: 'Perceptually uniform CIE Lab chroma prediction with mask-weighted reconstruction',
    },
    {
      icon: Layers,
      title: 'Multi-threat Support',
      description: 'Knife, wrench, and experimental syringe prototypes with threat-specific models',
    },
    {
      icon: BarChart2,
      title: 'Quantified Metrics',
      description: 'Lab ab MAE, chroma match tolerance, and reconstruction accuracy on foreground regions only',
    },
  ]

  const stats = [
    { value: '< 1s', label: 'Inference Time' },
    { value: '256×256', label: 'Model Input' },
    { value: '2-ch', label: 'Input Channels' },
    { value: 'Lab ab', label: 'Output Space' },
  ]

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Background Effects */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none" aria-hidden="true">
        <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-primary-500/10 rounded-full blur-3xl animate-float" />
        <div className="absolute bottom-1/4 right-1/4 w-96 h-96 bg-primary-600/10 rounded-full blur-3xl animate-float" style={{ animationDelay: '-3s' }} />
        <div className="absolute top-1/2 left-1/2 w-64 h-64 bg-primary-500/5 rounded-full blur-3xl animate-pulse-slow" />
      </div>

      {/* Navigation */}
      <nav className="fixed top-0 left-0 right-0 z-50 glass border-b border-slate-200/50">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="p-2 bg-gradient-to-br from-primary-500 to-primary-600 rounded-xl">
              <Zap className="w-6 h-6 text-white" />
            </div>
            <span className="text-xl font-bold text-slate-900">X-CAD</span>
          </div>
          <div className="hidden md:flex items-center gap-8">
            <a href="#features" className="text-slate-600 hover:text-slate-900 transition-colors text-sm font-medium">Features</a>
            <a href="#how-it-works" className="text-slate-600 hover:text-slate-900 transition-colors text-sm font-medium">How It Works</a>
            <a href="#playground-section" className="text-slate-600 hover:text-slate-900 transition-colors text-sm font-medium">Playground</a>
          </div>
          <div className="flex items-center gap-4">
            <Button variant="ghost" size="sm" onClick={scrollToPlayground}>
              Try Playground
              <ArrowRight className="w-4 h-4 ml-1" />
            </Button>
            <Button size="sm" onClick={scrollToPlayground}>
              <Sparkles className="w-4 h-4 mr-1" />
              Launch
            </Button>
          </div>
        </div>
      </nav>

      {/* Hero Section */}
      <section className="relative min-h-screen flex items-center justify-center pt-20 pb-32 px-6">
        <div className="max-w-7xl mx-auto w-full">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, ease: [0.25, 0.46, 0.45, 0.94] }}
            className="text-center space-y-8"
          >
            {/* Badge */}
            <motion.div
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.2, duration: 0.5 }}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-primary-500/10 border border-primary-500/30 text-primary-700 text-sm font-medium"
            >
              <span className="w-2 h-2 bg-primary-500 rounded-full animate-pulse" />
              <span>AI-Powered X-Ray Threat Colorization</span>
              <span className="px-2 py-0.5 bg-primary-500/20 rounded-full text-xs">Research Demo</span>
            </motion.div>

            {/* Main Headline */}
            <motion.h1
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.3, duration: 0.6 }}
              className="text-5xl md:text-7xl lg:text-8xl font-bold tracking-tight"
            >
              <span className="text-slate-900">Threat</span>
              <br />
              <span className="gradient-text">Colorization</span>
            </motion.h1>

            {/* Subheadline */}
            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.4, duration: 0.6 }}
              className="text-lg md:text-xl text-slate-600 max-w-3xl mx-auto text-balance"
            >
              Transform grayscale X-ray and CT projections into perceptually accurate color 
              images using RegionUNet — a mask-guided deep learning model trained on paired threat data.
            </motion.p>

            {/* CTA Buttons */}
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.5, duration: 0.6 }}
              className="flex flex-col sm:flex-row items-center justify-center gap-4"
            >
              <Button size="xl" onClick={scrollToPlayground} className="group">
                <Sparkles className="w-5 h-5 mr-2" />
                Launch Playground
                <ArrowRight className="w-5 h-5 ml-2 transition-transform group-hover:translate-x-1" />
              </Button>
              <Button size="xl" variant="outline" onClick={() => document.getElementById('features')?.scrollIntoView({ behavior: 'smooth' })}>
                <Eye className="w-5 h-5 mr-2" />
                View Demo Results
              </Button>
            </motion.div>

            {/* Stats */}
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.6, duration: 0.6 }}
              className="grid grid-cols-2 md:grid-cols-4 gap-6 max-w-2xl mx-auto pt-8"
            >
              {stats.map((stat, i) => (
                <motion.div
                  key={stat.label}
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.7 + i * 0.1, duration: 0.4 }}
                  className="text-center"
                >
                  <div className="text-3xl md:text-4xl font-bold text-slate-900 mb-1">{stat.value}</div>
                  <div className="text-sm text-slate-600">{stat.label}</div>
                </motion.div>
              ))}
            </motion.div>

            {/* Scroll indicator */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1, y: [0, 10, 0] }}
              transition={{ delay: 1.2, duration: 2, repeat: Infinity }}
              className="absolute bottom-12 left-1/2 -translate-x-1/2"
            >
              <ChevronDown className="w-6 h-6 text-slate-600" />
            </motion.div>
          </motion.div>
        </div>
      </section>

      {/* Features Section */}
      <section id="features" className="py-32 px-6 relative">
        <div className="max-w-7xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6 }}
            className="text-center space-y-4 mb-16"
          >
            <span className="text-primary-700 font-semibold uppercase tracking-wider text-sm">Key Capabilities</span>
            <h2 className="text-4xl md:text-5xl font-bold text-slate-900">Built for Security Research</h2>
            <p className="text-lg text-slate-600 max-w-2xl mx-auto">
              Every feature is designed for rigorous threat colorization research with quantified metrics and reproducible results.
            </p>
          </motion.div>

          <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
            {features.map((feature, i) => (
              <motion.div
                key={feature.title}
                initial={{ opacity: 0, y: 30 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, margin: '-100px' }}
                transition={{ delay: i * 0.1, duration: 0.5 }}
              >
                <Card variant="glass" padding="lg" hover className="h-full">
                  <div className="p-3 bg-gradient-to-br from-primary-500/20 to-primary-600/20 rounded-xl w-fit mb-4">
                    <feature.icon className="w-6 h-6 text-primary-700" />
                  </div>
                  <h3 className="text-xl font-semibold text-slate-900 mb-2">{feature.title}</h3>
                  <p className="text-slate-600">{feature.description}</p>
                </Card>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* How It Works Section */}
      <section id="how-it-works" className="py-32 px-6 relative bg-gradient-to-b from-slate-50 via-slate-50/50 to-slate-50">
        <div className="max-w-7xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6 }}
            className="text-center space-y-4 mb-16"
          >
            <span className="text-primary-700 font-semibold uppercase tracking-wider text-sm">Pipeline</span>
            <h2 className="text-4xl md:text-5xl font-bold text-slate-900">How It Works</h2>
            <p className="text-lg text-slate-600 max-w-2xl mx-auto">
              From CT volume to colorized threat — a complete pipeline with validated models at each step.
            </p>
          </motion.div>

          <div className="grid md:grid-cols-4 gap-4 relative">
            {/* Connecting line */}
            <div className="hidden md:block absolute top-14 left-1/4 right-1/4 h-0.5 bg-gradient-to-r from-transparent via-primary-500/30 to-transparent" />

            {[
              { step: '01', title: 'DRR Projection', desc: 'Generate CT projections from 3D volume using digitally reconstructed radiographs', icon: Cpu },
              { step: '02', title: 'Paired Data', desc: 'Align CT projections with real X-ray photos and binary threat masks', icon: Layers },
              { step: '03', title: 'Fine-tuning', desc: 'Transfer learning from STCray pretrained RegionUNet on paired threat data', icon: Brain },
              { step: '04', title: 'Colorization', desc: 'Inference on new CT views — luminance + mask → Lab chroma → RGB output', icon: Sparkles },
            ].map((item, i) => (
              <motion.div
                key={item.step}
                initial={{ opacity: 0, y: 30 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.15, duration: 0.5 }}
                className="relative"
              >
                <Card variant="glass" padding="lg" className="h-full text-center relative z-10">
                  <div className="text-3xl font-bold text-primary-700/50 mb-2">{item.step}</div>
                  <div className="p-3 bg-gradient-to-br from-primary-500/20 to-primary-600/20 rounded-xl w-fit mx-auto mb-4">
                    <item.icon className="w-7 h-7 text-primary-700" />
                  </div>
                  <h3 className="text-lg font-semibold text-slate-900 mb-2">{item.title}</h3>
                  <p className="text-sm text-slate-600">{item.desc}</p>
                </Card>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Playground Section */}
      <section id="playground" className="py-32 px-6 relative">
        <div className="max-w-7xl mx-auto">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.6 }}
            className="text-center space-y-4 mb-12"
          >
            <span className="text-primary-700 font-semibold uppercase tracking-wider text-sm">Interactive Demo</span>
            <h2 className="text-4xl md:text-5xl font-bold text-slate-900">Try It Yourself</h2>
            <p className="text-lg text-slate-600 max-w-2xl mx-auto">
              Upload your own CT projection or select from our curated samples. 
              Watch the AI colorize threats in real-time with side-by-side comparison.
            </p>
          </motion.div>

          <Card variant="elevated" padding="xl" className="relative overflow-hidden">
            <div className="absolute inset-0 bg-gradient-to-br from-primary-500/5 via-transparent to-primary-600/5" />
            <div className="relative grid lg:grid-cols-2 gap-12 items-center">
              <div>
                <h3 className="text-2xl md:text-3xl font-bold text-slate-900 mb-4">Real-time Colorization Playground</h3>
                <p className="text-slate-600 mb-8 text-lg">
                  Experience the full pipeline in your browser. Upload images, choose models, 
                  adjust settings, and download results — all powered by our FastAPI backend.
                </p>
                <ul className="space-y-3 mb-8">
                  {[
                    'Drag & drop CT/X-ray images (up to 50MB)',
                    'Auto mask generation or manual mask upload',
                    'Multiple model variants (pretrained, fine-tuned)',
                    'Interactive before/after comparison slider',
                    'Download high-quality PNG results',
                    'Sample gallery with validated test images',
                  ].map((item, i) => (
                    <motion.li
                      key={i}
                      initial={{ opacity: 0, x: -20 }}
                      whileInView={{ opacity: 1, x: 0 }}
                      viewport={{ once: true }}
                      transition={{ delay: 0.2 + i * 0.05 }}
                      className="flex items-center gap-3 text-slate-700"
                    >
                      <div className="w-6 h-6 rounded-full bg-primary-500/20 flex items-center justify-center flex-shrink-0">
                        <Sparkles className="w-3.5 h-3.5 text-primary-700" />
                      </div>
                      <span>{item}</span>
                    </motion.li>
                  ))}
                </ul>
                <Button size="xl" onClick={scrollToPlayground} className="w-full sm:w-auto">
                  <Sparkles className="w-5 h-5 mr-2" />
                  Open Playground
                  <ArrowRight className="w-5 h-5 ml-2" />
                </Button>
              </div>

              {/* Preview Mockup */}
              <div className="relative">
                <div className="aspect-video rounded-2xl overflow-hidden bg-slate-50 border border-slate-200 shadow-2xl relative">
                  <div className="absolute inset-0 grid grid-cols-2">
                    <div className="relative bg-gradient-to-br from-slate-100 to-slate-50 flex items-center justify-center">
                      <div className="text-center p-4">
                        <div className="w-24 h-24 mx-auto mb-4 rounded-xl bg-slate-50/50 flex items-center justify-center">
                          <Eye className="w-12 h-12 text-slate-600" />
                        </div>
                        <p className="text-slate-600 font-medium">Original CT</p>
                        <p className="text-slate-600 text-sm mt-1">Grayscale projection</p>
                      </div>
                    </div>
                    <div className="relative bg-gradient-to-br from-primary-500/10 to-primary-600/10 flex items-center justify-center">
                      <div className="text-center p-4">
                        <div className="w-24 h-24 mx-auto mb-4 rounded-xl bg-slate-50/50 flex items-center justify-center">
                          <Sparkles className="w-12 h-12 text-primary-700" />
                        </div>
                        <p className="text-slate-900 font-medium">Colorized</p>
                        <p className="text-slate-600 text-sm mt-1">AI-generated chroma</p>
                      </div>
                    </div>
                  </div>
                  {/* Slider mockup */}
                  <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300 -translate-x-1/2" />
                  <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 flex flex-col items-center gap-1 bg-white/20 backdrop-blur-sm rounded-full p-2">
                    <ChevronDown className="w-4 h-4 text-slate-700" />
                    <ChevronDown className="w-4 h-4 text-slate-700" rotate={180} />
                  </div>
                </div>
                {/* Floating badges */}
                <motion.div
                  animate={{ y: [0, -10, 0] }}
                  transition={{ duration: 3, repeat: Infinity }}
                  className="absolute -top-4 -right-4"
                >
                  <div className="glass px-3 py-1.5 rounded-xl text-xs font-medium text-primary-700 flex items-center gap-1">
                    <Zap className="w-3 h-3" />
                    <span>&lt;1s inference</span>
                  </div>
                </motion.div>
                <motion.div
                  animate={{ y: [0, -10, 0] }}
                  transition={{ duration: 3, repeat: Infinity, delay: 0.5 }}
                  className="absolute -bottom-4 -left-4"
                >
                  <div className="glass px-3 py-1.5 rounded-xl text-xs font-medium text-slate-700 flex items-center gap-1">
                    <Target className="w-3 h-3" />
                    <span>Lab ab MAE: 0.065</span>
                  </div>
                </motion.div>
              </div>
            </div>
          </Card>
        </div>
      </section>

      {/* Footer */}
      <footer className="py-16 px-6 border-t border-slate-100">
        <div className="max-w-7xl mx-auto">
          <div className="grid md:grid-cols-4 gap-8 mb-12">
            <div className="md:col-span-2">
              <div className="flex items-center gap-2 mb-4">
                <div className="p-2 bg-gradient-to-br from-primary-500 to-primary-600 rounded-xl">
                  <Zap className="w-6 h-6 text-white" />
                </div>
                <span className="text-xl font-bold text-slate-900">X-CAD</span>
              </div>
              <p className="text-slate-600 max-w-md">
                Advanced AI-powered X-ray threat colorization for security research. 
                Built with RegionUNet, PyTorch, and modern web technologies.
              </p>
            </div>
            <div>
              <h4 className="font-semibold text-slate-900 mb-4">Resources</h4>
              <ul className="space-y-2 text-slate-600">
                <li><a href="#" className="hover:text-primary-700 transition-colors">Documentation</a></li>
                <li><a href="#" className="hover:text-primary-700 transition-colors">API Reference</a></li>
                <li><a href="#" className="hover:text-primary-700 transition-colors">Research Papers</a></li>
                <li><a href="#" className="hover:text-primary-700 transition-colors">Model Zoo</a></li>
              </ul>
            </div>
            <div>
              <h4 className="font-semibold text-slate-900 mb-4">Community</h4>
              <ul className="space-y-2 text-slate-600">
                <li><a href="#" className="hover:text-primary-700 transition-colors">GitHub</a></li>
                <li><a href="#" className="hover:text-primary-700 transition-colors">Discord</a></li>
                <li><a href="#" className="hover:text-primary-700 transition-colors">Twitter</a></li>
                <li><a href="#" className="hover:text-primary-700 transition-colors">Blog</a></li>
              </ul>
            </div>
          </div>
          <div className="flex flex-col md:flex-row items-center justify-between gap-4 pt-8 border-t border-slate-100">
            <p className="text-slate-600 text-sm">
              © 2024 X-CAD Research. Open source under MIT license.
            </p>
            <div className="flex items-center gap-6">
              <a href="#" className="text-slate-600 hover:text-primary-700 transition-colors" aria-label="GitHub">
                <Github className="w-5 h-5" />
              </a>
              <a href="#" className="text-slate-600 hover:text-primary-700 transition-colors" aria-label="Twitter">
                <Twitter className="w-5 h-5" />
              </a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  )
}