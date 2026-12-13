'use client'

import Link from 'next/link'
import { Navbar } from '@/components/Navbar'
import { Upload, Brain, Zap, BarChart3, ArrowRight, Radio, Wifi, TrendingUp, Cpu, FlaskConical } from 'lucide-react'

export default function Home() {
  const features = [
    {
      icon: Upload,
      title: 'Upload Dataset',
      description: 'Import signal data in CSV, NPY, or WAV formats',
      href: '/upload'
    },
    {
      icon: Brain,
      title: 'Train Model',
      description: 'Configure and train the CNN classifier',
      href: '/training'
    },
    {
      icon: Zap,
      title: 'Make Predictions',
      description: 'Classify new modulation signals in real-time',
      href: '/predict'
    },
    {
      icon: FlaskConical,
      title: 'Test All 11 Types',
      description: 'Upload CSV files and test all modulation classes at once',
      href: '/test'
    },
    {
      icon: BarChart3,
      title: 'View Analytics',
      description: 'Analyze performance metrics and ROC curves',
      href: '/analytics'
    }
  ]

  const modulationTypes = [
    { name: '8PSK', fullName: '8 Phase Shift Keying', description: 'Phase modulation with 8 states' },
    { name: 'AM-DSB', fullName: 'Amplitude Modulation - Double Sideband', description: 'Analog amplitude modulation transmitting both sidebands' },
    { name: 'AM-SSB', fullName: 'Amplitude Modulation - Single Sideband', description: 'Analog amplitude modulation transmitting a single sideband' },
    { name: 'BPSK', fullName: 'Binary Phase Shift Keying', description: 'Uses 2 phase states (0° and 180°) for binary data' },
    { name: 'CPFSK', fullName: 'Continuous Phase Frequency Shift Keying', description: 'Frequency modulation with continuous phase' },
    { name: 'GFSK', fullName: 'Gaussian Frequency Shift Keying', description: 'FSK with Gaussian filtering to smooth transitions' },
    { name: 'PAM4', fullName: 'Pulse Amplitude Modulation 4-level', description: 'Amplitude modulation with 4 discrete levels' },
    { name: 'QAM16', fullName: '16-Quadrature Amplitude Modulation', description: 'Combines phase and amplitude in 16 states' },
    { name: 'QAM64', fullName: '64-Quadrature Amplitude Modulation', description: 'Combines phase and amplitude in 64 states' },
    { name: 'QPSK', fullName: 'Quadrature Phase Shift Keying', description: 'Uses 4 phase states (45°, 135°, 225°, 315°) for data' },
    { name: 'WBFM', fullName: 'Wideband Frequency Modulation', description: 'Analog wideband frequency modulation' }
  ]

  return (
    <main className="min-h-screen bg-background">
      <Navbar />

      {/* Hero Section */}
      <section className="relative overflow-hidden pt-12 pb-20 md:pt-24 md:pb-32">
        <div className="absolute inset-0 -z-10">
          <div className="absolute top-0 left-1/4 w-96 h-96 bg-primary/5 rounded-full blur-3xl"></div>
          <div className="absolute bottom-0 right-1/4 w-96 h-96 bg-accent/5 rounded-full blur-3xl"></div>
        </div>

        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center">
            <div className="inline-flex items-center justify-center px-4 py-2 rounded-full bg-secondary mb-6">
              <Radio className="w-4 h-4 text-primary mr-2" />
              <span className="text-sm font-medium text-primary">AI-Powered Signal Analysis</span>
            </div>

            <h1 className="text-4xl md:text-6xl font-bold text-foreground mb-6 leading-tight">
              Modulation Signal<br />Classification Platform
            </h1>

            <p className="text-lg text-muted-foreground mb-8 max-w-2xl mx-auto">
              Leverage deep learning to automatically classify 11 wireless modulation types including BPSK, QPSK, 8PSK, QAM16, QAM64, WBFM, and more — with real-time inference.
            </p>

            <div className="flex flex-col sm:flex-row gap-4 justify-center">
              <Link
                href="/predict"
                className="inline-flex items-center justify-center px-8 py-3 rounded-lg bg-primary text-primary-foreground font-semibold hover:bg-primary/90 transition-colors"
              >
                Start Predicting
                <ArrowRight className="ml-2 w-5 h-5" />
              </Link>
              <Link
                href="/upload"
                className="inline-flex items-center justify-center px-8 py-3 rounded-lg border border-border bg-card text-foreground font-semibold hover:bg-secondary transition-colors"
              >
                Upload Data
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="py-16 md:py-24 border-t border-border">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center mb-12">
            <h2 className="text-3xl md:text-4xl font-bold text-foreground mb-4">
              Complete Signal Analysis Workflow
            </h2>
            <p className="text-lg text-muted-foreground">
              Everything you need for modulation classification
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {features.map((feature) => {
              const Icon = feature.icon
              return (
                <Link
                  key={feature.href}
                  href={feature.href}
                  className="group relative overflow-hidden rounded-xl border border-border bg-card p-6 hover:border-primary hover:shadow-lg transition-all"
                >
                  <div className="absolute inset-0 bg-gradient-to-br from-primary/10 to-accent/10 opacity-0 group-hover:opacity-100 transition-opacity"></div>
                  <div className="relative z-10">
                    <div className="inline-flex items-center justify-center w-12 h-12 rounded-lg bg-secondary mb-4">
                      <Icon className="w-6 h-6 text-primary" />
                    </div>
                    <h3 className="text-lg font-semibold text-foreground mb-2">
                      {feature.title}
                    </h3>
                    <p className="text-sm text-muted-foreground">
                      {feature.description}
                    </p>
                    <div className="mt-4 flex items-center text-primary opacity-0 group-hover:opacity-100 transition-opacity">
                      <span className="text-sm font-medium">Get Started</span>
                      <ArrowRight className="ml-2 w-4 h-4" />
                    </div>
                  </div>
                </Link>
              )
            })}
          </div>
        </div>
      </section>

      {/* Modulation Types Section */}
      <section className="py-16 md:py-24 bg-secondary">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center mb-12">
            <h2 className="text-3xl md:text-4xl font-bold text-foreground mb-4">
              Supported Modulation Types
            </h2>
            <p className="text-lg text-muted-foreground">
              Detect and classify these advanced modulation schemes
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {modulationTypes.map((mod) => (
              <div
                key={mod.name}
                className="rounded-xl border border-border bg-card p-8"
              >
                <div className="flex items-start justify-between mb-4">
                  <div>
                    <h3 className="text-2xl font-bold text-primary mb-1">
                      {mod.name}
                    </h3>
                    <p className="text-sm text-muted-foreground">
                      {mod.fullName}
                    </p>
                  </div>
                  <Wifi className="w-6 h-6 text-accent mt-1" />
                </div>
                <p className="text-foreground">
                  {mod.description}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Stats Section */}
      <section className="py-16 md:py-24 border-t border-border">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            <div className="text-center">
              <Cpu className="w-8 h-8 text-primary mx-auto mb-4" />
              <p className="text-3xl font-bold text-foreground mb-2">98%</p>
              <p className="text-muted-foreground">Model Accuracy</p>
            </div>
            <div className="text-center">
              <TrendingUp className="w-8 h-8 text-primary mx-auto mb-4" />
              <p className="text-3xl font-bold text-foreground mb-2">Real-time</p>
              <p className="text-muted-foreground">Instant Classification</p>
            </div>
            <div className="text-center">
              <Zap className="w-8 h-8 text-primary mx-auto mb-4" />
              <p className="text-3xl font-bold text-foreground mb-2">Fast</p>
              <p className="text-muted-foreground">Optimized Performance</p>
            </div>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="py-16 md:py-24 bg-gradient-to-r from-primary/5 to-accent/5 border-t border-border">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
          <h2 className="text-3xl md:text-4xl font-bold text-foreground mb-4">
            Ready to Classify Signals?
          </h2>
          <p className="text-lg text-muted-foreground mb-8">
            Start with our prediction tool or upload your own dataset to train a custom model
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <Link
              href="/predict"
              className="inline-flex items-center justify-center px-8 py-3 rounded-lg bg-primary text-primary-foreground font-semibold hover:bg-primary/90 transition-colors"
            >
              Try Prediction
            </Link>
            <Link
              href="/training"
              className="inline-flex items-center justify-center px-8 py-3 rounded-lg border border-border bg-card text-foreground font-semibold hover:bg-secondary transition-colors"
            >
              Train Model
            </Link>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-border bg-card py-12">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-8 mb-8">
            <div>
              <h4 className="font-semibold text-foreground mb-4">Product</h4>
              <ul className="space-y-2 text-sm text-muted-foreground">
                <li><Link href="/predict" className="hover:text-primary transition-colors">Predict</Link></li>
                <li><Link href="/analytics" className="hover:text-primary transition-colors">Analytics</Link></li>
                <li><Link href="/training" className="hover:text-primary transition-colors">Training</Link></li>
              </ul>
            </div>
            <div>
              <h4 className="font-semibold text-foreground mb-4">Resources</h4>
              <ul className="space-y-2 text-sm text-muted-foreground">
                <li><a href="#" className="hover:text-primary transition-colors">Documentation</a></li>
                <li><a href="#" className="hover:text-primary transition-colors">GitHub</a></li>
                <li><a href="#" className="hover:text-primary transition-colors">API Docs</a></li>
              </ul>
            </div>
            <div>
              <h4 className="font-semibold text-foreground mb-4">Company</h4>
              <ul className="space-y-2 text-sm text-muted-foreground">
                <li><a href="#" className="hover:text-primary transition-colors">About</a></li>
                <li><a href="#" className="hover:text-primary transition-colors">Blog</a></li>
                <li><a href="#" className="hover:text-primary transition-colors">Contact</a></li>
              </ul>
            </div>
            <div>
              <h4 className="font-semibold text-foreground mb-4">Legal</h4>
              <ul className="space-y-2 text-sm text-muted-foreground">
                <li><a href="#" className="hover:text-primary transition-colors">Privacy</a></li>
                <li><a href="#" className="hover:text-primary transition-colors">Terms</a></li>
                <li><a href="#" className="hover:text-primary transition-colors">License</a></li>
              </ul>
            </div>
          </div>
          <div className="border-t border-border pt-8">
            <p className="text-center text-sm text-muted-foreground">
              © 2024 SignalAI. Powered by PyTorch and Next.js.
            </p>
          </div>
        </div>
      </footer>
    </main>
  )
}
