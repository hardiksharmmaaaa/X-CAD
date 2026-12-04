import type { Metadata, Viewport } from 'next'
import { Inter, JetBrains_Mono } from 'next/font/google'
import './globals.css'

const inter = Inter({
  subsets: ['latin'],
  display: 'swap',
  variable: '--font-inter',
})

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  display: 'swap',
  variable: '--font-mono',
})

export const metadata: Metadata = {
  title: 'X-CAD | Threat Colorization',
  description: 'Advanced AI-powered X-ray threat colorization using RegionUNet deep learning models',
  keywords: ['X-ray', 'colorization', 'AI', 'deep learning', 'security', 'threat detection'],
  authors: [{ name: 'X-CAD Research' }],
  openGraph: {
    title: 'X-CAD | Threat Colorization',
    description: 'Advanced AI-powered X-ray threat colorization',
    type: 'website',
  },
}

export const viewport: Viewport = {
  themeColor: '#f8fafc',
  width: 'device-width',
  initialScale: 1,
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable} antialiased`}>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
      </head>
      <body className="bg-slate-50 text-slate-950 min-h-screen">
        {children}
      </body>
    </html>
  )
}