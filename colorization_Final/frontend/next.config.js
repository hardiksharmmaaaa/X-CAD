/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  images: {
    remotePatterns: [
      {
        protocol: 'http',
        hostname: 'localhost',
        port: '8000',
        pathname: '/sample-image/**',
      },
      {
        protocol: 'https',
        hostname: '**',
      },
    ],
  },
  async rewrites() {
    return [
      {
        source: '/api/backend/:path*',
        destination: `${process.env.API_BASE_URL || 'http://127.0.0.1:8000'}/:path*`,
      },
    ]
  },
  experimental: {
    optimizePackageImports: ['lucide-react', 'framer-motion'],
  },
}

const isVercel = process.env.VERCEL === '1'

// Vercel manages the output directory and serverless runtime on its own.
// Locally (Docker / start-local.ps1), use standalone output in .next-production.
module.exports = {
  ...nextConfig,
  ...(isVercel
    ? {}
    : {
        output: 'standalone',
        distDir: '.next-production',
      }),
}