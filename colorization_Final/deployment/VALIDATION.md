# Validation on 2026-12-04

- All 57 packaged model/image/mask files passed size and SHA-256 verification.
- The two specialist weights matched the audited model registry hashes.
- All nine backend regression tests passed with CPU inference, including image
  downloads, knife/wrench inference, background preservation and browser CORS.
- Next.js 15.5.29 production build passed, including TypeScript validation.
- npm installation/audit reported zero known dependency vulnerabilities after
  pinning PostCSS 8.5.34 and overriding the older transitive copy.
- All deployment assets are tracked; no node_modules, build caches or local
  environment files are included. Each checkpoint is below 100 MiB.

Local validation used Windows, Node.js 24.19.0, Python 3.14 and PyTorch 2.13.0.
The portable Dockerfile targets Python 3.11 and CPU PyTorch on Linux. Docker is not
installed in the preparation environment, so the actual image build/run remains
to be verified on a Docker-capable host. No live service has been published.
