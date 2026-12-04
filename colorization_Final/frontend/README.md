# X-CAD Threat Colorization Frontend

Modern Next.js 14 frontend for the X-CAD threat colorization system.

## Features

- 🎨 **Interactive Landing Page** - Beautiful animations with Framer Motion
- 🔬 **Playground** - Real-time colorization with side-by-side comparison
- 📤 **Drag & Drop Upload** - Support for CT/X-ray images with auto mask generation
- 🖼️ **Sample Gallery** - Curated test images from the validation dataset
- ⚡ **Real-time Progress** - Live inference progress with animated feedback
- 📱 **Responsive Design** - Works on desktop, tablet, and mobile
- 🌙 **Dark Theme** - Professional dark UI with primary teal accents

## Tech Stack

- **Framework**: Next.js 14 (App Router)
- **Language**: TypeScript
- **Styling**: Tailwind CSS
- **Animations**: Framer Motion
- **Icons**: Lucide React
- **State Management**: React Hooks

## Getting Started

### Prerequisites

- Node.js 18+
- Backend API running on `http://localhost:8000`

### Installation

```bash
cd frontend
npm install
```

### Development

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000)

### Production Build

```bash
npm run build
npm start
```

## Project Structure

```
frontend/
├── src/
│   ├── app/
│   │   ├── api/           # API route proxies
│   │   │   ├── health/
│   │   │   ├── models/
│   │   │   ├── sample-images/
│   │   │   ├── colorize/
│   │   │   └── sample-image/[type]/[filename]/
│   │   ├── globals.css    # Global styles
│   │   ├── layout.tsx     # Root layout
│   │   └── page.tsx       # Main page
│   ├── components/
│   │   ├── ui/            # Reusable UI components
│   │   │   ├── Button.tsx
│   │   │   ├── Card.tsx
│   │   │   ├── Input.tsx
│   │   │   ├── Select.tsx
│   │   │   └── Switch.tsx
│   │   ├── FileUpload.tsx
│   │   ├── ImageComparison.tsx
│   │   ├── SampleGallery.tsx
│   │   ├── Playground.tsx
│   │   └── LandingPage.tsx
│   ├── hooks/
│   │   └── useColorize.ts
│   └── lib/
│       ├── api.ts         # API client
│       └── utils.ts       # Utility functions
├── public/
├── package.json
├── tsconfig.json
├── tailwind.config.ts
├── next.config.js
└── .env.local
```

## API Integration

The frontend proxies all API requests to the FastAPI backend:

- `GET /api/health` - Backend health check
- `GET /api/models` - List available models
- `GET /api/sample-images` - Get sample image gallery
- `POST /api/colorize` - Colorize uploaded image
- `GET /api/sample-image/:type/:filename` - Proxy for sample images

## Customization

### Colors

Edit `tailwind.config.ts` to customize the color palette:

```typescript
colors: {
  primary: {
    // Teal color scale
  },
  dark: {
    // Dark theme colors
  }
}
```

### Animations

Framer Motion animations are defined in components. Key animations:
- Page transitions
- Hover effects
- Loading states
- Progress indicators
- Comparison slider

## Deployment

### Vercel (Recommended)

1. Connect your repository to Vercel
2. Set environment variables:
   - `NEXT_PUBLIC_API_URL` - Your backend URL
   - `API_BASE_URL` - Your backend URL
3. Deploy

### Docker

```dockerfile
FROM node:20-alpine
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "start"]
```

## Performance

- **Static Generation**: Landing page is statically generated
- **Image Optimization**: Next.js Image component for samples
- **Code Splitting**: Automatic per-route code splitting
- **Font Optimization**: `next/font` for Inter & JetBrains Mono

## Accessibility

- Semantic HTML
- ARIA labels and roles
- Keyboard navigation
- Focus management
- Reduced motion support
- Color contrast compliance

## License

MIT