import { defineConfig } from 'vite'

declare const process: { env: Record<string, string | undefined> }

// Backend target for the dev proxy. Override to run against another instance:
//   DEJAVIEW_API=http://localhost:8765 npm run dev
const api = process.env.DEJAVIEW_API ?? 'http://localhost:8000'

export default defineConfig({
  // No React plugin needed: Vite compiles TSX with the automatic JSX runtime.
  oxc: { jsx: { runtime: 'automatic' } },
  server: {
    host: true,
    proxy: {
      '/api': { target: api, changeOrigin: true },
      '/files': { target: api, changeOrigin: true },
    },
  },
  // The static demo (VITE_DEMO=1) also ships the snapshot written by scripts/export_static_demo.py.
  publicDir: process.env.VITE_DEMO === '1' ? 'demo-public' : 'public',
  build: { outDir: process.env.VITE_DEMO === '1' ? 'dist-demo' : 'dist' },
})
