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
  build: { outDir: 'dist' },
})
