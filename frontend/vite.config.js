import { defineConfig } from "vite";

export default defineConfig({
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/video': {
        target: "http://127.0.0.1:8000",
        changeOrigin: false
      },
      '/auth': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: false
      },
      '/coach': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: false
      },
      // Shot statistics and outcome labels (same prefix as Caddy's /api/*).
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: false
      },
      '/results': 'http://127.0.0.1:8000',
    }
  }
});
