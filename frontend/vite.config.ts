import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // In production the frontend and API share one origin. In local dev, forward /api to FastAPI.
    proxy: { '/api': 'http://localhost:8000' },
  },
});
