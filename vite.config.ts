/// <reference types="vitest/config" />
import path from 'path';
import { fileURLToPath } from 'url';
import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// https://vite.dev/config/
export default defineConfig({
  // Relative base so the single-file build works from any subpath (GitHub Pages included)
  base: './',
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, 'src'),
    },
  },
  test: {
    exclude: ['e2e/**', 'node_modules/**'],
    coverage: {
      provider: 'v8',
      include: ['src/physics/**'],
      reporter: ['text', 'html'],
      // Baseline measured 2026-12-17: 64.21 stmts / 51.64 branch / 72.07 funcs / 64.94 lines (floor - 2)
      thresholds: {
        statements: 62,
        branches: 49,
        functions: 70,
        lines: 62,
      },
    },
  },
});
