# VoxTrace Frontend

Pixel-matched to the supplied VoxTrace mockup (1672 x 941). React + Vite + TypeScript, GSAP + ScrollTrigger,
WaveSurfer.js, Recharts, React Router, Axios, React Dropzone, Sonner, Lucide, Radix Tabs. Plain CSS (no Tailwind).

## 1. Install (one time)

1. Install **Node.js 20 LTS** (Node 18 also works): https://nodejs.org
2. In a terminal inside this folder:

```bash
npm install
```

## 2. Run

```bash
npm run dev
```

Open http://localhost:5173 in Chrome, Edge or Firefox.

`.env` is set to `VITE_USE_MOCK=true`, so everything works without a backend:
a generated 12-second **synthetic** sample is loaded into the workspace, and results are labelled **Demo result**.
They are not real predictions. To start with an empty workspace set `AUTO_LOAD_SAMPLE = false` in `src/config/theme.ts`.

## 3. Connect the real FastAPI backend

Edit `.env`:

```
VITE_USE_MOCK=false
VITE_API_BASE_URL=http://localhost:8000
VITE_PREDICT_PATH=/predict
```

Restart `npm run dev` after changing `.env`.

- The app sends `POST {base}{VITE_PREDICT_PATH}` as multipart form data, field name **file**.
- It expects JSON like `{"prediction":"bona_fide" | "spoof","confidence":0.987}`. Optional: `model_name`, `model_version`, `inference_time_ms`.
- These routes and fields are assumptions. Adjust `src/services/audioService.ts`, `src/types/prediction.ts` and `.env` to match your API.
- Enable CORS in FastAPI:

```python
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
```

Analytics, Model Insights and Monitoring pages use `VITE_METRICS_PATH`, `VITE_MODEL_PATH`, `VITE_DRIFT_PATH`. Response shapes: `src/types/monitoring.ts`.

## 4. Build for production

```bash
npm run build      # outputs to dist/
npm run preview
npm run typecheck  # optional strict TypeScript check
```

## 5. Customising the look

- **Fonts:** Bricolage Grotesque (headings and numbers), Instrument Sans (interface), IBM Plex Mono (times and data).
  They load from Google Fonts in `index.html`, so the first load needs internet. To self-host, install the matching
  `@fontsource-variable/*` packages and import them in `src/main.tsx`.
- **All styling:** `src/styles/voxtrace.css`. Light theme values are measured from the mockup; the dark theme is a designed
  palette (ink background, indigo glass surfaces, 1px hairlines) in the "Dark theme" section at the end of the file.
- **Hero artwork:** `public/hero-art.webp` (light) and `public/hero-art-dark.webp` (dark). Replace either with an image
  about 827 x 432 px. The waveforms, shield and chip are live elements on top.
- **Scaling:** on screens 1180px and wider the composition scales proportionally from the 1672px design.
  Below that it uses tablet (two columns) and phone (one column, top bar) layouts.
- **Motion (GSAP):** all timings come from `MOTION` and `ease` in `src/animations/animationConfig.ts`
  (fast 0.22 s, base 0.38 s, slow 0.55 s), so changing them changes the whole app. Effects: hero entrance, depth-layered
  mouse parallax, scroll parallax, cursor-reactive waveform bars, magnetic buttons, cursor light on panels and cards,
  sliding sidebar highlight, scroll reveals, ring count-up. Everything respects the system "reduce motion" setting and
  pointer effects are off on touch devices.
- **Dark theme:** the sun/moon switch in the sidebar (light is the default; the choice is remembered).

## Troubleshooting

- **Microphone not working:** needs `http://localhost` or HTTPS plus browser permission.
- **"Cannot reach the VoxTrace API":** backend not running, wrong `VITE_API_BASE_URL`, or CORS not enabled.
- **Changed `.env` but nothing changed:** stop and restart `npm run dev`.
- **`npm install` fails:** delete `node_modules` and `package-lock.json`, then run it again.
