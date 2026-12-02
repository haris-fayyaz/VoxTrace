# VoxTrace Frontend

React + Vite + TypeScript, GSAP + ScrollTrigger, WaveSurfer.js, Recharts, React Router, Axios, React Dropzone, Sonner, Lucide, Radix Tabs. Plain CSS (no Tailwind).

## Run locally

Requires Node.js 20 or newer (see `.nvmrc` and `engines` in `package.json`).

```bash
npm install
npm run dev        # http://localhost:5173
```

`.env` is set to `VITE_USE_MOCK=true`, so it runs without a backend. In mock mode every number is demo data, labelled **Demo** in the UI,
and a generated 12-second synthetic sample is loaded (turn off with `AUTO_LOAD_SAMPLE` in `src/config/theme.ts`).

## Use the real backend

The frontend and the API share one origin. All JSON endpoints are under `/api`, so no CORS setup is needed.

1. Set `VITE_USE_MOCK=false` in `.env` and leave `VITE_API_BASE_URL` empty.
2. Start FastAPI on `http://localhost:8000`. In dev, Vite proxies `/api` to it (see `vite.config.ts`).
3. Restart `npm run dev` after changing `.env`.

Production: `npm run build` uses `.env.production` (`VITE_USE_MOCK=false`, empty base URL). Serve `dist/` from the same origin as the API.

```bash
npm run build      # outputs dist/
npm run preview
npm run typecheck
```

## API contract used

| Endpoint | Used for |
| --- | --- |
| `POST /api/predict` (multipart: `file` up to 25 MB, `save_history` `"true"`/`"false"`) | Result card, segment timeline; returns `history_id` when saved |
| `GET /api/model` | Model Insights, selected model |
| `GET /api/performance` | Analytics (test and dev metrics), model comparison, Model Insights experiments |
| `GET /api/stats` | Monitoring, request statistics |
| `GET /api/drift` | Monitoring, drift, champion vs challenger, model history |
| `GET /api/history?limit=&offset=` | History page (newest first, default 20, max 100) |
| `DELETE /api/history/{id}` | Delete one saved recording (204; 404 if missing or not yours) |
| `DELETE /api/history` | Delete all saved recordings of this browser (`{"deleted": n}`) |

**Visitor id.** Every request to `/api/*` carries `X-Visitor-Id`, an anonymous UUID v4 generated once and kept in `localStorage` (in memory if storage is blocked). It is added in one place, the axios instance in `src/services/api.ts`, and it is the only thing that scopes History.

Errors are HTTP 4xx or 5xx with `{"detail": "message"}`, shown as-is. Types are in `src/types/`, calls in `src/services/`.
Endpoint paths can be overridden with `VITE_*_PATH` variables (see `.env.example`).

History and consent:

- The toggle "Save this recording to my history" is on by default and its value is kept in `localStorage` (the only other thing stored besides the visitor id and the theme choice). It is sent as `save_history`.
- History cards play audio with a native `<audio>` element using the signed `audio_url` (about 15 minutes). If playback fails the card asks to refresh the list, which fetches fresh links. In mock mode there is no audio and entries live in memory only.
- No audio or results are stored in the browser.

Notes on what the UI shows:

- Audio is analysed in 4 s windows every 2 s. The file verdict comes from the mean window score. Only the first 60 s are analysed, and the result card says so when a file is cut.
- Confidence is score-based (distance of the mean score from the decision threshold). It is not a calibrated probability, and the card says so.
- With mock mode off, no placeholder values are shown. Missing data shows an empty state, and a null latency shows "n/a".

## Customising

- **Styling:** `src/styles/voxtrace.css` (light theme measured from the mockup, dark theme at the end of the file).
- **Fonts:** Bricolage Grotesque, Instrument Sans and IBM Plex Mono are bundled from the `@fontsource` packages (imported in `src/main.tsx`), so the app makes no external requests.
- **Hero artwork:** `public/hero-art.webp` and `public/hero-art-dark.webp`.
- **Motion:** `src/animations/`. Timings come from `MOTION` and `ease` in `animationConfig.ts`. Everything respects "reduce motion".
- **Recording:** the microphone is opened with echo cancellation, noise suppression and auto gain off, and stops at 60 s. Recordings are converted to WAV in the browser.
- **Accepted files:** MP3, WAV, M4A, FLAC, OGG (what the browser can decode), up to 25 MB.

## Troubleshooting

- **Microphone not working:** needs `http://localhost` or HTTPS plus browser permission.
- **"Cannot reach the VoxTrace API":** backend not running, or not on `http://localhost:8000` for the dev proxy.
- **Changed `.env` but nothing changed:** restart `npm run dev`.
- **`npm install` fails:** delete `node_modules` and `package-lock.json`, then run it again.
