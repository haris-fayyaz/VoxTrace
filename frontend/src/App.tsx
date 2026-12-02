import { lazy } from 'react';
import { Route, Routes } from 'react-router-dom';
import { Toaster } from 'sonner';
import AppLayout from './components/layout/AppLayout';
import Home from './pages/Home';

// The landing page loads with the app; the other pages load when first opened.
const Analytics = lazy(() => import('./pages/Analytics'));
const Documentation = lazy(() => import('./pages/Documentation'));
const History = lazy(() => import('./pages/History'));
const ModelInsights = lazy(() => import('./pages/ModelInsights'));
const Monitoring = lazy(() => import('./pages/Monitoring'));

export default function App() {
  return (
    <>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<Home />} />
          <Route path="analytics" element={<Analytics />} />
          <Route path="model-insights" element={<ModelInsights />} />
          <Route path="history" element={<History />} />
          <Route path="monitoring" element={<Monitoring />} />
          <Route path="docs" element={<Documentation />} />
          <Route path="*" element={<Home />} />
        </Route>
      </Routes>
      <Toaster position="top-right" richColors closeButton />
    </>
  );
}
