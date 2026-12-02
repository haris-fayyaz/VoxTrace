import { Route, Routes } from 'react-router-dom';
import { Toaster } from 'sonner';
import AppLayout from './components/layout/AppLayout';
import Analytics from './pages/Analytics';
import Documentation from './pages/Documentation';
import Home from './pages/Home';
import ModelInsights from './pages/ModelInsights';
import Monitoring from './pages/Monitoring';

export default function App() {
  return (
    <>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<Home />} />
          <Route path="analytics" element={<Analytics />} />
          <Route path="model-insights" element={<ModelInsights />} />
          <Route path="monitoring" element={<Monitoring />} />
          <Route path="docs" element={<Documentation />} />
          <Route path="*" element={<Home />} />
        </Route>
      </Routes>
      <Toaster position="top-right" richColors closeButton />
    </>
  );
}
