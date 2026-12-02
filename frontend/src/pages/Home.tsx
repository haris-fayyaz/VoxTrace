import { useState } from 'react';
import Workspace from '../components/audio/Workspace';
import DemoDialog from '../components/hero/DemoDialog';
import FeatureStrip from '../components/hero/FeatureStrip';
import HeroSection from '../components/hero/HeroSection';

export default function Home() {
  const [demo, setDemo] = useState(false);
  return (
    <>
      <HeroSection onDemo={() => setDemo(true)} />
      <Workspace />
      <FeatureStrip />
      <DemoDialog open={demo} onClose={() => setDemo(false)} />
    </>
  );
}
