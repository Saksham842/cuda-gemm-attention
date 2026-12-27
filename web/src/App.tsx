import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { TopBar } from './components/TopBar';
import { Hero } from './components/Hero';
import { StepView } from './components/StepView';
import { STORY_DATA } from './data/storyData';

const EDITORIAL_EASE: [number, number, number, number] = [0.16, 1, 0.3, 1];

export function App() {
  // -1 = Hero, 0..3 = Steps 01..04
  const [activeStep, setActiveStep] = useState<number>(-1);
  const totalSteps = STORY_DATA.steps.length;

  const goPrev = () => setActiveStep((prev) => Math.max(-1, prev - 1));
  const goNext = () => setActiveStep((prev) => Math.min(totalSteps - 1, prev + 1));

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        goNext();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        goPrev();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const progressPct = activeStep < 0 ? 0 : ((activeStep + 1) / totalSteps) * 100;

  return (
    <div className="min-h-screen bg-[#0A0A0A] text-[#F4F3EE] pt-14">
      <TopBar
        activeStep={activeStep}
        onSelectStep={setActiveStep}
        onPrev={goPrev}
        onNext={goNext}
      />

      {/* Hairline Progress Indicator */}
      <div className="fixed top-14 left-0 right-0 z-40 h-[2px] bg-[#161616]">
        <motion.div
          className="h-full bg-[#FF2A00]"
          initial={{ width: 0 }}
          animate={{ width: `${progressPct}%` }}
          transition={{ duration: 0.55, ease: EDITORIAL_EASE }}
        />
      </div>

      <main>
        <AnimatePresence mode="wait">
          {activeStep < 0 ? (
            <motion.div
              key="hero"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              transition={{ duration: 0.4, ease: EDITORIAL_EASE }}
            >
              <Hero onStart={() => setActiveStep(0)} />
            </motion.div>
          ) : (
            <motion.div
              key={STORY_DATA.steps[activeStep].id}
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -14 }}
              transition={{ duration: 0.4, ease: EDITORIAL_EASE }}
            >
              <StepView step={STORY_DATA.steps[activeStep]} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

export default App;
