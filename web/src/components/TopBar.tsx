import { ArrowLeft, ArrowRight, ArrowUpRight } from 'lucide-react';
import { STORY_DATA } from '../data/storyData';

interface TopBarProps {
  activeStep: number; // -1 for Hero, 0..3 for Steps 01..04
  onSelectStep: (idx: number) => void;
  onPrev: () => void;
  onNext: () => void;
}

export function TopBar({ activeStep, onSelectStep, onPrev, onNext }: TopBarProps) {
  const totalSteps = STORY_DATA.steps.length;
  const displayIndex = activeStep < 0 ? '00' : String(activeStep + 1).padStart(2, '0');

  return (
    <header className="fixed top-0 left-0 right-0 z-50 border-b border-[#222222] bg-[#0A0A0A]/90 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between px-4 sm:px-8">
        {/* Left: Step Counter + Quick Jump */}
        <div className="flex items-center gap-4 sm:gap-6">
          <button
            type="button"
            onClick={() => onSelectStep(-1)}
            className="font-mono-tabular text-xs tracking-[0.2em] uppercase text-[#F4F3EE] hover:text-[#FF2A00] transition-colors cursor-pointer"
          >
            CUDA // T4
          </button>

          <span className="h-4 w-px bg-[#222222]" aria-hidden="true" />

          <div className="font-mono-tabular text-xs tracking-[0.15em]">
            <span className="text-[#FF2A00] font-semibold">{displayIndex}</span>
            <span className="text-[#6E6D68]"> / 0{totalSteps}</span>
          </div>

          <nav className="hidden md:flex items-center gap-1" aria-label="Steps">
            {STORY_DATA.steps.map((s, idx) => {
              const isActive = activeStep === idx;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onSelectStep(idx)}
                  className={`font-mono-tabular px-2.5 py-1 text-[11px] tracking-widest transition-colors cursor-pointer border ${
                    isActive
                      ? 'border-[#FF2A00] text-[#FF2A00] bg-[#FF2A00]/10'
                      : 'border-transparent text-[#6E6D68] hover:text-[#F4F3EE] hover:border-[#222222]'
                  }`}
                >
                  {s.id}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Right: Repo Link + Prev / Next Controls */}
        <div className="flex items-center gap-3 sm:gap-5">
          <a
            href={STORY_DATA.meta.repoUrl}
            target="_blank"
            rel="noreferrer"
            className="hidden sm:inline-flex items-center gap-1 font-mono-tabular text-[11px] tracking-[0.15em] uppercase text-[#8A8982] hover:text-[#F4F3EE] transition-colors"
          >
            GitHub <ArrowUpRight className="h-3.5 w-3.5" />
          </a>

          <div className="flex items-center border border-[#222222]">
            <button
              type="button"
              onClick={onPrev}
              disabled={activeStep < 0}
              aria-label="Previous step"
              className="flex items-center gap-1.5 px-3 py-1.5 font-mono-tabular text-[11px] tracking-[0.15em] uppercase text-[#F4F3EE] hover:bg-[#141414] disabled:opacity-30 disabled:cursor-not-allowed transition-colors cursor-pointer border-r border-[#222222]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Prev</span>
            </button>
            <button
              type="button"
              onClick={onNext}
              disabled={activeStep >= totalSteps - 1}
              aria-label="Next step"
              className="flex items-center gap-1.5 px-3 py-1.5 font-mono-tabular text-[11px] tracking-[0.15em] uppercase text-[#F4F3EE] hover:bg-[#FF2A00] hover:text-[#0A0A0A] disabled:opacity-30 disabled:hover:bg-transparent disabled:hover:text-[#F4F3EE] disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              <span className="hidden sm:inline">Next</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
