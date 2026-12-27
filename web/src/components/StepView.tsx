import { useEffect, useRef } from 'react';
import gsap from 'gsap';
import { ComparisonChart } from './ComparisonChart';
import { CodeDiff } from './CodeDiff';
import type { STORY_DATA } from '../data/storyData';

type StepItem = (typeof STORY_DATA.steps)[number];

interface StepViewProps {
  step: StepItem;
}

export function StepView({ step }: StepViewProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const counterRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({ defaults: { ease: 'power4.out' } });

      tl.fromTo(
        '.step-mask-line',
        { yPercent: 110, opacity: 0 },
        { yPercent: 0, opacity: 1, duration: 0.75, stagger: 0.08 }
      )
        .fromTo(
          '.step-rule',
          { scaleX: 0, transformOrigin: 'left center' },
          { scaleX: 1, duration: 0.65 },
          '-=0.45'
        )
        .fromTo(
          '.step-fade',
          { y: 14, opacity: 0 },
          { y: 0, opacity: 1, duration: 0.55, stagger: 0.07 },
          '-=0.4'
        );

      if (counterRef.current) {
        const counterObj = { val: 0 };
        gsap.to(counterObj, {
          val: step.headlineValue,
          duration: 0.9,
          ease: 'power3.out',
          onUpdate: () => {
            if (counterRef.current) {
              counterRef.current.textContent = counterObj.val.toLocaleString(undefined, {
                minimumFractionDigits: 2,
                maximumFractionDigits: 2,
              });
            }
          },
        });
      }
    }, rootRef);

    return () => ctx.revert();
  }, [step.id, step.headlineValue]);

  return (
    <section
      ref={rootRef}
      className="mx-auto min-h-[calc(100vh-3.5rem)] max-w-[1440px] px-4 py-8 sm:px-8 sm:py-12 flex flex-col justify-center"
    >
      <div className="grid grid-cols-1 gap-8 xl:grid-cols-12 xl:gap-10 items-start">
        {/* Left Column: Editorial Narrative + Telemetry */}
        <div className="xl:col-span-5 flex flex-col justify-between">
          <div>
            <div className="step-fade flex items-center gap-3 mb-4">
              <span className="font-mono-tabular text-xs font-bold tracking-[0.2em] text-[#FF2A00]">
                STEP {step.id}
              </span>
              <span className="h-px w-8 bg-[#222222]" />
              <span className="font-mono-tabular text-xs tracking-[0.14em] uppercase text-[#8A8982]">
                {step.subtitle}
              </span>
            </div>

            <h2 className="font-display text-4xl sm:text-5xl xl:text-[3.4rem] font-extrabold leading-[0.98] tracking-[-0.03em] text-[#F4F3EE] uppercase">
              <span className="block overflow-hidden">
                <span className="step-mask-line block">{step.title}</span>
              </span>
            </h2>

            {/* Animated Headline Metric */}
            <div className="step-fade mt-6 border-y border-[#222222] py-5">
              <div className="flex items-baseline gap-3">
                <span
                  ref={counterRef}
                  className="font-mono-tabular text-4xl sm:text-5xl font-bold tracking-tight text-[#FF2A00]"
                >
                  {step.headlineValue.toLocaleString(undefined, {
                    minimumFractionDigits: 2,
                    maximumFractionDigits: 2,
                  })}
                </span>
                <span className="font-mono-tabular text-xs tracking-[0.16em] uppercase text-[#8A8982]">
                  {step.headlineUnit}
                </span>
              </div>
              <div className="mt-2 font-mono-tabular text-xs tracking-[0.14em] uppercase text-[#F4F3EE]">
                {step.headlineDelta}
              </div>
            </div>

            <div className="step-rule my-6 h-px w-full bg-[#222222]" />

            {/* 2 Concise Bottleneck Sentences */}
            <p className="step-fade text-base sm:text-[17px] leading-[1.65] text-[#C8C7C0]">
              {step.summary}
            </p>
          </div>

          {/* 3 Monospace Telemetry Pills */}
          <div className="step-fade mt-8 grid grid-cols-1 gap-3 sm:grid-cols-3 xl:grid-cols-1 2xl:grid-cols-3">
            {step.telemetry.map((item) => (
              <div
                key={item.label}
                className="border border-[#222222] bg-[#0E0E0E] px-3.5 py-3"
              >
                <div className="font-mono-tabular text-[10px] tracking-[0.16em] uppercase text-[#6E6D68]">
                  {item.label}
                </div>
                <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#F4F3EE]">
                  {item.value}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right Column: High-Contrast Chart + Focused CUDA Diff */}
        <div className="xl:col-span-7 flex flex-col gap-5">
          <ComparisonChart
            series={step.chartSeries}
            ceiling={step.chartCeiling}
            ceilingLabel={step.chartCeilingLabel}
            stepId={step.id}
          />
          <CodeDiff
            title={step.diffTitle}
            lines={step.diffLines}
            stepId={step.id}
          />
        </div>
      </div>
    </section>
  );
}
