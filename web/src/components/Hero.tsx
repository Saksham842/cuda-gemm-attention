import { useEffect, useRef } from 'react';
import gsap from 'gsap';
import { ArrowRight } from 'lucide-react';
import { STORY_DATA } from '../data/storyData';

interface HeroProps {
  onStart: () => void;
}

export function Hero({ onStart }: HeroProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({ defaults: { ease: 'power4.out' } });

      tl.fromTo(
        '.hero-line',
        { yPercent: 110, opacity: 0 },
        { yPercent: 0, opacity: 1, duration: 0.95, stagger: 0.09 }
      )
        .fromTo(
          '.hero-rule',
          { scaleX: 0, transformOrigin: 'left center' },
          { scaleX: 1, duration: 0.8, stagger: 0.1 },
          '-=0.55'
        )
        .fromTo(
          '.hero-fade',
          { y: 18, opacity: 0 },
          { y: 0, opacity: 1, duration: 0.7, stagger: 0.08 },
          '-=0.5'
        );
    }, containerRef);

    return () => ctx.revert();
  }, []);

  const { meta } = STORY_DATA;

  return (
    <section
      ref={containerRef}
      className="mx-auto flex min-h-[calc(100vh-3.5rem)] max-w-[1440px] flex-col justify-between px-4 py-10 sm:px-8 sm:py-14"
    >
      {/* Top Hardware Tag */}
      <div className="hero-fade flex flex-wrap items-center justify-between gap-4 border-b border-[#222222] pb-4">
        <div className="flex items-center gap-3">
          <span className="h-2 w-2 bg-[#FF2A00]" />
          <span className="font-mono-tabular text-xs tracking-[0.2em] uppercase text-[#F4F3EE]">
            {meta.gpu} · {meta.arch} · {meta.architecture}
          </span>
        </div>
        <span className="font-mono-tabular text-xs tracking-[0.15em] uppercase text-[#6E6D68]">
          {meta.sms} SMs · {meta.vram} · {meta.clocks}
        </span>
      </div>

      {/* Center Display Headline */}
      <div className="my-auto py-10 sm:py-16">
        <p className="hero-fade mb-4 font-mono-tabular text-xs tracking-[0.22em] uppercase text-[#FF2A00]">
          CASE STUDY // 01 → 04
        </p>

        <h1 className="font-display text-[clamp(2.6rem,7.2vw,6.8rem)] font-extrabold leading-[0.92] tracking-[-0.04em] text-[#F4F3EE] uppercase">
          <span className="block overflow-hidden">
            <span className="hero-line block">FROM NAIVE</span>
          </span>
          <span className="block overflow-hidden">
            <span className="hero-line block">CUDA TO TENSOR</span>
          </span>
          <span className="block overflow-hidden">
            <span className="hero-line block text-[#FF2A00]">CORES &amp; FUSED</span>
          </span>
          <span className="block overflow-hidden">
            <span className="hero-line block">ATTENTION.</span>
          </span>
        </h1>

        <div className="hero-rule my-8 h-px w-full bg-[#222222]" />

        {/* Two Headline Measured Ratios + CTA */}
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-end">
          <div className="hero-fade grid grid-cols-1 gap-6 sm:grid-cols-2 lg:col-span-7">
            <div className="border-l border-[#222222] pl-5">
              <div className="font-display text-4xl sm:text-5xl font-extrabold tracking-tight text-[#F4F3EE] font-mono-tabular">
                {meta.heroFp32Ratio}
              </div>
              <div className="mt-1 font-mono-tabular text-xs tracking-[0.14em] uppercase text-[#8A8982]">
                of same-run cuBLAS FP32 ({meta.heroFp32Gflops.toLocaleString()} GFLOPS)
              </div>
            </div>

            <div className="border-l border-[#FF2A00] pl-5">
              <div className="font-display text-4xl sm:text-5xl font-extrabold tracking-tight text-[#FF2A00] font-mono-tabular">
                {meta.heroFp16Ratio}
              </div>
              <div className="mt-1 font-mono-tabular text-xs tracking-[0.14em] uppercase text-[#8A8982]">
                of cuBLAS FP16 Tensor Core ({meta.heroFp16Gflops.toLocaleString()} GFLOPS)
              </div>
            </div>
          </div>

          <div className="hero-fade flex flex-col items-start lg:col-span-5 lg:items-end">
            <button
              type="button"
              onClick={onStart}
              className="group inline-flex items-center gap-4 border border-[#FF2A00] bg-[#FF2A00] px-7 py-4 font-mono-tabular text-xs font-semibold tracking-[0.2em] uppercase text-[#0A0A0A] transition-all duration-300 hover:bg-transparent hover:text-[#FF2A00] cursor-pointer"
            >
              Start Walkthrough
              <ArrowRight className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-1.5" />
            </button>
            <span className="mt-3 font-mono-tabular text-[11px] tracking-[0.14em] uppercase text-[#6E6D68]">
              Use ← / → Arrow Keys or Click to Navigate
            </span>
          </div>
        </div>
      </div>

      {/* Bottom Footer Rule */}
      <div className="hero-fade flex flex-wrap items-center justify-between gap-2 border-t border-[#222222] pt-4 font-mono-tabular text-[11px] tracking-[0.15em] uppercase text-[#6E6D68]">
        <span>4096×4096 GEMM · 16×2048×64 Attention</span>
        <span>Verified against cuBLAS + CPU FP64</span>
      </div>
    </section>
  );
}
