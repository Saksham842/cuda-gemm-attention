import { useEffect, useRef } from 'react';
import gsap from 'gsap';

export interface DiffLine {
  readonly type: 'add' | 'del' | 'ctx';
  readonly code: string;
}

interface CodeDiffProps {
  title: string;
  lines: readonly DiffLine[];
  stepId: string;
}

export function CodeDiff({ title, lines, stepId }: CodeDiffProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const ctx = gsap.context(() => {
      gsap.fromTo(
        '.diff-line',
        { opacity: 0, x: -10 },
        { opacity: 1, x: 0, duration: 0.45, stagger: 0.04, ease: 'power3.out' }
      );
    }, containerRef);

    return () => ctx.revert();
  }, [stepId]);

  return (
    <div ref={containerRef} className="border border-[#222222] bg-[#0D0D0D]">
      <div className="flex items-center justify-between border-b border-[#222222] px-4 py-2.5">
        <span className="font-mono-tabular text-[11px] tracking-[0.14em] uppercase text-[#8A8982]">
          {title}
        </span>
        <span className="font-mono-tabular text-[10px] tracking-[0.16em] uppercase text-[#FF2A00]">
          CUDA C++
        </span>
      </div>

      <pre className="overflow-x-auto p-4 font-mono-tabular text-[11.5px] leading-[1.65]">
        {lines.map((line, i) => {
          const isAdd = line.type === 'add';
          const isDel = line.type === 'del';
          return (
            <div
              key={`${stepId}-${i}`}
              className={`diff-line px-2 whitespace-pre ${
                isAdd
                  ? 'border-l-2 border-[#FF2A00] bg-[#FF2A00]/[0.07] text-[#F4F3EE]'
                  : isDel
                  ? 'border-l-2 border-[#444440] bg-[#141414] text-[#787770]'
                  : 'border-l-2 border-transparent text-[#8A8982]'
              }`}
            >
              {line.code}
            </div>
          );
        })}
      </pre>
    </div>
  );
}
