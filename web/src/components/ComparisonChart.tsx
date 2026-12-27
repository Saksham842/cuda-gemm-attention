import { useEffect, useRef } from 'react';
import gsap from 'gsap';

export interface ChartDatum {
  readonly name: string;
  readonly gflops: number;
  readonly ms: number;
  readonly isOurs: boolean;
}

interface ComparisonChartProps {
  series: readonly ChartDatum[];
  ceiling: number;
  ceilingLabel: string;
  stepId: string;
}

export function ComparisonChart({
  series,
  ceiling,
  ceilingLabel,
  stepId,
}: ComparisonChartProps) {
  const svgRef = useRef<SVGSVGElement>(null);

  const width = 620;
  const height = 270;
  const padLeft = 56;
  const padRight = 20;
  const padTop = 30;
  const padBottom = 56;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxVal = Math.max(ceiling, ...series.map((d) => d.gflops)) * 1.12;
  const yOf = (val: number) => padTop + plotH - (val / maxVal) * plotH;
  const ceilingY = yOf(ceiling);

  const slotW = plotW / series.length;
  const barW = Math.min(64, slotW * 0.56);

  useEffect(() => {
    const ctx = gsap.context(() => {
      gsap.fromTo(
        '.chart-bar',
        { scaleY: 0, transformOrigin: 'bottom center' },
        { scaleY: 1, duration: 0.75, stagger: 0.08, ease: 'power4.out' }
      );
      gsap.fromTo(
        '.chart-label',
        { opacity: 0, y: 6 },
        { opacity: 1, y: 0, duration: 0.5, stagger: 0.07, delay: 0.25, ease: 'power3.out' }
      );
    }, svgRef);

    return () => ctx.revert();
  }, [stepId]);

  return (
    <div className="border border-[#222222] bg-[#0E0E0E] p-4 sm:p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="font-mono-tabular text-[11px] tracking-[0.18em] uppercase text-[#8A8982]">
          Measured Throughput (GFLOPS, Median of 20)
        </span>
        <span className="font-mono-tabular text-[11px] tracking-[0.14em] uppercase text-[#FF2A00]">
          ● Active Step
        </span>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label={`Throughput comparison chart for step ${stepId}`}
      >
        {/* Horizontal Grid Lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = maxVal * frac;
          const y = yOf(val);
          return (
            <g key={frac}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke="#1A1A1A"
                strokeWidth={1}
              />
              <text
                x={padLeft - 8}
                y={y + 3}
                textAnchor="end"
                fill="#5A5955"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val >= 1000 ? `${(val / 1000).toFixed(1)}k` : val.toFixed(0)}
              </text>
            </g>
          );
        })}

        {/* Reference Ceiling Line */}
        <line
          x1={padLeft}
          x2={width - padRight}
          y1={ceilingY}
          y2={ceilingY}
          stroke="#6E6D68"
          strokeDasharray="4 4"
          strokeWidth={1.2}
        />
        <text
          x={width - padRight}
          y={ceilingY - 7}
          textAnchor="end"
          fill="#A09F98"
          fontSize="10"
          fontFamily="JetBrains Mono, monospace"
        >
          {ceilingLabel}
        </text>

        {/* Bars */}
        {series.map((d, idx) => {
          const x = padLeft + idx * slotW + (slotW - barW) / 2;
          const barTop = yOf(d.gflops);
          const barH = Math.max(3, padTop + plotH - barTop);
          const fill = d.isOurs ? '#FF2A00' : '#2C2C2A';
          const textFill = d.isOurs ? '#FF2A00' : '#B8B7B0';

          return (
            <g key={d.name}>
              <rect
                className="chart-bar"
                x={x}
                y={barTop}
                width={barW}
                height={barH}
                fill={fill}
              />
              <text
                className="chart-label"
                x={x + barW / 2}
                y={barTop - 7}
                textAnchor="middle"
                fill={textFill}
                fontSize="10.5"
                fontWeight={d.isOurs ? '700' : '500'}
                fontFamily="JetBrains Mono, monospace"
              >
                {d.gflops >= 1000
                  ? d.gflops.toLocaleString(undefined, { maximumFractionDigits: 0 })
                  : d.gflops.toFixed(1)}
              </text>
              <text
                x={x + barW / 2}
                y={padTop + plotH + 16}
                textAnchor="middle"
                fill={d.isOurs ? '#F4F3EE' : '#7E7D77'}
                fontSize="9.5"
                fontWeight={d.isOurs ? '600' : '400'}
                fontFamily="JetBrains Mono, monospace"
              >
                {d.name}
              </text>
              <text
                x={x + barW / 2}
                y={padTop + plotH + 30}
                textAnchor="middle"
                fill="#5A5955"
                fontSize="8.8"
                fontFamily="JetBrains Mono, monospace"
              >
                {d.ms.toFixed(d.ms >= 100 ? 1 : 2)} ms
              </text>
            </g>
          );
        })}

        {/* Baseline Axis */}
        <line
          x1={padLeft}
          x2={width - padRight}
          y1={padTop + plotH}
          y2={padTop + plotH}
          stroke="#222222"
          strokeWidth={1.2}
        />
      </svg>
    </div>
  );
}
