/** Semi-circular gauge for P(ROP) with the decision threshold marked. Pure SVG, no chart library. */
export default function ProbabilityGauge({ value, threshold }: { value: number; threshold: number }) {
  const r = 80, cx = 100, cy = 100;
  const arc = (v: number) => {
    const a = Math.PI * (1 - v);
    return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
  };
  const [ex, ey] = arc(Math.min(Math.max(value, 0), 1));
  const tick = (v: number, rr: number) => {
    const a = Math.PI * (1 - v);
    return [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
  };
  const [t1x, t1y] = tick(threshold, r - 13);
  const [t2x, t2y] = tick(threshold, r + 13);
  const large = value > 0.5 ? 1 : 0;
  return (
    <svg viewBox="0 0 200 115" className="gauge" role="img" aria-label={`P(ROP) ${(value * 100).toFixed(1)} percent`}>
      <defs>
        <linearGradient id="gauge-g" x1="0" x2="1">
          <stop offset="0" stopColor="#22D3EE" />
          <stop offset="1" stopColor="#0E7490" />
        </linearGradient>
      </defs>
      <path d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`} className="gauge-track" />
      {value > 0.001 && <path d={`M ${cx - r} ${cy} A ${r} ${r} 0 ${large} 1 ${ex} ${ey}`} className="gauge-fill" />}
      <line x1={t1x} y1={t1y} x2={t2x} y2={t2y} className="gauge-threshold" />
      <text x={cx} y={cy - 18} className="gauge-value">{(value * 100).toFixed(1)}%</text>
      <text x={cx} y={cy - 2} className="gauge-label">P(ROP) · threshold {threshold}</text>
    </svg>
  );
}
