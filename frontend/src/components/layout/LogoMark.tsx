export default function LogoMark() {
  const bars: [number, number][] = [[3, 12], [12, 28], [21, 42], [30, 42], [39, 28], [48, 12]];
  return (
    <svg viewBox="0 0 60 48" aria-hidden>
      <defs><linearGradient id="lg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#A5B0FF" /><stop offset="1" stopColor="#6D5CFF" /></linearGradient></defs>
      <g fill="url(#lg)">{bars.map(([x, h]) => <rect key={x} className="logo-bar" x={x} y={24 - h / 2} width="5" height={h} rx="2.5" />)}</g>
    </svg>
  );
}
