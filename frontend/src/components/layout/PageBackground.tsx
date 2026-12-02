// Layered page background: gradients are in CSS, the animated ribbons are drawn here.
export default function PageBackground() {
  return (
    <div className="page-bg" aria-hidden>
      <svg className="ribbons" viewBox="0 0 1672 430" preserveAspectRatio="none">
        <defs>
          <linearGradient id="rbA" x1="0" x2="1"><stop offset="0" stopColor="#3F8AF8" /><stop offset=".55" stopColor="#7FA8FF" /><stop offset="1" stopColor="#B9A7FF" /></linearGradient>
          <linearGradient id="rbB" x1="0" x2="1"><stop offset="0" stopColor="#8A6CF5" /><stop offset=".5" stopColor="#B7A4FF" /><stop offset="1" stopColor="#C79BFF" /></linearGradient>
          <linearGradient id="rbC" x1="0" x2="1"><stop offset="0" stopColor="#5C7BFF" /><stop offset="1" stopColor="#AA6BFF" /></linearGradient>
        </defs>
        <path d="M-40 250C190 175 380 335 640 272S1010 185 1260 300 1560 335 1720 255V430H-40Z" fill="url(#rbA)" opacity=".62" />
        <path d="M-40 335C250 268 430 388 710 335S1110 262 1390 345 1610 335 1720 300V430H-40Z" fill="url(#rbB)" opacity=".5" />
        <path d="M-40 262C190 190 380 345 640 285S1010 205 1260 312 1560 345 1720 268" fill="none" stroke="#fff" strokeOpacity=".75" strokeWidth="3" />
        <path d="M1180 430C1330 265 1500 255 1720 190V430Z" fill="url(#rbC)" opacity=".45" />
      </svg>
    </div>
  );
}
