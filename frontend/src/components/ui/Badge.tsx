import type { ReactNode } from 'react';

const tone = { ok: 'b-ok', bad: 'b-bad', info: 'b-info' };
export default function Badge({ t = 'info', children }: { t?: keyof typeof tone; children: ReactNode }) {
  return <span className={`badge-s ${tone[t]}`}>{children}</span>;
}
