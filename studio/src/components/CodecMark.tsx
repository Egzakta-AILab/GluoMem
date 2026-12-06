export function CodecMark({ type }: { type: "I" | "P" | "B" }) {
  return (
    <span className={`codec-mark codec-${type}`} title={`${type}-frame`}>
      {type}
    </span>
  );
}

export function GluoMemLogo() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <polygon
        points="12,2.5 20.5,7.25 20.5,16.75 12,21.5 3.5,16.75 3.5,7.25"
        stroke="currentColor"
        strokeWidth="1.5"
      />
      <line x1="12" y1="2.5" x2="12" y2="21.5" stroke="currentColor" strokeWidth="1.2" opacity="0.45" />
      <line x1="3.5" y1="7.25" x2="20.5" y2="16.75" stroke="currentColor" strokeWidth="1.2" opacity="0.45" />
      <line x1="20.5" y1="7.25" x2="3.5" y2="16.75" stroke="currentColor" strokeWidth="1.2" opacity="0.45" />
      <circle cx="12" cy="12" r="2.2" fill="var(--accent-trace)" />
    </svg>
  );
}
