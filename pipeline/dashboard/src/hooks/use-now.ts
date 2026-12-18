import { useEffect, useState } from "react";

/** Current time in ms, ticking while active. */
export function useNow(active: boolean, intervalMs = 100): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    setNow(Date.now());
    if (!active) return;
    const t = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(t);
  }, [active, intervalMs]);
  return now;
}

export function runElapsed(run: { createdAt: string; finishedAt: string | null; elapsedSeconds: number }, now: number) {
  if (run.finishedAt) return run.elapsedSeconds;
  return Math.max(0, (now - Date.parse(run.createdAt)) / 1000);
}
