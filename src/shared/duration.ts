/**
 * Compact human-readable duration for live estimates: "45 s", "16 min",
 * "2.4 h". Values are estimates, so precision beyond one significant unit is
 * noise; callers decide the surrounding wording ("left", "to the cap", ...).
 */
export function formatDurationCompact(totalSeconds: number): string {
  const safe = Number.isFinite(totalSeconds) ? Math.max(0, totalSeconds) : 0
  if (safe < 60) {
    return `${Math.max(1, Math.round(safe))} s`
  }
  if (safe < 3600) {
    const minutes = safe / 60
    return minutes < 10 ? `${minutes.toFixed(1).replace(/\.0$/, '')} min` : `${Math.round(minutes)} min`
  }
  const hours = safe / 3600
  return hours < 10 ? `${hours.toFixed(1).replace(/\.0$/, '')} h` : `${Math.round(hours)} h`
}
