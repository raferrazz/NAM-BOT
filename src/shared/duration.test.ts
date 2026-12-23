import { describe, expect, it } from 'vitest'
import { formatDurationCompact } from './duration'

describe('formatDurationCompact', () => {
  it('formats seconds under a minute', () => {
    expect(formatDurationCompact(0)).toBe('1 s')
    expect(formatDurationCompact(4)).toBe('4 s')
    expect(formatDurationCompact(59.4)).toBe('59 s')
  })

  it('formats minutes with one decimal below ten minutes', () => {
    expect(formatDurationCompact(60)).toBe('1 min')
    expect(formatDurationCompact(16 * 60)).toBe('16 min')
    expect(formatDurationCompact(9 * 60 + 36)).toBe('9.6 min')
  })

  it('formats whole minutes above ten minutes without decimals', () => {
    expect(formatDurationCompact(45 * 60)).toBe('45 min')
  })

  it('formats hours with one decimal below ten hours', () => {
    expect(formatDurationCompact(3600)).toBe('1 h')
    expect(formatDurationCompact(2.4 * 3600)).toBe('2.4 h')
    expect(formatDurationCompact(23 * 3600)).toBe('23 h')
  })

  it('clamps invalid input to seconds', () => {
    expect(formatDurationCompact(Number.NaN)).toBe('1 s')
    expect(formatDurationCompact(-30)).toBe('1 s')
  })
})
