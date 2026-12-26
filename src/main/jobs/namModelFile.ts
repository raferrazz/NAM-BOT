import { readFileSync } from 'node:fs'
import { atomicWriteFileSync } from '../persistence/atomicFile'

/**
 * .nam files are written by the trainer from a template, not a JSON library,
 * and their number formatting is deliberate: floats always carry a decimal
 * point ("48000.0", "1.0") because some NAM players' JSON parsers tell
 * integers from floats and reject a float field written as an integer.
 *
 * Rewriting the whole file with JSON.stringify would collapse those back to
 * "48000" and "1". Everything here therefore edits only the metadata member
 * and leaves the rest of the file byte-for-byte as the trainer wrote it.
 */

interface MemberSpan {
  /** Index of the first character of the value (after the colon and spaces). */
  valueStart: number
  /** Index one past the last character of the value. */
  valueEnd: number
}

function skipString(text: string, start: number): number {
  // text[start] is the opening quote; returns the index one past the closing quote.
  let escaped = false
  for (let index = start + 1; index < text.length; index += 1) {
    const char = text[index]
    if (escaped) {
      escaped = false
    } else if (char === '\\') {
      escaped = true
    } else if (char === '"') {
      return index + 1
    }
  }
  return -1
}

/**
 * Index one past the JSON value that starts at `start`, or -1 when the text
 * ends first. Objects and arrays scan with escape-aware brace matching;
 * strings and scalars (numbers, true, false, null) end at their first
 * natural boundary.
 */
function scanValueEnd(text: string, start: number): number {
  const first = text[start]

  if (first === '"' ) {
    return skipString(text, start)
  }

  if (first === '{' || first === '[') {
    let depth = 0
    let inString = false
    let escaped = false
    for (let index = start; index < text.length; index += 1) {
      const char = text[index]
      if (inString) {
        if (escaped) {
          escaped = false
        } else if (char === '\\') {
          escaped = true
        } else if (char === '"') {
          inString = false
        }
        continue
      }
      if (char === '"') {
        inString = true
      } else if (char === '{' || char === '[') {
        depth += 1
      } else if (char === '}' || char === ']') {
        depth -= 1
        if (depth === 0) {
          return index + 1
        }
      }
    }
    return -1
  }

  for (let index = start; index < text.length; index += 1) {
    const char = text[index]
    if (char === ',' || char === '}' || char === ']') {
      return trimScalarEnd(text, index)
    }
  }
  return trimScalarEnd(text, text.length)
}

function trimScalarEnd(text: string, end: number): number {
  while (end > 0 && /\s/.test(text[end - 1])) {
    end -= 1
  }
  return end
}

/**
 * Find the top-level `"key": value` member of a JSON object without parsing
 * the whole file. String contents and escapes are honored, so braces, colons
 * and quote characters inside strings never confuse the scan. Returns null
 * when the member is absent.
 */
function findTopLevelMember(text: string, key: string): MemberSpan | null {
  const keyPattern = `"${key}"`
  let index = 0
  let depth = 0

  while (index < text.length) {
    const char = text[index]

    if (char === '"') {
      if (depth === 1 && text.startsWith(keyPattern, index)) {
        const afterKey = index + keyPattern.length
        let cursor = afterKey
        while (cursor < text.length && /\s/.test(text[cursor])) {
          cursor += 1
        }
        if (text[cursor] === ':') {
          let valueStart = cursor + 1
          while (valueStart < text.length && /\s/.test(text[valueStart])) {
            valueStart += 1
          }
          const valueEnd = scanValueEnd(text, valueStart)
          if (valueEnd === -1) {
            return null
          }
          return { valueStart, valueEnd }
        }
      }
      const stringEnd = skipString(text, index)
      if (stringEnd === -1) {
        return null
      }
      index = stringEnd
      continue
    }

    if (char === '{' || char === '[') {
      depth += 1
    } else if (char === '}' || char === ']') {
      depth -= 1
    }

    index += 1
  }

  return null
}

/** Read only the top-level metadata object of a .nam file. */
export function readNamModelMetadata(path: string): Record<string, unknown> | null {
  let parsed: unknown
  try {
    parsed = JSON.parse(readFileSync(path, 'utf8'))
  } catch {
    return null
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return null
  }
  const metadata = (parsed as Record<string, unknown>).metadata
  if (typeof metadata !== 'object' || metadata === null || Array.isArray(metadata)) {
    return null
  }
  return metadata as Record<string, unknown>
}

/**
 * Write a copy of the .nam at `sourcePath` to `destinationPath` with its
 * top-level metadata replaced by `metadata`. Every byte outside the metadata
 * member — sample rates, weights, scales, all of the trainer's deliberate
 * float formatting — is preserved exactly.
 */
export function writeNamModelWithMetadata(
  sourcePath: string,
  destinationPath: string,
  metadata: Record<string, unknown>
): void {
  const text = readFileSync(sourcePath, 'utf8')
  const serialized = JSON.stringify(metadata)
  const member = findTopLevelMember(text, 'metadata')

  let nextText: string
  if (member) {
    nextText = text.slice(0, member.valueStart) + serialized + text.slice(member.valueEnd)
  } else {
    const closing = text.lastIndexOf('}')
    if (closing === -1) {
      throw new Error('The model file does not contain a JSON object.')
    }
    const opening = text.indexOf('{')
    const onlyWhitespace = text.slice(opening + 1, closing).trim().length === 0
    const prefix = onlyWhitespace ? '' : ','
    nextText = text.slice(0, closing) + `${prefix}"metadata": ${serialized}` + text.slice(closing)
  }

  atomicWriteFileSync(destinationPath, nextText, { backup: false })
}
