// Unicode properties include astral tags/selectors, not just BMP bidi/zero-width characters.
const INVISIBLE_CHARS = /[\p{Cc}\p{Cf}\p{Default_Ignorable_Code_Point}\u2028\u2029]/gu;

/** Render control and bidi characters visibly (\n, \u{202e}) instead of acting on them. */
export function escapeInvisibleChars(text: string, keepNewlines = false): string {
  return text.replace(/\\/g, '\\\\').replace(INVISIBLE_CHARS, (ch) => {
    if (keepNewlines && ch === '\n') return ch;
    if (ch === '\n') return '\\n';
    if (ch === '\r') return '\\r';
    if (ch === '\t') return '\\t';
    return `\\u{${ch.codePointAt(0)!.toString(16)}}`;
  });
}
