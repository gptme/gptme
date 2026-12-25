import type { KeyboardEvent } from 'react';

/**
 * Whether a key press belongs to the input method (Japanese, Chinese, Korean...)
 * rather than to the page, such as the Enter that accepts a suggested word.
 *
 * WebKit sends that Enter after compositionend, with isComposing false and
 * keyCode 229, so the flag alone is not enough.
 */
export function isImeKey(e: KeyboardEvent): boolean {
  return e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229;
}
