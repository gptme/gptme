/*
Pure helpers of the streaming markdown parser (smd.js).
*/

import { EQUATION_BLOCK, EQUATION_INLINE, PARAGRAPH } from './smd';

/**
 * @param {number} charcode
 * @returns {boolean} */
export function is_digit(charcode) {
  return charcode >= 48 && charcode <= 57;
}

/**
 * CommonMark underscore delimiter rules. Unlike asterisks, underscores cannot
 * open or close emphasis inside a word. Symbols count as punctuation too.
 * @param {string} left
 * @param {string} right
 */
export function underscore_flanking(left, right) {
  const leftWhitespace = !left || /\s/u.test(left);
  const rightWhitespace = !right || /\s/u.test(right);
  const leftPunctuation = /[\p{P}\p{S}]/u.test(left);
  const rightPunctuation = /[\p{P}\p{S}]/u.test(right);
  const leftFlanking = !rightWhitespace && (!rightPunctuation || leftWhitespace || leftPunctuation);
  const rightFlanking =
    !leftWhitespace && (!leftPunctuation || rightWhitespace || rightPunctuation);
  return {
    open: leftFlanking && (!rightFlanking || leftPunctuation),
    close: rightFlanking && (!leftFlanking || rightPunctuation),
  };
}

/**
 * How far a line is from opening a list item, quote or heading.
 * The indent is capped, so that a long run of spaces is not held (and copied
 * again for every character) until the line is known.
 * @param   {string} line Text after the newline, as far as it is known
 * @returns {1 | 0 | -1} 1 a block marker, 0 could still become one, -1 not one */
export function block_marker_state(line) {
  if (/^[ \t]{0,40}(?:[-*+] |>|#{1,6} |\d{1,9}\. )/.test(line)) return 1;
  return /^[ \t]{0,40}(?:[-*+]|#{1,6}|\d{1,9}\.?)?$/.test(line) ? 0 : -1;
}

/**
 * Newline inside an equation that began after text on its line (`- pid: $$`).
 * A following line that starts a list item, quote or heading cannot belong to
 * it: the equation was never closed, so it goes back to plain text (its opener
 * is already in the text). A blank line is left to the parser, which ends it there.
 * Called with the newline in `pending`; `-`, `>` and the like are held in
 * `pending` until the line is known to be a marker or not.
 * @param   {import('./smd').Parser} p
 * @param   {string} char The character after `pending`
 * @param   {(p: import('./smd').Parser, chunk: string) => void} write
 * @returns {boolean} the character is handled */
export function equation_line_start(p, char, write) {
  if (char === '\n' && p.pending === '\n') return false;
  const held = p.pending + char;
  const state = block_marker_state(held.slice(1));
  if (state === 0) {
    p.pending = held;
    return true;
  }
  if (state === -1) {
    // Not a marker: the held characters are equation text. Only the first
    // line after the opener can end it, so a later `+ b` line of a closed
    // equation stays math.
    if (held.slice(1).trim()) p.eq_literal = '';
    if (p.token === EQUATION_INLINE && p.dollar_len === p.len) {
      // A nested `$` ends at this newline, even when the next line is not a block.
      // Replay held prefixes through the parser's normal newline handler.
      p.eq_literal = '';
      p.pending = '\n';
      write(p, held.slice(1));
      return true;
    }
    p.text += p.pending;
    p.pending = char;
    return true;
  }
  const { renderer } = p;
  if (p.text) {
    renderer.add_text(renderer.data, p.text);
    p.text = '';
  }
  p.eq_literal = '';
  // A `$PPID` inside the `$$` is an equation too: unwrap every open one.
  do {
    p.len -= 1;
    p.token = /** @type {import('./smd').Token} */ (p.tokens[p.len]);
    if (renderer.unwrap_token) renderer.unwrap_token(renderer.data, '');
    else renderer.end_token(renderer.data);
  } while (p.token === EQUATION_BLOCK || p.token === EQUATION_INLINE);
  if (p.dollar_len > p.len) p.dollar_len = 0;
  p.pending = '\n';
  write(p, held.slice(1));
  return true;
}

/**
 * Display math is a `$$` or `\\[` alone on its line, in a plain paragraph: a blank
 * line stays in it and only the closing delimiter ends it. `p.eq_display` is 0 (not
 * display math), 1 (a `$$` whose line has not ended yet) or 2 (display math; a
 * `\\[` always is). It drops to 0 once no such block is open, and a `$` inside
 * display math is plain text.
 * @param   {import('./smd').Parser} p
 * @param   {string} char The character about to be processed
 * @returns {number} The new `p.eq_display` */
export function display_next(p, char) {
  if (p.eq_display === 0) return 0;
  const block = p.tokens.lastIndexOf(EQUATION_BLOCK, p.len);
  if (block < 1 || p.tokens[block - 1] !== PARAGRAPH) return 0;
  if (p.eq_display !== 1 || char === ' ' || char === '\t') return p.eq_display;
  return char === '\n' ? 2 : 0;
}

/**
 * At a newline: the equation stays open. A `$` equation ends with its line;
 * `\\(` and `$$` blocks end at a blank line, as in TeX; display math does not.
 * @param   {import('./smd').Parser} p
 * @param   {string} char The character after the newline
 * @returns {boolean} */
export function equation_continues(p, char) {
  if (p.token === EQUATION_BLOCK && p.eq_display === 2) return true;
  const open =
    p.token === EQUATION_BLOCK || (p.token === EQUATION_INLINE && p.dollar_len !== p.len);
  return open && char !== '\n';
}
