/*
Pure helpers of the streaming markdown parser (smd.js).
*/

/**
 * @param {number} charcode
 * @returns {boolean} */
export function is_digit(charcode) {
  switch (charcode) {
    case 48:
    case 49:
    case 50:
    case 51:
    case 52:
    case 53:
    case 54:
    case 55:
    case 56:
    case 57:
      return true;
    default:
      return false;
  }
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
 * @param   {string} line Text after the newline, as far as it is known
 * @returns {1 | 0 | -1} 1 a block marker, 0 could still become one, -1 not one */
export function block_marker_state(line) {
  if (/^[ \t]*(?:[-*+] |> |#{1,6} |\d{1,9}\. )/.test(line)) return 1;
  return /^[ \t]*(?:[-*+>]|#{1,6}|\d{1,9}\.?)?$/.test(line) ? 0 : -1;
}

/**
 * Newline inside an equation that began after text on its line (`- pid: $$`).
 * A following line that starts a list item, quote or heading cannot belong to
 * it: the equation was never closed, so it goes back to its literal source.
 * Called with the newline in `pending`; `-`, `>` and the like are held in
 * `pending` until the line is known to be a marker or not.
 * @param   {import('./smd').Parser} p
 * @param   {string} char The character after `pending`
 * @param   {(p: import('./smd').Parser, chunk: string) => void} write
 * @returns {boolean} the character is handled */
export function equation_line_start(p, char, write) {
  const held = p.pending + char;
  const state = block_marker_state(held.slice(1));
  if (state === 0) {
    p.pending = held;
    return true;
  }
  if (state === -1) {
    // Not a marker: the held characters are equation text. Only the first
    // line after the opener can end it, so a later `+ b` line of a closed
    // equation stays math. A blank line says nothing and keeps the check.
    if (held.slice(1).trim()) p.eq_literal = '';
    p.text += p.pending;
    p.pending = char;
    return true;
  }
  const { renderer, eq_literal } = p;
  if (p.text) {
    renderer.add_text(renderer.data, p.text);
    p.text = '';
  }
  p.eq_literal = '';
  p.len -= 1;
  p.token = /** @type {import('./smd').Token} */ (p.tokens[p.len]);
  if (renderer.unwrap_token) renderer.unwrap_token(renderer.data, eq_literal);
  else renderer.end_token(renderer.data);
  p.pending = '\n';
  write(p, held.slice(1));
  return true;
}
