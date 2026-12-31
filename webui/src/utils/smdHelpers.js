/*
Pure helpers of the streaming markdown parser (smd.js).
*/

import {
  BLOCKQUOTE,
  EQUATION_BLOCK,
  EQUATION_INLINE,
  ITALIC_AST,
  PARAGRAPH,
  STRIKE,
  STRONG_AST,
} from './smd';

// The most characters of a line in a code fence held back to see whether the line closes it. Each
// one goes through the held ones again, so a long run of spaces can't be held whole.
const FENCE_LINE_HELD = 200;

// At the end of a raw URL, these belong to the sentence around it.
export const URL_PUNCTUATION = '.,;:!?\'"';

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

/**
 * @param   {import('./smd').Parser} p
 * @param   {number} token
 * @param   {number} start_idx
 * @returns {number} */
export function idx_of_token(p, token, start_idx) {
  while (start_idx <= p.len) {
    if (p.tokens[start_idx] === token) {
      return start_idx;
    }
    start_idx += 1;
  }
  return -1;
}

/** `17*23` is a multiplication, whether or not emphasis is open around it. */
export function is_multiplication(
  /** @type {string} */ pending,
  /** @type {string} */ before,
  /** @type {string} */ char
) {
  return '*' === pending && /^\d$/.test(before) && /^\d$/.test(char);
}

/** @param {number} token */
export function ast_or_strike(token) {
  return token === ITALIC_AST || token === STRONG_AST || token === STRIKE;
}

/**
 * The code in a line of a fenced block, without the `>` of the quotes around the
 * block and without the indentation of its opening fence.
 * @param   {import('./smd').Parser} p
 * @param   {string} line The line, or its start
 * @returns {string | number | undefined} number: last matching quote index, undefined: too short to tell */
export function fence_line_code(p, line) {
  let i = 0;
  let matched = 0;
  for (let idx = 1; idx <= p.blockquote_idx; idx += 1) {
    if (p.tokens[idx] !== BLOCKQUOTE) continue;
    while (' ' === line[i] || '\t' === line[i]) i += 1;
    if (i === line.length) return i < FENCE_LINE_HELD ? undefined : matched;
    if ('>' !== line[i]) return matched;
    matched = idx;
    i += 1;
    // The marker takes one space after it
    if (' ' === line[i] || '\t' === line[i]) i += 1;
  }
  for (let indent = p.fence_indent; indent > 0; i += 1) {
    if (' ' === line[i]) indent -= 1;
    else if ('\t' === line[i] && indent >= 4) indent -= 4;
    else break;
  }
  return i === line.length && i < FENCE_LINE_HELD ? undefined : line.slice(i);
}

/**
 * Whether a line of a code fence closes it: at least as many backticks as
 * opened it, then only optional spaces or tabs before the end of the line. "```js" opens an example
 * inside the block instead.
 * @param   {string} code Line so far, without quote markers and the fence's indentation
 * @param   {number} backticks_count Backticks of the opening fence
 * @returns {boolean | undefined} undefined while more characters can decide it */
export function closes_fence(code, backticks_count) {
  const run = /^[ \t]*(`*)[ \t]*\r?(\n?)$/.exec(code);
  if (!run) return false;
  if (run[2]) return run[1].length >= backticks_count;
  return code.length < FENCE_LINE_HELD ? undefined : false;
}

/**
 * How much of a raw URL is the link: the punctuation after it belongs to the
 * sentence, and so does a `)` that no `(` in the URL opens.
 * @param   {string} url
 * @returns {number} */
export function url_length(url) {
  let unopened = url.split(')').length - url.split('(').length;
  let end = url.length;
  while (URL_PUNCTUATION.includes(url[end - 1]) || (')' === url[end - 1] && unopened > 0)) {
    if (')' === url[end - 1]) unopened -= 1;
    end -= 1;
  }
  return end;
}
