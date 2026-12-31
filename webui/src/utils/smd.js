/*
Streaming Markdown Parser and Renderer
MIT License
Copyright 2024 Damian Tarnawski
https://github.com/thetarnav/streaming-markdown
*/

import {
  block_marker_state,
  equation_line_start,
  equation_continues,
  display_next,
  is_digit,
  underscore_flanking,
} from './smdHelpers';

export const DOCUMENT = 1,
  PARAGRAPH = 2,
  HEADING_1 = 3,
  HEADING_2 = 4,
  HEADING_3 = 5,
  HEADING_4 = 6,
  HEADING_5 = 7,
  HEADING_6 = 8,
  CODE_BLOCK = 9,
  CODE_FENCE = 10,
  CODE_INLINE = 11,
  ITALIC_AST = 12,
  ITALIC_UND = 13,
  STRONG_AST = 14,
  STRONG_UND = 15,
  STRIKE = 16,
  LINK = 17,
  RAW_URL = 18,
  IMAGE = 19,
  BLOCKQUOTE = 20,
  LINE_BREAK = 21,
  RULE = 22,
  LIST_UNORDERED = 23,
  LIST_ORDERED = 24,
  LIST_ITEM = 25,
  CHECKBOX = 26,
  TABLE = 27,
  TABLE_ROW = 28,
  TABLE_CELL = 29,
  MAYBE_URL = 30,
  MAYBE_TASK = 31,
  EQUATION_BLOCK = 32,
  EQUATION_INLINE = 33,
  THINKING_BLOCK = 34,
  THINKING_CONTENT = 35,
  THINKING_SUMMARY = 36;

/** @enum {(typeof Token)[keyof typeof Token]} */
export const Token = /** @type {const} */ ({
  Document: DOCUMENT,
  Blockquote: BLOCKQUOTE,
  Paragraph: PARAGRAPH,
  Heading_1: HEADING_1,
  Heading_2: HEADING_2,
  Heading_3: HEADING_3,
  Heading_4: HEADING_4,
  Heading_5: HEADING_5,
  Heading_6: HEADING_6,
  Code_Block: CODE_BLOCK,
  Code_Fence: CODE_FENCE,
  Code_Inline: CODE_INLINE,
  Italic_Ast: ITALIC_AST,
  Italic_Und: ITALIC_UND,
  Strong_Ast: STRONG_AST,
  Strong_Und: STRONG_UND,
  Strike: STRIKE,
  Link: LINK,
  Raw_URL: RAW_URL,
  Image: IMAGE,
  Line_Break: LINE_BREAK,
  Rule: RULE,
  List_Unordered: LIST_UNORDERED,
  List_Ordered: LIST_ORDERED,
  List_Item: LIST_ITEM,
  Checkbox: CHECKBOX,
  Table: TABLE,
  Table_Row: TABLE_ROW,
  Table_Cell: TABLE_CELL,
  Equation_Block: EQUATION_BLOCK,
  Equation_Inline: EQUATION_INLINE,
  Thinking_Block: THINKING_BLOCK,
  Thinking_Content: THINKING_CONTENT,
  Thinking_Summary: THINKING_SUMMARY,
});

/**
 * @param   {Token} type
 * @returns {string    } */
export function token_to_string(type) {
  switch (type) {
    case DOCUMENT:
      return 'Document';
    case BLOCKQUOTE:
      return 'Blockquote';
    case PARAGRAPH:
      return 'Paragraph';
    case HEADING_1:
      return 'Heading_1';
    case HEADING_2:
      return 'Heading_2';
    case HEADING_3:
      return 'Heading_3';
    case HEADING_4:
      return 'Heading_4';
    case HEADING_5:
      return 'Heading_5';
    case HEADING_6:
      return 'Heading_6';
    case CODE_BLOCK:
      return 'Code_Block';
    case CODE_FENCE:
      return 'Code_Fence';
    case CODE_INLINE:
      return 'Code_Inline';
    case ITALIC_AST:
      return 'Italic_Ast';
    case ITALIC_UND:
      return 'Italic_Und';
    case STRONG_AST:
      return 'Strong_Ast';
    case STRONG_UND:
      return 'Strong_Und';
    case STRIKE:
      return 'Strike';
    case LINK:
      return 'Link';
    case RAW_URL:
      return 'Raw URL';
    case IMAGE:
      return 'Image';
    case LINE_BREAK:
      return 'Line_Break';
    case RULE:
      return 'Rule';
    case LIST_UNORDERED:
      return 'List_Unordered';
    case LIST_ORDERED:
      return 'List_Ordered';
    case LIST_ITEM:
      return 'List_Item';
    case CHECKBOX:
      return 'Checkbox';
    case TABLE:
      return 'Table';
    case TABLE_ROW:
      return 'Table_Row';
    case TABLE_CELL:
      return 'Table_Cell';
    case EQUATION_BLOCK:
      return 'Equation_Block';
    case EQUATION_INLINE:
      return 'Equation_Inline';
    case THINKING_BLOCK:
      return 'Thinking_Block';
    case THINKING_CONTENT:
      return 'Thinking_Content';
    case THINKING_SUMMARY:
      return 'Thinking_Summary';
  }
}

export const HREF = 1,
  SRC = 2,
  LANG = 4,
  CHECKED = 8,
  START = 16,
  TYPE = 32;

/** @enum {(typeof Attr)[keyof typeof Attr]} */
export const Attr = /** @type {const} */ ({
  Href: HREF,
  Src: SRC,
  Lang: LANG,
  Checked: CHECKED,
  Start: START,
  Type: TYPE,
});

/**
 * @param   {Attr} type
 * @returns {string    } */
export function attr_to_html_attr(type) {
  switch (type) {
    case HREF:
      return 'href';
    case SRC:
      return 'src';
    case LANG:
      return 'class';
    case CHECKED:
      return 'checked';
    case START:
      return 'start';
    case TYPE:
      return 'type';
  }
}

/**
 * @typedef  {object      } Parser
 * @property {Any_Renderer} renderer        - {@link Renderer} interface
 * @property {string      } text            - Text to be added to the last token in the next flush
 * @property {string      } pending         - Characters for identifying tokens
 * @property {string      } previous_char   - Character before pending, retained across writes
 * @property {string      } underscore_left - Character before the current underscore run
 * @property {string      } high_surrogate  - Incomplete Unicode code point at a write boundary
 * @property {string      } url_held        - End of a raw URL that may not belong to it, not yet rendered
 * @property {string      } url             - Raw URL or link destination read so far. Kept out of
 *                                            pending: per-character reads of a growing string
 *                                            copy it each time, so long URLs became quadratic.
 * @property {Uint32Array } tokens          - Current token and it's parents (a slice of a tree)
 * @property {number      } len             - Number of tokens in types without root
 * @property {number      } mid_bold_len    - Depth of a `*` emphasis opened after text in a bold, or 0
 * @property {number      } dollar_len      - Depth of the open `$` equation (ends with its line), or 0
 * @property {number      } token           - Last token in the tree
 * @property {Uint8Array  } spaces
 * @property {string      } indent
 * @property {number      } indent_len
 * @property {0 | 1       } code_fence_body - In a {@link Token.Code_Fence}: 0 at the start of a line, 1 in its text
 * @property {number      } fence_indent    - Indentation of the opening fence, removed from each line of code
 * @property {number      } backticks_count
 * @property {number      } blockquote_idx  - For Blockquote parsing
 * @property {string      } hr_char         - For horizontal rule parsing
 * @property {number      } hr_chars        - For horizontal rule parsing
 * @property {number      } table_state
 * @property {boolean     } line_has_text   - Text was already flushed on the current line
 * @property {string      } eq_literal      - Opener of the open equation, if it began after text
 * @property {number      } eq_display      - Open `$$` or `\\[` alone on its line (a blank line stays in it): 2; `$$` still on its line: 1; else 0
 * @property {number      } thinking_state  - For thinking block parsing
 * @property {boolean     } parsing_thinking_tag
 * @property {string      } thinking_tag_buffer
 * @property {string      } thinking_tag_type - Either 'thinking' or 'think'
 */

const TOKEN_ARRAY_CAP = 24;
// Unmatched underscore openers stack up until their block ends. Stop nesting
// them well before the token array is full.
const UNDERSCORE_NEST_LIMIT = 16;
// At the end of a raw URL, these belong to the sentence around it.
const URL_PUNCTUATION = '.,;:!?\'"';

/**
 * Makes a new Parser object.
 * @param   {Any_Renderer} renderer
 * @returns {Parser      } */
export function parser(renderer) {
  const tokens = new Uint32Array(TOKEN_ARRAY_CAP);
  tokens[0] = DOCUMENT;
  return {
    renderer: renderer,
    text: '',
    pending: '',
    previous_char: '',
    underscore_left: '',
    high_surrogate: '',
    url_held: '',
    url: '',
    tokens: tokens,
    len: 0,
    mid_bold_len: 0,
    dollar_len: 0,
    token: DOCUMENT,
    code_fence_body: 0,
    fence_indent: 0,
    blockquote_idx: 0,
    hr_char: '',
    hr_chars: 0,
    backticks_count: 0,
    spaces: new Uint8Array(TOKEN_ARRAY_CAP),
    indent: '',
    indent_len: 0,
    table_state: 0,
    line_has_text: false,
    eq_literal: '',
    eq_display: 0,
    thinking_state: 0,
    parsing_thinking_tag: false,
    thinking_tag_buffer: '',
    thinking_tag_type: '',
  };
}

/**
 * Finish rendering the markdown - flushes any remaining text.
 * @param   {Parser} p
 * @returns {void  } */
export function parser_end(p) {
  if (p.pending.length > 0) {
    parser_write(p, '\n');
  }
  // Still waiting for a URL: a second newline ends it.
  if (p.pending.startsWith('](')) parser_write(p, '\n');
  for (let i = 1; i <= p.len; i += 1) {
    if (opening_literal(p.tokens[i])) {
      end_tokens_to_len(p, i - 1);
      break;
    }
  }
}

/**
 * @param   {Parser} p
 * @returns {void  } */
function add_text(p) {
  if (p.text.length === 0) return;
  console.assert(p.len > 0, 'Never adding text to root');
  if (p.pending[0] !== '\n' && /\S/.test(p.text)) p.line_has_text = true;
  p.renderer.add_text(p.renderer.data, p.text);
  p.text = '';
}

/**
 * @param   {Parser} p
 * @returns {void  } */
function end_token(p) {
  console.assert(p.len > 0, 'No nodes to end');
  p.len -= 1;
  if (p.mid_bold_len > p.len) p.mid_bold_len = 0;
  if (p.dollar_len > p.len) p.dollar_len = 0;
  p.token = /** @type {Token} */ (p.tokens[p.len]);
  p.renderer.end_token(p.renderer.data);
}

/**
 * @param   {Parser } p
 * @param   {Token  } token
 * @param   {string } [literal] For an equation: its opening delimiter
 * @returns {void   } */
function add_token(p, token, literal) {
  // A token opened inside an open equation (a code span) must not forget its opener.
  if (literal !== undefined || (p.token !== EQUATION_BLOCK && p.token !== EQUATION_INLINE))
    p.eq_literal = (p.line_has_text && literal) || '';
  if (literal !== undefined) p.eq_display = p.eq_literal ? 0 : { $$: 1, '\\[': 2 }[literal] || 0;
  /*
	 If a list doesn't start with a list item
	 it means that there was a newline after the list:

	 1. foo
	 2. bar
	 <empty line>
	 <not_a_list_item> <- new token
	*/
  if (
    (p.tokens[p.len] === LIST_ORDERED || p.tokens[p.len] === LIST_UNORDERED) &&
    token !== LIST_ITEM
  ) {
    end_token(p);
  }

  p.len += 1;
  p.tokens[p.len] = token;
  p.token = token;
  p.renderer.add_token(p.renderer.data, token);
}

/**
 * @param   {Parser} p
 * @param   {number} token
 * @param   {number} start_idx
 * @returns {number} */
function idx_of_token(p, token, start_idx) {
  while (start_idx <= p.len) {
    if (p.tokens[start_idx] === token) {
      return start_idx;
    }
    start_idx += 1;
  }
  return -1;
}

/**
 * The source delimiter of an underscore emphasis token, or '' for other tokens.
 * @param   {number} token
 * @returns {string} */
function underscore_literal(token) {
  return token === ITALIC_UND ? '_' : token === STRONG_UND ? '__' : '';
}

/** `17*23` is a multiplication, whether or not emphasis is open around it. */
function is_multiplication(
  /** @type {string} */ pending,
  /** @type {string} */ before,
  /** @type {string} */ char
) {
  return '*' === pending && /^\d$/.test(before) && /^\d$/.test(char);
}

/** @param {number} token */
function ast_or_strike(token) {
  return token === ITALIC_AST || token === STRONG_AST || token === STRIKE;
}

/** @param {number} token The opener of a token that is plain text until it closes, or ''. */
function opening_literal(token) {
  switch (token) {
    case LINK:
      return '[';
    case IMAGE:
      return '![';
    case ITALIC_AST:
      return '*';
    case STRONG_AST:
      return '**';
    case STRIKE:
      return '~~';
    default:
      return underscore_literal(token);
  }
}

/**
 * End tokens until the parser has the given length. Only block boundaries, the end of input
 * and a `**` over an inner `*` come through here, so emphasis ended this way was never closed
 * (closers call end_token) and goes back to literal text.
 * @param   {Parser} p
 * @param   {number} len
 * @returns {void  } */
function end_tokens_to_len(p, len) {
  while (p.len > len) {
    const literal = opening_literal(p.tokens[p.len]);
    if (literal && p.renderer.unwrap_token) {
      p.len -= 1;
      if (p.mid_bold_len > p.len) p.mid_bold_len = 0;
      if (p.dollar_len > p.len) p.dollar_len = 0;
      p.token = /** @type {Token} */ (p.tokens[p.len]);
      p.renderer.unwrap_token(p.renderer.data, literal);
    } else {
      end_token(p);
    }
  }
}

/**
 * @param   {Parser } p
 * @param   {Token  } list_token
 * @returns {boolean} added a new list */
function continue_or_add_list(p, list_token) {
  /* will create a new list inside the last item
	   if the amount of spaces is greater than the last one (with prefix)
	   1. foo
	      - bar      <- new nested ul
	         - baz   <- new nested ul
	      12. qux    <- cannot be nested in "baz" or "bar",
	                    so it's a new list in "foo"
	*/
  let list_idx = -1;
  let item_idx = -1;

  for (let i = p.blockquote_idx + 1; i <= p.len; i += 1) {
    if (p.tokens[i] === LIST_ITEM) {
      if (p.indent_len < p.spaces[i]) {
        item_idx = -1;
        break;
      }
      item_idx = i;
    } else if (p.tokens[i] === list_token) {
      list_idx = i;
    }
  }

  if (item_idx === -1) {
    if (list_idx === -1) {
      end_tokens_to_len(p, p.blockquote_idx);
      add_token(p, list_token);
      return true;
    }
    end_tokens_to_len(p, list_idx);
    return false;
  }
  end_tokens_to_len(p, item_idx);
  add_token(p, list_token);
  return true;
}

/**
 * Create a new list
 * or continue the last one
 * @param   {Parser } p
 * @param   {number } prefix_length
 * @returns {void   } */
function add_list_item(p, prefix_length) {
  add_token(p, LIST_ITEM);
  p.spaces[p.len] = p.indent_len + prefix_length;
  clear_root_pending(p);
  p.token = MAYBE_TASK;
}

/**
 * @param {Parser} p
 * @returns {void  } */
function clear_root_pending(p) {
  p.indent = '';
  p.indent_len = 0;
  p.pending = '';
}

/**
 * The code in a line of a fenced block, without the `>` of the quotes around the
 * block and without the indentation of its opening fence.
 * @param   {Parser} p
 * @param   {string} line The line, or its start
 * @returns {string | null | undefined} null: the line is outside the quote, undefined: too short to tell */
function fence_line_code(p, line) {
  let i = 0;
  for (let idx = 1; idx <= p.blockquote_idx; idx += 1) {
    if (p.tokens[idx] !== BLOCKQUOTE) continue;
    while (' ' === line[i] || '\t' === line[i]) i += 1;
    if (i === line.length) return undefined;
    if ('>' !== line[i]) return null;
    i += 1;
  }
  for (let indent = p.fence_indent; indent > 0; i += 1) {
    if (' ' === line[i]) indent -= 1;
    else if ('\t' === line[i] && indent >= 4) indent -= 4;
    else break;
  }
  return i === line.length ? undefined : line.slice(i);
}

/**
 * How much of a raw URL is the link: the punctuation after it belongs to the
 * sentence, and so does a `)` that no `(` in the URL opens.
 * @param   {string} url
 * @returns {number} */
function url_length(url) {
  let unopened = url.split(')').length - url.split('(').length;
  let end = url.length;
  while (URL_PUNCTUATION.includes(url[end - 1]) || (')' === url[end - 1] && unopened > 0)) {
    if (')' === url[end - 1]) unopened -= 1;
    end -= 1;
  }
  return end;
}

/**
 * Drop the pending delimiter after `char` completed it, keeping `char` as the
 * left context for underscore flanking.
 * @param {Parser} p
 * @param {string} char
 * @returns {void  } */
function consume(p, char) {
  p.pending = '';
  p.previous_char = char;
}

/**
 * Parse and render another chunk of markdown.
 * @param   {Parser} p
 * @param   {string} chunk
 * @returns {void  } */
export function parser_write(p, chunk) {
  chunk = p.high_surrogate + chunk;
  p.high_surrogate = '';
  let high_surrogate = '';
  if (/[\uD800-\uDBFF]$/.test(chunk)) {
    high_surrogate = chunk.slice(-1);
    chunk = chunk.slice(0, -1);
  }
  for (const char of chunk) {
    if (p.pending[0] === '\n') p.line_has_text = false;
    p.eq_display = display_next(p, char);
    const pending_with_char = p.pending + char;
    // pending holds the lookahead character. Keep its left context even when
    // add_text flushes at a chunk boundary (p.text may then be empty).
    const before_pending = p.pending[0] === '_' ? p.underscore_left : p.previous_char;
    // Include previous_char so a surrogate pair split across writes remains a
    // Unicode symbol, rather than misclassifying its low surrogate as a letter.
    // Only look at the tail: pending can hold a very long link or image URL.
    const last_char =
      (p.previous_char + p.pending.slice(-2)).slice(-2).match(/[\s\S]$/u)?.[0] || '';
    if (char === '_' && !p.pending.endsWith('_')) {
      p.underscore_left = last_char;
    }
    p.previous_char = last_char;

    // Emphasis, link text and alt text cannot cross a table cell or enclosing link text.
    if (
      ((p.pending === '|' || p.pending === ']') &&
        (underscore_literal(p.token) || ast_or_strike(p.token))) ||
      (p.pending === '|' &&
        (p.token === EQUATION_INLINE || p.token === EQUATION_BLOCK) &&
        before_pending !== '\\') ||
      (p.pending === '|' && (p.token === LINK || p.token === IMAGE))
    ) {
      const container = idx_of_token(p, p.pending === '|' ? TABLE_CELL : LINK, 1);
      if (container !== -1) {
        add_text(p);
        end_tokens_to_len(p, container);
      }
    }

    // An equation that began after text on its line ends at a line that starts a block.
    if (
      p.eq_literal &&
      p.pending[0] === '\n' &&
      (p.token === EQUATION_BLOCK || p.token === EQUATION_INLINE) &&
      equation_line_start(p, char, parser_write)
    )
      continue;

    /*
		Token specific checks
		*/
    switch (p.token) {
      case LINE_BREAK:
      case DOCUMENT:
      case BLOCKQUOTE:
      case LIST_ORDERED:
      case LIST_UNORDERED:
        console.assert(p.text.length === 0, 'Root should not have any text');

        switch (p.pending[0]) {
          case undefined:
            p.pending = char;
            continue;
          case ' ':
            console.assert(p.pending.length === 1);
            p.pending = char;
            p.indent += ' ';
            p.indent_len += 1;
            continue;
          case '\t':
            console.assert(p.pending.length === 1);
            p.pending = char;
            p.indent += '\t';
            p.indent_len += 4;
            continue;
          case '\n':
            console.assert(p.pending.length === 1);
            /*
				 Lists can have an empty line in between items:
				 1. foo
				 <empty>
				 2. bar
				*/
            if (p.tokens[p.len] === LIST_ITEM && p.token === LINE_BREAK) {
              end_token(p);
              p.pending = char;
              continue;
            }
            /*
				 Exit out of tokens
				 And ignore newlines in root
				*/
            end_tokens_to_len(p, p.blockquote_idx);
            p.blockquote_idx = 0;
            p.backticks_count = 0;
            p.pending = char;
            continue;
          /* Heading */
          case '#':
            switch (char) {
              case '#':
                if (p.pending.length < 6) {
                  p.pending = pending_with_char;
                  continue;
                }
                break; // fail
              case ' ':
                switch (p.pending.length) {
                  case 1:
                    add_token(p, HEADING_1);
                    clear_root_pending(p);
                    continue;
                  case 2:
                    add_token(p, HEADING_2);
                    clear_root_pending(p);
                    continue;
                  case 3:
                    add_token(p, HEADING_3);
                    clear_root_pending(p);
                    continue;
                  case 4:
                    add_token(p, HEADING_4);
                    clear_root_pending(p);
                    continue;
                  case 5:
                    add_token(p, HEADING_5);
                    clear_root_pending(p);
                    continue;
                  case 6:
                    add_token(p, HEADING_6);
                    clear_root_pending(p);
                    continue;
                }
                console.assert(false, 'Should not reach here');
            }
            break; // fail
          /* Blockquote */
          case '>': {
            const next_blockquote_idx = idx_of_token(p, BLOCKQUOTE, p.blockquote_idx + 1);

            /*
				Only when there is no blockquote to the right of blockquote_idx
				a new blockquote can be created
				*/
            if (next_blockquote_idx === -1) {
              end_tokens_to_len(p, p.blockquote_idx);
              p.blockquote_idx += 1;
              p.backticks_count = 0;
              add_token(p, BLOCKQUOTE);
            } else {
              p.blockquote_idx = next_blockquote_idx;
            }

            clear_root_pending(p);
            p.pending = char;
            continue;
          }
          /* Horizontal Rule
			   "-- - --- - --"
			*/
          case '-':
          case '*':
          case '_':
            if (p.hr_chars === 0) {
              console.assert(p.pending.length === 1, 'Pending should be one character');
              p.hr_chars = 1;
              p.hr_char = p.pending;
            }

            if (p.hr_chars > 0) {
              switch (char) {
                case p.hr_char:
                  p.hr_chars += 1;
                  p.pending = pending_with_char;
                  continue;
                case ' ':
                  p.pending = pending_with_char;
                  continue;
                case '\n':
                  if (p.hr_chars < 3) break;
                  p.renderer.add_token(p.renderer.data, RULE);
                  p.renderer.end_token(p.renderer.data);
                  p.pending = '';
                  p.hr_chars = 0;
                  continue;
              }

              p.hr_chars = 0;
            }

            /* Unordered list
				/  * foo
				/  * *bar*
				/  * **baz**
				/*/
            if ('_' !== p.pending[0] && ' ' === p.pending[1]) {
              continue_or_add_list(p, LIST_UNORDERED);
              add_list_item(p, 2);
              parser_write(p, pending_with_char.slice(2));
              continue;
            }

            break; // fail
          /* Code Fence */
          case '`':
            /*  ``?
				      ^
				*/
            if (p.pending.length < 3) {
              if ('`' === char) {
                p.pending = pending_with_char;
                p.backticks_count = pending_with_char.length;
                continue;
              }
              p.backticks_count = 0;
              break; // fail
            }

            switch (char) {
              case '`':
                /*  ````?
					       ^
					*/
                if (p.pending.length === p.backticks_count) {
                  p.pending = pending_with_char;
                  p.backticks_count = pending_with_char.length;
                } else {
                  /*  ```code`
					           ^
					*/
                  add_token(p, PARAGRAPH);
                  clear_root_pending(p);
                  p.backticks_count = 0;
                  parser_write(p, pending_with_char);
                }
                continue;
              case '\n':
                /*  ```lang\n
					            ^
					*/
                add_token(p, CODE_FENCE);
                p.fence_indent = p.indent_len;
                p.code_fence_body = 0;
                if (p.pending.length > p.backticks_count) {
                  p.renderer.set_attr(p.renderer.data, LANG, p.pending.slice(p.backticks_count));
                }
                clear_root_pending(p);
                continue;
              default:
                /*  ```lang\n
					        ^
					*/
                p.pending = pending_with_char;
                continue;
            }
          /*
			List Unordered for '+'
			The other list types are handled with HORIZONTAL_RULE
			*/
          case '+':
            if (' ' !== char) break; // fail

            continue_or_add_list(p, LIST_UNORDERED);
            add_list_item(p, 2);
            continue;
          /* List Ordered */
          case '0':
          case '1':
          case '2':
          case '3':
          case '4':
          case '5':
          case '6':
          case '7':
          case '8':
          case '9':
            /*
				12. foo
				   ^
				*/
            if ('.' === p.pending[p.pending.length - 1]) {
              if (' ' !== char) break; // fail

              if (continue_or_add_list(p, LIST_ORDERED) && p.pending !== '1.') {
                p.renderer.set_attr(p.renderer.data, START, p.pending.slice(0, -1));
              }
              add_list_item(p, p.pending.length + 1);
              continue;
            } else {
              const char_code = char.charCodeAt(0);
              if (
                46 === char_code || // '.'
                is_digit(char_code) // 0-9
              ) {
                p.pending = pending_with_char;
                continue;
              }
            }
            break; // fail
          /* Table */
          case '|':
            add_token(p, TABLE);
            add_token(p, TABLE_ROW);

            p.pending = '';
            parser_write(p, char);

            continue;
        }

        let to_write = pending_with_char;

        /* Add line break */
        if (p.token === LINE_BREAK) {
          /* Add a line break and continue in previous token */
          p.token = p.tokens[p.len];
          p.renderer.add_token(p.renderer.data, LINE_BREAK);
          p.renderer.end_token(p.renderer.data);
        } else if (p.indent_len >= 4) {
          /* Code Block */
          /*
				Case where there are additional spaces
				after the indent that makes the code block
				_________________________
				       code
				^^^^----indent
				    ^^^-part of code
				_________________________
				 \t   code
				^^-----indent
				   ^^^-part of code
				*/
          let code_start = 0;
          for (; code_start < 4; code_start += 1) {
            if (p.indent[code_start] === '\t') {
              code_start = code_start + 1;
              break;
            }
          }
          to_write = p.indent.slice(code_start) + pending_with_char;
          add_token(p, CODE_BLOCK);
        } else {
          /* Paragraph */
          add_token(p, PARAGRAPH);
        }

        clear_root_pending(p);
        parser_write(p, to_write);
        continue;
      case TABLE:
        if (p.table_state === 1) {
          switch (char) {
            case '-':
            case ' ':
            case '|':
            case ':':
              p.pending = pending_with_char;
              continue;
            case '\n':
              p.table_state = 2;
              p.pending = '';
              continue;
            default:
              end_token(p);
              p.table_state = 0;
              break;
          }
        } else {
          switch (p.pending) {
            case '|':
              add_token(p, TABLE_ROW);
              p.pending = '';
              parser_write(p, char);
              continue;
            case '\n':
              end_token(p);
              p.pending = '';
              p.table_state = 0;
              parser_write(p, char);
              continue;
          }
        }
        break;
      case TABLE_ROW:
        switch (p.pending) {
          case '':
            break;
          case '|':
            add_token(p, TABLE_CELL);
            end_token(p);
            p.pending = '';
            parser_write(p, char);
            continue;
          case '\n':
            end_token(p);
            p.table_state = Math.min(p.table_state + 1, 2);
            p.pending = '';
            parser_write(p, char);
            continue;
          default:
            add_token(p, TABLE_CELL);
            parser_write(p, char);
            continue;
        }
        break;
      case TABLE_CELL:
        if (p.pending === '|') {
          add_text(p);
          end_token(p);
          p.pending = '';
          parser_write(p, char);
          continue;
        }
        break;
      case CODE_BLOCK:
        switch (pending_with_char) {
          case '\n    ':
          case '\n   \t':
          case '\n  \t':
          case '\n \t':
          case '\n\t':
            p.text += '\n';
            p.pending = '';
            continue;
          case '\n':
          case '\n ':
          case '\n  ':
          case '\n   ':
            p.pending = pending_with_char;
            continue;
          default:
            if (p.pending.length !== 0) {
              add_text(p);
              end_token(p);
              p.pending = char;
            } else {
              p.text += char;
            }
            continue;
        }
      case CODE_FENCE:
        if (p.code_fence_body) {
          if ('\n' === char) {
            p.pending = char;
            p.code_fence_body = 0;
          } else {
            p.text += char;
          }
          continue;
        }
        {
          // pending is the line break before this line, if any, and the line so far
          const line_break = p.pending[0] === '\n' ? '\n' : '';
          const line = pending_with_char.slice(line_break.length);
          const code = fence_line_code(p, line);
          if (code === null) {
            // A line outside the quote ends the code block with it
            add_text(p);
            end_token(p);
            p.pending = '';
            p.backticks_count = 0;
            parser_write(p, line_break + line);
          } else if (code === undefined) {
            p.pending = pending_with_char;
          } else if ('\n' === char) {
            p.text += line_break + code.slice(0, -1);
            p.pending = char;
          } else if (code.trimStart() === '`'.repeat(p.backticks_count)) {
            add_text(p);
            end_token(p);
            p.pending = '';
            p.backticks_count = 0;
          } else if (/^[ \t]*`*$/.test(code)) {
            p.pending = pending_with_char;
          } else {
            p.text += line_break + code;
            p.pending = '';
            p.code_fence_body = 1;
          }
          continue;
        }
      case CODE_INLINE:
        switch (char) {
          case '`':
            if (
              pending_with_char.length ===
              p.backticks_count + Number(p.pending[0] === ' ') // 0 or 1 for space
            ) {
              add_text(p);
              end_token(p);
              consume(p, char);
              p.backticks_count = 0;
            } else {
              p.pending = pending_with_char;
            }
            continue;
          case '\n':
            p.text += p.pending;
            p.pending = '';
            p.token = LINE_BREAK;
            p.blockquote_idx = 0;
            add_text(p);
            continue;
          /* Trim space before ` */
          case ' ':
            p.text += p.pending;
            p.pending = char;
            continue;
          default:
            p.text += pending_with_char;
            p.pending = '';
            continue;
        }
      /* Checkboxes */
      case MAYBE_TASK:
        switch (p.pending.length) {
          case 0:
            if ('[' !== char) break; // fail
            p.pending = pending_with_char;
            continue;
          case 1:
            if (' ' !== char && 'x' !== char) break; // fail
            p.pending = pending_with_char;
            continue;
          case 2:
            if (']' !== char) break; // fail
            p.pending = pending_with_char;
            continue;
          case 3:
            if (' ' !== char) break; // fail
            p.renderer.add_token(p.renderer.data, CHECKBOX);
            if ('x' === p.pending[1]) {
              p.renderer.set_attr(p.renderer.data, CHECKED, '');
            }
            p.renderer.end_token(p.renderer.data);
            p.pending = ' ';
            continue;
        }

        p.token = p.tokens[p.len];
        p.pending = '';
        parser_write(p, pending_with_char);
        continue;
      case STRONG_AST:
      case STRONG_UND: {
        /** @type {string} */ let symbol = '*';
        /** @type {Token } */ let italic = ITALIC_AST;
        if (p.token === STRONG_UND) {
          symbol = '_';
          italic = ITALIC_UND;
        }

        if (is_multiplication(p.pending, before_pending, char)) break;
        if (
          symbol === '_' &&
          /^_+$/.test(p.pending) &&
          char !== '_' &&
          !underscore_flanking(before_pending, char).close
        ) {
          if (underscore_flanking(before_pending, char).open) break;
          p.text += p.pending;
          p.pending = char;
          continue;
        }
        if (symbol === '_' && /^_{1,2}$/.test(p.pending) && char === '_') {
          p.pending = pending_with_char;
          continue;
        }
        if (symbol === '_' && /^_{2,3}$/.test(p.pending) && char !== '_') {
          add_text(p);
          end_token(p);
          p.text += p.pending.slice(2);
          p.pending = char;
          continue;
        }

        if (
          symbol === p.pending &&
          (symbol !== '_' ||
            char === '_' ||
            (p.len < UNDERSCORE_NEST_LIMIT && underscore_flanking(before_pending, char).open))
        ) {
          add_text(p);
          /* **Bold**
				          ^
				*/
          if (symbol === char) {
            end_token(p);
            consume(p, char);
            continue;
          }
          /* **Bold*Bold->Em*
				          ^
				*/
          add_token(p, italic);
          if (symbol === '*') p.mid_bold_len = p.len;
          p.pending = char;
          continue;
        }

        break;
      }
      case ITALIC_AST:
      case ITALIC_UND: {
        /** @type {string} */ let symbol = '*';
        /** @type {Token } */ let strong = STRONG_AST;
        if (p.token === ITALIC_UND) {
          symbol = '_';
          strong = STRONG_UND;
        }

        if (is_multiplication(p.pending, before_pending, char)) break;
        // `match *.py` and `**f(*a, **kw)**`: a `*` or `**` after whitespace cannot close; stay literal.
        if (pending_with_char === '**' && p.mid_bold_len === p.len && /\s/.test(before_pending)) {
          p.text += pending_with_char;
          consume(p, char);
          continue;
        }
        if (symbol === '*' && p.pending === '*' && char !== '*' && /\s/.test(before_pending)) {
          p.text += p.pending;
          p.pending = char;
          continue;
        }
        if (symbol === '_' && /^_+$/.test(p.pending)) {
          if (char === '_' && p.pending.length < 3) {
            p.pending = pending_with_char;
            continue;
          }
          const flanking = underscore_flanking(before_pending, char);
          if (!flanking.open && !flanking.close) {
            p.text += p.pending;
            p.pending = char;
            continue;
          }
          if (
            p.pending === '__' &&
            flanking.open &&
            (p.tokens[p.len - 1] !== strong || !flanking.close)
          ) {
            if (p.len < UNDERSCORE_NEST_LIMIT) {
              add_text(p);
              add_token(p, strong);
            } else {
              p.text += p.pending;
            }
            p.pending = char;
            continue;
          }
          if (p.pending === '__' && p.tokens[p.len - 1] !== strong && flanking.close) {
            add_text(p);
            end_token(p);
            p.text += '_';
            p.pending = char;
            continue;
          }
          if (p.pending === '_' && !flanking.close) {
            if (flanking.open && p.len < UNDERSCORE_NEST_LIMIT) {
              add_text(p);
              add_token(p, ITALIC_UND);
              p.pending = char;
              continue;
            }
            p.text += p.pending;
            p.pending = char;
            continue;
          }
          if (p.pending === '___' && flanking.close && p.tokens[p.len - 1] === strong) {
            add_text(p);
            end_token(p);
            end_token(p);
            p.pending = char;
            continue;
          }
        }

        switch (p.pending) {
          case symbol:
            if (symbol === char) {
              /* Decide between ***bold>em**em* and **bold*bold>em***
					                             ^                       ^
					   With the help of the next character
					*/
              if (p.tokens[p.len - 1] === strong) {
                p.pending = pending_with_char;
              } else {
                /* *em**bold
					       ^
					*/
                add_text(p);
                add_token(p, strong);
                consume(p, char);
              }
            } else {
              /* *em*foo
				       ^
				*/
              add_text(p);
              end_token(p);
              p.pending = char;
            }
            continue;
          case symbol + symbol:
            const italic = p.token;
            add_text(p);
            // `**f(*args)** here`: as in CommonMark, the bold closes and its inner `*` stays.
            const mid_bold = symbol !== char && p.mid_bold_len === p.len;
            if (mid_bold) end_tokens_to_len(p, p.len - 1);
            else end_token(p);
            end_token(p);
            /* ***bold>em**em* or **bold*bold>em***
				               ^                      ^
				*/
            if (symbol !== char) {
              if (!mid_bold) add_token(p, italic);
              p.pending = char;
            } else {
              consume(p, char);
            }
            continue;
        }
        break;
      }
      case STRIKE:
        if ('~~' === pending_with_char) {
          add_text(p);
          end_token(p);
          consume(p, char);
          continue;
        }
        break;
      /* Nothing draws equations, so their delimiters stay in the text. */
      case EQUATION_BLOCK:
        if ('\\]' === pending_with_char || '$$' === pending_with_char) {
          p.text += pending_with_char;
          add_text(p);
          end_token(p);
          consume(p, char);
          continue;
        }
        break;
      case EQUATION_INLINE:
        if ('\\)' === pending_with_char || '$' === p.pending[0]) {
          p.text += '$' === p.pending[0] ? '$' : pending_with_char;
          add_text(p);
          end_token(p);

          // Only `\)` owns its `)`; the char after a closing `$` is ordinary text.
          if ('\\)' === pending_with_char) {
            consume(p, char);
          } else {
            p.pending = char;
          }
          continue;
        }
        break;
      /* Raw URLs */
      case MAYBE_URL:
        if ('http://' === pending_with_char || 'https://' === pending_with_char) {
          add_text(p);
          add_token(p, RAW_URL);
          p.url = pending_with_char;
          p.pending = char;
          p.text = pending_with_char;
        } else if ('http:/'[p.pending.length] === char || 'https:/'[p.pending.length] === char) {
          p.pending = pending_with_char;
        } else {
          p.token = p.tokens[p.len];
          parser_write(p, char);
        }
        continue;
      case LINK:
      case IMAGE:
        if (']' === p.pending) {
          /*
				[Link](url)
				     ^
				*/
          add_text(p);
          if ('(' === char) {
            p.pending = pending_with_char;
            p.url = '';
          } else {
            end_tokens_to_len(p, p.len - 1);
            p.text = ']';
            p.pending = char;
          }
          continue;
        }
        if (']' === p.pending[0] && '(' === p.pending[1]) {
          /*
				[Link](url)
				          ^
				*/
          // A URL may start on the next line, but it never spans lines after that.
          if ('\n' === char && (p.url.trim() || p.url.includes('\n'))) {
            const url = p.url.trimEnd();
            p.url = '';
            end_tokens_to_len(p, p.len - 1);
            p.text = '](' + url;
            p.pending = url ? char : '\n';
            if (!url) parser_write(p, char); // a blank line: both newlines count
          } else if (')' === char) {
            const type = p.token === LINK ? HREF : SRC;
            p.renderer.set_attr(p.renderer.data, type, p.url.trim());
            p.url = '';
            end_token(p);
            consume(p, char);
          } else {
            p.url += char;
          }
          continue;
        }
        break;
      case RAW_URL:
        /* http://example.com?
			                     ^
			*/
        {
          // Hold back what may follow the URL until it ends: punctuation and,
          // inside underscore emphasis, enough underscores to close it.
          const delimiter = underscore_literal(p.tokens[p.len - 1]);
          if (' ' === char || '\n' === char || '\\' === char) {
            let end = url_length(p.url);
            const underscores = /_*$/.exec(p.url.slice(0, end))[0].length;
            // A lone italic token cannot consume a triple closer; that path
            // only closes italic nested inside strong underscore emphasis.
            if (
              delimiter !== '' &&
              underscores >= delimiter.length &&
              underscores <= 3 &&
              (underscores !== 3 || delimiter === '__' || p.tokens[p.len - 2] === STRONG_UND) &&
              underscore_flanking(p.url[end - underscores - 1], p.url[end] || char).close
            ) {
              end = url_length(p.url.slice(0, end - underscores));
            }
            const url = p.url.slice(0, end);
            const after = p.url.slice(end);
            p.text += p.url_held.slice(0, p.url_held.length - after.length);
            p.url = '';
            p.url_held = '';
            p.renderer.set_attr(p.renderer.data, HREF, url);
            add_text(p);
            end_token(p);
            p.pending = '';
            p.previous_char = url.slice(-1);
            parser_write(p, after + char);
          } else {
            if (URL_PUNCTUATION.includes(char) || ')' === char || (delimiter && '_' === char)) {
              p.url_held += char;
            } else {
              p.text += p.url_held + char;
              p.url_held = '';
            }
            p.url += char;
            p.pending = char;
          }
        }
        continue;
      case THINKING_BLOCK:
        // Check if we're at the end of the thinking block
        const expectedClosingTagWithoutBracket = '</' + p.thinking_tag_type;
        if (p.pending === expectedClosingTagWithoutBracket) {
          if (char === '>') {
            add_text(p);
            end_token(p); // End THINKING_CONTENT
            end_token(p); // End THINKING_BLOCK
            p.pending = '';
            p.thinking_state = 0;
            p.thinking_tag_type = '';
            continue;
          }
          p.pending = pending_with_char;
          continue;
        }

        // Check if we're parsing a closing tag
        const expectedClosingTag = '</' + p.thinking_tag_type + '>';
        if (
          p.pending.startsWith(expectedClosingTagWithoutBracket) &&
          p.pending.length < expectedClosingTag.length
        ) {
          p.pending = pending_with_char;
          continue;
        }

        // If we've just entered the thinking block, create the structure
        if (p.thinking_state === 0) {
          p.thinking_state = 1;
          add_token(p, THINKING_SUMMARY);
          p.text = 'Thinking';
          add_text(p);
          end_token(p); // End THINKING_SUMMARY
          add_token(p, THINKING_CONTENT);
          p.pending = char;
          continue;
        }

        // Just add character to content
        p.text += p.pending;
        p.pending = char;
        continue;
      case THINKING_CONTENT:
        // If we just entered thinking content and got a newline, skip it
        if (p.thinking_state === 1 && char === '\n') {
          p.thinking_state = 2; // Mark that we've processed the newline
          p.pending = '';
          continue;
        }

        // Reset thinking state if it's 1 (just entered thinking content)
        if (p.thinking_state === 1) {
          p.thinking_state = 2;
        }

        // Check for the start of a closing tag
        if (p.pending === '<' && char === '/') {
          p.pending = '</';
          continue;
        }

        // Building the closing tag character by character
        if (p.pending.startsWith('</')) {
          const expectedClosingTag = '</' + p.thinking_tag_type + '>';
          if (expectedClosingTag.substring(0, p.pending.length + 1) === p.pending + char) {
            p.pending = pending_with_char;

            // If we have the complete closing tag
            if (p.pending === expectedClosingTag) {
              add_text(p);
              end_token(p); // End THINKING_CONTENT
              end_token(p); // End THINKING_BLOCK
              p.pending = '';
              p.thinking_state = 0;
              p.thinking_tag_type = '';
              continue;
            }
            continue;
          } else {
            // Not a closing tag, add as content
            p.text += p.pending;
            p.pending = char;
            continue;
          }
        }

        // Regular content
        p.text += p.pending;
        p.pending = char;
        continue;
    }

    /*
		Common checks
		*/
    switch (p.pending[0]) {
      /* Escape character */
      case '\\':
        if (p.token === IMAGE || p.token === EQUATION_BLOCK || p.token === EQUATION_INLINE) break;

        if ('\\' === p.pending) {
          if ('(' === char || '[' === char) {
            p.pending = pending_with_char;
            continue;
          }
        } else {
          if (pending_with_char === '\\[\n') {
            add_text(p);
            add_token(p, EQUATION_BLOCK, '\\[');
            p.text = '\\[';
            p.pending = char;
            continue;
          } else if (pending_with_char === '\\( ' || pending_with_char.startsWith('\\(')) {
            add_text(p);
            add_token(p, EQUATION_INLINE);
            p.text = '\\(';
            p.pending = char;
            continue;
          } else {
            p.text += pending_with_char.slice(-2);
            p.pending = '';
          }
          continue;
        }

        if ('\n' === char) {
          // Escaped newline has the same affect as unescaped one
          p.pending = char;
        } else {
          const char_code = char.charCodeAt(0);
          consume(p, char);
          p.text +=
            is_digit(char_code) || // 0-9
            (char_code >= 65 && char_code <= 90) || // A-Z
            (char_code >= 97 && char_code <= 122) // a-z
              ? pending_with_char
              : char;
        }
        continue;
      /* Newline */
      case '\n':
        if (equation_continues(p, char)) break;

        add_text(p);
        // An unclosed `$HOME` or `$$` must not take the paragraphs after it along.
        if (p.token === EQUATION_INLINE || p.token === EQUATION_BLOCK) end_token(p);
        p.token = LINE_BREAK;
        p.blockquote_idx = 0;
        p.pending = char;
        continue;
      /* `Code Inline` */
      case '`':
        if (p.token === IMAGE) break;

        if ('`' === char) {
          p.backticks_count += 1;
          p.pending = pending_with_char;
        } else {
          p.backticks_count += 1; // started at 0, and first wasn't counted
          add_text(p);
          add_token(p, CODE_INLINE);
          p.text = ' ' === char || '\n' === char ? '' : char; // trim leading space
          p.pending = '';
        }
        continue;
      case '_':
      case '*': {
        if (
          p.token === IMAGE ||
          p.token === EQUATION_BLOCK ||
          p.token === EQUATION_INLINE ||
          p.token === STRONG_AST
        )
          break;

        /** @type {Token} */ let italic = ITALIC_AST;
        /** @type {Token} */ let strong = STRONG_AST;
        const symbol = p.pending[0];
        if ('_' === symbol) {
          // Collect the run before classifying it; the left context must stay
          // the character before the FIRST underscore, not the previous one.
          if (char === '_') {
            // Four already make the run literal; keep the rest out of pending.
            if (p.pending.length < 4) p.pending = pending_with_char;
            else p.text += char;
            continue;
          }
          // Longer runs (e.g. a `_____` blank to fill in) stay literal.
          if (p.pending.length > 3 || !underscore_flanking(before_pending, char).open) break;
          if (p.len >= UNDERSCORE_NEST_LIMIT) break;
          italic = ITALIC_UND;
          strong = STRONG_UND;
          if (p.pending.length === 3) {
            add_text(p);
            add_token(p, strong);
            add_token(p, italic);
            p.pending = char;
            continue;
          }
        }

        if (is_multiplication(p.pending, before_pending, char)) break;
        if (p.pending.length === 1) {
          /* **Strong**
				    ^
				*/
          if (symbol === char) {
            p.pending = pending_with_char;
            continue;
          }
          /* *Em*
				    ^
				*/
          if (' ' !== char && '\n' !== char) {
            add_text(p);
            add_token(p, italic);
            p.pending = char;
            continue;
          }
        } else {
          /* ***Strong->Em***
				     ^
				*/
          if (symbol === char) {
            add_text(p);
            add_token(p, strong);
            add_token(p, italic);
            p.pending = '';
            continue;
          }
          /* **Strong**
				     ^
				*/
          if (' ' !== char && '\n' !== char) {
            add_text(p);
            add_token(p, strong);
            p.pending = char;
            continue;
          }
        }

        break;
      }
      case '~':
        if (p.token === IMAGE || p.token === STRIKE) break;

        if ('~' === p.pending) {
          /* ~~Strike~~
				    ^
				*/
          if ('~' === char) {
            p.pending = pending_with_char;
            continue;
          }
        } else {
          /* ~~Strike~~
				     ^
				*/
          if (' ' !== char && '\n' !== char) {
            add_text(p);
            add_token(p, STRIKE);
            p.pending = char;
            continue;
          }
        }
        break;

      case '$':
        if (p.token === IMAGE || p.token === STRIKE || p.eq_display === 2) break;

        const delimiters = [' ', ':', ';', ')', '', ',', '!', '.', '?', ']', '\n'];

        if ('$' === p.pending) {
          if ('$' === char) {
            /* $$EQUATION_BLOCK$$
						^
					*/
            add_text(p);
            add_token(p, EQUATION_BLOCK, '$$');
            p.text = '$$';
            p.pending = '';
            continue;
          } else if (delimiters.includes(char) || /^\d$/.test(char)) {
            /* $123
						^
					*/
            break;
          } else {
            /* $EQUATION_INLINE$
						^
					*/
            add_text(p);
            add_token(p, EQUATION_INLINE);
            p.dollar_len = p.len;
            p.text = '$';
            p.pending = char;
            continue;
          }
        }
        break;
      /* [Image](url) */
      case '[':
        if (
          p.token === IMAGE ||
          p.token === STRIKE ||
          p.token === EQUATION_BLOCK ||
          p.token === EQUATION_INLINE
        )
          break;

        if (p.token !== IMAGE && p.token !== LINK && ']' !== char) {
          add_text(p);
          add_token(p, LINK);
          p.pending = char;
          continue;
        }
        break;
      /* ![Image](url) */
      case '!':
        if (!(p.token === IMAGE) && '[' === char) {
          add_text(p);
          add_token(p, IMAGE);
          p.pending = '';
          continue;
        }
        break;
      /* Trim spaces */
      case ' ':
        if (p.pending.length === 1 && ' ' === char) {
          continue;
        }
        break;
      /* <thinking> and <think> tags - Handle opening tags */
      case '<':
        // Complete opening tag for <thinking>
        if (p.pending === '<thinking' && char === '>') {
          add_text(p);
          add_token(p, THINKING_BLOCK);
          p.renderer.set_attr(p.renderer.data, TYPE, 'thinking');
          p.thinking_tag_type = 'thinking';
          add_token(p, THINKING_SUMMARY);
          p.text = 'Thinking';
          add_text(p);
          end_token(p); // End THINKING_SUMMARY
          add_token(p, THINKING_CONTENT);
          p.thinking_state = 1; // Mark that we just entered thinking content
          p.pending = '';
          continue;
        }

        // Complete opening tag for <think>
        if (p.pending === '<think' && char === '>') {
          add_text(p);
          add_token(p, THINKING_BLOCK);
          p.renderer.set_attr(p.renderer.data, TYPE, 'thinking');
          p.thinking_tag_type = 'think';
          add_token(p, THINKING_SUMMARY);
          p.text = 'Thinking';
          add_text(p);
          end_token(p); // End THINKING_SUMMARY
          add_token(p, THINKING_CONTENT);
          p.thinking_state = 1; // Mark that we just entered thinking content
          p.pending = '';
          continue;
        }

        // Build opening tag character by character for <thinking>
        if ('<thinking'.startsWith(p.pending) && p.pending.length < '<thinking'.length) {
          if ('<thinking'[p.pending.length] === char) {
            p.pending = pending_with_char;
            continue;
          }
        }

        // Build opening tag character by character for <think>
        if ('<think'.startsWith(p.pending) && p.pending.length < '<think'.length) {
          if ('<think'[p.pending.length] === char) {
            p.pending = pending_with_char;
            continue;
          }
        }

        // Not a thinking tag, treat as regular text
        break;
    }

    /* foo http://...
		       ^
		*/
    if (
      p.token !== IMAGE &&
      p.token !== LINK &&
      'h' === char &&
      (' ' === p.pending || '' === p.pending)
    ) {
      p.text += p.pending;
      p.pending = char;

      if (
        p.token === IMAGE ||
        p.token === STRIKE ||
        p.token === EQUATION_BLOCK ||
        p.token === EQUATION_INLINE
      )
        continue; // `break` would end the whole chunk loop

      p.token = MAYBE_URL;
      continue;
    }

    /*
		No check hit
		*/
    p.text += p.pending;
    p.pending = char;
  }

  add_text(p);
  p.high_surrogate = high_surrogate;
}

/**
 * @template T
 * @callback Renderer_Add_Token
 * @param   {T    } data
 * @param   {Token} type
 * @returns {void } */

/**
 * @template T
 * @callback Renderer_End_Token
 * @param   {T    } data
 * @returns {void } */

/**
 * @template T
 * @callback Renderer_Add_Text
 * @param   {T     } data
 * @param   {string} text
 * @returns {void  } */

/**
 * @template T
 * @callback Renderer_Set_Attr
 * @param   {T     } data
 * @param   {Attr  } type
 * @param   {string} value
 * @returns {void  } */

/**
 * @template T
 * @callback Renderer_Unwrap_Token
 * @param   {T     } data
 * @param   {string} literal
 * @returns {void  } */

/**
 * The renderer interface.
 * @template T
 * @typedef  {object               } Renderer
 * @property {T                    } data      User data object. Available as first param in callbacks.
 * @property {Renderer_Add_Token<T>} add_token When the tokens starts.
 * @property {Renderer_End_Token<T>} end_token When the token ends.
 * @property {Renderer_Add_Text <T>} add_text  To append text to current token. Can be called multiple times or none.
 * @property {Renderer_Set_Attr <T>} set_attr  Set additional attributes of current token eg. the link url.
 * @property {Renderer_Unwrap_Token<T>} [unwrap_token] End a token that was never closed, restoring its delimiter.
 */

/** @typedef {Renderer<any>} Any_Renderer */

/**
 * @typedef  {object} Default_Renderer_Data
 * @property {HTMLElement[]} nodes
 * @property {number       } index
 *
 * @typedef {Renderer          <Default_Renderer_Data>} Default_Renderer
 * @typedef {Renderer_Add_Token<Default_Renderer_Data>} Default_Renderer_Add_Token
 * @typedef {Renderer_End_Token<Default_Renderer_Data>} Default_Renderer_End_Token
 * @typedef {Renderer_Add_Text <Default_Renderer_Data>} Default_Renderer_Add_Text
 * @typedef {Renderer_Set_Attr <Default_Renderer_Data>} Default_Renderer_Set_Attr
 */

/** @type {Default_Renderer_Add_Token} */
export function default_add_token(data, type) {
  /**@type {Element}*/ let parent = data.nodes[data.index];

  /**@type {HTMLElement}*/ let slot;

  switch (type) {
    case DOCUMENT:
      return; // document is provided
    case BLOCKQUOTE:
      slot = document.createElement('blockquote');
      break;
    case PARAGRAPH:
      slot = document.createElement('p');
      break;
    case LINE_BREAK:
      slot = document.createElement('br');
      break;
    case RULE:
      slot = document.createElement('hr');
      break;
    case HEADING_1:
      slot = document.createElement('h1');
      break;
    case HEADING_2:
      slot = document.createElement('h2');
      break;
    case HEADING_3:
      slot = document.createElement('h3');
      break;
    case HEADING_4:
      slot = document.createElement('h4');
      break;
    case HEADING_5:
      slot = document.createElement('h5');
      break;
    case HEADING_6:
      slot = document.createElement('h6');
      break;
    case ITALIC_AST:
    case ITALIC_UND:
      slot = document.createElement('em');
      break;
    case STRONG_AST:
    case STRONG_UND:
      slot = document.createElement('strong');
      break;
    case STRIKE:
      slot = document.createElement('s');
      break;
    case CODE_INLINE:
      slot = document.createElement('code');
      break;
    case RAW_URL:
    case LINK:
      slot = document.createElement('a');
      break;
    case IMAGE:
      slot = document.createElement('img');
      break;
    case LIST_UNORDERED:
      slot = document.createElement('ul');
      break;
    case LIST_ORDERED:
      slot = document.createElement('ol');
      break;
    case LIST_ITEM:
      slot = document.createElement('li');
      break;
    case CHECKBOX:
      let checkbox = (slot = document.createElement('input'));
      checkbox.type = 'checkbox';
      checkbox.disabled = true;
      break;
    case CODE_BLOCK:
    case CODE_FENCE:
      parent = parent.appendChild(document.createElement('pre'));
      slot = document.createElement('code');
      break;
    case TABLE:
      slot = document.createElement('table');
      break;
    case TABLE_ROW:
      switch (parent.children.length) {
        case 0:
          parent = parent.appendChild(document.createElement('thead'));
          break;
        case 1:
          parent = parent.appendChild(document.createElement('tbody'));
          break;
        default:
          parent = parent.children[1];
      }
      slot = document.createElement('tr');
      break;
    case TABLE_CELL:
      slot = document.createElement(parent.parentElement?.tagName === 'THEAD' ? 'th' : 'td');
      break;
    case EQUATION_BLOCK:
      slot = document.createElement('equation-block');
      break;
    case EQUATION_INLINE:
      slot = document.createElement('equation-inline');
      break;
    case THINKING_BLOCK:
      slot = document.createElement('details');
      slot.setAttribute('type', 'thinking');
      // slot.setAttribute('open', 'true'); // Always open by default
      break;
    case THINKING_SUMMARY:
      slot = document.createElement('summary');
      break;
    case THINKING_CONTENT:
      slot = document.createElement('div');
      // Add some minimal styling
      slot.style.whiteSpace = 'pre-wrap';
      slot.style.paddingTop = '0';
      slot.style.paddingBottom = '0.5rem';
      break;
  }

  data.nodes[++data.index] = parent.appendChild(slot);
}

/** @type {Default_Renderer_End_Token} */
export function default_end_token(data) {
  data.index -= 1;
}

/**
 * Replace the current element with `literal` followed by its children.
 * @type {Renderer_Unwrap_Token<Default_Renderer_Data>} */
export function default_unwrap_token(data, literal) {
  const node = data.nodes[data.index];
  // Collect in a fragment: a long reply has too many children to spread as
  // arguments.
  const fragment = document.createDocumentFragment();
  fragment.append(literal);
  while (node.firstChild) fragment.appendChild(node.firstChild);
  node.replaceWith(fragment);
  data.index -= 1;
}

/** @type {Default_Renderer_Add_Text} */
export function default_add_text(data, text) {
  data.nodes[data.index].appendChild(document.createTextNode(text));
}

/** @type {Default_Renderer_Set_Attr} */
export function default_set_attr(data, type, value) {
  data.nodes[data.index].setAttribute(attr_to_html_attr(type), value);
}
