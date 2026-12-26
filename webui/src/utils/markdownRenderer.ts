import * as smd from '@/utils/smd';
import { highlightCode } from '@/utils/highlightUtils';
import { createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { Brain } from 'lucide-react';
import { codeBlockLabelHtml } from '@/utils/codeBlockIcons';
import { iconHtml } from '@/utils/iconHtml';
import { createRemoteImagePlaceholder, isRemoteImageUrl } from '@/utils/remoteImages';
import { TabbedCodeBlock } from '@/components/TabbedCodeBlock';
import { ToolPreview } from '@/components/ToolPreview';
import type { ToolUse } from '@/types/conversation';
import { registerToolPreviewBlock } from '@/utils/toolBlockPanel';
import { getToolSummary } from '@/utils/toolCallParser';

/**
 * Langtags whose blocks are collapsed by default: actual tool-use (executing
 * tools, file writes, etc.) and tool output. Deliberately excludes highlight-only
 * langs like `python`/`sh` — those are agent code examples shown to the user, so
 * they stay open. (Note: this differs from toolCallParser's GPTME_TOOL_ALLOWLIST,
 * which includes `python` for tool-call detection.)
 */
const COLLAPSE_BY_DEFAULT = new Set([
  // tool-use
  'shell',
  'tmux',
  'ipython',
  'save',
  'append',
  'patch',
  'morph',
  'read',
  'browser',
  'vision',
  'screenshot',
  'gh',
  'mcp',
  'subagent',
  'tool-call',
  // tool output
  'stdout',
  'stderr',
  'result',
  'output',
]);

function collapsesByDefault(langtag: string): boolean {
  return COLLAPSE_BY_DEFAULT.has((langtag || '').split(' ')[0].toLowerCase());
}

/**
 * Checks if the language is markdown or html
 * @param language - The language of the code block
 * @returns True if the language is markdown or html, false otherwise
 */
function isMarkdownOrHtml(language: string | null | undefined): boolean {
  return (
    language?.toLowerCase() === 'md' ||
    language?.toLowerCase() === 'markdown' ||
    language?.toLowerCase() === 'html'
  );
}

// Schemes that can run script when navigated to. `data:` is only dropped for
// links: a data: image cannot run script, but a data: link can open HTML.
const UNSAFE_HREF_SCHEME = /^(?:javascript|vbscript|data):/;
const UNSAFE_SRC_SCHEME = /^(?:javascript|vbscript):/;

/**
 * Whether a markdown link/image URL is safe to put in href/src. Browsers strip
 * ASCII whitespace/control characters from URLs before reading the scheme
 * (e.g. `java\tscript:`), so normalize the same way before matching.
 */
function isSafeMarkdownUrl(type: 'href' | 'src', value: string): boolean {
  // eslint-disable-next-line no-control-regex
  const normalized = value.replace(/[\u0000-\u0020\u007f]/g, '').toLowerCase();
  return !(type === 'href' ? UNSAFE_HREF_SCHEME : UNSAFE_SRC_SCHEME).test(normalized);
}

/**
 * CustomRendererData extends the default renderer data with additional properties
 * for tracking code blocks, their language, and content.
 */
const TEXT_BLOCKS = new Set<smd.Token>([
  smd.PARAGRAPH,
  smd.HEADING_1,
  smd.HEADING_2,
  smd.HEADING_3,
  smd.HEADING_4,
  smd.HEADING_5,
  smd.HEADING_6,
  smd.BLOCKQUOTE,
  smd.LIST_UNORDERED,
  smd.LIST_ORDERED,
  smd.TABLE,
]);

export type CustomRendererData = smd.Default_Renderer_Data & {
  placeholder: HTMLElement | null;
  summary: HTMLElement | null;
  code: HTMLElement | null;
  lang: string | null;
  codeText: string; // Store code text for preview
};

/**
 * CustomRenderer type extends the default renderer with our own implementation
 * of the render methods.
 */
export type CustomRenderer = Omit<
  smd.Default_Renderer,
  'add_token' | 'end_token' | 'set_attr' | 'add_text'
> & {
  add_token: (data: CustomRendererData, type: smd.Token) => void;
  end_token: (data: CustomRendererData) => void;
  set_attr: (data: CustomRendererData, type: smd.Attr, value: string) => void;
  add_text: (data: CustomRendererData, text: string) => void;
  data: CustomRendererData;
};

/**
 * Creates a custom renderer for streaming markdown that can optionally render
 * code blocks as React components with tabs for viewing code and its preview.
 *
 * @param root - The HTML element to render content into
 * @param log - Whether to log rendering details (for debugging)
 * @param useReactTabbed - Whether to use React components for code blocks with tabs
 * @param blocksDefaultOpen - Whether code blocks should be open by default
 * @param standardMarkdown - When true, renders plain code blocks without chat-specific
 *   chrome (no collapsible details, no tool labels/icons). Use for non-chat contexts
 *   like workspace file previews and artifact viewers.
 * @returns A CustomRenderer instance
 */
export function customRenderer(
  root: HTMLElement,
  log: boolean = false,
  useReactTabbed: boolean = false,
  blocksDefaultOpen: boolean = true,
  standardMarkdown: boolean = false
): CustomRenderer {
  return {
    add_token: (data: CustomRendererData, type: smd.Token) => {
      if (log) {
        console.log('add_token:', smd.token_to_string(type));
      }
      let parent = data.nodes[data.index];
      let slot;

      switch (type) {
        case smd.CODE_BLOCK:
        case smd.CODE_FENCE: {
          if (standardMarkdown) {
            // Standard mode: plain pre+code, no collapsible details/summary chrome
            parent = parent.appendChild(document.createElement('pre'));
            slot = document.createElement('code');
            data.code = slot;
            slot.setAttribute('class', 'hljs');
            data.nodes[++data.index] = parent.appendChild(slot);
            break;
          }

          parent = parent.appendChild(document.createElement('details'));
          // Default to open (agent code shown to the user). Tool-use/output
          // blocks are collapsed once their langtag is known (see smd.LANG),
          // unless the blocksDefaultOpen override forces everything open.
          parent.setAttribute('open', 'true');
          data.summary = parent.appendChild(document.createElement('summary'));
          data.summary.innerHTML = codeBlockLabelHtml('');

          if (useReactTabbed) {
            // Create placeholder element to be replaced with React component later
            const placeholderDiv = document.createElement('div');
            placeholderDiv.className = 'tabbed-code-block-placeholder !p-0';
            data.placeholder = placeholderDiv;
            data.codeText = ''; // Initialize codeText for this block
            parent = parent.appendChild(placeholderDiv);
          }

          parent = parent.appendChild(document.createElement('pre'));
          slot = document.createElement('code');
          data.code = slot;
          slot.setAttribute('class', 'hljs');
          data.nodes[++data.index] = parent.appendChild(slot);
          // }
          break;
        }
        case smd.THINKING_SUMMARY: {
          // Render the thinking summary with a lucide icon (smd.js sets the text
          // "Thinking" right after via add_text), matching the code-block labels.
          const summary = document.createElement('summary');
          summary.innerHTML = `<span class="codeblock-icon">${iconHtml(Brain)}</span>`;
          data.nodes[++data.index] = parent.appendChild(summary);
          break;
        }
        default:
          smd.default_add_token(data, type);
          return;
      }
    },
    end_token: (data: CustomRendererData) => {
      if (log) {
        console.log('end_token');
      }

      // Keep streamed partial arguments visible as plain text until the fence is
      // complete. Only then decode native JSON for the same preview used by approval.
      const langtag = data.summary?.dataset.langtag || '';
      let toolUse: ToolUse | null = null;
      if (!standardMarkdown && data.code && data.summary) {
        if (langtag.startsWith('tool-call ')) {
          try {
            const kwargs: unknown = JSON.parse(data.codeText);
            if (kwargs && typeof kwargs === 'object' && !Array.isArray(kwargs)) {
              toolUse = {
                tool: langtag.slice('tool-call '.length),
                args: null,
                content: null,
                kwargs: kwargs as Record<string, unknown>,
              };
            }
          } catch {
            // Malformed/incomplete arguments retain the generic code rendering.
          }
        } else if (langtag === 'shell') {
          toolUse = { tool: 'shell', args: [], content: data.codeText };
        }
        if (toolUse) {
          const preview = document.createElement('div');
          preview.className = 'p-3';
          // Keep the full command reachable for the side panel (it opens instead of expanding inline).
          registerToolPreviewBlock(
            data.summary.parentElement,
            toolUse.tool === 'shell' && typeof toolUse.kwargs?.command === 'string'
              ? toolUse.kwargs.command
              : toolUse.kwargs
                ? JSON.stringify(toolUse.kwargs, null, 2)
                : data.codeText,
            toolUse
          );
          // A closed call row says what it runs, not only which tool: the same one-line
          // summary the paired result row shows. textContent only, never markup.
          const callSummary = getToolSummary(toolUse);
          if (callSummary && callSummary !== toolUse.tool) {
            const label = document.createElement('span');
            label.className = 'ml-2 min-w-0 truncate font-normal text-muted-foreground';
            label.dataset.toolCallSummary = '';
            label.textContent = callSummary;
            data.summary.append(label);
          }
          // ToolPreview owns the bounded/expanded height, not the output-pane cap.
          data.summary.parentElement?.classList.remove('tool-block');
          data.code.parentElement?.replaceWith(preview);
          createRoot(preview).render(createElement(ToolPreview, { toolUse }));
          data.placeholder?.remove();
          data.placeholder = null;
          data.summary = null;
          data.lang = null;
          data.code = null;
          data.codeText = '';
          smd.default_end_token(data);
          return;
        }
      }

      // Run syntax highlight exactly once on the complete code text (O(n) per block).
      // add_text now accumulates raw text and shows escaped HTML during streaming;
      // this pass replaces it with properly highlighted HTML at block completion.
      if (data.code && data.codeText) {
        const langFromInfo = data.lang ? data.lang.split('.').pop() : undefined;
        const highlighted = highlightCode(data.codeText, langFromInfo, true);
        if (highlighted.language) {
          data.lang = highlighted.language;
          data.code.setAttribute('class', `hljs language-${highlighted.language}`);
        }
        data.code.innerHTML = highlighted.code;
      }

      if (!standardMarkdown) {
        if (useReactTabbed && data.placeholder && data.code && data.lang && data.codeText) {
          const langFromInfo = data.lang ? data.lang.split('.').pop() : undefined;
          // Only render for markdown and html
          if (!isMarkdownOrHtml(langFromInfo)) return;
          try {
            // Create React root and render the component
            const reactRoot = createRoot(data.placeholder);
            reactRoot.render(
              createElement(TabbedCodeBlock, {
                language: langFromInfo,
                codeText: data.codeText,
                code: data.code!,
              })
            );
          } catch (error) {
            console.error('Error rendering TabbedCodeBlock:', error);
          }
        }

        // Convert short code blocks (≤2 lines) from <details> to inline display.
        // Long lines scroll horizontally; the label stays fixed on the left.
        if (data.code && data.summary) {
          const codeText = (data.code.textContent || '').replace(/\n$/, '');
          const lineCount = codeText.split('\n').length;
          const details = data.summary.parentElement; // the <details> element

          if (
            lineCount <= 2 &&
            codeText.length <= 1000 &&
            !collapsesByDefault(data.summary.dataset.langtag || '') &&
            details?.tagName === 'DETAILS'
          ) {
            // Replace <details><summary>...<pre><code>... with inline element
            const inline = document.createElement('div');
            inline.className = 'inline-codeblock';
            // Move the rendered nodes instead of re-parsing them as HTML: the
            // code's className carries the untrusted fence langtag.
            const label = document.createElement('span');
            label.className = 'inline-codeblock-label';
            label.append(...Array.from(data.summary.childNodes));
            inline.append(label, data.code);
            details.replaceWith(inline);
          }
        }
      }

      data.summary = null;
      data.lang = null;
      data.code = null;
      data.codeText = '';
      smd.default_end_token(data);
    },
    add_text: (data: CustomRendererData, text: string) => {
      if (log) {
        console.log('add_text:', text);
      }

      if (data.code) {
        // Accumulate raw text; full syntax highlight runs once in end_token
        // (previously re-highlighted the whole block on every token → O(n²))
        data.codeText += text;

        // Null the TabbedCodeBlock placeholder early for non-markdown/html blocks
        // so end_token skips the TabbedCodeBlock path (which has an early return
        // that would bypass cleanup). Language is known from set_attr(LANG) which
        // fires before add_text for explicitly-tagged fences.
        if (useReactTabbed && data.placeholder) {
          const langFromInfo = data.lang ? data.lang.split('.').pop() : undefined;
          // Normalize 'result' alias — highlightCode maps it to 'markdown', so
          // treat it as markdown here too to preserve TabbedCodeBlock rendering.
          const normalizedLang = langFromInfo === 'result' ? 'markdown' : langFromInfo;
          if (!isMarkdownOrHtml(normalizedLang)) {
            data.placeholder = null;
          }
        }

        // Append to the current text node when possible. This keeps each update O(1)
        // without retaining one DOM node per streamed fragment until the fence closes.
        // Text nodes are never interpreted as HTML, so entities remain safe.
        const lastChild = data.code.lastChild;
        if (lastChild instanceof Text) {
          lastChild.appendData(text);
        } else {
          data.code.appendChild(document.createTextNode(text));
        }
      } else {
        smd.default_add_text(data, text);
      }
    },
    set_attr: (data: CustomRendererData, type: smd.Attr, value: string) => {
      if (log) {
        console.log('set_attr:', smd.attr_to_html_attr(type), value);
      }

      // Set the language in the summary tag
      if (type === smd.LANG) {
        data.lang = value;
        if (!standardMarkdown && data.summary) {
          // Code-block label — CHAT renderer (smd custom renderer, real DOM nodes).
          // This is the path the chat view (/chat/...) actually uses. We build a
          // lucide icon + langtag label as innerHTML (carried over to the inline
          // label below). The NON-CHAT path (marked) in markdownUtils.ts still uses
          // getCodeBlockEmoji; keep the two in sync when changing labels.
          data.summary.innerHTML = codeBlockLabelHtml(value);
          data.summary.dataset.langtag = value;

          // Smart collapse: tool-use and tool-output blocks are for
          // inspection/review, so collapse them by default. Agent code examples
          // (```python, ```sh, file content, …) stay open. blocksDefaultOpen is
          // an override that force-expands everything.
          if (collapsesByDefault(value)) {
            const details = data.summary.parentElement;
            if (details?.tagName === 'DETAILS') {
              // Tool blocks get a bounded, internally scrollable body (see
              // index.css) so opening one large output can't grow the
              // conversation by its entire payload (gptme/gptme#5023). This
              // applies even when blocksDefaultOpen force-expands them.
              details.classList.add('tool-block');
              if (!blocksDefaultOpen) {
                details.removeAttribute('open');
              }
            }
          }
        }
        if (data.code) {
          const langFromInfo = value ? value.split('.').pop() : undefined;
          data.code.setAttribute('class', `hljs ${langFromInfo ? `language-${langFromInfo}` : ''}`);
        }
      } else if (type === smd.SRC) {
        // Drop script URLs entirely (#5145), before the remote-image check.
        if (!isSafeMarkdownUrl('src', value)) return;
        const node = data.nodes[data.index];
        if (node instanceof HTMLImageElement && isRemoteImageUrl(value)) {
          // Model output is model-controlled, so a remote image is an
          // exfiltration beacon until the user asks for it: render a
          // placeholder that carries no `src` (gptme/gptme#5223).
          const placeholder = createRemoteImagePlaceholder(value);
          node.replaceWith(placeholder);
          data.nodes[data.index] = placeholder;
          return;
        }
        smd.default_set_attr(data, type, value);
      } else if (type === smd.HREF) {
        // Model/tool-controlled markdown must not produce script URLs (#5145);
        // leave the link without an href so its text still renders.
        if (isSafeMarkdownUrl('href', value)) {
          smd.default_set_attr(data, type, value);
        }
        // Open external links in new tab
        const node = data.nodes[data.index];
        node.setAttribute('target', '_blank');
        node.setAttribute('rel', 'noopener noreferrer');
      } else {
        smd.default_set_attr(data, type, value);
      }
    },
    unwrap_token: smd.default_unwrap_token,
    data: {
      nodes: [root],
      index: 0,
      placeholder: null,
      summary: null,
      lang: null,
      code: null,
      codeText: '',
    },
  };
}

// Skipped by the browser for the same reason (see below), so that a file name, a
// formula or the label "Thinking" does not decide the direction of the text around it.
const LEFT_TO_RIGHT = new Set<smd.Token>([
  smd.CODE_INLINE,
  smd.RAW_URL,
  smd.EQUATION_INLINE,
  smd.EQUATION_BLOCK,
  smd.THINKING_BLOCK,
]);

/**
 * Let each block follow its own text, so Arabic and Hebrew run from right to
 * left. Only the outermost block gets the attribute: the browser skips children
 * that have their own `dir` when it looks for the first letter, so a list whose
 * items all had one would keep its bullets on the left.
 */
export function withTextDirection(renderer: CustomRenderer): CustomRenderer {
  return {
    ...renderer,
    add_token: (data, type) => {
      renderer.add_token(data, type);
      const node = data.nodes[data.index];
      if (LEFT_TO_RIGHT.has(type)) node.dir = 'ltr';
      else if (type === smd.THINKING_CONTENT) node.dir = 'auto';
      else if (TEXT_BLOCKS.has(type) && !node.parentElement?.closest('[dir="auto"]'))
        node.dir = 'auto';
    },
  };
}
