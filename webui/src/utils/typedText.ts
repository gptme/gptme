import { customRenderer } from '@/utils/markdownRenderer';
import { scanMarkdownFences } from '@/utils/markdownFences';
import { processNestedCodeBlocks } from '@/utils/markdownUtils';
import * as smd from '@/utils/smd';

const URL_RE = /https?:\/\/[^\s<>"'`]+/g;

/** Punctuation after a URL belongs to the sentence, as does an unpaired `)`. */
function trimUrl(url: string): string {
  let end = url.replace(/[.,;:!?*]+$/, '');
  while (end.endsWith(')') && end.split(')').length > end.split('(').length) {
    end = end.slice(0, -1).replace(/[.,;:!?*]+$/, '');
  }
  return end;
}

function appendText(root: HTMLElement, text: string) {
  if (!text) return;
  const block = document.createElement('div');
  // As in the box it was typed in, each line runs in the direction of its own text.
  block.dir = 'auto';
  block.className = 'whitespace-pre-wrap [overflow-wrap:anywhere] [unicode-bidi:plaintext]';
  let from = 0;
  for (const match of text.matchAll(URL_RE)) {
    const url = trimUrl(match[0]);
    block.append(text.slice(from, match.index));
    const link = document.createElement('a');
    link.href = url;
    link.dir = 'ltr'; // so that a leading address does not decide the direction of the line
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = url;
    block.append(link);
    from = match.index + url.length;
  }
  block.append(text.slice(from));
  root.append(block);
}

/**
 * Show what a person typed the way they typed it: `print(42*2, x*3)` and
 * `__init__` are not emphasis, and line breaks and indentation stay. Only closed
 * code fences become code blocks, and web addresses become links.
 */
export function renderTypedText(root: HTMLElement, content: string, blocksDefaultOpen: boolean) {
  root.replaceChildren();
  let from = 0;
  for (const fence of scanMarkdownFences(content)) {
    if (fence.depth !== 0 || fence.closerLine === null) continue;
    appendText(root, content.slice(from, fence.start).replace(/\n$/, ''));
    const block = document.createElement('div');
    root.append(block);
    const parser = smd.parser(customRenderer(block, false, true, blocksDefaultOpen));
    const source = content.slice(fence.start, fence.end);
    smd.parser_write(parser, processNestedCodeBlocks(source).processedContent);
    smd.parser_end(parser);
    from = fence.end;
  }
  appendText(root, content.slice(from));
}
