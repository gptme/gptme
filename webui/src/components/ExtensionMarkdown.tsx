import { useLayoutEffect, useRef } from 'react';
import { customRenderer, withTextDirection } from '@/utils/markdownRenderer';
import { processNestedCodeBlocks } from '@/utils/markdownUtils';
import { renderNativeToolCalls } from '@/utils/nativeToolCalls';
import * as smd from '@/utils/smd';

interface Props {
  text: string;
  /** More text may follow: unfinished Markdown stays open. */
  streaming?: boolean;
}

/**
 * An answer in the extension's panel, rendered like a message in the web UI but
 * without live HTML previews: this page can use the `chrome` APIs.
 */
export default function ExtensionMarkdown({ text, streaming = false }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const open = useRef<{ parser: smd.Parser; written: string } | null>(null);

  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    const { processedContent } = processNestedCodeBlocks(renderNativeToolCalls(text, streaming));
    let current = open.current;
    // Only appended text can go to the open parser. A nested fence rewrites an earlier line.
    if (!current || !processedContent.startsWith(current.written)) {
      node.replaceChildren();
      current = {
        parser: smd.parser(withTextDirection(customRenderer(node, false, false, false))),
        written: '',
      };
    }
    smd.parser_write(current.parser, processedContent.slice(current.written.length));
    current.written = processedContent;
    if (!streaming) smd.parser_end(current.parser);
    open.current = streaming ? current : null;
  }, [text, streaming]);

  return (
    <div
      ref={ref}
      className="chat-message prose prose-sm dark:prose-invert max-w-none break-words py-0"
    />
  );
}
