import { useEffect, useRef, useState } from 'react';
import { PreviewTabs } from '@/components/PreviewTabs';
import { openToolBlockInPanel } from '@/stores/sidebar';
import { panelContextFor } from '@/utils/toolBlockPanel';

/**
 * Props for the TabbedCodeBlock component
 */
interface TabbedCodeBlockProps {
  /** The language or file extension of the code */
  language?: string;
  /** The raw code content to display */
  codeText: string;
  /** The code element to display */
  code: HTMLElement;
}

/**
 * TabbedCodeBlock is the chat's inline Code/Preview block for markdown and
 * HTML fences: the shared PreviewTabs in its inline variant, showing the
 * renderer's own highlighted code. In a chat that hosts the side panel it can
 * open the same content there, on the panel's Preview tab.
 */
export const TabbedCodeBlock: React.FC<TabbedCodeBlockProps> = ({ language, codeText, code }) => {
  const ref = useRef<HTMLDivElement>(null);
  // The block is mounted into the message after the message registers its
  // panel context, so look it up once mounted.
  const [canOpenInPanel, setCanOpenInPanel] = useState(false);
  useEffect(() => setCanOpenInPanel(!!panelContextFor(ref.current)), []);

  const openInPanel = () => {
    const ctx = panelContextFor(ref.current);
    if (!ctx) return;
    openToolBlockInPanel({
      conversationId: ctx.conversationId,
      messageIndex: ctx.messageIndex,
      // Not a tool block, so no transcript block gets the selected highlight.
      blockIndex: -1,
      lang: language || '',
      text: codeText,
    });
  };

  return (
    <div ref={ref}>
      <PreviewTabs
        variant="inline"
        content={codeText}
        language={language}
        codeHtml={code.outerHTML}
        onOpenInPanel={canOpenInPanel ? openInPanel : undefined}
      />
    </div>
  );
};
