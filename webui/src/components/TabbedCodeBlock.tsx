import { PreviewTabs } from '@/components/PreviewTabs';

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
 * renderer's own highlighted code.
 */
export const TabbedCodeBlock: React.FC<TabbedCodeBlockProps> = ({ language, codeText, code }) => (
  <PreviewTabs variant="inline" content={codeText} language={language} codeHtml={code.outerHTML} />
);
