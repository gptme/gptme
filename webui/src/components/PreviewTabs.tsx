import { useState, useRef, useEffect, useId } from 'react';
import { PanelRightOpen } from 'lucide-react';
import { iconForLangtag } from '@/utils/codeBlockIcons';
import * as smd from '@/utils/smd';
import { customRenderer } from '@/utils/markdownRenderer';
import { processNestedCodeBlocks } from '@/utils/markdownUtils';
import { staticHtmlPreviewSrcDoc } from '@/utils/remoteImages';
import { CodeDisplay } from '@/components/CodeDisplay';

export type PreviewKind = 'markdown' | 'html';

/** The preview a language tag or file extension gets, or null for code only. */
export function previewKindFor(language?: string): PreviewKind | null {
  const lang = language?.toLowerCase();
  if (lang === 'md' || lang === 'markdown') return 'markdown';
  if (lang === 'html' || lang === 'htm') return 'html';
  return null;
}

interface PreviewTabsProps {
  /** The raw source to preview. */
  content: string;
  /** Language tag or file extension; decides the preview kind and highlighting. */
  language?: string;
  /**
   * `inline` sits in the chat: Code tab first, compact tabs, preview capped at
   * the tool-block height. `panel` fills a side panel: Preview tab first.
   */
  variant: 'inline' | 'panel';
  /** Pre-highlighted code markup (the chat renderer's own). Defaults to CodeDisplay. */
  codeHtml?: string;
  /** The server sent only the start of the file. */
  truncated?: boolean;
  /** Full file size in bytes, when truncated. */
  totalSize?: number;
  /** Loads a longer start of a truncated file. */
  onShowMore?: () => void;
  /** Shows an "Open in side panel" button in the tab bar. */
  onOpenInPanel?: () => void;
}

/**
 * Code/Preview tabs for markdown and HTML, shared by the inline chat block
 * (TabbedCodeBlock), workspace files (FilePreview) and the side panel
 * (StepPanel), so the three stop drifting apart (gptme/gptme#6581).
 *
 * Markdown renders through the streaming markdown parser. HTML renders in a
 * sandboxed iframe with scripts and remote content off until the user asks.
 */
export function PreviewTabs({
  content,
  language,
  variant,
  codeHtml,
  truncated,
  totalSize,
  onShowMore,
  onOpenInPanel,
}: PreviewTabsProps) {
  const kind = previewKindFor(language);
  const isPanel = variant === 'panel';
  const [activeTab, setActiveTab] = useState<'code' | 'preview'>(
    isPanel && kind ? 'preview' : 'code'
  );
  const previewRef = useRef<HTMLDivElement>(null);
  // Inline only: the rendered document inside the capped box, which keeps growing
  // with the content after the box has stopped at its cap. The panel renders
  // straight into `.chat-message`, whose styles match direct children.
  const documentRef = useRef<HTMLDivElement>(null);
  const [renderError, setRenderError] = useState<string | null>(null);
  // The exact content the user chose to run: new content needs a new click.
  const [allowedHtml, setAllowedHtml] = useState<string | null>(null);
  const isInteractive = allowedHtml === content;
  // The inline preview is capped at the tool-block height so a long one cannot
  // take over the chat; Expand lifts the cap. The panel scrolls instead.
  const [expanded, setExpanded] = useState(false);
  const id = useId();
  const codeTabId = `${id}-code-tab`;
  const previewTabId = `${id}-preview-tab`;
  const codePanelId = `${id}-code`;
  const previewPanelId = `${id}-preview`;
  const previewContentId = `${id}-preview-content`;

  // Set when the rendered preview is taller than the cap: source length alone
  // misses short sources that render tall (many headings).
  const [overflows, setOverflows] = useState(false);

  const LangIcon = iconForLangtag(language || '');
  const isMarkdown = kind === 'markdown';
  const isHtml = kind === 'html';

  // Roughly the line count that fills the cap; shorter previews need no toggle.
  const isLongMarkdown =
    !isPanel && isMarkdown && (content.length > 2000 || content.split('\n').length > 25);
  const hasToggle = isLongMarkdown || overflows;
  const isCapped = !isPanel && isMarkdown && !expanded;

  useEffect(() => {
    const target = isPanel ? previewRef.current : documentRef.current;
    if (target && isMarkdown) {
      try {
        target.innerHTML = '';
        setRenderError(null);
        // Standard mode: no chat chrome around the rendered document.
        const renderer = customRenderer(target, false, false, true, true);
        const parser = smd.parser(renderer);
        smd.parser_write(parser, processNestedCodeBlocks(content).processedContent);
        smd.parser_end(parser);
      } catch (error) {
        console.error('Error rendering preview:', error);
        setRenderError('Failed to render preview');
      }
    }
  }, [content, isPanel, isMarkdown]);

  // Measure while capped on the Preview tab; the pane is hidden on Code. The
  // height changes after that too: images load, nested blocks open, the column
  // narrows, and the viewport-relative cap follows the window.
  useEffect(() => {
    const el = previewRef.current;
    const doc = documentRef.current;
    if (!el || !doc || isPanel || !isMarkdown || activeTab !== 'preview' || expanded) return;
    const measure = () => {
      // Not laid out (a hidden ancestor): keep what was last measured.
      if (el.clientHeight === 0 && el.scrollHeight === 0) return;
      // The room left under the fade must not count as content, or a preview
      // that shrinks back under the cap would keep its toggle.
      const padding = parseFloat(getComputedStyle(el).paddingBottom) || 0;
      setOverflows(el.scrollHeight - padding > el.clientHeight + 1);
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    observer.observe(doc);
    return () => observer.disconnect();
  }, [content, isPanel, isMarkdown, activeTab, expanded]);

  const tabClass = (tab: 'code' | 'preview') =>
    `px-4 py-2 ${isPanel ? 'text-sm font-medium' : 'text-xs font-normal'} transition-colors ${
      activeTab === tab
        ? 'border-b-2 border-blue-500 bg-white dark:bg-gray-800'
        : 'hover:bg-gray-100 dark:hover:bg-gray-800'
    }`;

  const codeTab = (
    <button
      key="code"
      type="button"
      role="tab"
      id={codeTabId}
      aria-selected={activeTab === 'code'}
      aria-controls={codePanelId}
      className={tabClass('code')}
      onClick={() => setActiveTab('code')}
    >
      <span className="inline-flex items-center gap-1">
        <LangIcon className="h-3.5 w-3.5" /> Code
      </span>
    </button>
  );
  const previewTab = kind && (
    <button
      key="preview"
      type="button"
      role="tab"
      id={previewTabId}
      aria-selected={activeTab === 'preview'}
      aria-controls={previewPanelId}
      className={tabClass('preview')}
      onClick={() => setActiveTab('preview')}
    >
      👁️ Preview
    </button>
  );

  const truncatedNotice = truncated && (
    <div className="border-b bg-amber-50 px-4 py-1.5 text-xs text-amber-800 dark:bg-amber-900/20 dark:text-amber-300">
      Showing only the start of this file
      {totalSize ? ` (${(totalSize / 1024).toFixed(1)} KB in total)` : ''}.{' '}
      {onShowMore ? (
        <button type="button" className="font-medium underline" onClick={onShowMore}>
          Show more
        </button>
      ) : (
        'Download it for the full content.'
      )}
    </div>
  );

  return (
    <div className={isPanel ? 'flex h-full min-h-0 flex-col' : undefined}>
      {truncatedNotice}
      {/* Code with nothing to preview needs no tab bar. */}
      {kind && (
        <div
          className={`flex bg-gray-50 !p-0 dark:bg-gray-900 ${isPanel ? 'border-b' : ''}`}
          role="tablist"
        >
          {isPanel ? [previewTab, codeTab] : [codeTab, previewTab]}
          {onOpenInPanel && (
            <button
              type="button"
              className="ml-auto inline-flex items-center gap-1 px-3 py-2 text-xs text-muted-foreground transition-colors hover:bg-gray-100 hover:text-foreground dark:hover:bg-gray-800"
              title="Open in side panel"
              aria-label="Open in side panel"
              onClick={onOpenInPanel}
            >
              <PanelRightOpen className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}

      <div className={isPanel ? 'flex min-h-0 flex-1 flex-col overflow-auto' : 'overflow-auto'}>
        <div
          role={kind ? 'tabpanel' : undefined}
          id={codePanelId}
          aria-labelledby={kind ? codeTabId : undefined}
          hidden={activeTab !== 'code'}
        >
          {codeHtml !== undefined ? (
            <pre className="m-0 overflow-auto" dangerouslySetInnerHTML={{ __html: codeHtml }} />
          ) : (
            <CodeDisplay code={content} language={language} maxHeight="none" />
          )}
        </div>

        {kind && (
          <div
            role="tabpanel"
            id={previewPanelId}
            aria-labelledby={previewTabId}
            hidden={activeTab !== 'preview'}
            // Only the active panel gets a display class: one would override `hidden`.
            className={
              activeTab === 'preview' && isPanel && isHtml
                ? 'flex min-h-0 flex-1 flex-col'
                : undefined
            }
          >
            {renderError && (
              <div className="rounded-md bg-red-50 p-4 text-sm text-red-600 dark:bg-red-900/20 dark:text-red-400">
                {renderError}
              </div>
            )}
            {isMarkdown && (
              <>
                <div
                  className={`relative ${isPanel ? '' : 'mb-4'} ${renderError ? '!hidden' : ''}`}
                >
                  {/* `prose` is a no-op here (no typography plugin), so the panel
                      borrows `chat-message` for the chat's heading, list and
                      table styles; inline previews inherit them already. */}
                  <div
                    ref={previewRef}
                    id={previewContentId}
                    className={`preview-content prose prose-sm dark:prose-invert max-w-none ${
                      isPanel ? 'chat-message px-4 py-3' : 'mx-4 !mt-[-10px]'
                    } ${isCapped ? 'inline-preview-capped' : ''} ${
                      !isPanel && isMarkdown && expanded ? 'inline-preview-expanded' : ''
                    } ${isCapped && hasToggle ? 'pb-12' : ''}`}
                  >
                    {!isPanel && <div ref={documentRef}></div>}
                  </div>
                  {isCapped && hasToggle && (
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-x-0 bottom-0 h-12 bg-gradient-to-t from-background to-transparent"
                    />
                  )}
                </div>
                {hasToggle && !renderError && (
                  <div className="flex justify-center pb-2">
                    <button
                      type="button"
                      className="rounded border px-2 py-1 text-xs hover:bg-gray-100 dark:hover:bg-gray-800"
                      aria-expanded={expanded}
                      aria-controls={previewContentId}
                      onClick={() => setExpanded(!expanded)}
                    >
                      {expanded ? 'Collapse' : 'Expand'}
                    </button>
                  </div>
                )}
              </>
            )}
            {/* Mount only on the Preview tab: a mounted iframe parses its srcDoc
                even while CSS keeps it hidden. The HTML is model or workspace
                content, so the default preview is static; running it can send
                data to any host (gptme/gptme#5223). */}
            {isHtml && activeTab === 'preview' && (
              <>
                {!isInteractive && (
                  <div className="flex flex-wrap items-center gap-2 px-4 py-2 text-xs text-muted-foreground">
                    <span>Static preview: scripts and remote content are blocked.</span>
                    <button
                      type="button"
                      className="rounded border px-2 py-1 hover:bg-gray-100 dark:hover:bg-gray-800"
                      title="The page will be able to send data to any website"
                      onClick={() => setAllowedHtml(content)}
                    >
                      Run scripts and load remote content
                    </button>
                  </div>
                )}
                {/* Keyed so the new sandbox applies: it is read at navigation. */}
                <iframe
                  key={isInteractive ? 'interactive' : 'static'}
                  sandbox={isInteractive ? 'allow-scripts' : ''}
                  srcDoc={isInteractive ? content : staticHtmlPreviewSrcDoc(content)}
                  className={`w-full border-0 ${
                    isPanel ? 'min-h-[300px] flex-1 bg-white' : 'inline-preview-frame'
                  }`}
                  title="HTML Preview"
                ></iframe>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
