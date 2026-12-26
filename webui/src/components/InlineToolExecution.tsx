import type { ConversationState, ExecutingTool } from '@/stores/conversations';
import { Loader2, CheckCircle, XCircle, Terminal } from 'lucide-react';
import { type Observable } from '@legendapp/state';
import { use$ } from '@legendapp/state/react';
import { useEffect, useRef, useState } from 'react';
import { CodeDisplay } from '@/components/CodeDisplay';
import { MessageAvatar } from './MessageAvatar';
import { ToolPreview } from './ToolPreview';
import { observable } from '@legendapp/state';

interface InlineToolExecutionProps {
  executingTool$: Observable<ExecutingTool | null>;
  /** The last tool's result, shown on the card until the next tool starts. */
  lastCompletedTool$?: Observable<ConversationState['lastCompletedTool']>;
  /**
   * Whether the turn is still open with no approval waiting. While it is, the
   * card stays up between tools and shows the next one in place; without it,
   * the card leaves with its tool.
   */
  turnOpen$?: Observable<boolean>;
  /** Called when the card appears after waiting out the show delay. */
  onShown?: () => void;
}

/**
 * How long a tool must run before its card appears. Most tools (allowlisted
 * commands, patches, saves) finish in milliseconds, so their card would mount
 * and unmount within a frame or two: text popping in and out of the
 * conversation (gptme/gptme#5736). The result still lands in the log.
 */
export const EXECUTING_CARD_DELAY_MS = 300;

function formatElapsed(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function ElapsedTimer({ startedAt }: { startedAt: number }) {
  const [elapsed, setElapsed] = useState(() => Date.now() - startedAt);

  useEffect(() => {
    const id = setInterval(() => setElapsed(Date.now() - startedAt), 100);
    return () => clearInterval(id);
  }, [startedAt]);

  return (
    <span className="ml-1 font-mono text-xs text-blue-500 dark:text-blue-400">
      {formatElapsed(elapsed)}
    </span>
  );
}

export function InlineToolExecution({
  executingTool$,
  lastCompletedTool$,
  turnOpen$,
  onShown,
}: InlineToolExecutionProps) {
  const executingTool = use$(executingTool$);
  const lastCompleted = use$(() => lastCompletedTool$?.get() ?? null);
  const turnOpen = use$(() => turnOpen$?.get() ?? false);
  // Once up, the card belongs to the turn, not to one tool: the next tool takes
  // it over in place and a finished tool stays on it until then. A card per tool
  // mounted and unmounted for every call of a turn (gptme/gptme#5736).
  const [cardUp, setCardUp] = useState(false);
  // The last tool the card ran, kept with its output for the finished state.
  const [lastTool, setLastTool] = useState<ExecutingTool | null>(null);
  // The run (tool id and start) that may bring the card up; see EXECUTING_CARD_DELAY_MS.
  const run = executingTool ? `${executingTool.id}:${executingTool.startedAt}` : null;
  const startedAt = executingTool?.startedAt;
  const onShownRef = useRef(onShown);
  onShownRef.current = onShown;

  useEffect(() => {
    if (run === null || startedAt === undefined || cardUp) return;
    const wait = EXECUTING_CARD_DELAY_MS - (Date.now() - startedAt);
    if (wait <= 0) {
      // Already due (e.g. restored on reconnect): shown with the transition.
      setCardUp(true);
      return;
    }
    const timer = setTimeout(() => {
      setCardUp(true);
      onShownRef.current?.();
    }, wait);
    return () => clearTimeout(timer);
  }, [run, startedAt, cardUp]);

  // Once a tool of the turn has shown output, the section stays for the next
  // ones too, instead of unmounting until their first output arrives.
  const [outputShown, setOutputShown] = useState(false);
  useEffect(() => {
    if (executingTool && cardUp) {
      setLastTool(executingTool);
      if (executingTool.partialOutput) setOutputShown(true);
    }
  }, [executingTool, cardUp]);

  useEffect(() => {
    // The turn is over (or waits for an approval): the card goes with it.
    if (!executingTool && !turnOpen) {
      setCardUp(false);
      setLastTool(null);
      setOutputShown(false);
    }
  }, [executingTool, turnOpen]);

  // Decided during render: the effect above runs after this render can paint.
  const tool = cardUp && (executingTool || turnOpen) ? (executingTool ?? lastTool) : null;
  const running = executingTool !== null;
  // This tool's result. Null while it runs, and when its completion was missed
  // during a disconnect: then the card says neither completed nor failed.
  const finished = !running && lastCompleted?.toolId === tool?.id ? lastCompleted : null;

  // Format args for display
  const formatArgs = (args: string[] | null) => {
    if (!args || args.length === 0) return 'No arguments';
    if (args.length === 1) return args[0];
    return args.map((arg, i) => `${i + 1}. ${arg}`).join('\n');
  };

  if (!tool) return null;

  return (
    <div className="role-system mb-2 mt-2" data-testid="tool-execution-card">
      <div className="mx-auto max-w-3xl px-4">
        <div className="relative">
          <MessageAvatar
            role$={observable('system' as const)}
            isError$={observable(false)}
            isSuccess$={observable(false)}
            chainType$={observable('standalone' as const)}
          />
          <div className="md:px-12">
            <div className="rounded-lg border border-blue-200 bg-blue-50 dark:border-blue-800 dark:bg-blue-950/20">
              {/* Compact header */}
              <div className="flex items-center gap-2 border-b border-blue-200 px-3 py-2 dark:border-blue-800">
                {running ? (
                  <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-blue-600 dark:text-blue-400" />
                ) : !finished ? (
                  <Terminal className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                ) : finished.success ? (
                  <CheckCircle className="h-3.5 w-3.5 shrink-0 text-green-600 dark:text-green-400" />
                ) : (
                  <XCircle className="h-3.5 w-3.5 shrink-0 text-red-600 dark:text-red-400" />
                )}
                <span className="text-sm font-medium text-blue-800 dark:text-blue-200">
                  {running ? 'Running ' : ''}
                  <code className="rounded bg-blue-100 px-1.5 py-0.5 font-mono text-xs dark:bg-blue-900/40">
                    {tool.tooluse.tool}
                  </code>
                  {running
                    ? ''
                    : !finished
                      ? ' ended'
                      : finished.success
                        ? ' completed'
                        : ' failed'}
                </span>
                {running ? (
                  <ElapsedTimer startedAt={tool.startedAt} />
                ) : (
                  finished && (
                    <span className="ml-1 font-mono text-xs text-blue-500 dark:text-blue-400">
                      in {formatElapsed(finished.durationMs)}
                    </span>
                  )
                )}
              </div>

              <div className="space-y-3 p-3">
                {/* Arguments */}
                {(tool.tooluse.args?.length ?? 0) > 0 && (
                  <div className="space-y-1">
                    <span className="text-xs font-medium text-muted-foreground">Arguments:</span>
                    <CodeDisplay
                      code={formatArgs(tool.tooluse.args)}
                      maxHeight="80px"
                      showLineNumbers={false}
                    />
                  </div>
                )}

                {/* Code */}
                <div className="space-y-1">
                  <ToolPreview toolUse={tool.tooluse} />
                </div>

                {/* Partial output */}
                {(outputShown || !!tool.partialOutput) && (
                  <div className="space-y-1">
                    <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                      <Terminal className="h-3.5 w-3.5" />
                      Output
                    </div>
                    {/* Plain text, updated in place: CodeDisplay renders nothing for an
                        empty output and replaces its nodes on every change, so the box
                        would vanish and come back for each tool. A no-break space keeps
                        the text node while a tool has no output yet (React drops an
                        empty one). The log keeps the copyable result. */}
                    <div
                      className="overflow-auto rounded bg-muted text-xs"
                      style={{ maxHeight: '160px' }}
                    >
                      <pre className="min-h-6 whitespace-pre px-4 leading-6">
                        {tool.partialOutput || '\u00a0'}
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
