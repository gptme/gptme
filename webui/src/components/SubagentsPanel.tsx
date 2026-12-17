import {
  type FC,
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { use$ } from '@legendapp/state/react';
import {
  ArrowLeft,
  Bot,
  Check,
  ChevronRight,
  CircleDashed,
  CircleHelp,
  Clock,
  ExternalLink,
  Loader2,
  Pause,
  X,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { ScrollArea } from '@/components/ui/scroll-area';
import { useSubagentRuns } from '@/hooks/useSubagentRuns';
import { cn } from '@/lib/utils';
import { conversations$ } from '@/stores/conversations';
import {
  openMessageInPanel,
  openSubagentsPanel,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  selectedSubagent$,
} from '@/stores/sidebar';
import type { Message } from '@/types/conversation';
import { SUBAGENT_STATUS_LABELS, type SubagentRunStatus } from '@/utils/conversationSummary';
import { customRenderer } from '@/utils/markdownRenderer';
import { chatRoute } from '@/utils/routes';
import * as smd from '@/utils/smd';
import {
  buildSubagentViews,
  formatDuration,
  isActive,
  type SubagentRunView,
  type SubagentView,
} from '@/utils/subagentRuns';

interface Props {
  conversationId: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
}

const STATUS_ICONS: Record<SubagentRunStatus, { icon: typeof Check; className: string }> = {
  started: { icon: CircleDashed, className: 'text-muted-foreground' },
  running: { icon: Loader2, className: 'text-primary motion-safe:animate-spin' },
  success: { icon: Check, className: 'text-green-600 dark:text-green-400' },
  failure: { icon: X, className: 'text-destructive' },
  timeout: { icon: Clock, className: 'text-amber-600 dark:text-amber-400' },
  clarification_needed: { icon: CircleHelp, className: 'text-amber-600 dark:text-amber-400' },
  blocked_external: { icon: Pause, className: 'text-muted-foreground' },
  budget_exceeded: { icon: X, className: 'text-destructive' },
  cancelled: { icon: X, className: 'text-muted-foreground' },
  cleanup_required: { icon: CircleHelp, className: 'text-amber-600 dark:text-amber-400' },
  unknown: { icon: CircleDashed, className: 'text-muted-foreground' },
};

const StatusIcon: FC<{ status: SubagentRunStatus }> = ({ status }) => {
  const { icon: Icon, className } = STATUS_ICONS[status];
  return <Icon aria-hidden className={cn('h-3.5 w-3.5 shrink-0', className)} />;
};

/** Stable colour per agent name, so the same agent is recognizable across views. */
const AgentAvatar: FC<{ agentId: string }> = ({ agentId }) => {
  let hash = 0;
  for (const char of agentId) hash = (hash * 31 + char.charCodeAt(0)) | 0;
  return (
    <span
      aria-hidden
      className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold text-white"
      style={{ backgroundColor: `hsl(${Math.abs(hash) % 360} 45% 38%)` }}
    >
      {agentId.charAt(0).toUpperCase()}
    </span>
  );
};

/** Seconds since `since`, ticking while `active`. */
function useSecondsSince(since: number, active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [active, since]);
  return active ? Math.max(0, (now - since) / 1000) : 0;
}

function durationLabel(run: SubagentRunView, sinceFetch: number): string | null {
  if (run.durationS === null) return null;
  return formatDuration(run.durationS + (isActive(run) ? sinceFetch : 0));
}

const AgentRow: FC<{
  agent: SubagentView;
  sinceFetch: number;
  onSelect: () => void;
  buttonRef: (el: HTMLButtonElement | null) => void;
}> = ({ agent, sinceFetch, onSelect, buttonRef }) => {
  const run = agent.runs[agent.runs.length - 1];
  const duration = durationLabel(run, sinceFetch);
  return (
    <li>
      <button
        ref={buttonRef}
        type="button"
        onClick={onSelect}
        data-testid="subagent-row"
        className="flex w-full items-center gap-3 rounded-md px-2 py-2 text-left hover:bg-muted/50 focus-visible:bg-muted focus-visible:outline-none"
      >
        <AgentAvatar agentId={agent.agentId} />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium">{agent.agentId}</span>
          <span className="flex items-center gap-1 text-xs text-muted-foreground">
            <StatusIcon status={run.status} />
            <span className="truncate">
              {run.progress ?? SUBAGENT_STATUS_LABELS[run.status]}
              {agent.runs.length > 1 && ` · ${agent.runs.length} runs`}
            </span>
          </span>
        </span>
        {duration && (
          <span className="shrink-0 text-xs tabular-nums text-muted-foreground">{duration}</span>
        )}
        <ChevronRight aria-hidden className="h-4 w-4 shrink-0 text-muted-foreground" />
      </button>
    </li>
  );
};

/** Results are Markdown, like any agent message. */
const ResultText: FC<{ text: string }> = ({ text }) => {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    node.replaceChildren();
    const parser = smd.parser(customRenderer(node, false, false, true, true));
    smd.parser_write(parser, text);
    smd.parser_end(parser);
  }, [text]);
  return (
    <div
      ref={ref}
      data-testid="subagent-result"
      className="prose prose-sm dark:prose-invert prose-p:my-1 prose-pre:my-1 max-w-none break-words"
    />
  );
};

/**
 * Identity of a run that survives earlier runs being added, so an expanded row
 * stays with its own run. A logged run keeps its message; its start time is not
 * used because the server's replaces the message's. Runs spawned in one cell
 * share a message, so the n-th such run gets a suffix.
 */
function runKey(runs: SubagentRunView[], index: number): string {
  const base = (run: SubagentRunView) => run.messageIndex ?? `t${run.startedAt}`;
  const key = String(base(runs[index]));
  const earlier = runs.slice(0, index).filter((run) => String(base(run)) === key).length;
  return earlier ? `${key}#${earlier}` : key;
}

const RunItem: FC<{
  run: SubagentRunView;
  /** 1-based, shown only when the agent ran more than once. */
  number: number | null;
  sinceFetch: number;
  conversationId: string;
  serverId?: string;
}> = ({ run, number, sinceFetch, conversationId, serverId }) => {
  const duration = durationLabel(run, sinceFetch);
  const started =
    run.startedAt === null
      ? null
      : new Date(run.startedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return (
    <li data-testid="subagent-run" data-status={run.status}>
      <Collapsible>
        <CollapsibleTrigger className="group flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm hover:bg-muted/50 focus-visible:bg-muted focus-visible:outline-none">
          <StatusIcon status={run.status} />
          <span className="min-w-0 flex-1 truncate">
            {number !== null && <span className="text-muted-foreground">Run {number} · </span>}
            {SUBAGENT_STATUS_LABELS[run.status]}
            {duration && <span className="tabular-nums"> · {duration}</span>}
          </span>
          <ChevronRight
            aria-hidden
            className="h-3.5 w-3.5 shrink-0 text-muted-foreground transition-transform group-data-[state=open]:rotate-90"
          />
        </CollapsibleTrigger>
        <CollapsibleContent className="space-y-2 px-2 pb-2 pl-7 text-xs text-muted-foreground">
          {run.task && <p className="whitespace-pre-wrap break-words">Task: {run.task}</p>}
          {started && <p>Started {started}</p>}
          {run.toolUses !== null && (
            <p>
              {run.toolUses} tool call{run.toolUses === 1 ? '' : 's'}
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            {run.messageIndex !== null && (
              <Button
                variant="outline"
                size="sm"
                className="h-7 text-xs"
                onClick={() => openMessageInPanel(conversationId, run.messageIndex)}
              >
                Show step
              </Button>
            )}
            {run.conversationId && (
              <Button variant="outline" size="sm" className="h-7 text-xs" asChild>
                <Link
                  to={chatRoute(
                    run.conversationId,
                    serverId ? new URLSearchParams({ server: serverId }).toString() : undefined
                  )}
                >
                  Full transcript
                  <ExternalLink className="ml-1 h-3 w-3" />
                </Link>
              </Button>
            )}
          </div>
        </CollapsibleContent>
      </Collapsible>
      <div className="pl-7 pr-2">
        {isActive(run) && (
          <p className="pb-1 text-xs text-muted-foreground" data-testid="subagent-activity">
            {run.progress ?? 'Working…'}
          </p>
        )}
        {run.result && <ResultText text={run.result} />}
        {run.resultTruncated && (
          <p className="pb-1 text-xs text-muted-foreground">Shortened; see the full transcript.</p>
        )}
      </div>
    </li>
  );
};

const Notice: FC<{ children: ReactNode }> = ({ children }) => (
  <p className="px-4 pb-2 text-xs text-muted-foreground">{children}</p>
);

/** The agents a conversation spawned, and the runs of one of them. */
export const SubagentsPanel: FC<Props> = ({ conversationId, serverId }) => {
  const conversation = conversations$[conversationId];
  const log = use$(conversation?.data.log) as Message[] | undefined;
  const logOffset = use$(conversation?.logOffset) ?? 0;
  const hasMoreBefore = use$(conversation?.hasMoreBefore) ?? false;
  const isGenerating = use$(conversation?.isGenerating) ?? false;
  const branch = use$(conversation?.currentBranch);
  // The panel can stay mounted behind another tab; don't poll from there.
  const shown = use$(
    () => rightSidebarVisible$.get() && rightSidebarActiveTab$.get() === 'subagents'
  );
  const selection = use$(selectedSubagent$);
  const selectedId = selection?.conversationId === conversationId ? selection.agentId : null;

  const query = useSubagentRuns({ conversationId, branch, serverId, isGenerating, enabled: shown });
  const agents = useMemo(
    // The log changes on every streamed token, so derive only while shown.
    () => (shown ? buildSubagentViews(log ?? [], logOffset, query.data ?? []) : []),
    [shown, log, logOffset, query.data]
  );
  const activeCount = agents.filter((agent) => agent.runs.some(isActive)).length;
  const sinceFetch = useSecondsSince(query.dataUpdatedAt, shown && activeCount > 0);

  // Keep keyboard focus in the panel across drilling in and going back.
  const backRef = useRef<HTMLButtonElement>(null);
  const rowRefs = useRef(new Map<string, HTMLButtonElement>());
  const focusAfter = useRef<{ back: true } | { row: string } | null>(null);
  useEffect(() => {
    const target = focusAfter.current;
    focusAfter.current = null;
    if (!target) return;
    ('back' in target ? backRef.current : rowRefs.current.get(target.row))?.focus();
  }, [selectedId]);

  const notices = (
    <>
      {query.isError && (
        <Notice>Live status is unavailable; showing what the chat recorded.</Notice>
      )}
      {hasMoreBefore && <Notice>Earlier runs may be in messages that aren’t loaded yet.</Notice>}
    </>
  );

  if (selectedId !== null) {
    const agent = agents.find((candidate) => candidate.agentId === selectedId);
    return (
      <div className="flex h-full min-h-0 flex-col" data-testid="subagents-panel">
        <div className="flex items-center gap-2 border-b p-2">
          <Button
            ref={backRef}
            variant="ghost"
            size="icon"
            className="h-7 w-7"
            aria-label="Back to subagents"
            onClick={() => {
              focusAfter.current = { row: selectedId };
              selectedSubagent$.set(null);
            }}
          >
            <ArrowLeft className="h-4 w-4" />
          </Button>
          <AgentAvatar agentId={selectedId} />
          <h3 className="min-w-0 flex-1 truncate text-sm font-medium">{selectedId}</h3>
        </div>
        <ScrollArea className="flex-1">
          {agent ? (
            <ol className="space-y-2 p-2" aria-label={`Runs of ${selectedId}`}>
              {agent.runs.map((run, i) => (
                <RunItem
                  key={runKey(agent.runs, i)}
                  run={run}
                  number={agent.runs.length > 1 ? i + 1 : null}
                  sinceFetch={sinceFetch}
                  conversationId={conversationId}
                  serverId={serverId}
                />
              ))}
            </ol>
          ) : (
            <p className="p-4 text-sm text-muted-foreground">
              {query.isLoading ? 'Loading…' : 'No runs of this agent in the loaded messages.'}
            </p>
          )}
          {notices}
        </ScrollArea>
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col" data-testid="subagents-panel">
      <div className="flex items-center justify-between border-b p-4">
        <h3 className="text-sm font-medium">Subagents</h3>
        {activeCount > 0 && (
          <span className="text-xs text-muted-foreground">{activeCount} active</span>
        )}
      </div>
      <ScrollArea className="flex-1">
        {agents.length === 0 ? (
          <div className="flex flex-col items-center gap-2 p-8 text-center text-muted-foreground">
            <Bot aria-hidden className="h-8 w-8 opacity-40" />
            <p className="text-sm">
              {query.isLoading ? 'Loading…' : 'No subagents in this conversation yet.'}
            </p>
          </div>
        ) : (
          <ul className="p-2">
            {agents.map((agent) => (
              <AgentRow
                key={agent.agentId}
                agent={agent}
                sinceFetch={sinceFetch}
                onSelect={() => {
                  focusAfter.current = { back: true };
                  openSubagentsPanel(conversationId, agent.agentId);
                }}
                buttonRef={(el) => {
                  if (el) rowRefs.current.set(agent.agentId, el);
                  else rowRefs.current.delete(agent.agentId);
                }}
              />
            ))}
          </ul>
        )}
        {notices}
      </ScrollArea>
    </div>
  );
};
