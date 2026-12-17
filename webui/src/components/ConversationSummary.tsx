import { type FC, type ReactNode, useEffect, useId, useMemo, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import {
  Bot,
  ChevronRight,
  Database,
  ExternalLink,
  Globe,
  Layers,
  Package,
  Search,
} from 'lucide-react';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { conversations$ } from '@/stores/conversations';
import {
  openArtifactsPanel,
  openStepInPanel,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
  stepGroupMembers$,
} from '@/stores/sidebar';
import type { Artifact } from '@/types/artifact';
import type { Message } from '@/types/conversation';
import { useArtifactsApi } from '@/utils/artifactsApi';
import {
  buildConversationSummary,
  latestRun,
  SUBAGENT_STATUS_LABELS,
  type ConversationSummaryData,
  type ProviderSummary,
  type SourceSummary,
  type SubagentSummary,
} from '@/utils/conversationSummary';
import { cn } from '@/lib/utils';

const RECENT_LIMIT = 3;

interface Props {
  conversationId: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
}

/**
 * Open the step that contains a message, so the reader sees the call and its
 * result in the workspace without the chat scrolling. Falls back to the tool
 * activity panel when the message is not part of a collapsed step.
 */
function openMessageInPanel(conversationId: string, messageIndex: number | null) {
  const groups = stepGroupMembers$[conversationId]?.peek() ?? {};
  const groupId =
    messageIndex === null
      ? undefined
      : Object.entries(groups).find(([, members]) => members.includes(messageIndex))?.[0];
  if (groupId !== undefined) {
    openStepInPanel(conversationId, Number(groupId));
  } else {
    rightSidebarVisible$.set(true);
    rightSidebarActiveTab$.set('tools');
  }
}

const Section: FC<{
  icon: ReactNode;
  title: string;
  count: number | null;
  status?: string;
  children: ReactNode;
}> = ({ icon, title, count, status, children }) => (
  <section aria-label={title} className="py-2 first:pt-0 last:pb-0">
    <div className="mb-1 flex items-center gap-2 px-1 text-xs font-medium text-muted-foreground">
      {icon}
      <span>{title}</span>
      {count !== null && <span className="tabular-nums">{count}</span>}
      {status && <span className="ml-auto font-normal">{status}</span>}
    </div>
    {children}
  </section>
);

const Row: FC<{
  label: string;
  detail?: string;
  onSelect: () => void;
  trailing?: ReactNode;
  testId?: string;
}> = ({ label, detail, onSelect, trailing, testId }) => (
  <div className="flex items-center gap-1">
    <button
      type="button"
      onClick={onSelect}
      data-testid={testId}
      className="flex min-w-0 flex-1 items-baseline gap-2 rounded px-1 py-1 text-left text-sm hover:bg-muted focus-visible:bg-muted focus-visible:outline-none"
    >
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {detail && <span className="shrink-0 text-xs text-muted-foreground">{detail}</span>}
    </button>
    {trailing}
  </div>
);

const Empty: FC<{ children: ReactNode }> = ({ children }) => (
  <p className="px-1 py-1 text-xs text-muted-foreground">{children}</p>
);

const SeeAll: FC<{ onSelect: () => void; children: ReactNode }> = ({ onSelect, children }) => (
  <button
    type="button"
    onClick={onSelect}
    className="mt-0.5 rounded px-1 py-0.5 text-xs text-muted-foreground hover:text-foreground focus-visible:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
  >
    {children}
  </button>
);

function useOutputs(conversationId: string, serverId: string | undefined, open: boolean) {
  const { listArtifacts } = useArtifactsApi(serverId);
  // Outputs are tagged with the conversation and server they came from, so a
  // sidebar that stays mounted across a chat switch never shows another chat's.
  const scope = `${serverId ?? ''}\u0000${conversationId}`;
  const [state, setState] = useState<{
    scope: string;
    artifacts: Artifact[] | null;
    error: string | null;
  }>({ scope, artifacts: null, error: null });

  // Fetch on every open: outputs change as the agent works, and a closed
  // popover should cost nothing.
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    listArtifacts(conversationId, controller.signal)
      .then((artifacts) => {
        if (!controller.signal.aborted) setState({ scope, artifacts, error: null });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setState((prev) => ({
          scope,
          artifacts: prev.scope === scope ? prev.artifacts : null,
          error: err instanceof Error ? err.message : 'Failed to load outputs',
        }));
      });
    return () => controller.abort();
  }, [conversationId, listArtifacts, open, scope]);

  return state.scope === scope ? state : { scope, artifacts: null, error: null };
}

function subagentDetail(summary: SubagentSummary): string {
  const status = SUBAGENT_STATUS_LABELS[latestRun(summary).status];
  return summary.runs.length > 1 ? `${status} · ${summary.runs.length} runs` : status;
}

function sourceLabel(source: SourceSummary): string {
  if (source.kind === 'search') return source.value;
  try {
    const url = new URL(source.value);
    return `${url.hostname}${url.pathname === '/' ? '' : url.pathname}`;
  } catch {
    return source.value;
  }
}

/** One provider, expandable to its lookups and the turn that asked for each. */
const ProviderGroup: FC<{
  group: ProviderSummary;
  onSelect: (messageIndex: number) => void;
}> = ({ group, onSelect }) => {
  const [expanded, setExpanded] = useState(false);
  const listId = useId();
  return (
    <div>
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls={listId}
        onClick={() => setExpanded((value) => !value)}
        data-testid="conversation-summary-provider"
        className="flex w-full items-center gap-2 rounded px-1 py-1 text-left text-sm hover:bg-muted focus-visible:bg-muted focus-visible:outline-none"
      >
        <ChevronRight
          className={cn(
            'h-3.5 w-3.5 shrink-0 text-muted-foreground transition-transform',
            expanded && 'rotate-90'
          )}
        />
        <span className="min-w-0 flex-1 truncate">{group.provider}</span>
        <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
          {group.count} {group.count === 1 ? 'call' : 'calls'}
        </span>
        <Database className="mx-1 h-3.5 w-3.5 shrink-0 text-muted-foreground" />
      </button>
      <ul id={listId} hidden={!expanded} className="mb-1 ml-5">
        {group.lookups.map((lookup) => (
          <li key={lookup.label}>
            <button
              type="button"
              onClick={() => onSelect(lookup.lastIndex)}
              data-testid="conversation-summary-lookup"
              className="block w-full rounded px-1 py-1 text-left hover:bg-muted focus-visible:bg-muted focus-visible:outline-none"
            >
              <span className="flex items-baseline gap-2 text-sm">
                <span className="min-w-0 flex-1 truncate">{lookup.label}</span>
                {lookup.count > 1 && (
                  <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                    ×{lookup.count}
                  </span>
                )}
              </span>
              {lookup.requestedBy && (
                <span className="block truncate text-xs text-muted-foreground">
                  Asked in “{lookup.requestedBy}”
                </span>
              )}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
};

function sourcesStatus(summary: ConversationSummaryData | null): string | undefined {
  if (!summary || summary.sources.length + summary.providers.length === 0) return undefined;
  // A tool that never declared itself read-only may have done more than look up.
  return summary.providers.every((group) => group.readOnly)
    ? 'Retrieved, not cited'
    : 'Used, not cited';
}

function safeHttpUrl(value: string): string | null {
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : null;
  } catch {
    return null;
  }
}

export const ConversationSummary: FC<Props> = ({ conversationId, serverId }) => {
  const [open, setOpen] = useState(false);
  const conversation = conversations$[conversationId];
  const log = use$(conversation?.data.log) as Message[] | undefined;
  const logOffset = use$(conversation?.logOffset) ?? 0;
  const hasMoreBefore = use$(conversation?.hasMoreBefore) ?? false;

  // Only derive while open: the log changes on every streamed token.
  const summary = useMemo(
    () => (open ? buildConversationSummary(log ?? [], logOffset) : null),
    [open, log, logOffset]
  );
  const outputs = useOutputs(conversationId, serverId, open);

  const select = (action: () => void) => {
    setOpen(false);
    action();
  };

  const recentOutputs = useMemo(
    () =>
      [...(outputs.artifacts ?? [])]
        .sort((a, b) => b.created_at.localeCompare(a.created_at))
        .slice(0, RECENT_LIMIT),
    [outputs.artifacts]
  );

  const running = summary?.subagents.filter((s) => latestRun(s).status === 'started').length ?? 0;

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          aria-label="Conversation summary"
          title="Conversation summary"
          data-testid="conversation-summary-trigger"
          className={cn(
            'flex h-10 w-10 items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
            open && 'bg-muted text-foreground'
          )}
        >
          <Layers className="h-5 w-5" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        side="left"
        align="start"
        className="max-h-[var(--radix-popover-content-available-height)] w-80 divide-y overflow-y-auto p-3"
        data-testid="conversation-summary"
      >
        <Section
          icon={<Package className="h-3.5 w-3.5" />}
          title="Outputs"
          count={outputs.artifacts?.length ?? null}
        >
          {outputs.artifacts === null && !outputs.error && <Empty>Loading…</Empty>}
          {outputs.error && (
            <Empty>
              <span title={outputs.error}>
                {outputs.artifacts === null
                  ? 'Couldn’t load outputs'
                  : 'Couldn’t refresh outputs; showing the last loaded list'}
              </span>
            </Empty>
          )}
          {outputs.artifacts?.length === 0 && <Empty>No outputs yet</Empty>}
          {recentOutputs.map((artifact) => (
            <Row
              key={artifact.id}
              label={artifact.title}
              detail={artifact.kind}
              testId="conversation-summary-output"
              onSelect={() => select(() => openArtifactsPanel(conversationId, artifact.id))}
            />
          ))}
          {(outputs.artifacts?.length ?? 0) > RECENT_LIMIT && (
            <SeeAll onSelect={() => select(() => openArtifactsPanel(conversationId))}>
              See all {outputs.artifacts?.length} outputs
            </SeeAll>
          )}
        </Section>

        <Section
          icon={<Bot className="h-3.5 w-3.5" />}
          title="Subagents"
          count={summary?.subagents.length ?? null}
          status={running > 0 ? `${running} without a result` : undefined}
        >
          {summary?.subagents.length === 0 && <Empty>No subagents in loaded messages</Empty>}
          {summary?.subagents.map((agent) => (
            <Row
              key={agent.agentId}
              label={agent.agentId}
              detail={subagentDetail(agent)}
              testId="conversation-summary-subagent"
              onSelect={() =>
                select(() => {
                  const run = latestRun(agent);
                  openMessageInPanel(conversationId, run.spawnIndex ?? run.completionIndex);
                })
              }
            />
          ))}
        </Section>

        <Section
          icon={<Globe className="h-3.5 w-3.5" />}
          title="Sources"
          count={summary ? summary.sources.length + summary.providers.length : null}
          status={sourcesStatus(summary)}
        >
          {summary && summary.sources.length + summary.providers.length === 0 && (
            <Empty>No sources in loaded messages</Empty>
          )}
          {summary?.providers.map((group) => (
            <ProviderGroup
              key={group.provider}
              group={group}
              onSelect={(index) => select(() => openMessageInPanel(conversationId, index))}
            />
          ))}
          {summary?.sources.slice(0, RECENT_LIMIT).map((source) => {
            const href = source.kind === 'url' ? safeHttpUrl(source.value) : null;
            return (
              <Row
                key={`${source.kind}:${source.value}`}
                label={sourceLabel(source)}
                testId="conversation-summary-source"
                onSelect={() => select(() => openMessageInPanel(conversationId, source.lastIndex))}
                trailing={
                  source.kind === 'search' ? (
                    <Search className="mx-1 h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                  ) : href ? (
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      aria-label={`Open ${sourceLabel(source)}`}
                      className="rounded p-1 text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  ) : null
                }
              />
            );
          })}
          {(summary?.sources.length ?? 0) > RECENT_LIMIT && (
            <SeeAll
              onSelect={() =>
                select(() => {
                  rightSidebarVisible$.set(true);
                  rightSidebarActiveTab$.set('tools');
                })
              }
            >
              See all in tool activity
            </SeeAll>
          )}
        </Section>

        {hasMoreBefore && (
          <p className="pt-2 text-xs text-muted-foreground">
            Subagents and sources cover loaded messages only.
          </p>
        )}
      </PopoverContent>
    </Popover>
  );
};
