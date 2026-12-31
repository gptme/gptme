import { useCallback, useRef, useState, type FC } from 'react';
import { use$ } from '@legendapp/state/react';
import { ListTree, X } from 'lucide-react';
import { conversations$ } from '@/stores/conversations';
import {
  closeRightSidebarTab,
  selectedStep$,
  selectedToolBlock$,
  stepGroupMembers$,
  stepGroupResponses$,
} from '@/stores/sidebar';
import { Button } from '@/components/ui/button';
import { ChatMessage } from './ChatMessage';
import { MessageMetaLabel } from './MessageMetaLabel';
import { CodeDisplay } from './CodeDisplay';
import { PreviewTabs, previewKindFor } from './PreviewTabs';
import { ToolPreview } from './ToolPreview';
import { ToolApprovalBadge } from './ToolApprovalBadge';
import { followingToolCallIdsKey } from '@/utils/nativeToolCalls';
import { describeToolResult, segmentToolRuns, type ToolUnit } from '@/utils/toolResultRows';
import type { Message, ToolUse } from '@/types/conversation';

/**
 * Logical line count for the panel footer. A single terminal newline ends the
 * last line rather than starting an empty one (shell previews keep it so Copy
 * returns the exact bytes); further trailing blank lines still count.
 */
export function countLines(text: string | undefined): number {
  if (!text) return 0;
  return text.replace(/\n$/, '').split('\n').length;
}

/**
 * The preview language for a tool block that holds a whole markdown or HTML
 * document: a bare `md`/`html` fence or a `save <file>.html` block. `patch` and
 * `append` blocks hold diffs and fragments, so they stay code.
 */
export function previewLanguageForToolBlock(lang: string): string | null {
  const [command, ...rest] = lang.trim().split(/\s+/);
  if (rest.length === 0) return previewKindFor(command) ? command : null;
  if (command !== 'save') return null;
  const ext = rest.join(' ').split('.').pop();
  return previewKindFor(ext) ? ext! : null;
}

interface Props {
  conversationId: string;
  serverId?: string;
}

/**
 * Shows the messages of one collapsed step group in the right sidebar, so
 * reviewing a long tool output doesn't grow (and scroll) the transcript.
 */
export const StepPanel: FC<Props> = () => {
  const selected = use$(selectedStep$);
  const toolBlock = use$(selectedToolBlock$);
  // The clicked split pane may differ from the URL-selected layout conversation.
  const conversationId = selected?.conversationId;
  const members = use$(() =>
    selected ? stepGroupMembers$[selected.conversationId]?.[selected.groupId]?.get() : undefined
  );
  const conversation = conversationId ? conversations$.get(conversationId) : undefined;
  const logOffset = use$(conversation?.logOffset) ?? 0;
  const logRevision = use$(conversation?.logRevision) ?? 0;
  const serverId = use$(conversation?.serverId);
  // Bare plugin tool names need the following tool-result call ids here too.
  const logMessages = (conversation?.data.log.peek() ?? []) as Message[];
  const responseIndex = use$(() =>
    selected ? stepGroupResponses$[selected.conversationId]?.[selected.groupId]?.get() : undefined
  );
  const indices = members ? [...members] : [];
  if (responseIndex !== undefined && !indices.includes(responseIndex)) indices.push(responseIndex);
  indices.sort((a, b) => a - b);

  // The user's choice per run (by first message) overrides the default. A run
  // that forms around messages already on screen defaults open, so output being
  // read doesn't fold away; a failed run is open too.
  const [runChoice, setRunChoice] = useState<ReadonlyMap<string, boolean>>(new Map());
  const shownPlain = useRef<Set<string>>(new Set());
  // The reader's open/closed choice on a result rendered as its own row. A
  // result being on screen is not the same as being read: opening its folded
  // unit on that alone would expand output nobody asked for.
  const resultOpen = useRef<Map<string, boolean>>(new Map());
  // Indices are reused after an edit, regenerate or branch switch, which also
  // remounts the rows (their keys carry `logRevision`): drop what was seen.
  const shownRevision = useRef(logRevision);
  if (shownRevision.current !== logRevision) {
    shownRevision.current = logRevision;
    shownPlain.current.clear();
    resultOpen.current.clear();
  }
  const onResultOpenChange = useCallback((key: string, open: boolean) => {
    resultOpen.current.set(key, open);
  }, []);
  // A run's default open state is fixed when it first renders: recomputing it from
  // its members would fold the whole run — every member row, including calls the
  // reader never saw — the moment they close the one member that made it open. A
  // run that grows keeps an open default and re-derives a closed one, so a call
  // being watched when it folds into the run doesn't vanish inside it.
  const runDefaults = useRef<Map<string, { members: number; open: boolean }>>(new Map());
  const runDefaultsRevision = useRef(logRevision);
  if (runDefaultsRevision.current !== logRevision) {
    runDefaultsRevision.current = logRevision;
    runDefaults.current.clear();
  }

  const close = () => {
    closeRightSidebarTab('step');
  };

  const header = (title: string) => (
    <div className="flex items-center justify-between border-b px-3 py-2">
      <h3 className="text-sm font-medium">{title}</h3>
      <Button
        variant="ghost"
        size="icon"
        className="h-6 w-6"
        onClick={close}
        aria-label="Close"
        data-step-panel-close
      >
        <X className="h-4 w-4" />
      </Button>
    </div>
  );

  if (toolBlock) {
    const lineCount = countLines(toolBlock.text);
    const previewLanguage =
      !toolBlock.toolUse && toolBlock.text ? previewLanguageForToolBlock(toolBlock.lang) : null;
    if (previewLanguage) {
      return (
        <div className="flex h-full min-h-0 flex-col" data-testid="step-panel">
          {/* A bare md/html fence comes from the chat's inline preview, not a tool. */}
          {header(
            /\s/.test(toolBlock.lang.trim())
              ? `Tool output — ${toolBlock.lang}`
              : `Preview — ${toolBlock.lang}`
          )}
          <div className="flex min-h-0 flex-1 flex-col" data-testid="step-panel-tool-block">
            <PreviewTabs
              key={`${toolBlock.messageIndex}:${toolBlock.blockIndex}:${toolBlock.lang}:${toolBlock.text}`}
              variant="panel"
              content={toolBlock.text}
              language={previewLanguage}
            />
          </div>
        </div>
      );
    }
    return (
      <div className="flex h-full min-h-0 flex-col" data-testid="step-panel">
        {header(toolBlock.lang ? `Tool output — ${toolBlock.lang}` : 'Tool output')}
        <div className="min-h-0 min-w-0 flex-1 overflow-y-auto">
          <div className="min-w-0 p-3" data-testid="step-panel-tool-block">
            {toolBlock.toolUse ? (
              <ToolPreview toolUse={toolBlock.toolUse} />
            ) : toolBlock.text ? (
              <CodeDisplay
                code={toolBlock.text}
                maxHeight="none"
                showLineNumbers={false}
                wrap
                language={
                  toolBlock.lang.startsWith('tool-call') ? 'json' : toolBlock.lang.split('.').pop()
                }
                copyLabel="Copy output"
              />
            ) : (
              <p className="text-sm text-muted-foreground">This block is empty.</p>
            )}
            {lineCount > 0 && (
              <p className="mt-2 text-xs text-muted-foreground">
                {lineCount} line{lineCount !== 1 ? 's' : ''}
              </p>
            )}
          </div>
        </div>
      </div>
    );
  }

  if (!members || members.length === 0 || !conversation || !conversationId) {
    return (
      <div className="flex h-full flex-col" data-testid="step-panel">
        {header('Turn details')}
        <div className="flex flex-1 flex-col items-center justify-center gap-2 p-4 text-center text-muted-foreground">
          <ListTree className="h-8 w-8 opacity-40" />
          <p className="text-sm">Select a turn in the conversation to see its details here.</p>
        </div>
      </div>
    );
  }

  // Every message sits in a wrapper keyed by its index, whether plain or in a
  // run: folding a run only hides wrappers, so nothing remounts (and no opened
  // result closes) when a new call joins the run.
  const renderMessage = (absIdx: number, hidden = false, inUnit = false) => {
    const message$ = conversation.data.log[absIdx - logOffset];
    if (!message$) return null;
    // A unit's summary row already names the call, so its result renders in full.
    const result = inUnit ? null : describeToolResult(logMessages, absIdx - logOffset);
    return (
      <div key={`${conversationId}:${logRevision}:${absIdx}`} hidden={hidden} className="min-w-0">
        <ChatMessage
          message$={message$}
          knownCallIdsKey={followingToolCallIdsKey(logMessages, absIdx - logOffset + 1)}
          conversationId={conversationId}
          serverId={serverId}
          messageIndex={absIdx}
          hideAvatar
          compact
          inlineToolBlocks
          isToolResult={message$.role.peek() === 'system'}
          resultTool={result?.tool}
          resultSummary={result?.summary}
          resultLines={result?.lines}
          resultFailed={result?.failed}
          resultDenied={result?.denied}
          resultOpenKey={`${conversationId}:${logRevision}:${absIdx}`}
          onResultOpenChange={onResultOpenChange}
        />
      </div>
    );
  };

  const rowClass =
    'my-1 flex w-full min-w-0 cursor-pointer select-none flex-wrap items-center gap-1 rounded border border-border/40 px-2 py-1 text-left text-xs text-muted-foreground';
  const toggle = (choiceKey: string, open: boolean) =>
    setRunChoice((prev) => new Map(prev).set(choiceKey, !open));
  const unitKey = (unit: ToolUnit) =>
    `${conversationId}:${logRevision}:${unit.indices[0] + logOffset}`;
  // A result the reader opened as its own row must not close when the last
  // result of a multi-call message arrives and the plain rows become units.
  // Only results count: a call watched live still folds to its row.
  const resultWasOpen = (absIdx: number) =>
    resultOpen.current.get(`${conversationId}:${logRevision}:${absIdx}`) === true;
  // A completed call folds to its row, whether or not it was watched live; it
  // starts open only when it failed or did not run, or when the reader opened it.
  const unitOpen = (unit: ToolUnit, wasPlainResult = false) =>
    unit.entries
      ? unit.entries.some(
          (entry) =>
            runChoice.get(
              `unit:${conversationId}:${logRevision}:${entry.resultIndex + logOffset}`
            ) ??
            (entry.failed || entry.denied || resultWasOpen(entry.resultIndex + logOffset))
        )
      : (runChoice.get(`unit:${unitKey(unit)}`) ??
        (unit.failed ||
          unit.denied ||
          (wasPlainResult && resultWasOpen(unit.indices[0] + logOffset))));
  const runDefaultOpen = (runKey: string, members: number, compute: () => boolean): boolean => {
    const cached = runDefaults.current.get(runKey);
    if (cached?.members === members) return cached.open;
    // A run that grew since its default was computed may have gained a member
    // that was on screen; a run that is already open stays open.
    const value = (cached?.open ?? false) || compute();
    runDefaults.current.set(runKey, { members, open: value });
    return value;
  };

  // One call and its paired result behind a single row naming the command. The
  // messages stay mounted (hidden), so opening one shows the call and its full
  // output unchanged. `hiddenByRun` hides the row itself inside a folded run.
  const renderUnit = (
    unit: ToolUnit,
    hiddenByRun = false,
    call?: ToolUse,
    wasPlainResult = false
  ): React.ReactNode[] => {
    if (unit.entries) {
      // Each call gets its own row, so the message that issued them is not
      // mounted: show its model, time and cost once, with the open calls.
      const message = logMessages[unit.indices[0]];
      const meta = (
        <div
          key={`unit:${unitKey(unit)}:meta`}
          hidden={hiddenByRun || !unitOpen(unit)}
          className="min-w-0"
          data-tool-unit-meta
        >
          <MessageMetaLabel timestamp={message?.timestamp} metadata={message?.metadata} />
        </div>
      );
      const rows = unit.entries.flatMap((entry) =>
        renderUnit(
          {
            tool: entry.tool,
            indices: [entry.resultIndex],
            calls: 1,
            failed: entry.failed,
            denied: entry.denied ?? false,
            summary: entry.summary,
            lines: entry.lines,
            approval: entry.approval,
          },
          hiddenByRun,
          entry.call,
          true
        )
      );
      return [...rows, meta];
    }
    const choiceKey = `unit:${unitKey(unit)}`;
    const open = unitOpen(unit, wasPlainResult);
    return [
      <button
        key={choiceKey}
        type="button"
        aria-expanded={open}
        data-tool-unit={unit.tool}
        // `hidden` loses to the row's `flex` display, so hide it by class.
        className={hiddenByRun ? `${rowClass} hidden` : rowClass}
        onClick={() => toggle(choiceKey, open)}
      >
        <code className="shrink-0 rounded bg-muted px-1.5 py-0.5 font-medium">{unit.tool}</code>
        <span className="min-w-0 truncate">{unit.summary}</span>
        <span className={`shrink-0 ${unit.failed ? 'text-destructive' : ''}`}>
          {unit.failed ? 'failed · ' : unit.denied ? 'not run · ' : '→ '}
          {unit.lines} line{unit.lines === 1 ? '' : 's'}
        </span>
        <ToolApprovalBadge approval={unit.approval} />
      </button>,
      ...(call
        ? [
            <div key={`${choiceKey}:call`} hidden={hiddenByRun || !open} className="min-w-0">
              <ToolPreview toolUse={call} />
            </div>,
          ]
        : []),
      ...unit.indices.map((i) => renderMessage(i + logOffset, hiddenByRun || !open, true)),
    ];
  };

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col" data-testid="step-panel">
      {header(`Turn details (${indices.length} message${indices.length !== 1 ? 's' : ''})`)}
      <div className="min-h-0 min-w-0 flex-1 overflow-y-auto" data-testid="turn-details-scroll">
        <div className="min-w-0 px-3 py-2">
          {segmentToolRuns(
            logMessages,
            indices.map((absIdx) => absIdx - logOffset)
          ).flatMap((segment) => {
            if (segment.type === 'message') {
              shownPlain.current.add(
                `${conversationId}:${logRevision}:${segment.index + logOffset}`
              );
              return [renderMessage(segment.index + logOffset)];
            }
            if (segment.type === 'unit') return renderUnit(segment);
            const runKey = `${conversationId}:${logRevision}:${segment.indices[0] + logOffset}`;
            // A run that forms around something on screen (a call shown plain, or a unit
            // the reader opened) starts open, so what they are reading doesn't fold away.
            const open =
              runChoice.get(`run:${runKey}`) ??
              runDefaultOpen(
                runKey,
                segment.indices.length,
                () =>
                  segment.failed ||
                  segment.denied ||
                  segment.units.some((u) => unitOpen(u) || shownPlain.current.has(unitKey(u)))
              );
            return [
              <button
                key={`run:${runKey}`}
                type="button"
                aria-expanded={open}
                data-tool-run={segment.tool}
                className={rowClass}
                onClick={() => toggle(`run:${runKey}`, open)}
              >
                <code className="rounded bg-muted px-1.5 py-0.5 font-medium">{segment.tool}</code>
                <span>×{segment.calls}</span>
                {segment.failed && <span>· includes a failure</span>}
                {segment.denied && <span>· includes a call that did not run</span>}
              </button>,
              ...segment.units.flatMap((unit) => renderUnit(unit, !open)),
            ];
          })}
          {responseIndex !== undefined && (
            <Button
              variant="link"
              className="h-auto px-0 py-2 text-xs"
              onClick={() => {
                close();
                window.dispatchEvent(
                  new CustomEvent('gptme:jump-to-message', {
                    detail: { conversationId, messageIndex: responseIndex },
                  })
                );
              }}
            >
              Back to conversation
            </Button>
          )}
        </div>
      </div>
    </div>
  );
};
