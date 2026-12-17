import type { Message } from '@/types/conversation';
import type { ServerSubagentRun } from '@/types/subagent';
import {
  buildConversationSummary,
  terminalStatus,
  type SubagentRun,
  type SubagentRunStatus,
} from './conversationSummary';

/**
 * Runs shown in the Subagents panel. The log supplies the history (including
 * continued and retried runs); the server adds what the log cannot show: live
 * progress, exact durations, and results that were not announced yet.
 */

export interface SubagentRunView {
  status: SubagentRunStatus;
  /** Epoch ms; null when neither the log nor the server knows it. */
  startedAt: number | null;
  /** Seconds. For a live run, as of the last server response. */
  durationS: number | null;
  /** Latest progress line of a live run. */
  progress: string | null;
  task: string | null;
  result: string | null;
  resultTruncated: boolean;
  toolUses: number | null;
  /** Message to show for this run: its spawning call, else its notice. */
  messageIndex: number | null;
  /** The run's own conversation, when it can be opened. */
  conversationId: string | null;
}

export interface SubagentView {
  agentId: string;
  /** Oldest first. */
  runs: SubagentRunView[];
}

export function isActive(run: SubagentRunView): boolean {
  return run.status === 'running';
}

function parseTime(timestamp: string | undefined): number | null {
  const ms = timestamp ? Date.parse(timestamp) : NaN;
  return Number.isNaN(ms) ? null : ms;
}

/** Drop the "✅ Subagent 'x' completed: " lead-in, which the run row already says. */
function noticeBody(content: string, agentId: string): string {
  const lead = `Subagent '${agentId}' `;
  const start = content.indexOf(lead);
  const colon = start >= 0 && start < 4 ? content.indexOf(': ', start + lead.length) : -1;
  return (colon < 0 ? content : content.slice(colon + 2)).trim();
}

/** Drop the child's log path, which the server appends for the parent agent. */
function withoutLogPath(result: string | null): string | null {
  return result?.replace(/\s*\bFull log: \S+\s*$/, '') || null;
}

interface LogRun extends SubagentRunView {
  completedAt: number | null;
  announced: boolean;
}

function fromLog(run: SubagentRun, agentId: string, messageAt: (i: number) => Message | undefined) {
  const spawn = run.spawnIndex === null ? undefined : messageAt(run.spawnIndex);
  const notice = run.completionIndex === null ? undefined : messageAt(run.completionIndex);
  const startedAt = parseTime(spawn?.timestamp);
  const completedAt = parseTime(notice?.timestamp);
  const view: LogRun = {
    status: run.status,
    startedAt,
    // The notice can arrive well after the run ended, so this is an upper
    // bound; a duration is only shown when the server recorded one.
    durationS: null,
    progress: null,
    task: null,
    result: withoutLogPath(notice ? noticeBody(notice.content, agentId) : null),
    resultTruncated: false,
    toolUses: null,
    messageIndex: run.spawnIndex ?? run.completionIndex,
    conversationId: null,
    completedAt,
    announced: notice !== undefined,
  };
  return view;
}

function withServer(run: LogRun | null, server: ServerSubagentRun): LogRun {
  const live = server.status === 'running';
  const announced = run?.announced ?? false;
  return {
    // What the parent was told wins; the server fills in runs without a notice.
    status: announced
      ? run!.status
      : live
        ? 'running'
        : server.status === 'unknown'
          ? (run?.status ?? 'started')
          : terminalStatus(server.status),
    startedAt: parseTime(server.started_at) ?? run?.startedAt ?? null,
    durationS: server.elapsed_s,
    progress: live ? server.progress : null,
    task: server.prompt_preview || null,
    // The server keeps the full result; notices carry a shortened one.
    result: withoutLogPath(server.result) ?? run?.result ?? null,
    resultTruncated: server.result !== null && server.result_truncated,
    toolUses: server.tool_uses,
    messageIndex: run?.messageIndex ?? null,
    conversationId: server.conversation_id,
    completedAt: run?.completedAt ?? null,
    announced,
  };
}

/**
 * Index of the logged run that the server run belongs to, or -1.
 *
 * Runs of one agent are sequential, so each covers the time from its spawn (or
 * the previous run's notice) to its own notice (or the next spawn). Windows
 * overlap when one cell spawns and continues an agent: both calls carry the
 * same message timestamp and the first run's notice arrives after the cell
 * ends. The server keeps the newest runs, so the latest candidate wins.
 *
 * A run whose outcome the log announced must agree with a finished server run,
 * so a notice is never given another run's duration or result. A running
 * snapshot may only be stale (its notice arrived first), so it is not held to
 * that: a newer unannounced run takes it first. It never claims a notice whose
 * spawn is not loaded, since that could be a continuation's snapshot.
 */
function matchingRun(runs: LogRun[], taken: Set<number>, server: ServerSubagentRun): number {
  const startedAt = parseTime(server.started_at);
  if (startedAt === null) return -1;
  const outcome = server.status === 'running' ? 'running' : terminalStatus(server.status);
  for (let i = runs.length - 1; i >= 0; i--) {
    const run = runs[i];
    if (taken.has(i)) continue;
    if (run.announced && outcome !== 'unknown' && outcome !== 'running' && run.status !== outcome) {
      continue;
    }
    // A notice with no loaded spawn cannot tell a stale snapshot of its own run
    // from a continuation started before the notice arrived; the latter hides
    // live work if merged, the former only shows a row until the next poll.
    if (run.announced && run.startedAt === null && outcome === 'running') continue;
    const from = run.startedAt ?? runs[i - 1]?.completedAt ?? -Infinity;
    const to = run.completedAt ?? runs[i + 1]?.startedAt ?? Infinity;
    if (from <= startedAt && startedAt <= to) return i;
  }
  return -1;
}

export function buildSubagentViews(
  messages: Message[],
  logOffset: number,
  serverRuns: ServerSubagentRun[]
): SubagentView[] {
  const messageAt = (index: number): Message | undefined => messages[index - logOffset];
  const logged = new Map(
    buildConversationSummary(messages, logOffset).subagents.map((agent) => [
      agent.agentId,
      agent.runs.map((run) => fromLog(run, agent.agentId, messageAt)),
    ])
  );
  const ids = new Set([...logged.keys(), ...serverRuns.map((run) => run.agent_id)]);

  const views = Array.from(ids, (agentId) => {
    const runs = logged.get(agentId) ?? [];
    const merged: LogRun[] = [...runs];
    const taken = new Set<number>();
    // Newest first: the server's history is a suffix of the agent's runs.
    const own = serverRuns
      .filter((server) => server.agent_id === agentId)
      .sort((a, b) => (parseTime(b.started_at) ?? 0) - (parseTime(a.started_at) ?? 0));
    for (const server of own) {
      const i = matchingRun(runs, taken, server);
      if (i >= 0) {
        taken.add(i);
        merged[i] = withServer(runs[i], server);
      } else {
        // Not in the loaded log: started by a batch helper, before the loaded
        // window, or finished without its notice having arrived.
        merged.push(withServer(null, server));
      }
    }
    // A run whose spawn is not loaded began before the loaded window and before
    // the server's history (a suffix of the runs), whenever its notice arrived.
    merged.sort((a, b) =>
      a.startedAt === null && b.startedAt === null
        ? (a.completedAt ?? 0) - (b.completedAt ?? 0)
        : a.startedAt === null
          ? -1
          : b.startedAt === null
            ? 1
            : a.startedAt - b.startedAt
    );
    return { agentId, runs: merged };
  });

  const lastSeen = (runs: LogRun[]) =>
    Math.max(...runs.map((run) => run.completedAt ?? run.startedAt ?? 0));
  return (
    views
      // Active agents first, then the most recently heard from.
      .sort(
        (a, b) =>
          Number(b.runs.some(isActive)) - Number(a.runs.some(isActive)) ||
          lastSeen(b.runs) - lastSeen(a.runs)
      )
      .map(({ agentId, runs }) => ({
        agentId,
        runs: runs.map(({ completedAt: _c, announced: _a, ...run }) => run),
      }))
  );
}

/** "8s", "2m 05s", "1h 03m". */
export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const pad = (n: number) => String(n).padStart(2, '0');
  if (total < 60) return `${total}s`;
  if (total < 3600) return `${Math.floor(total / 60)}m ${pad(total % 60)}s`;
  return `${Math.floor(total / 3600)}h ${pad(Math.floor((total % 3600) / 60))}m`;
}
