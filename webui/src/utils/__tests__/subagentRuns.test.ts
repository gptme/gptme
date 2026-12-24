import type { Message } from '@/types/conversation';
import type { ServerSubagentRun } from '@/types/subagent';
import { buildSubagentViews, formatDuration } from '../subagentRuns';

const at = (minute: number) => `2026-12-17T10:${String(minute).padStart(2, '0')}:00`;
const ipython = (code: string, minute: number): Message[] => [
  { role: 'assistant', content: `\`\`\`ipython\n${code}\n\`\`\``, timestamp: at(minute) },
  { role: 'system', content: 'ok', timestamp: at(minute), metadata: { tool: 'ipython' } },
];
const notice = (agentId: string, status: string, text: string, minute: number): Message => ({
  role: 'system',
  content: `✅ Subagent '${agentId}' completed: ${text}`,
  timestamp: at(minute),
  metadata: { subagent_completion: { agent_id: agentId, status } },
});
const server = (over: Partial<ServerSubagentRun>): ServerSubagentRun => ({
  agent_id: 'a',
  status: 'success',
  started_at: at(0),
  elapsed_s: null,
  execution_mode: 'thread',
  prompt_preview: 'the task',
  progress: null,
  result: null,
  result_truncated: false,
  tool_uses: null,
  conversation_id: null,
  ...over,
});

describe('buildSubagentViews', () => {
  it('shows logged runs, including a continued one, without the server', () => {
    const log = [
      ...ipython('subagent("a", "look")', 1),
      notice('a', 'failure', 'no: network', 3),
      ...ipython('subagent_continue("a", "try again")', 5),
      notice('a', 'success', 'found it', 8),
    ];
    const [agent] = buildSubagentViews(log, 10, []);
    expect(agent.runs.map((r) => [r.status, r.result, r.messageIndex, r.durationS])).toEqual([
      ['failure', 'no: network', 10, null],
      ['success', 'found it', 13, null],
    ]);
  });

  it('adds recorded details to the run that started then, not to its neighbours', () => {
    const log = [
      ...ipython('subagent("a", "look")', 1),
      notice('a', 'failure', 'short', 3),
      ...ipython('subagent("a", "again")', 5),
      notice('a', 'success', 'done', 8),
    ];
    const [agent] = buildSubagentViews(log, 0, [
      server({ status: 'failure', started_at: at(2), elapsed_s: 12, result: 'the full text' }),
      server({ started_at: at(6), elapsed_s: 90, tool_uses: 4 }),
    ]);
    expect(agent.runs.map((r) => [r.status, r.durationS, r.result, r.toolUses])).toEqual([
      ['failure', 12, 'the full text', null],
      ['success', 90, 'done', 4],
    ]);
  });

  it('marks a live run as running and sorts active agents first', () => {
    const log = [
      ...ipython('subagent("a", "look")', 1),
      ...ipython('subagent("b", "look")', 2),
      notice('b', 'success', 'done', 9),
    ];
    const views = buildSubagentViews(log, 0, [
      server({ status: 'running', started_at: at(1), elapsed_s: 30, progress: 'reading' }),
    ]);
    expect(views.map((v) => v.agentId)).toEqual(['a', 'b']);
    expect(views[0].runs).toHaveLength(1);
    expect(views[0].runs[0]).toMatchObject({
      status: 'running',
      durationS: 30,
      progress: 'reading',
      messageIndex: 0,
    });
  });

  it('adds a run the log does not show instead of rewriting a finished one', () => {
    const log = [...ipython('subagent("a", "look")', 1), notice('a', 'failure', 'no', 3)];
    const [agent] = buildSubagentViews(log, 0, [
      server({ status: 'running', started_at: at(6), elapsed_s: 5 }),
    ]);
    expect(agent.runs.map((r) => r.status)).toEqual(['failure', 'running']);
  });

  it('drops the log path the server appends for the parent agent', () => {
    const log = [
      ...ipython('subagent("a", "look")', 1),
      notice('a', 'success', 'It printed **42**.\n\nFull log: /logs/subagent-a-1', 3),
    ];
    expect(buildSubagentViews(log, 0, [])[0].runs[0].result).toBe('It printed **42**.');
    const [agent] = buildSubagentViews(log, 0, [
      server({ started_at: at(2), result: 'Full **42**.\n\nFull log: /logs/subagent-a-1' }),
    ]);
    expect(agent.runs[0].result).toBe('Full **42**.');
  });

  it('gives a notice-only run the run whose outcome it announced', () => {
    // Only run 2's notice is loaded; the server still has run 1 (failed) and run 2.
    const log = [notice('a', 'success', 'found', 30)];
    const [agent] = buildSubagentViews(log, 0, [
      server({ status: 'failure', started_at: at(0), elapsed_s: 5, result: 'network error' }),
      server({ started_at: at(20), elapsed_s: 60, result: 'found it', tool_uses: 3 }),
    ]);
    expect(agent.runs.map((r) => [r.status, r.durationS, r.result])).toEqual([
      ['failure', 5, 'network error'],
      ['success', 60, 'found it'],
    ]);
  });

  it('does not give an earlier notice to a continuation spawned in the same cell', () => {
    // One cell starts the agent, waits, then continues it: both calls carry the
    // cell's timestamp, and the first run's notice arrives after the cell ends.
    const cell = ipython(
      'subagent("a", "look")\nsubagent_wait("a")\nsubagent_continue("a", "more")',
      1
    );
    const log = [...cell.slice(0, 1), ...cell.slice(1), notice('a', 'success', 'first', 6)];
    const [continuing] = buildSubagentViews(log, 0, [
      server({ status: 'running', started_at: at(3), elapsed_s: 4, progress: 'more work' }),
    ]);
    expect(continuing.runs.map((r) => [r.status, r.progress])).toEqual([
      ['success', null],
      ['running', 'more work'],
    ]);
    // Finished too: the snapshot is still the continuation's, not the first run's.
    const [done] = buildSubagentViews(log, 0, [
      server({ started_at: at(3), elapsed_s: 4, result: 'second' }),
    ]);
    expect(done.runs.map((r) => [r.durationS, r.result])).toEqual([
      [null, 'first'],
      [4, 'second'],
    ]);
  });

  it('does not add a second run for a stale running snapshot of a finished one', () => {
    const log = [...ipython('subagent("a", "look")', 1), notice('a', 'success', 'done', 3)];
    const [agent] = buildSubagentViews(log, 0, [
      server({ status: 'running', started_at: at(2), elapsed_s: 30 }),
    ]);
    expect(agent.runs.map((r) => r.status)).toEqual(['success']);
  });

  it('keeps a running continuation out of a notice-only run', () => {
    // Only the first run's notice (10:06) is loaded; the continuation started at
    // 10:03, after that run ended but before its notice was delivered.
    const [agent] = buildSubagentViews([notice('a', 'success', 'first', 6)], 0, [
      server({ status: 'running', started_at: at(3), elapsed_s: 4, progress: 'more work' }),
    ]);
    // The earlier run is first, so the row reads the live continuation.
    expect(agent.runs.map((r) => [r.status, r.progress])).toEqual([
      ['success', null],
      ['running', 'more work'],
    ]);
  });

  it('does not claim an outcome the server did not record', () => {
    const log = ipython('subagent("a", "look")', 1);
    const [agent] = buildSubagentViews(log, 0, [server({ status: 'unknown', started_at: at(1) })]);
    expect(agent.runs.map((r) => r.status)).toEqual(['started']);
  });
});

test('formatDuration', () => {
  expect([0.4, 59.9, 125, 3780].map(formatDuration)).toEqual(['0s', '59s', '2m 05s', '1h 03m']);
});
