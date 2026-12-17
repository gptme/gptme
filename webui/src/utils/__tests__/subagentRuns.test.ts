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

  it('does not claim an outcome the server did not record', () => {
    const log = ipython('subagent("a", "look")', 1);
    const [agent] = buildSubagentViews(log, 0, [server({ status: 'unknown', started_at: at(1) })]);
    expect(agent.runs.map((r) => r.status)).toEqual(['started']);
  });
});

test('formatDuration', () => {
  expect([0.4, 59.9, 125, 3780].map(formatDuration)).toEqual(['0s', '59s', '2m 05s', '1h 03m']);
});
