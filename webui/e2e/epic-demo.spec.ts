import { test, expect, type Page } from '@playwright/test';

// The gptme/gptme#6425 end-to-end demo as one chained flow: a long synthetic chat
// with tool calls, a web search, two runs of one subagent, a generated output and
// a streaming answer. Each feature has its own spec; this one checks that they
// compose without moving the reader or stealing the active tab.

const ID = 'epic-demo';
const at = (minute: number) => `2026-12-08T10:${String(minute).padStart(2, '0')}:00`;

const call = (code: string, minute: number, output = 'Started') => [
  { role: 'assistant', content: `\`\`\`ipython\n${code}\n\`\`\``, timestamp: at(minute) },
  { role: 'system', content: output, timestamp: at(minute), metadata: { tool: 'ipython' } },
];
const notice = (agentId: string, status: string, content: string, minute: number) => ({
  role: 'system',
  content,
  timestamp: at(minute),
  metadata: { subagent_completion: { agent_id: agentId, status } },
});

const log = [
  { role: 'user', content: 'Which parser should we ship?', timestamp: at(0) },
  ...call('search("parser benchmarks 2026")', 1, 'Found 3 results'),
  ...call('subagent("researcher", "Find the parser benchmarks")', 2),
  notice('researcher', 'failure', "❌ Subagent 'researcher' failed: The docs site timed out", 3),
  ...call('subagent_continue("researcher", "Use the mirror")', 4),
  notice('researcher', 'success', "✅ Subagent 'researcher' completed: Parser B is faster", 5),
  ...call('save("parser-report.md", report)', 6, 'Saved parser-report.md'),
  { role: 'assistant', content: 'Parser B, see the report.', timestamp: at(6) },
  ...Array.from({ length: 30 }, (_, i) => [
    { role: 'user', content: `Follow-up ${i}`, timestamp: at(8) },
    { role: 'assistant', content: `Answer ${i}`, timestamp: at(8) },
  ]).flat(),
  { role: 'user', content: 'Summarize the trade-offs', timestamp: at(9) },
  // The agent is mid-run: its next step starts after this tool result.
  ...call('print(compare())', 9, 'A: 12 ms, B: 7 ms'),
];

const artifact = {
  id: 'report',
  kind: 'markdown',
  title: 'parser-report.md',
  source: { type: 'workspace', path: 'parser-report.md', url: null },
  created_at: at(6),
  size: 120,
  mime_type: 'text/markdown',
  provenance: { message_index: 9, tool: 'save' },
  preview: { type: 'text' },
  actions: [],
  diff: null,
};

interface Live {
  progress: string;
}

/**
 * Replace EventSource with one the test drives, so a streamed answer arrives on
 * a single open connection as it does in production (a routed response would
 * end after its body and make the client reconnect between tokens).
 */
async function fakeEventStream(page: Page) {
  await page.addInitScript(() => {
    type Listener = (event: MessageEvent) => void;
    class FakeEventSource {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSED = 2;
      readyState = 0;
      onopen: (() => void) | null = null;
      onmessage: Listener | null = null;
      onerror: ((event: Event) => void) | null = null;
      constructor(public url: string) {
        const w = window as unknown as { __sse: FakeEventSource[] };
        (w.__sse ??= []).push(this);
        setTimeout(() => {
          this.readyState = 1;
          this.onopen?.();
          this.emit({ type: 'connected', session_id: 'synthetic' });
        });
      }
      emit(data: unknown) {
        if (this.readyState === 1)
          this.onmessage?.(new MessageEvent('message', { data: JSON.stringify(data) }));
      }
      addEventListener() {}
      removeEventListener() {}
      close() {
        this.readyState = 2;
      }
    }
    (window as unknown as { EventSource: unknown }).EventSource = FakeEventSource;
  });
}

/** Deliver one event on every open stream. */
const emit = (page: Page, data: unknown) =>
  page.evaluate((d) => {
    const w = window as unknown as { __sse?: { url: string; emit(d: unknown): void }[] };
    for (const es of w.__sse ?? []) es.emit(d);
  }, data);

async function openChat(page: Page, live: Live) {
  await fakeEventStream(page);
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const headers = {
      'Access-Control-Allow-Origin': request.headers()['origin'] ?? '*',
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
    };
    const reply = (json: unknown) => route.fulfill({ headers, json });
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    if (path === '/api/v2') return reply({ api_version: 2, contract_revision: 5 });
    if (path.endsWith('/models'))
      return reply({ default: 'mock/echo', models: [], recommended: [] });
    if (path.endsWith('/user/settings')) return reply({ providers_configured: ['mock'] });
    if (path.endsWith('/user')) return reply({ username: 'synthetic' });
    if (path.endsWith('/config')) return reply({ chat: { model: 'mock/echo' } });
    if (path.endsWith(`/conversations/${ID}/subagents`))
      return reply({
        subagents: [
          {
            agent_id: 'researcher',
            status: 'success',
            started_at: at(4),
            elapsed_s: 62,
            execution_mode: 'thread',
            progress: null,
            result: null,
            result_truncated: false,
            tool_uses: 4,
            prompt_preview: 'Find the parser benchmarks',
            conversation_id: null,
          },
          {
            agent_id: 'builder',
            status: 'running',
            started_at: at(7),
            elapsed_s: 30,
            execution_mode: 'thread',
            progress: live.progress,
            result: null,
            result_truncated: false,
            tool_uses: null,
            prompt_preview: 'Port it',
            conversation_id: null,
          },
        ],
      });
    if (path.endsWith(`/conversations/${ID}/artifacts`)) return reply({ artifacts: [artifact] });
    if (path.endsWith(`/conversations/${ID}`))
      return reply({ id: ID, name: 'Parsers', logfile: ID, workspace: '.', branches: {}, log });
    if (path.endsWith('/conversations')) return reply({ conversations: [] });
    return reply({ tasks: [], sessions: [], files: [], workspaces: [], agents: [] });
  });
  await page.goto(`/chat/${ID}`);
  await expect(page.getByText('Answer 29', { exact: true })).toBeVisible();
}

test('jump, inspect a source, follow a subagent, open an output, and keep the place', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const live: Live = { progress: 'Reading the grammar' };
  await openChat(page, live);
  const viewport = page.getByTestId('message-scroll-viewport');
  const scrollTop = () => viewport.evaluate((el) => Math.round(el.scrollTop));
  const question = viewport.getByText('Which parser should we ship?');

  // Jump to the first question from the minimap.
  const ticks = page.getByTestId('minimap-tick');
  await expect(ticks.first()).toBeVisible();
  const tail = await scrollTop();
  await ticks.first().click();
  await expect.poll(scrollTop).toBeLessThan(tail);
  await expect(question).toBeInViewport();
  // Require stability across several rendered frames, not two same-frame reads.
  const place = await viewport.evaluate(async (el) => {
    let previous = el.scrollTop;
    let stableFrames = 0;
    for (let frame = 0; frame < 120; frame++) {
      await new Promise(requestAnimationFrame);
      const now = el.scrollTop;
      stableFrames = Math.abs(now - previous) < 0.1 ? stableFrames + 1 : 0;
      previous = now;
      if (stableFrames >= 6) return Math.round(now);
    }
    throw new Error('Minimap jump did not settle within 120 frames');
  });

  // An answer streams in below; the reader stays where they jumped to.
  await emit(page, { type: 'generation_started' });
  for (const token of ['Trade-offs: ', 'B is faster, ']) {
    await emit(page, { type: 'generation_progress', token });
    await page.waitForTimeout(100);
  }
  await page.waitForTimeout(500);
  expect(Math.abs((await scrollTop()) - place)).toBeLessThanOrEqual(2);
  await expect(question).toBeInViewport();

  // Inspect the source.
  const trigger = page.getByTestId('conversation-summary-trigger');
  const summary = page.getByTestId('conversation-summary');
  await trigger.click();
  await expect(summary.getByTestId('conversation-summary-source')).toHaveText([
    'parser benchmarks 2026',
  ]);
  await summary.getByTestId('conversation-summary-source').click();
  await expect(page.getByTestId('step-panel')).toContainText('parser benchmarks 2026');

  // Follow the subagent from the summary into its two runs.
  await trigger.click();
  await summary
    .getByTestId('conversation-summary-subagent')
    .filter({ hasText: 'researcher' })
    .click();
  const runs = page.getByTestId('subagents-panel').getByTestId('subagent-run');
  await expect(runs).toHaveCount(2);
  await expect(runs.nth(0)).toContainText('Run 1 · Failed');
  await expect(runs.nth(1)).toContainText('Run 2 · Done');

  // Switch to the generated output.
  await trigger.click();
  await summary
    .getByTestId('conversation-summary-output')
    .filter({ hasText: 'parser-report.md' })
    .click();
  const outputsTab = page.getByTestId('workspace-tab-artifacts');
  await expect(outputsTab).toHaveAttribute('aria-selected', 'true');
  await expect(page.getByTestId('workspace-tab-subagents')).toHaveAttribute(
    'aria-selected',
    'false'
  );

  // The answer keeps streaming while Artifacts is selected (the Subagents query
  // is disabled while its tab is inactive, so the stream is the live path). It
  // must not take the tab; its arrival is checked at the end.
  await emit(page, { type: 'generation_progress', token: 'A is simpler.' });
  await page.waitForTimeout(500);
  await expect(outputsTab).toHaveAttribute('aria-selected', 'true');

  // Back in the chat, the reader is still at the question they jumped to.
  expect(Math.abs((await scrollTop()) - place)).toBeLessThanOrEqual(2);
  await expect(question).toBeInViewport();

  // The streamed answer did arrive; it is one click away.
  await page.getByRole('button', { name: 'Scroll to bottom' }).click();
  await expect(viewport.getByText(/B is faster, A is simpler/)).toBeInViewport();
});
