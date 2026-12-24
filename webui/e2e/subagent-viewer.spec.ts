import { test, expect, type Page } from '@playwright/test';

const ID = 'subagents-synthetic';
const at = (minute: number) => `2026-12-08T10:${String(minute).padStart(2, '0')}:00`;

const call = (code: string, minute: number) => [
  { role: 'assistant', content: `\`\`\`ipython\n${code}\n\`\`\``, timestamp: at(minute) },
  { role: 'system', content: 'Started', timestamp: at(minute), metadata: { tool: 'ipython' } },
];
const notice = (agentId: string, status: string, content: string, minute: number) => ({
  role: 'system',
  content,
  timestamp: at(minute),
  metadata: { subagent_completion: { agent_id: agentId, status } },
});

const log = [
  { role: 'user', content: 'Compare the two parsers', timestamp: at(0) },
  ...call('subagent("researcher", "Find the parser benchmarks")', 1),
  notice('researcher', 'failure', "❌ Subagent 'researcher' failed: The docs site timed out", 3),
  ...call('subagent_continue("researcher", "Use the mirror")\nsubagent("builder", "Port it")', 4),
  notice('researcher', 'success', "✅ Subagent 'researcher' completed: Parser B is faster", 7),
  ...Array.from({ length: 40 }, (_, i) => [
    { role: 'user', content: `Follow-up ${i}`, timestamp: at(8) },
    { role: 'assistant', content: `Answer ${i}`, timestamp: at(8) },
  ]).flat(),
];

const run = (over: Record<string, unknown>) => ({
  status: 'success',
  elapsed_s: null,
  execution_mode: 'thread',
  progress: null,
  result: null,
  result_truncated: false,
  tool_uses: null,
  conversation_id: null,
  ...over,
});

/** Serve the chat, with the builder's progress line read from `state`. */
async function openChat(page: Page, state: { progress: string }) {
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
    if (path.endsWith('/events'))
      return route.fulfill({
        headers: { ...headers, 'Content-Type': 'text/event-stream' },
        body: `data: ${JSON.stringify({ type: 'connected', session_id: 'synthetic' })}\n\n`,
      });
    if (path.endsWith(`/conversations/${ID}/subagents`))
      return reply({
        subagents: [
          run({
            agent_id: 'researcher',
            started_at: at(5),
            elapsed_s: 102,
            tool_uses: 6,
            prompt_preview: 'Find the parser benchmarks',
            conversation_id: 'subagent-researcher-ab12',
          }),
          run({
            agent_id: 'builder',
            status: 'running',
            started_at: at(5),
            elapsed_s: 200,
            prompt_preview: 'Port it',
            progress: state.progress,
          }),
        ],
      });
    if (path.endsWith(`/conversations/${ID}`))
      return reply({ id: ID, name: 'Parsers', logfile: ID, workspace: '.', branches: {}, log });
    if (path.endsWith('/conversations')) return reply({ conversations: [] });
    if (path.endsWith('/artifacts')) return reply({ artifacts: [] });
    return reply({ tasks: [], sessions: [], files: [], workspaces: [], agents: [] });
  });
  await page.goto(`/chat/${ID}`);
  await expect(page.getByText('Answer 39', { exact: true })).toBeVisible();
}

test('summary opens an agent; its runs show outcome, duration and result', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await openChat(page, { progress: 'Reading the grammar' });
  const viewport = page.getByTestId('message-scroll-viewport');
  await viewport.evaluate((el) => (el.scrollTop = 400));
  const before = await viewport.evaluate((el) => el.scrollTop);

  await page.getByTestId('conversation-summary-trigger').click();
  await page.getByTestId('conversation-summary-subagent').filter({ hasText: 'researcher' }).click();

  const panel = page.getByTestId('subagents-panel');
  const runs = panel.getByTestId('subagent-run');
  await expect(runs).toHaveCount(2);
  await expect(runs.nth(0)).toContainText('Run 1 · Failed');
  await expect(runs.nth(0).getByTestId('subagent-result')).toHaveText('The docs site timed out');
  await expect(runs.nth(1)).toContainText('Run 2 · Done · 1m 42s');
  // The duration must fit the default panel width, not be cut off.
  const label = runs.nth(1).getByText('Run 2 · Done · 1m 42s');
  expect(await label.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  await expect(runs.nth(1).getByTestId('subagent-result')).toHaveText('Parser B is faster');

  // Details stay folded until asked for.
  await expect(panel.getByText('6 tool calls')).toBeHidden();
  await runs.nth(1).getByRole('button').first().click();
  await expect(panel.getByText('6 tool calls')).toBeVisible();
  await expect(panel.getByRole('link', { name: 'Full transcript' })).toHaveAttribute(
    'href',
    /\/chat\/subagent-researcher-ab12/
  );
  expect(await viewport.evaluate((el) => el.scrollTop)).toBe(before);
});

test('list shows live activity and is keyboard operable', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  const state = { progress: 'Reading the grammar' };
  await openChat(page, state);
  await page.getByRole('button', { name: 'Subagents', exact: true }).click();

  const panel = page.getByTestId('subagents-panel');
  await expect(panel.getByText('1 active')).toBeVisible();
  const rows = panel.getByTestId('subagent-row');
  await expect(rows).toHaveCount(2);
  await expect(rows.nth(0)).toContainText('builder');
  await expect(rows.nth(0)).toContainText('Reading the grammar');
  await expect(rows.nth(1)).toContainText('Done · 2 runs');

  await rows.nth(0).focus();
  await page.keyboard.press('Enter');
  const back = panel.getByRole('button', { name: 'Back to subagents' });
  await expect(back).toBeFocused();
  state.progress = 'Porting the tokenizer';
  await expect(panel.getByTestId('subagent-activity')).toHaveText('Porting the tokenizer');

  await page.keyboard.press('Enter');
  await expect(rows.nth(0)).toBeFocused();
});

test('fits a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await openChat(page, { progress: 'Reading the grammar' });
  await page.evaluate(async () => {
    const { openSubagentsPanel } = await import('/src/stores/sidebar.ts' as string);
    openSubagentsPanel('subagents-synthetic', 'researcher');
  });
  const panel = page.getByTestId('subagents-panel');
  await expect(panel.getByTestId('subagent-run')).toHaveCount(2);
  expect(await panel.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
});
