import { test, expect } from '@playwright/test';

// Real EventSource + rendered card, synthetic server events (no LLM). The
// second response models a reconnect while A runs and sibling B is pending.
test('reconnect retains running A after sibling B starts and finishes (#5764)', async ({
  page,
}) => {
  const id = 'reconnect-executing';
  const toolA = { tool: 'shell', args: [], content: 'echo retained-tool-A' };
  const toolB = { tool: 'shell', args: [], content: 'echo sibling-tool-B' };
  let streams = 0;
  let reconnect!: () => void;
  let complete!: () => void;
  let idle!: () => void;
  const reconnectGate = new Promise<void>((resolve) => (reconnect = resolve));
  const completionGate = new Promise<void>((resolve) => (complete = resolve));
  const idleGate = new Promise<void>((resolve) => (idle = resolve));
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const headers = {
      'Access-Control-Allow-Origin': request.headers()['origin'] ?? '*',
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    };
    const reply = (json: unknown) => route.fulfill({ headers, json });
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    if (path === '/api/v2') return reply({ api_version: 2, contract_revision: 5 });
    if (path.endsWith('/models'))
      return reply({
        default: 'mock/echo',
        recommended: [],
        models: [{ id: 'mock/echo', provider: 'mock', model: 'echo' }],
      });
    if (path.endsWith('/user/settings')) return reply({ providers_configured: ['mock'] });
    if (path.endsWith('/user')) return reply({ username: 'reconnect-test' });
    if (path.endsWith('/events')) {
      const stream = ++streams;
      if (stream === 2) await reconnectGate;
      if (stream === 3) await completionGate;
      if (stream >= 4) await idleGate;
      const events =
        stream === 1
          ? [
              { type: 'connected', session_id: 'reconnect-session', executing_tools: [] },
              { type: 'tool_pending', tool_id: 'a', tooluse: toolA, auto_confirm: false },
              { type: 'tool_executing', tool_id: 'a' },
              { type: 'tool_output', tool_id: 'a', output: 'before reconnect' },
            ]
          : stream === 2
            ? [
                {
                  type: 'connected',
                  session_id: 'reconnect-session',
                  generating: true,
                  executing_tools: ['a'],
                  pending_tools: [{ tool_id: 'b', tooluse: toolB, auto_confirm: true }],
                },
                { type: 'tool_executing', tool_id: 'b' },
                { type: 'tool_complete', tool_id: 'b', duration_ms: 5, success: true },
                { type: 'tool_output', tool_id: 'a', output: '\nafter sibling B completed' },
              ]
            : stream === 3
              ? [{ type: 'tool_complete', tool_id: 'a', duration_ms: 20, success: true }]
              : [
                  {
                    type: 'connected',
                    session_id: 'reconnect-session',
                    generating: false,
                    executing_tools: [],
                    pending_tools: [],
                  },
                ];
      return route.fulfill({
        headers: { ...headers, 'Content-Type': 'text/event-stream' },
        body: events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''),
      });
    }
    if (path.endsWith('/config')) return reply({ model: 'mock/echo', stream: true });
    if (path.endsWith('/conversations') || path.endsWith('/conversations/'))
      return reply({ conversations: [{ id, name: id, message_count: 0, modified: 1796688000 }] });
    if (path.endsWith(`/conversations/${id}`))
      return reply({ id, name: id, log: [], branches: {}, workspace: '.' });
    return reply({});
  });
  await page.goto(`/chat/${id}`);
  const preview = page.locator('[data-tool-preview="shell"]');
  await expect(preview).toContainText('retained-tool-A');
  await expect(page.getByText('before reconnect', { exact: false })).toBeVisible();
  reconnect();
  await expect(page.getByText('after sibling B completed', { exact: false })).toBeVisible();
  await expect(preview).toHaveCount(1);
  await expect(preview).toContainText('retained-tool-A');
  await expect(preview).not.toContainText('sibling-tool-B');
  await page.screenshot({ path: 'test-results/reconnect-retains-tool-a.png', fullPage: true });
  complete();
  // The idle snapshot must not mask a dropped completion event. The turn is
  // still open, so the card stays and must say A completed: a missed
  // completion would read "ended" instead.
  const card = page.getByTestId('tool-execution-card');
  await expect(card).toContainText('shell completed');
  await expect(card).not.toContainText('Running');
  await expect(preview).toContainText('retained-tool-A');
  const idleResponse = page.waitForResponse((response) =>
    new URL(response.url()).pathname.endsWith('/events')
  );
  idle();
  await idleResponse;
  await expect(preview).toHaveCount(0);
});
