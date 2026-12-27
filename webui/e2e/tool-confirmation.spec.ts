/**
 * E2E tests for the tool confirmation flow (InlineToolConfirmation).
 *
 * These tests use page.route() to inject tool_pending SSE events into
 * the conversation view, bypassing the LLM entirely. No live gptme-server
 * is required — the tests mock the minimum API surface needed to render
 * a conversation and receive SSE events.
 *
 * Acceptance criteria covered:
 *   1.1 Confirmation panel appears when tool_pending SSE event is received
 *   1.2 Clicking Execute sends POST .../tool/confirm with action=confirm
 *   1.3 Clicking Skip sends POST .../tool/confirm with action=skip
 *
 * Related:
 *   - webui/src/components/InlineToolConfirmation.tsx — the component
 *   - gptme/hooks/server_confirm.py — the server-side hook
 *   - gptme/server/api_v2_sessions.py — /tool/confirm endpoint
 */

import { test, expect, type Page } from '@playwright/test';
import type { ToolUse } from '../src/types/conversation';

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

const CONV_ID = 'e2e-tool-confirm-test';
const SESSION_ID = 'sess-e2e-tool-confirm-1';
const TOOL_ID = 'tool-e2e-1';

const PENDING_TOOLUSE = {
  tool: 'shell',
  args: [],
  content: 'echo "hello from e2e test"',
};

const TOOL_CONFIRM_TIMEOUT = 15_000;

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/** Encode a list of objects as SSE event bodies. */
function buildSseBody(events: Record<string, unknown>[]): string {
  return events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('');
}

/**
 * Set up route mocks for the minimum API surface needed to render a
 * conversation view and receive SSE events.
 *
 * After calling this, navigate to `/chat/${conversationId}` and the webui
 * will:
 *  - Think it is connected to a server (via the mocked /api/v2 endpoint)
 *  - Load an empty conversation (via /api/v2/conversations/:id)
 *  - Receive a `connected` + `tool_pending` event from the SSE stream
 *
 * Reconnection attempts after the initial stream closes get only a
 * `connected` event so the test doesn't re-trigger the confirmation panel.
 */
async function setupMocks(
  page: Page,
  conversationId: string,
  tooluse: ToolUse = PENDING_TOOLUSE,
  state: { executing?: boolean; history?: string; holdReconnect?: boolean } = {}
): Promise<void> {
  let sseCallCount = 0;

  // Broad catch-all for the API server: return 404 for any endpoint we haven't
  // specifically mocked.  Added FIRST so it has lowest priority (Playwright LIFO).
  // Include CORS header so the browser doesn't flag it as a CORS violation.
  await page.route(/127\.0\.0\.1:5700\/api\//, (route) =>
    route.fulfill({
      status: 404,
      headers: { 'Access-Control-Allow-Origin': '*' },
      json: { error: 'not mocked' },
    })
  );

  // /api/v2 — version handshake + auth probe target
  await page.route('**/api/v2', (route) =>
    route.fulfill({ json: { api_version: 2, contract_revision: 5 } })
  );

  // /api/v2/models — connection quality check. Must return ModelInfo objects
  // (id, provider, …), not strings — useModels / ModelPicker read those fields.
  await page.route('**/api/v2/models**', (route) =>
    route.fulfill({
      json: {
        default: 'mock/echo',
        models: [
          {
            id: 'mock/echo',
            provider: 'mock',
            model: 'echo',
            context: 8192,
            supports_streaming: true,
            supports_vision: false,
            supports_reasoning: false,
            price_input: 0,
            price_output: 0,
          },
        ],
        recommended: [],
      },
    })
  );

  // /api/v2/user — general user endpoint (must come before /user/settings so
  // the more-specific route registered after it wins in Playwright LIFO order).
  await page.route('**/api/v2/user**', (route) =>
    route.fulfill({ json: { username: 'e2e', email: 'e2e@test.local' } })
  );

  // /api/v2/user/settings — must return providers_configured as string[] or
  // useSpeechToText calls .includes() on undefined (UserSettings interface).
  // Registered AFTER /api/v2/user** so it takes priority (Playwright LIFO).
  await page.route('**/api/v2/user/settings**', (route) =>
    route.fulfill({
      json: { providers_configured: [], default_model: null },
    })
  );

  // /api/v2/tasks — wrapped task list (code does data.tasks)
  await page.route('**/api/v2/tasks**', (route) => route.fulfill({ json: { tasks: [] } }));

  // /api/v2/external-sessions — wrapped sessions list (code does resp.sessions)
  await page.route('**/api/v2/external-sessions**', (route) =>
    route.fulfill({ json: { sessions: [] } })
  );

  // /api/v2/conversations (list) — return one entry so the sidebar has something.
  // Use a function predicate to match ONLY the list endpoint (no sub-path).
  await page.route(
    (url) => {
      const path = new URL(url).pathname;
      return path === '/api/v2/conversations' || path === '/api/v2/conversations/';
    },
    (route) =>
      route.fulfill({
        json: {
          conversations: [
            {
              id: conversationId,
              name: conversationId,
              modified: Math.floor(Date.now() / 1000),
              message_count: 0,
            },
          ],
        },
      })
  );

  // /api/v2/conversations/:id — empty conversation data (GET only, base path).
  // Added before sub-path routes so those take priority (Playwright LIFO).
  await page.route(
    (url) => {
      const path = new URL(url).pathname;
      return path === `/api/v2/conversations/${conversationId}`;
    },
    (route) => {
      if (route.request().method() === 'GET') {
        return route.fulfill({
          json: {
            id: conversationId,
            name: conversationId,
            log: state.history
              ? [{ role: 'assistant', content: state.history, timestamp: '2026-12-07T00:00:00Z' }]
              : [],
            logfile: conversationId,
            branches: {},
            workspace: '.',
          },
        });
      }
      return route.continue();
    }
  );

  // /api/v2/conversations/:id/config
  await page.route(`**/api/v2/conversations/${conversationId}/config`, (route) =>
    route.fulfill({ json: { model: 'mock/echo', stream: true } })
  );

  // /api/v2/conversations/:id/events — SSE stream
  //   First call: connected + tool_pending (triggers the confirmation UI)
  //   Subsequent reconnects: connected only (prevents re-triggering)
  await page.route(`**/api/v2/conversations/${conversationId}/events**`, (route) => {
    sseCallCount += 1;
    // A reconnect that reports no pending tool clears the card. Leave it unanswered
    // for a test that needs the card to stay.
    if (sseCallCount > 1 && state.holdReconnect) return;
    const events: Record<string, unknown>[] =
      sseCallCount === 1
        ? [
            { type: 'connected', session_id: SESSION_ID },
            {
              type: 'tool_pending',
              tool_id: TOOL_ID,
              tooluse,
              auto_confirm: false,
            },
            ...(state.executing
              ? [
                  { type: 'tool_executing', tool_id: TOOL_ID },
                  {
                    type: 'tool_output',
                    tool_id: TOOL_ID,
                    output: 'partial output still streaming',
                  },
                ]
              : []),
          ]
        : [{ type: 'connected', session_id: SESSION_ID }];

    // EventSource is created with withCredentials: true, so CORS requires the
    // exact origin echo (not '*') plus Allow-Credentials.
    const origin = route.request().headers()['origin'] ?? '*';
    return route.fulfill({
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
        'Access-Control-Allow-Origin': origin,
        'Access-Control-Allow-Credentials': 'true',
      },
      body: buildSseBody(events),
    });
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Tool Confirmation Flow (InlineToolConfirmation)', () => {
  /**
   * 1.1 — panel appears on tool_pending event
   *
   * Verifies that the InlineToolConfirmation panel is rendered when the SSE
   * stream emits a tool_pending event: tool name, code preview, and the
   * Execute / Skip buttons must all be visible.
   */
  test('1.1: confirmation panel appears on tool_pending SSE event', async ({ page }) => {
    await setupMocks(page, CONV_ID);

    // Absorb tool/confirm POSTs so the webui doesn't log 404s.
    await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, (route) =>
      route.fulfill({ json: { status: 'ok' }, headers: { 'Access-Control-Allow-Origin': '*' } })
    );

    await page.goto(`/chat/${CONV_ID}`);

    // Target the panel's heading instead of a bare 'shell' substring, which
    // could match unrelated UI text and pass before the panel renders.
    // The heading's accessible name is its visible text ("Run shell?"), so this
    // also asserts the pending tool name is exposed to heading navigation.
    await expect(
      page.getByRole('heading', { name: new RegExp(`Run ${PENDING_TOOLUSE.tool}\\?`) })
    ).toBeVisible({
      timeout: TOOL_CONFIRM_TIMEOUT,
    });

    // Code preview should contain the command.
    await expect(
      page
        .getByTestId('message-scroll-viewport')
        .getByText(PENDING_TOOLUSE.content, { exact: false })
    ).toBeVisible({
      timeout: TOOL_CONFIRM_TIMEOUT,
    });

    // Both primary action buttons must be present.
    await expect(page.getByRole('button', { name: /execute/i })).toBeVisible();
    await expect(page.getByRole('button', { name: /skip/i })).toBeVisible();
  });

  // Answering removes the card. A keyboard user goes on from the message field; after a
  // tap or click the focus must not go there, since that opens a phone's keyboard.
  for (const by of ['keyboard', 'mouse'] as const) {
    test(`focus after Execute by ${by}`, async ({ page }) => {
      await setupMocks(page, CONV_ID);
      await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, (route) =>
        route.fulfill({
          json: { status: 'ok' },
          headers: {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Headers': 'Content-Type, Authorization',
          },
        })
      );
      await page.goto(`/chat/${CONV_ID}`);
      const execute = page.getByRole('button', { name: 'Execute', exact: true });
      const composer = page.getByTestId('chat-input');
      await expect(execute).toBeVisible({ timeout: TOOL_CONFIRM_TIMEOUT });
      await expect(page.getByTestId('chat-announcer')).toContainText('Run shell?');
      await expect(composer).toBeFocused();
      if (by === 'keyboard') {
        for (let i = 0; i < 5 && !(await execute.evaluate((e) => e.matches(':focus'))); i++) {
          await page.keyboard.press('Shift+Tab');
        }
        await expect(execute).toBeFocused();
        await page.keyboard.press('Enter');
        await expect(execute).toBeDisabled();
        await expect(composer).toBeFocused();
        await expect(composer).toHaveValue('');
      } else {
        await execute.click();
        await expect(execute).toBeDisabled();
        await expect(composer).not.toBeFocused();
      }
    });
  }

  /**
   * 1.2 — Execute button POSTs action=confirm
   *
   * Clicks Execute and verifies the webui sent POST .../tool/confirm with
   * { action: 'confirm', tool_id: TOOL_ID, session_id: SESSION_ID }.
   */
  test('1.2: Execute sends POST with action=confirm', async ({ page }) => {
    await setupMocks(page, CONV_ID);

    const confirmRequests: { method: string; body: Record<string, unknown> }[] = [];
    await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, async (route) => {
      const request = route.request();
      // The webui dev server (5701) calls the API (5700) cross-origin, so a
      // JSON POST triggers a CORS preflight OPTIONS. Answer it with CORS
      // headers and keep it out of the recorded requests.
      if (request.method() === 'OPTIONS') {
        await route.fulfill({
          status: 204,
          headers: {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'POST, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type, Authorization',
            'Access-Control-Max-Age': '600',
          },
        });
        return;
      }
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(request.postData() ?? '{}');
      } catch {
        // ignore parse errors
      }
      confirmRequests.push({ method: request.method(), body });
      await route.fulfill({
        json: { status: 'ok', message: 'Tool confirmed' },
        headers: { 'Access-Control-Allow-Origin': '*' },
      });
    });

    await page.goto(`/chat/${CONV_ID}`);

    const executeBtn = page.getByRole('button', { name: /execute/i });
    await expect(executeBtn).toBeVisible({ timeout: TOOL_CONFIRM_TIMEOUT });
    await executeBtn.click();

    // Wait for the POST to arrive.
    await expect.poll(() => confirmRequests.length, { timeout: 5_000 }).toBeGreaterThan(0);

    expect(confirmRequests[0].method).toBe('POST');
    expect(confirmRequests[0].body).toMatchObject({
      action: 'confirm',
      tool_id: TOOL_ID,
      session_id: SESSION_ID,
    });
  });

  /**
   * 1.3 — Skip button POSTs action=skip
   *
   * Clicks Skip and verifies the webui sent POST .../tool/confirm with
   * { action: 'skip', tool_id: TOOL_ID, session_id: SESSION_ID }.
   */
  test('1.3: Skip sends POST with action=skip', async ({ page }) => {
    await setupMocks(page, CONV_ID);

    const confirmRequests: { method: string; body: Record<string, unknown> }[] = [];
    await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, async (route) => {
      const request = route.request();
      // CORS preflight handling — same rationale as test 1.2.
      if (request.method() === 'OPTIONS') {
        await route.fulfill({
          status: 204,
          headers: {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'POST, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type, Authorization',
            'Access-Control-Max-Age': '600',
          },
        });
        return;
      }
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(request.postData() ?? '{}');
      } catch {
        // ignore parse errors
      }
      confirmRequests.push({ method: request.method(), body });
      await route.fulfill({
        json: { status: 'ok', message: 'Tool skipped' },
        headers: { 'Access-Control-Allow-Origin': '*' },
      });
    });

    await page.goto(`/chat/${CONV_ID}`);

    const skipBtn = page.getByRole('button', { name: /skip/i });
    await expect(skipBtn).toBeVisible({ timeout: TOOL_CONFIRM_TIMEOUT });
    await skipBtn.click();

    // Wait for the POST to arrive.
    await expect.poll(() => confirmRequests.length, { timeout: 5_000 }).toBeGreaterThan(0);

    expect(confirmRequests[0].method).toBe('POST');
    expect(confirmRequests[0].body).toMatchObject({
      action: 'skip',
      tool_id: TOOL_ID,
      session_id: SESSION_ID,
    });
  });

  /**
   * 1.4 — "Accept for this session" saves the conversation policy, then runs
   * this tool (gptme/gptme#5695). It must not use the transient auto counter.
   */
  test('1.4: Accept for this session saves policy then confirms', async ({ page }) => {
    await setupMocks(page, CONV_ID);

    const calls: string[] = [];
    const cors = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'POST, PUT, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    };
    await page.route(`**/api/v2/conversations/${CONV_ID}/approval-policy`, async (route) => {
      if (route.request().method() === 'OPTIONS') {
        return route.fulfill({ status: 204, headers: cors });
      }
      calls.push(`policy:${JSON.parse(route.request().postData() ?? '{}').policy}`);
      return route.fulfill({ json: { status: 'ok' }, headers: cors });
    });
    await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, async (route) => {
      if (route.request().method() === 'OPTIONS') {
        return route.fulfill({ status: 204, headers: cors });
      }
      calls.push(`confirm:${JSON.parse(route.request().postData() ?? '{}').action}`);
      return route.fulfill({ json: { status: 'ok' }, headers: cors });
    });

    await page.goto(`/chat/${CONV_ID}`);
    const sessionBtn = page.getByRole('button', { name: /accept for this session/i });
    await expect(sessionBtn).toBeVisible({ timeout: TOOL_CONFIRM_TIMEOUT });
    await expect(page.getByRole('button', { name: /accept this turn/i })).toBeVisible();

    await sessionBtn.click();
    await expect
      .poll(() => calls, { timeout: TOOL_CONFIRM_TIMEOUT })
      .toEqual(['policy:session', 'confirm:confirm']);
  });

  /**
   * 1.5 — while the saved policy is active, an indicator offers Ask again,
   * which revokes it on the server.
   */
  test('1.5: active session policy shows Ask again, which revokes', async ({ page }) => {
    await setupMocks(page, CONV_ID);
    await page.route(`**/api/v2/conversations/${CONV_ID}/config`, (route) =>
      route.fulfill({
        json: {
          chat: { model: 'mock/echo', stream: true, approval_policy: 'session' },
          env: {},
          mcp: {},
        },
      })
    );
    const policies: string[] = [];
    const cors = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'PUT, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    };
    await page.route(`**/api/v2/conversations/${CONV_ID}/approval-policy`, async (route) => {
      if (route.request().method() === 'OPTIONS') {
        return route.fulfill({ status: 204, headers: cors });
      }
      policies.push(JSON.parse(route.request().postData() ?? '{}').policy);
      return route.fulfill({ json: { status: 'ok' }, headers: cors });
    });

    await page.goto(`/chat/${CONV_ID}`);
    const indicator = page.getByTestId('approval-policy-indicator');
    await expect(indicator).toBeVisible({ timeout: TOOL_CONFIRM_TIMEOUT });
    await indicator.getByRole('button', { name: /ask again/i }).click();
    await expect.poll(() => policies, { timeout: TOOL_CONFIRM_TIMEOUT }).toEqual(['ask']);
  });
});

test('Enter in the empty composer approves the tool instead of stopping the turn', async ({
  page,
}) => {
  await setupMocks(page, CONV_ID);
  const actions: string[] = [];
  let interrupts = 0;
  // A JSON POST from the dev server (5701) to the API (5700) is cross-origin, so
  // answer the preflight too, or the POST is never sent and nothing is counted.
  const cors = {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  };
  await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, (route) => {
    if (route.request().method() === 'OPTIONS')
      return route.fulfill({ status: 204, headers: cors });
    actions.push((route.request().postDataJSON() as { action: string }).action);
    return route.fulfill({ json: { status: 'ok' }, headers: cors });
  });
  await page.route(`**/api/v2/conversations/${CONV_ID}/interrupt`, (route) => {
    if (route.request().method() === 'OPTIONS')
      return route.fulfill({ status: 204, headers: cors });
    interrupts += 1;
    return route.fulfill({ json: { status: 'ok' }, headers: cors });
  });
  await page.goto(`/chat/${CONV_ID}`);
  await expect(
    page.getByTestId('message-scroll-viewport').getByText('Press Enter to execute')
  ).toBeVisible({
    timeout: TOOL_CONFIRM_TIMEOUT,
  });

  // The focus is in the composer after sending a message.
  const composer = page.getByTestId('chat-input');
  await composer.focus();
  await page.keyboard.press('Enter');

  await expect.poll(() => actions).toEqual(['confirm']);
  await expect(composer).toHaveValue('');
  // An interrupt is its own cross-origin POST (preflight, then request), so it
  // can land after the confirm. Give it time to arrive before asserting none did.
  await page.waitForTimeout(1000);
  expect(interrupts).toBe(0);
});

test('native save path exposes invisible Unicode characters in the confirmation card', async ({
  page,
}) => {
  // Synthetic tool_pending payload; no file is written and Execute is never clicked.
  const path = `/tmp/${'long-directory/'.repeat(8)}notes\u{e0068}\ufe0f\u180e\ufff9\n\u202e.txt`;
  const escaped = `/tmp/${'long-directory/'.repeat(8)}notes\\u{e0068}\\u{fe0f}\\u{180e}\\u{fff9}\\n\\u{202e}.txt`;
  await setupMocks(page, CONV_ID, {
    tool: 'save',
    args: null,
    content: 'Synthetic preview only; no file will be written.',
    kwargs: { path, content: 'Synthetic preview only; no file will be written.' },
  });
  await page.goto(`/chat/${CONV_ID}`);
  await expect(page.getByRole('heading', { name: /Run save/ })).toBeVisible({
    timeout: TOOL_CONFIRM_TIMEOUT,
  });
  const argumentsPreview = page
    .getByText('Arguments:', { exact: true })
    .locator('..')
    .locator('pre');
  await expect(argumentsPreview).toHaveText(escaped);
  await expect(argumentsPreview).toHaveCSS('white-space', 'pre-wrap');
  if (process.env.TOOL_PATH_SCREENSHOT) {
    await page.screenshot({ path: process.env.TOOL_PATH_SCREENSHOT, fullPage: true });
  }
});

test('native shell preview preserves heredocs, wraps long lines, and omits redundant raw arguments', async ({
  page,
}) => {
  const command = "cat <<'EOF'\n" + 'long single line; '.repeat(60) + '\nEOF\nprintf done';
  await setupMocks(page, CONV_ID, {
    tool: 'shell',
    args: null,
    content: null,
    kwargs: { command, background: true },
  });
  await page.goto(`/chat/${CONV_ID}`);
  const preview = page.locator('[data-tool-preview="shell"]');
  await expect(preview).toBeVisible();
  await expect(preview.locator('pre').first()).toHaveText(command);
  await expect(preview.getByText('Background', { exact: true })).toBeVisible();
  await expect(preview.getByRole('button', { name: 'Copy command', exact: true })).toBeVisible();
  await preview.getByRole('button', { name: 'Expand', exact: true }).click();
  await expect(preview.getByRole('button', { name: 'Collapse', exact: true })).toHaveAttribute(
    'aria-expanded',
    'true'
  );
  await preview.getByRole('checkbox', { name: 'Wrap lines' }).uncheck();
  await expect(preview.locator('pre').first()).toHaveCSS('white-space', 'pre');
  await preview.getByRole('checkbox', { name: 'Wrap lines' }).check();
  await expect(preview.locator('pre').first()).toHaveCSS('white-space', 'pre-wrap');
  // command and background are both shown, so Raw arguments would repeat them (#6582).
  await expect(preview.getByRole('button', { name: 'Raw arguments', exact: true })).toHaveCount(0);
  let approvals = 0;
  await page.route(`**/api/v2/conversations/${CONV_ID}/tool/confirm`, (route) => {
    approvals += 1;
    return route.fulfill({ json: { status: 'ok' } });
  });
  // Chromium makes overflowing scroll regions keyboard-focusable. Inspecting
  // the command there must not trigger the global Enter-to-execute shortcut.
  const viewport = preview.locator('pre').first().locator('../..');
  await viewport.evaluate((element) => {
    element.setAttribute('tabindex', '0');
  });
  await viewport.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: /Run shell/ })).toBeVisible();
  expect(approvals).toBe(0);
  await page.screenshot({
    path: process.env.TOOL_PREVIEW_SCREENSHOT || 'test-results/native-tool-preview.png',
    fullPage: true,
  });
});

test('running and historical native shell cards share the command preview', async ({ page }) => {
  const command = "printf '%s\\n' first\nprintf '%s\\n' second; echo done";
  const tooluse: ToolUse = {
    tool: 'shell',
    args: null,
    content: null,
    kwargs: { command, background: false },
  };
  await setupMocks(page, CONV_ID, tooluse, {
    executing: true,
    history: `Previously ran:\n@shell(call_history): ${JSON.stringify(tooluse.kwargs)}`,
  });
  await page.goto(`/chat/${CONV_ID}`);
  await expect(
    page.getByText('Running', { exact: false }).filter({ hasText: 'shell' }).first()
  ).toBeVisible();
  const previews = page.locator('[data-tool-preview="shell"]');
  await expect(previews).toHaveCount(2);
  // History retains the standard collapsed card until explicitly inspected.
  const historical = page.locator('details').filter({ has: previews.first() }).first();
  // Shift-click: a plain click opens the block in the side panel instead (gptme#5740).
  await historical
    .locator('summary')
    .first()
    .click({ modifiers: ['Shift'] });
  for (const preview of await previews.all()) {
    await expect(preview.locator('pre').first()).toHaveText(command);
    await expect(preview.getByRole('button', { name: 'Copy command', exact: true })).toBeVisible();
    await expect(preview.getByText('Background', { exact: true })).toHaveCount(0);
  }
  await expect(page.getByText('partial output still streaming', { exact: false })).toBeVisible();
  // History mounts the preview inside `.chat-message`, whose markdown code
  // theme must not repaint it (dark surface hid the copy button).
  const surfaces = [];
  for (const preview of await previews.all()) {
    const code = preview.locator('pre code').first();
    await expect(code).toBeAttached();
    surfaces.push(
      await code.evaluate((element) =>
        [element, element.parentElement!].map((node) => {
          const style = getComputedStyle(node);
          return { color: style.color, background: style.backgroundColor };
        })
      )
    );
  }
  expect(surfaces[0]).toEqual(surfaces[1]);
  await page.screenshot({
    path: process.env.TOOL_HISTORY_SCREENSHOT || 'test-results/native-tool-history.png',
    fullPage: true,
  });
});

for (const theme of ['light', 'dark']) {
  for (const executing of [false, true]) {
    test(`shell preview token contrast: ${theme}, ${executing ? 'running/history' : 'approval'}`, async ({
      page,
    }) => {
      await page.addInitScript((theme) => localStorage.setItem('theme', theme), theme);
      const command = '# Preserve exact shell text\nfor n in 1 2; do\n  printf "%s\\n" "$n"\ndone';
      const tooluse: ToolUse = {
        tool: 'shell',
        args: null,
        content: null,
        kwargs: { command, background: false },
      };
      await setupMocks(page, CONV_ID, tooluse, {
        executing,
        history: executing ? `@shell(call_history): ${JSON.stringify(tooluse.kwargs)}` : undefined,
      });
      await page.goto(`/chat/${CONV_ID}`);
      const previews = page.locator('[data-tool-preview="shell"]');
      await expect(previews).toHaveCount(executing ? 2 : 1);
      if (executing) {
        await page
          .locator('details')
          .filter({ has: previews.first() })
          .first()
          .locator('summary')
          .click({ modifiers: ['Shift'] });
      }
      for (const preview of await previews.all()) {
        await preview.hover();
        await expect(preview.locator('code .hljs-string').first()).toBeVisible();
        const samples = await preview.locator('code, code span').evaluateAll((nodes) => {
          const luminance = (color: string) => {
            const channels = color
              .match(/[\d.]+/g)!
              .slice(0, 3)
              .map(Number)
              .map((n) => {
                const s = n / 255;
                return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
              });
            return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722;
          };
          return nodes
            .filter((node) => node.textContent?.trim())
            .map((node) => {
              let surface: Element | null = node;
              let background = 'rgba(0, 0, 0, 0)';
              while (surface && background === 'rgba(0, 0, 0, 0)') {
                background = getComputedStyle(surface).backgroundColor;
                surface = surface.parentElement;
              }
              const foreground = getComputedStyle(node).color;
              const a = luminance(foreground);
              const b = luminance(background);
              return {
                token: node.className || 'plain',
                foreground,
                background,
                contrast: (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05),
              };
            });
        });
        if (process.env.TOOL_CONTRAST_SCREENSHOT) {
          await page.screenshot({
            path: `${process.env.TOOL_CONTRAST_SCREENSHOT}-${theme}-${executing}.png`,
            fullPage: true,
          });
        }
        expect(samples.length).toBeGreaterThan(5);
        for (const sample of samples) {
          expect(sample.contrast, JSON.stringify(sample)).toBeGreaterThanOrEqual(4.5);
        }
      }
    });
  }
}

test.describe('on a phone', () => {
  test.use({ viewport: { width: 320, height: 700 }, hasTouch: true, isMobile: true });

  test('the chat is usable with a thumb', async ({ page }) => {
    // No hyphens: a browser may break a line after one.
    const link = `https://example.invalid/${'longpathsegment'.repeat(12)}`;
    const history = `See ${link}\n\n${'A paragraph above the approval card.\n\n'.repeat(40)}`;
    await setupMocks(page, CONV_ID, PENDING_TOOLUSE, { history, holdReconnect: true });
    await page.goto(`/chat/${CONV_ID}`);

    // The card asks for a decision, so its buttons must be on screen without scrolling.
    const execute = page.getByRole('button', { name: 'Execute' });
    await expect(execute).toBeInViewport({ ratio: 1, timeout: TOOL_CONFIRM_TIMEOUT });
    // Nor behind the composer, which floats over the end of the chat.
    const behindComposer = async () => {
      const card = (await execute.boundingBox())!;
      const composer = (await page.getByTestId('floating-composer').boundingBox())!;
      return card.y + card.height - composer.y;
    };
    await expect.poll(behindComposer).toBeLessThanOrEqual(0);

    // The same once the keyboard takes part of the screen.
    const { width, height } = page.viewportSize()!;
    await page.setViewportSize({ width, height: height - 200 });
    await expect.poll(behindComposer).toBeLessThanOrEqual(0);
    await page.setViewportSize({ width, height });

    // 44px is the common minimum for a touch target; the icon buttons are 40px wide.
    for (const [name, minWidth] of [
      ['Execute', 44],
      ['Skip', 44],
      ['Open navigation', 44],
      ['Attach files', 40],
      ['More chat options', 40],
      ['Stop generation', 44],
    ] as const) {
      const box = (await page.getByRole('button', { name, exact: true }).boundingBox())!;
      expect(box.height, name).toBeGreaterThanOrEqual(44);
      expect(box.width, name).toBeGreaterThanOrEqual(minWidth);
    }

    // The model name gives way, so the last button is not pushed out of the toolbar.
    const stopBox = (await page.getByRole('button', { name: 'Stop generation' }).boundingBox())!;
    const optionsBox = (await page
      .getByRole('button', { name: 'More chat options' })
      .boundingBox())!;
    expect(optionsBox.x + optionsBox.width).toBeLessThanOrEqual(stopBox.x);

    // The header leaves room to read the conversation's name.
    const title = (await page.getByTestId('conversation-title-bar-name').boundingBox())!;
    expect(title.width).toBeGreaterThan(40);

    // iOS Safari zooms the page when a focused field is under 16px.
    const input = page.getByTestId('chat-input');
    await expect(input).toHaveCSS('font-size', '16px');

    // A long link wraps instead of widening the whole chat.
    const pane = page.getByTestId('message-scroll-viewport');
    await pane.evaluate((el) => el.scrollTo(0, 0));
    await expect(page.getByRole('link', { name: link })).toBeVisible();
    expect(await pane.evaluate((el) => el.scrollWidth - el.clientWidth)).toBe(0);

    // A tap between the toolbar's controls reaches the textarea under it. At 320px a
    // running turn leaves no gap there, so turn the phone.
    await page.setViewportSize({ width: 568, height: 320 });
    await input.blur();
    const options = (await page.getByRole('button', { name: 'More chat options' }).boundingBox())!;
    await page.touchscreen.tap(options.x + options.width + 20, options.y + options.height / 2);
    await expect(input).toBeFocused();
  });
});

test('a mouse can use the whole composer toolbar', async ({ page }) => {
  await setupMocks(page, CONV_ID);
  await page.goto(`/chat/${CONV_ID}`);
  const input = page.getByTestId('chat-input');
  await expect(input).toBeVisible();
  const toolbar = page.getByTestId('composer-toolbar');
  const hit = (el: Element) => {
    const { x, y, width, height } = el.getBoundingClientRect();
    return el.contains(document.elementFromPoint(x + width / 2, y + height / 2));
  };
  // The row scrolls when it is narrow, and a disabled control still shows its title.
  expect(await toolbar.locator(':scope > div').first().evaluate(hit)).toBe(true);
  for (const button of await toolbar.getByRole('button').all()) {
    expect(await button.evaluate(hit), (await button.getAttribute('aria-label')) ?? '').toBe(true);
  }

  // Typing in a popover opened from the toolbar must not move focus to the composer.
  await page.getByTestId('model-selector').click();
  const field = page.getByRole('dialog').locator('input').first();
  await field.click();
  await expect(field).toBeFocused();

  // Nor may a click on a disabled control: on a phone that opens the keyboard.
  await page.goto('/');
  const send = toolbar.locator('button:disabled').last();
  await expect(send).toBeVisible();
  await input.blur();
  const box = (await send.boundingBox())!;
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  await expect(input).not.toBeFocused();
});
