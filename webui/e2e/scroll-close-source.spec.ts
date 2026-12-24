import { test, expect, type Page } from '@playwright/test';

const TARGET_SENTENCE = 'Collapsible sections for code and thinking';
// Visible band (viewport-relative px) the tracked sentence must sit in before the source opens.
const ANCHOR_BAND_MIN_Y = 150;
const ANCHOR_BAND_MAX_Y = 550;
// Bound the wait from last wheel to just-before-click, not Playwright's click()
// round-trip. Actionability checks are harness overhead and can exceed 500ms on a
// loaded CI worker while the reading anchor is still at 0px drift.
const NO_PAUSE_MAX_WAIT_MS = 500;
const EDITABLE_TARGET = 'Track this exact sentence across opening and closing the source tab.';

async function findTextRangeY(page: Page, phrase: string): Promise<number | null> {
  return page.getByTestId('message-scroll-viewport').evaluate((viewport, target) => {
    const walker = document.createTreeWalker(viewport, NodeFilter.SHOW_TEXT);
    const nodes: { node: Text; start: number; end: number }[] = [];
    let full = '';
    let n: Node | null;
    while ((n = walker.nextNode())) {
      const text = n.textContent ?? '';
      const start = full.length;
      full += text;
      nodes.push({ node: n as Text, start, end: full.length });
    }
    const idx = full.indexOf(target);
    if (idx === -1) return null;
    const endIdx = idx + target.length;
    const startEntry = nodes.find((e) => idx >= e.start && idx < e.end);
    const endEntry = nodes.find((e) => endIdx > e.start && endIdx <= e.end);
    if (!startEntry || !endEntry) return null;
    const range = document.createRange();
    range.setStart(startEntry.node, idx - startEntry.start);
    range.setEnd(endEntry.node, endIdx - endEntry.start);
    return range.getBoundingClientRect().top;
  }, phrase);
}

async function settleViewport(page: Page) {
  await page.evaluate(async () => {
    const viewport = document.querySelector('[data-testid="message-scroll-viewport"]');
    if (!viewport) return;
    let lastH = -1;
    let lastT = -1;
    let stable = 0;
    for (let i = 0; i < 120 && stable < 8; i++) {
      await new Promise<void>((r) => requestAnimationFrame(() => r()));
      if (viewport.scrollHeight === lastH && viewport.scrollTop === lastT) {
        stable++;
      } else {
        stable = 0;
      }
      lastH = viewport.scrollHeight;
      lastT = viewport.scrollTop;
    }
  });
}

async function wheelToPhrase(page: Page, phrase: string): Promise<number> {
  const viewport = page.getByTestId('message-scroll-viewport');
  const box = (await viewport.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);

  let wheelAt = Date.now();
  for (let i = 0; i < 40; i++) {
    const y = await findTextRangeY(page, phrase);
    if (y !== null && y >= ANCHOR_BAND_MIN_Y && y <= ANCHOR_BAND_MAX_Y) return wheelAt;
    const delta = y === null || y < ANCHOR_BAND_MIN_Y ? -200 : 200;
    await page.mouse.wheel(0, delta);
    wheelAt = Date.now();
    await page.waitForTimeout(30);
  }
  const y = await findTextRangeY(page, phrase);
  if (y !== null && y >= ANCHOR_BAND_MIN_Y && y <= ANCHOR_BAND_MAX_Y) return wheelAt;
  throw new Error(`"${phrase}" never reached the visible band after wheeling (last y=${y})`);
}

function expectClickTiming(waitMs: number, pauseMs: number) {
  if (pauseMs > 0) {
    expect(waitMs).toBeGreaterThanOrEqual(pauseMs);
  } else {
    expect(waitMs).toBeLessThan(NO_PAUSE_MAX_WAIT_MS);
  }
}

async function measureScrollCloseSource(
  page: Page,
  phrase: string,
  pauseMs: number,
  {
    injectCloseShiftPx = 0,
    openWith = 'summary',
    closeWith = 'button',
    beforeOpen,
    whileOpen,
  }: {
    injectCloseShiftPx?: number;
    // 'summary' opens a source from the conversation summary popover (right sidebar,
    // desktop only). 'step-group' opens the collapsed step group that holds the source.
    openWith?: 'summary' | 'step-group';
    closeWith?: 'button' | 'escape';
    beforeOpen?: () => Promise<void>;
    whileOpen?: () => Promise<void>;
  } = {}
) {
  const viewport = page.getByTestId('message-scroll-viewport');
  const wheelAt = await wheelToPhrase(page, phrase);
  if (pauseMs > 0) {
    await page.waitForTimeout(pauseMs);
  }

  const beforeY = await findTextRangeY(page, phrase);
  const scrollTopBefore = await viewport.evaluate((el) => el.scrollTop);
  await beforeOpen?.();

  const preClickAt = Date.now();
  if (openWith === 'step-group') {
    // The step group is far above the reader. A programmatic click opens it without
    // scrolling it into view, so the measurement is the open/close reflow alone.
    await page
      .getByTitle(/Open in side panel/)
      .first()
      .evaluate((el) => (el as HTMLElement).click());
  } else {
    await page.getByTestId('conversation-summary-trigger').click();
  }
  const clickedAt = Date.now();
  const waitMs = preClickAt - wheelAt;
  const clickMs = clickedAt - preClickAt;
  const wheelToClickMs = clickedAt - wheelAt;
  if (openWith === 'summary') {
    const summary = page.getByTestId('conversation-summary');
    await expect(summary).toBeVisible();
    await summary.getByTestId('conversation-summary-source').first().click();
  }
  await expect(page.getByTestId('step-panel')).toBeVisible();
  if (openWith === 'step-group') {
    // At phone width the source is a bottom sheet over the chat, not a side panel.
    await expect(page.getByTestId('step-bottom-sheet')).toBeVisible();
  }
  await settleViewport(page);

  const openY = await findTextRangeY(page, phrase);
  await whileOpen?.();

  if (closeWith === 'escape') {
    await page.keyboard.press('Escape');
  } else {
    await page
      .getByRole('button', { name: 'Close', exact: true })
      .and(page.locator(':visible'))
      .click();
  }
  await expect(page.getByTestId('step-panel')).toBeHidden();
  await settleViewport(page);

  if (injectCloseShiftPx !== 0) {
    await viewport.evaluate((el, shift) => {
      el.scrollTop = Math.max(0, el.scrollTop - shift);
    }, injectCloseShiftPx);
    await settleViewport(page);
  }

  const afterY = await findTextRangeY(page, phrase);
  const scrollTopAfter = await viewport.evaluate((el) => el.scrollTop);

  return {
    waitMs,
    clickMs,
    wheelToClickMs,
    beforeY,
    openY,
    afterY,
    openDeltaPx: beforeY !== null && openY !== null ? Number((openY - beforeY).toFixed(2)) : null,
    closeDeltaPx:
      beforeY !== null && afterY !== null ? Number((afterY - beforeY).toFixed(2)) : null,
    scrollTopBefore,
    scrollTopAfter,
  };
}

// First reproduction from gptme/gptme#6555: public demo Introduction to gptme.
// Tracks "Collapsible sections" with a DOM Range across opening a source from
// the conversation summary and closing the source tab at 1280px and 1440px,
// comparing immediate click vs 500ms pause after wheeling.
for (const width of [1280, 1440] as const) {
  for (const pauseMs of [0, 500] as const) {
    test(`demo scroll-then-close-source stays anchored at ${width}px (pause=${pauseMs}ms)`, async ({
      page,
    }, testInfo) => {
      await page.setViewportSize({ width, height: 800 });
      await page.goto('/chat?demo=1');
      await page
        .getByTestId('conversation-title')
        .filter({ hasText: 'Introduction to gptme' })
        .click();
      await expect(page).toHaveURL(/\/chat\/[^?]+/);
      await settleViewport(page);

      const metrics = await measureScrollCloseSource(page, TARGET_SENTENCE, pauseMs);
      await testInfo.attach('scroll-close-source-metrics.json', {
        body: JSON.stringify({ surface: 'demo', width, pauseMs, ...metrics }, null, 2),
        contentType: 'application/json',
      });

      expect(metrics.beforeY).not.toBeNull();
      expect(metrics.afterY).not.toBeNull();
      expectClickTiming(metrics.waitMs, pauseMs);
      expect(Math.abs(metrics.closeDeltaPx!)).toBeLessThanOrEqual(2);
    });
  }
}

const EXTRA_TOOL_STEPS = [
  'gptme virtualized message list scroll anchoring',
  'gptme web interface side panel source viewer',
].flatMap((query, i) => [
  {
    role: 'assistant',
    content: `Searching further.\n\n\`\`\`ipython\nsearch("${query}")\n\`\`\``,
    timestamp: `2026-01-01T00:00:02.${2 * i + 1}00Z`,
  },
  {
    role: 'system',
    content: 'Search results:\n1. https://github.com/gptme/gptme - gptme repository',
    timestamp: `2026-01-01T00:00:02.${2 * i + 2}00Z`,
  },
]);

// Two completed runs of one subagent. Compact one-line ipython cells, not extra
// wrapping search steps (gptme/gptme#6651).
const SUBAGENT_RUNS = [
  {
    role: 'assistant',
    content: '```ipython\nsubagent("worker-a", "Check the layout, pass 1")\n```',
    timestamp: '2026-01-01T00:00:03.100Z',
  },
  {
    role: 'system',
    content: 'Started',
    timestamp: '2026-01-01T00:00:03.100Z',
    metadata: { tool: 'ipython' },
  },
  {
    role: 'system',
    content: "✅ Subagent 'worker-a' completed: Layout is stable.",
    timestamp: '2026-01-01T00:00:03.150Z',
    metadata: { subagent_completion: { agent_id: 'worker-a', status: 'success' } },
  },
  {
    role: 'assistant',
    content: '```ipython\nsubagent("worker-a", "Check the layout, pass 2")\n```',
    timestamp: '2026-01-01T00:00:03.200Z',
  },
  {
    role: 'system',
    content: 'Started',
    timestamp: '2026-01-01T00:00:03.200Z',
    metadata: { tool: 'ipython' },
  },
  {
    role: 'system',
    content: "✅ Subagent 'worker-a' completed: Still stable after the second pass.",
    timestamp: '2026-01-01T00:00:03.250Z',
    metadata: { subagent_completion: { agent_id: 'worker-a', status: 'success' } },
  },
];

// Mocked server for the editable conversation: a long assistant stream with a
// web-search source, so the surface is editable without a live gptme-server.
async function mockEditableConversation(
  page: Page,
  {
    extraSteps = false,
    withSubagentRuns = false,
    expansionTail = false,
  }: { extraSteps?: boolean; withSubagentRuns?: boolean; expansionTail?: boolean } = {}
) {
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const headers = {
      'Access-Control-Allow-Origin': request.headers()['origin'] ?? '*',
      'Access-Control-Allow-Credentials': 'true',
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    };
    const reply = (json: unknown) => route.fulfill({ headers, json });
    if (request.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
    if (url.pathname === '/api/v2' || url.pathname === '/api/v2/') {
      return reply({ api_version: 2, contract_revision: 5 });
    }
    if (url.pathname.endsWith('/models')) {
      return reply({
        default: 'mock/echo',
        recommended: ['mock/echo'],
        favorites: [],
        models: [],
      });
    }
    if (url.pathname.endsWith('/user/settings')) return reply({ providers_configured: ['openai'] });
    if (url.pathname.endsWith('/user')) return reply({ username: 'scroll-test' });
    if (url.pathname.endsWith('/config')) return reply({ chat: { model: 'mock/echo' } });
    if (url.pathname.endsWith('/conversations')) {
      return reply({
        conversations: [
          {
            id: 'editable-scroll-test',
            name: 'Editable scroll test',
            modified: 1735689600,
            messages:
              6 +
              (extraSteps ? EXTRA_TOOL_STEPS.length : 0) +
              (withSubagentRuns ? SUBAGENT_RUNS.length : 0),
          },
        ],
      });
    }
    if (url.pathname.endsWith('/conversations/editable-scroll-test/subagents')) {
      return reply({ subagents: [] });
    }
    if (url.pathname.endsWith('/conversations/editable-scroll-test')) {
      const filler = (n: number) =>
        `Paragraph ${n}: ` +
        'The web UI streams markdown, code blocks, and collapsible tool results without losing the reader position. '.repeat(
          4
        );
      return reply({
        id: 'editable-scroll-test',
        name: 'Editable scroll test',
        workspace: '.',
        log: [
          {
            role: 'user',
            content: 'Research gptme and explain the layout.',
            timestamp: '2026-01-01T00:00:00Z',
          },
          {
            role: 'assistant',
            content:
              'Let me search for the repository.\n\n```ipython\nsearch("gptme github repository")\n```',
            timestamp: '2026-01-01T00:00:01Z',
          },
          {
            role: 'system',
            content: 'Search results:\n1. https://github.com/gptme/gptme - gptme repository',
            timestamp: '2026-01-01T00:00:02Z',
          },
          // Two more tool steps make the collapsed step group wrap onto another line at
          // the width the chat has while the source panel is open (gptme/gptme#6651).
          ...(extraSteps ? EXTRA_TOOL_STEPS : []),
          ...(withSubagentRuns ? SUBAGENT_RUNS : []),
          {
            role: 'assistant',
            content: [filler(1), filler(2), EDITABLE_TARGET, filler(3), filler(4), filler(5)].join(
              '\n\n'
            ),
            timestamp: '2026-01-01T00:00:03Z',
          },
          {
            role: 'user',
            content: 'Summarize the rest of the stream.',
            timestamp: '2026-01-01T00:00:04Z',
          },
          {
            role: 'assistant',
            content: expansionTail
              ? `Inspect this command.\n@shell(call_tail): ${JSON.stringify({
                  command: Array.from({ length: 60 }, (_, i) => `echo line_${i}`).join('\n'),
                })}`
              : [filler(6), filler(7), filler(8), filler(9), filler(10)].join('\n\n'),
            timestamp: '2026-01-01T00:00:05Z',
          },
        ],
        logfile: 'editable-scroll-test/conversation.jsonl',
        branches: { main: [] },
      });
    }
    if (url.pathname.endsWith('/events')) {
      return route.fulfill({
        status: 200,
        headers: { ...headers, 'Content-Type': 'text/event-stream' },
        body: 'data: {"type":"connected","session_id":"scroll-test","pending_tools":[],"executing_tools":[],"generating":false}\n\n',
      });
    }
    return reply({ tasks: [], sessions: [], files: [], workspaces: [], agents: [] });
  });
}

// Editable conversation confirmation (gptme/gptme#6555 Row 1):
// Long multi-message conversation with a web-search source and an unsent draft.
// Includes a failing-control run that injects a 44px close shift to prove the
// DOM Range oracle detects the regression.
for (const { width, pauseMs, faultShiftPx } of [
  { width: 1280, pauseMs: 0, faultShiftPx: 0 },
  { width: 1280, pauseMs: 500, faultShiftPx: 0 },
  { width: 1440, pauseMs: 0, faultShiftPx: 0 },
  { width: 1440, pauseMs: 500, faultShiftPx: 0 },
  { width: 1280, pauseMs: 0, faultShiftPx: 44 },
] as const) {
  const label = faultShiftPx
    ? `editable conversation detects injected ${faultShiftPx}px close shift at ${width}px`
    : `editable conversation preserves reading anchor and draft at ${width}px (pause=${pauseMs}ms)`;

  test(label, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 800 });
    await mockEditableConversation(page);

    await page.goto('/chat/editable-scroll-test');
    await expect(page.getByText(EDITABLE_TARGET)).toBeAttached({ timeout: 10000 });
    await settleViewport(page);

    const draft = 'Keep this unsent draft intact while inspecting sources';
    const input = page.getByTestId('chat-input');
    await expect(input).toBeEnabled({ timeout: 10000 });
    await input.fill(draft);

    const metrics = await measureScrollCloseSource(page, EDITABLE_TARGET, pauseMs, {
      injectCloseShiftPx: faultShiftPx,
    });
    await testInfo.attach('editable-scroll-close-source-metrics.json', {
      body: JSON.stringify(
        { surface: 'editable', width, pauseMs, faultShiftPx, ...metrics },
        null,
        2
      ),
      contentType: 'application/json',
    });

    expect(metrics.beforeY).not.toBeNull();
    expect(metrics.afterY).not.toBeNull();
    await expect(input).toHaveValue(draft);
    expectClickTiming(metrics.waitMs, pauseMs);
    if (faultShiftPx) {
      expect(Math.abs(metrics.closeDeltaPx!)).toBeGreaterThanOrEqual(40);
    } else {
      expect(Math.abs(metrics.closeDeltaPx!)).toBeLessThanOrEqual(2);
    }
  });
}

// Theme and phone width (gptme/gptme#6555 Row 1, second slice). Same editable
// conversation and DOM Range oracle as above. Light and dark at desktop width, and a
// phone width where the source opens as a bottom sheet and closes with its own button
// or with Escape. Escape on the desktop side panel is deliberately not covered: it does
// not close that panel (reported on the issue), which is not a scroll-anchor question.
for (const { theme, width, height, openWith, closeWith, faultShiftPx = 0 } of [
  { theme: 'light', width: 1280, height: 800, openWith: 'summary', closeWith: 'button' },
  { theme: 'dark', width: 1280, height: 800, openWith: 'summary', closeWith: 'button' },
  { theme: 'dark', width: 390, height: 844, openWith: 'step-group', closeWith: 'button' },
  { theme: 'dark', width: 390, height: 844, openWith: 'step-group', closeWith: 'escape' },
  { theme: 'light', width: 390, height: 844, openWith: 'step-group', closeWith: 'button' },
  // Failing control: the same phone run with a 44px shift injected after close.
  {
    theme: 'dark',
    width: 390,
    height: 844,
    openWith: 'step-group',
    closeWith: 'button',
    faultShiftPx: 44,
  },
] as const) {
  const label = faultShiftPx
    ? `editable conversation detects injected ${faultShiftPx}px close shift: ${theme}, ${width}px`
    : `editable conversation keeps its reading anchor: ${theme}, ${width}px, close via ${closeWith}`;
  test(label, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height });
    await page.emulateMedia({ colorScheme: theme });
    await page.addInitScript((value) => localStorage.setItem('theme', value), theme);
    await mockEditableConversation(page);

    await page.goto('/chat/editable-scroll-test');
    await expect(page.getByText(EDITABLE_TARGET)).toBeAttached({ timeout: 10000 });
    await settleViewport(page);
    await expect(page.locator('html')).toHaveClass(
      theme === 'dark' ? /\bdark\b/ : /^(?!.*\bdark\b)/
    );

    const draft = 'Keep this unsent draft intact while inspecting sources';
    const input = page.getByTestId('chat-input');
    await expect(input).toBeEnabled({ timeout: 10000 });
    await input.fill(draft);

    const metrics = await measureScrollCloseSource(page, EDITABLE_TARGET, 500, {
      injectCloseShiftPx: faultShiftPx,
      openWith,
      closeWith,
    });
    await testInfo.attach('editable-scroll-close-source-metrics.json', {
      body: JSON.stringify(
        { surface: 'editable', theme, width, openWith, closeWith, faultShiftPx, ...metrics },
        null,
        2
      ),
      contentType: 'application/json',
    });

    expect(metrics.beforeY).not.toBeNull();
    expect(metrics.afterY).not.toBeNull();
    await expect(input).toHaveValue(draft);
    if (faultShiftPx) {
      expect(Math.abs(metrics.closeDeltaPx!)).toBeGreaterThanOrEqual(40);
    } else {
      expect(Math.abs(metrics.closeDeltaPx!)).toBeLessThanOrEqual(2);
    }
  });
}

// gptme/gptme#6651: an item above the reader that wraps at the narrower width must not
// leave the reader somewhere else after the source panel closes again.
for (const pauseMs of [0, 500] as const) {
  test(`reading anchor survives a step group above wrapping (pause=${pauseMs}ms)`, async ({
    page,
  }, testInfo) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await mockEditableConversation(page, { extraSteps: true });
    await page.goto('/chat/editable-scroll-test');
    await expect(page.getByText(EDITABLE_TARGET)).toBeAttached({ timeout: 10000 });
    await settleViewport(page);

    const groupRow = page.locator('[data-step-group]').first();
    const groupHeight = async () => (await groupRow.boundingBox())!.height;
    let wideHeight = 0;
    let narrowHeight = 0;
    const metrics = await measureScrollCloseSource(page, EDITABLE_TARGET, pauseMs, {
      beforeOpen: async () => {
        wideHeight = await groupHeight();
      },
      whileOpen: async () => {
        narrowHeight = await groupHeight();
      },
    });
    await testInfo.attach('wrapping-group-metrics.json', {
      body: JSON.stringify({ pauseMs, wideHeight, narrowHeight, ...metrics }, null, 2),
      contentType: 'application/json',
    });

    // The fixture only exercises the bug if the group really wraps.
    expect(narrowHeight).toBeGreaterThan(wideHeight);
    // A missing sentence gives null deltas, which Math.abs would read as 0.
    expect(metrics.beforeY).not.toBeNull();
    expect(metrics.openY).not.toBeNull();
    expect(metrics.afterY).not.toBeNull();
    // Text between the top of the viewport and the sentence still rewraps while open.
    expect(Math.abs(metrics.openDeltaPx!)).toBeLessThan(100);
    expect(Math.abs(metrics.closeDeltaPx!)).toBeLessThanOrEqual(2);
  });
}

test('opening a panel after expanding the last disclosure does not jump to the bottom', async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await mockEditableConversation(page, { expansionTail: true });
  await page.goto('/chat/editable-scroll-test');
  const viewport = page.getByTestId('message-scroll-viewport');
  const disclosure = page.locator('[data-message-index="5"] details').first();
  await expect(page.getByText('Inspect this command.')).toBeAttached({ timeout: 10000 });
  await settleViewport(page);
  await viewport.evaluate((el) => (el.scrollTop = el.scrollHeight));
  await settleViewport(page);
  await expect(disclosure).toBeAttached({ timeout: 10000 });
  expect(
    await viewport.evaluate((el) => el.scrollHeight - el.scrollTop - el.clientHeight)
  ).toBeLessThanOrEqual(1);

  // Shift-click is the real caller's inline-disclosure action; ordinary click
  // opens the source panel instead. Avoid Playwright scrolling the summary.
  await disclosure
    .locator('summary')
    .evaluate((el) => el.dispatchEvent(new MouseEvent('click', { bubbles: true, shiftKey: true })));
  await expect(disclosure).toHaveAttribute('open', '');
  await settleViewport(page);
  const before = await viewport.evaluate((el) => ({
    top: el.scrollTop,
    bottomGap: el.scrollHeight - el.scrollTop - el.clientHeight,
  }));
  expect(before.bottomGap).toBeGreaterThan(100);

  await openFromSummary(page, 'conversation-summary-source');
  await page
    .getByRole('button', { name: 'Close', exact: true })
    .and(page.locator(':visible'))
    .click();
  await settleViewport(page);
  const after = await viewport.evaluate((el) => el.scrollTop);
  await testInfo.attach('expanded-tail-panel-metrics.json', {
    body: JSON.stringify({ before, after, drift: after - before.top }, null, 2),
    contentType: 'application/json',
  });
  await page.screenshot({ path: testInfo.outputPath('expanded-tail-panel.png') });
  expect(Math.abs(after - before.top)).toBeLessThanOrEqual(2);
});

async function openFromSummary(page: Page, testId: string) {
  await page.getByTestId('conversation-summary-trigger').click();
  const summary = page.getByTestId('conversation-summary');
  await expect(summary).toBeVisible();
  await summary.getByTestId(testId).first().click();
  await settleViewport(page);
}

// Panel and output switching (gptme/gptme#6555 Row 1, third slice): inspect a
// source, open two runs of one subagent, switch those outputs, return to the
// source, then close both panels. The reading anchor and unsent draft must
// survive. Closing the source tab leaves the subagents tab (and the sidebar)
// open, which would keep the chat column narrow — close that tab too.
for (const faultShiftPx of [0, 44] as const) {
  test(
    faultShiftPx
      ? `panel switching detects an injected ${faultShiftPx}px shift`
      : 'switching source and subagent outputs keeps the reading anchor and draft',
    async ({ page }, testInfo) => {
      await page.setViewportSize({ width: 1280, height: 800 });
      await mockEditableConversation(page, { withSubagentRuns: true });
      await page.goto('/chat/editable-scroll-test');
      await expect(page.getByText(EDITABLE_TARGET)).toBeAttached({ timeout: 10000 });
      await settleViewport(page);

      const draft = 'Keep this unsent draft intact while switching panels';
      const input = page.getByTestId('chat-input');
      await expect(input).toBeEnabled({ timeout: 10000 });
      await input.fill(draft);

      const viewport = page.getByTestId('message-scroll-viewport');
      await wheelToPhrase(page, EDITABLE_TARGET);
      await page.waitForTimeout(500);
      const beforeY = await findTextRangeY(page, EDITABLE_TARGET);

      await openFromSummary(page, 'conversation-summary-source');
      await expect(page.getByTestId('step-panel')).toBeVisible();
      const sourceOpenY = await findTextRangeY(page, EDITABLE_TARGET);

      await openFromSummary(page, 'conversation-summary-subagent');
      const panel = page.getByTestId('subagents-panel');
      await expect(panel).toBeVisible();
      await expect(page.getByTestId('step-panel')).toBeHidden();
      const runs = panel.getByTestId('subagent-run');
      await expect(runs).toHaveCount(2);
      await runs.nth(0).getByRole('button').first().click();
      await expect(runs.nth(0).getByTestId('subagent-result')).toHaveText('Layout is stable.');
      await runs.nth(1).getByRole('button').first().click();
      await expect(runs.nth(1).getByTestId('subagent-result')).toHaveText(
        'Still stable after the second pass.'
      );
      const afterOutputsY = await findTextRangeY(page, EDITABLE_TARGET);

      await openFromSummary(page, 'conversation-summary-source');
      await expect(page.getByTestId('step-panel')).toBeVisible();
      await page
        .getByRole('button', { name: 'Close', exact: true })
        .and(page.locator(':visible'))
        .click();
      await expect(page.getByTestId('step-panel')).toBeHidden();
      await page.getByRole('button', { name: 'Close Subagents' }).click();
      await expect(page.getByTestId('subagents-panel')).toBeHidden();
      await settleViewport(page);

      if (faultShiftPx) {
        await viewport.evaluate((el, shift) => {
          el.scrollTop = Math.max(0, el.scrollTop - shift);
        }, faultShiftPx);
        await settleViewport(page);
      }

      const afterY = await findTextRangeY(page, EDITABLE_TARGET);
      const closeDeltaPx =
        beforeY !== null && afterY !== null ? Number((afterY - beforeY).toFixed(2)) : null;
      await testInfo.attach('panel-switching-metrics.json', {
        body: JSON.stringify(
          { faultShiftPx, beforeY, sourceOpenY, afterOutputsY, afterY, closeDeltaPx },
          null,
          2
        ),
        contentType: 'application/json',
      });

      expect(beforeY).not.toBeNull();
      expect(afterY).not.toBeNull();
      await expect(input).toHaveValue(draft);
      if (faultShiftPx) {
        expect(Math.abs(closeDeltaPx!)).toBeGreaterThanOrEqual(40);
      } else {
        expect(Math.abs(closeDeltaPx!)).toBeLessThanOrEqual(2);
      }
    }
  );
}
