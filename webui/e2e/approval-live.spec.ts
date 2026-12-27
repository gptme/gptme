import { expect, test } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

// Opt in only with a disposable gptme-server. Set MODEL=mock/echo,
// GPTME_DISABLE_AUTH=1 and GPTME_LOGS_HOME to a fresh absolute path, then
// run Playwright with E2E_MOCK_LOGS pointing at the same directory.
test('approve, skip, stop and resume after reload', { tag: '@dev-only' }, async ({ page }) => {
  const logs = process.env.E2E_MOCK_LOGS;
  test.skip(!logs && !process.env.CI, 'Requires the isolated development server');
  if (!logs) throw new Error('Set E2E_MOCK_LOGS to the dev server logs directory');
  const modelsResponse = page.waitForResponse('**/api/v2/models');
  await page.goto('/');
  const models = await modelsResponse;
  expect(new URL(models.url()).hostname).toBe('127.0.0.1');
  expect(models.ok()).toBe(true);
  expect((await models.json()).default).toBe('mock/echo');
  const input = page.getByTestId('chat-input');
  await expect(input).toBeEnabled({ timeout: 15000 });
  // Echo repeats this same proposal after every tool result. Appending
  // makes a duplicate execution observable even if the UI deduplicates it.
  await input.fill(
    ['Check the log.', '', '```shell', 'echo approved >> receipt.txt', '```'].join('\n')
  );
  await input.press('Enter');
  await page.waitForURL(/\/chat\//);
  const id = new URL(page.url()).pathname.split('/').pop()!;
  expect(id).toMatch(/^[\w-]+$/);
  const directory = join(logs, id);
  const receipt = join(directory, 'workspace', 'receipt.txt');
  const execute = page.getByRole('button', { name: 'Execute', exact: true });
  const skip = page.getByRole('button', { name: 'Skip', exact: true });
  const stop = page.getByRole('button', { name: 'Stop generation' });
  await expect(execute).toBeVisible();
  expect(existsSync(join(directory, 'conversation.jsonl'))).toBe(true);
  expect(existsSync(receipt)).toBe(false);

  await execute.click();
  await expect.poll(() => existsSync(receipt) && readFileSync(receipt, 'utf8')).toBe('approved\n');

  // Wait for each new proposal, not the outgoing prompt's still-visible buttons.
  const pane = page.locator('[data-conversation-pane]');
  await expect(pane.getByRole('button', { name: /^1 step\b/ })).toBeVisible();
  const twoSteps = pane.getByRole('button', { name: /^2 steps\b/ });
  const skipped = page.waitForResponse(
    (response) => response.request().method() === 'POST' && response.url().endsWith('/tool/confirm')
  );
  await skip.click();
  const response = await skipped;
  expect(response.ok()).toBe(true);
  expect(response.request().postDataJSON().action).toBe('skip');
  await expect(twoSteps).toBeVisible();
  await expect(execute).toBeVisible();
  const interrupted = page.waitForResponse(
    (response) => response.request().method() === 'POST' && response.url().endsWith('/interrupt')
  );
  await stop.click();
  expect((await interrupted).ok()).toBe(true);
  await expect(stop).toBeHidden();
  await expect(execute).toBeHidden();
  // The persisted history can render before SSE reconnects. Observe the
  // browser's actual subscription through the next turn, including replays.
  const network = await page.context().newCDPSession(page);
  await network.send('Network.enable');
  const streams = new Set<string>();
  const snapshots: unknown[] = [];
  const proposals: unknown[] = [];
  network.on('Network.requestWillBeSent', ({ requestId, request }) => {
    if (new URL(request.url).pathname === `/api/v2/conversations/${id}/events`) {
      streams.add(requestId);
    }
  });
  network.on('Network.eventSourceMessageReceived', ({ requestId, data }) => {
    if (!streams.has(requestId)) return;
    const event = JSON.parse(data);
    if (event.type === 'connected') snapshots.push(event);
    if (event.type === 'tool_pending') proposals.push(event);
  });
  await page.reload();
  await expect.poll(() => snapshots.length).toBeGreaterThan(0);
  await expect(twoSteps).toBeVisible();
  await expect(execute).toBeHidden();
  await input.fill('resume-check');
  await input.press('Enter');
  await expect(
    pane.getByTestId('message-scroll-viewport').getByText('Echo: resume-check')
  ).toBeVisible();
  await expect(execute).toBeHidden();
  for (const snapshot of snapshots) {
    expect(snapshot).toMatchObject({ pending_tools: [], executing_tools: [], generating: false });
  }
  expect(proposals).toEqual([]);
  expect(readFileSync(receipt, 'utf8')).toBe('approved\n');
});
