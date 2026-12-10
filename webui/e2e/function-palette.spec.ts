import { test, expect } from '@playwright/test';

// Synthetic descriptors only: no MCP server, private prompt or provider call.
test('Functions distinguishes native exposure from registration and cold state', async ({
  page,
}) => {
  let initialized = true;
  let acp = false;
  let toolFormat = 'tool';
  // Demo clients deliberately have a non-network base URL. Redirect only this
  // synthetic palette request to the intercepted same-origin test route.
  await page.addInitScript(() => {
    const originalFetch = window.fetch;
    window.fetch = (input, init) =>
      originalFetch(
        typeof input === 'string' && input.startsWith('demo://offline/api/v2/')
          ? input.replace('demo://offline', window.location.origin)
          : input,
        init
      );
  });
  await page.route('**/api/v2/conversations/*/tools', async (route) => {
    await route.fulfill({
      json: {
        conversation_id: 'demo',
        state: acp ? 'unavailable' : initialized ? 'last_generation' : 'not_initialized',
        reason: acp ? 'Tool observations are unavailable for ACP-backed conversations.' : null,
        observed_at: initialized ? '2026-12-07T02:00:00+00:00' : null,
        model: initialized ? 'example/model' : null,
        tool_format: initialized ? toolFormat : null,
        tools: initialized
          ? [
              {
                name: 'goldfish.search_memory',
                desc: 'Search synthetic memories',
                instructions: '',
                block_types: ['goldfish.search_memory'],
                is_mcp: true,
                is_available: true,
                disabled_by_default: false,
                parameters: [],
                enabled: true,
                model_exposed: toolFormat === 'tool',
                native_name: toolFormat === 'tool' ? 'goldfish_search_memory_123456789abc' : null,
                unavailable_reason:
                  toolFormat === 'tool' ? null : `No native schema sent in ${toolFormat} format.`,
              },
              {
                name: 'goldfish.get_chronicle',
                desc: 'Read synthetic chronicle',
                instructions: '',
                block_types: ['goldfish.get_chronicle'],
                is_mcp: true,
                is_available: true,
                disabled_by_default: false,
                parameters: [],
                enabled: false,
                model_exposed: false,
                native_name: null,
                unavailable_reason: "Excluded by the conversation's effective tool allowlist.",
              },
            ]
          : [],
      },
    });
  });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').click();
  await page.getByRole('button', { name: 'Functions', exact: true }).click();
  const panel = page.locator('[data-panel-id="chat-details"]');
  await expect(panel.getByText('2 registered in last generation')).toBeVisible();
  await expect(panel.getByText('goldfish_search_memory_123456789abc')).toBeVisible();
  await page.screenshot({ path: 'test-results/function-palette-exposed.png', fullPage: true });
  await panel.getByRole('button', { name: /goldfish.get_chronicle/ }).click();
  await expect(
    panel.getByText("Excluded by the conversation's effective tool allowlist.")
  ).toBeVisible();
  await page.screenshot({ path: 'test-results/function-palette-excluded.png', fullPage: true });
  for (const format of ['markdown', 'xml']) {
    toolFormat = format;
    await panel.getByRole('button', { name: 'Refresh' }).click();
    await expect(panel.getByText(`Tool format: ${format}`)).toBeVisible();
    await panel.getByRole('button', { name: /goldfish.search_memory/ }).click();
    await expect(panel.getByText('no native schema').first()).toBeVisible();
    await expect(panel.getByText('not model exposed', { exact: true })).toHaveCount(0);
    await page.screenshot({ path: `test-results/function-palette-${format}.png`, fullPage: true });
  }
  initialized = false;
  await panel.getByRole('button', { name: 'Refresh' }).click();
  await expect(panel.getByText(/No verified palette yet\. Run a generation/)).toBeVisible();
  await expect(panel.getByText('goldfish_search_memory_123456789abc')).toHaveCount(0);
  await page.screenshot({ path: 'test-results/function-palette-cold.png', fullPage: true });
  acp = true;
  await panel.getByRole('button', { name: 'Refresh' }).click();
  await expect(
    panel.getByText('Tool observations are unavailable for ACP-backed conversations.').first()
  ).toBeVisible();
  await expect(panel.getByText(/Run a generation/)).toHaveCount(0);
  await page.screenshot({ path: 'test-results/function-palette-acp.png', fullPage: true });
});
