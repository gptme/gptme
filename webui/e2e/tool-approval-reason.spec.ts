import { test, expect } from '@playwright/test';

const log = [
  { role: 'user', content: 'Inspect the workspace.', timestamp: '2026-01-01T00:00:00Z' },
  {
    role: 'assistant',
    content: '@shell(read_call): {"command":"ls"}',
    timestamp: '2026-01-01T00:00:01Z',
  },
  {
    role: 'system',
    content: '```stdout\nREADME.md\n```',
    call_id: 'read_call',
    metadata: {
      tool: 'shell',
      approval_source: 'risk_class',
      risk_class: 'read-only',
      approval_reason: 'Read-only command within the workspace',
    },
    timestamp: '2026-01-01T00:00:02Z',
  },
  {
    role: 'assistant',
    content: 'Now run the check you approved.',
    timestamp: '2026-01-01T00:00:03Z',
  },
  {
    role: 'assistant',
    content: '@shell(manual_call): {"command":"pytest"}',
    timestamp: '2026-01-01T00:00:04Z',
  },
  {
    role: 'system',
    content: '```stdout\n1 passed\n```',
    call_id: 'manual_call',
    metadata: { tool: 'shell' },
    timestamp: '2026-01-01T00:00:05Z',
  },
  { role: 'assistant', content: 'Done.', timestamp: '2026-01-01T00:00:06Z' },
];

for (const width of [1280, 390]) {
  test(`auto-approval explanation is live and survives reload (${width}px)`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/chat/introduction?demo=1');
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    const loadSavedLog = async (live = false) => {
      await page.evaluate(
        async ({ fixture, live }) => {
          const { replaceLog, addMessage } = await import('/src/stores/conversations.ts');
          replaceLog('introduction', live ? fixture.slice(0, 2) : fixture);
          if (live) {
            for (const message of fixture.slice(2)) addMessage('introduction', message);
          }
        },
        { fixture: log, live }
      );
      await page
        .getByRole('button', { name: /steps?/ })
        .first()
        .click();
      const panel = page.getByTestId('step-panel');
      const badge = panel.locator('[data-tool-auto-approved]:visible');
      await expect(badge).toHaveCount(1);
      await expect(badge).toContainText('Auto-approved · read-only');
      await expect(badge).toHaveAttribute('title', 'Read-only command within the workspace');
      const manual = panel.locator('[data-tool-unit="shell"]').filter({ hasText: 'pytest' });
      await expect(manual).toBeVisible();
      await expect(manual.locator('[data-tool-auto-approved]')).toHaveCount(0);
    };
    await loadSavedLog(true);
    await page.reload();
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await loadSavedLog();
    await page.screenshot({
      path: `test-results/tool-approval-reason-${width}.png`,
      fullPage: true,
    });
  });
}
