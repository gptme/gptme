import { test, expect } from '@playwright/test';

for (const width of [1280, 390]) {
  test(`turn details fit a narrow panel and jump to the final reply (${width}px)`, async ({
    page,
  }, testInfo) => {
    // Open the demo conversation before switching to the phone layout, where
    // the navigation list is intentionally hidden behind a drawer.
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto('/?demo=1');
    await page.getByText('Introduction to gptme').first().click();
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await page.evaluate(async () => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', [
        { role: 'user', content: 'Inspect this turn.', timestamp: '2026-01-01T00:00:00Z' },
        {
          role: 'assistant',
          content: '```shell\nprintf hello\n```',
          timestamp: '2026-01-01T00:00:01Z',
        },
        {
          role: 'system',
          content: `Ran command: printf hello\n\n\`\`\`stdout\n${'wide-output-'.repeat(100)}\n\`\`\``,
          timestamp: '2026-01-01T00:00:02Z',
        },
        {
          role: 'assistant',
          content:
            'FINAL REPLY: everything is complete.\n\n```python\n# A code example\nfor i in range(3):\n    print("A code example in the final reply", i)\n```',
          timestamp: '2026-01-01T00:00:03Z',
        },
      ]);
    });
    const previousViewport = await page.getByTestId('message-scroll-viewport').elementHandle();
    await page.setViewportSize({ width, height: 900 });
    // Crossing the responsive breakpoint remounts the demo's chat loader.
    // Reinstall the fixture after that reload rather than testing the sample log.
    if (width < 768) {
      await expect.poll(() => previousViewport!.evaluate((el) => el.isConnected)).toBe(false);
      await expect
        .poll(() =>
          page.evaluate(async () => {
            const { conversations$ } = await import('/src/stores/conversations.ts');
            const { getDemoMessages } = await import('/src/democonversations.ts');
            return (
              JSON.stringify(conversations$.get('introduction').data.log.peek()) ===
              JSON.stringify(getDemoMessages('introduction'))
            );
          })
        )
        .toBe(true);
      await page.evaluate(async () => {
        const { replaceLog } = await import('/src/stores/conversations.ts');
        replaceLog('introduction', [
          { role: 'user', content: 'Inspect this turn.' },
          { role: 'assistant', content: '```shell\nprintf hello\n```' },
          {
            role: 'system',
            content: `Ran command: printf hello\n\n\`\`\`stdout\n${'wide-output-'.repeat(100)}\n\`\`\``,
          },
          {
            role: 'assistant',
            content:
              'FINAL REPLY: everything is complete.\n\n```python\n# A code example\nfor i in range(3):\n    print("A code example in the final reply", i)\n```',
          },
        ]);
      });
    }
    await page.getByRole('button', { name: /1 step/ }).click();
    const panel = page.getByTestId('step-panel');
    await expect(panel.getByRole('heading', { name: /Turn details/ })).toBeVisible();
    await expect(panel.getByText('FINAL REPLY: everything is complete.')).toBeVisible();
    const geometry = await panel.evaluate((node) => {
      const scroller = node.querySelector('[data-testid="turn-details-scroll"]')!;
      const message = node.querySelector('.role-assistant')!;
      const box = message.getBoundingClientRect();
      const parent = node.getBoundingClientRect();
      return {
        overflow: scroller.scrollWidth - scroller.clientWidth,
        gutter: box.left - parent.left,
        width: box.width,
        panelWidth: parent.width,
      };
    });
    expect(geometry.overflow).toBeLessThanOrEqual(1);
    expect(geometry.gutter).toBeLessThan(20);
    expect(geometry.width).toBeGreaterThan(geometry.panelWidth - 40);
    // Measure rendered code, not just its message wrapper: the transcript's
    // viewport-minus-sidebar class must not squeeze code in the phone sheet.
    const tool = panel.locator('details.tool-block').first();
    await tool.locator('> summary').click();
    const code = panel.locator('.chat-message pre').filter({ hasText: 'A code example' });
    await expect(code).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath('turn-details.png') });
    const codeWidth = await code.evaluate((el) => el.getBoundingClientRect().width);
    expect(codeWidth).toBeGreaterThan(geometry.panelWidth * 0.7);
    await panel.getByRole('button', { name: 'Back to conversation' }).click();
    await expect(panel).not.toBeVisible();
    await expect(page.locator('[data-message-index="3"]')).toBeInViewport();
  });
}

test('back to conversation mounts an off-screen virtualized final reply', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').first().click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(async () => {
    const { replaceLog } = await import('/src/stores/conversations.ts');
    const { openStepInPanel } = await import('/src/stores/sidebar.ts');
    replaceLog('introduction', [
      { role: 'user', content: 'First request' },
      { role: 'assistant', content: '```shell\npwd\n```' },
      { role: 'system', content: 'Ran command: pwd\n/tmp' },
      { role: 'assistant', content: 'First turn final reply' },
      ...Array.from({ length: 60 }, (_, i) => [
        { role: 'user', content: `Later request ${i}` },
        { role: 'assistant', content: `Later reply ${i}\n\n${'More detail. '.repeat(60)}` },
      ]).flat(),
    ]);
    openStepInPanel('introduction', 1);
  });
  const panel = page.getByTestId('step-panel');
  await expect(panel.getByText('First turn final reply')).toBeVisible();
  const viewport = page.getByTestId('message-scroll-viewport');
  await viewport.evaluate((el) => {
    el.scrollTop = el.scrollHeight;
  });
  await expect(viewport.locator('[data-message-index="3"]')).toHaveCount(0);
  await panel.getByRole('button', { name: 'Back to conversation' }).click();
  await expect(viewport.locator('[data-message-index="3"]')).toBeInViewport();
});
