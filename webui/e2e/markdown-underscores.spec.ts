import { test, expect } from '@playwright/test';

const reported =
  'what can you read in it about the related concepts/issues? weird, isee goldfish.search_memory etc (10+ more) in the “Functions” right-side panel in gptme-webui';

test('chat preserves intraword underscores on load, streaming completion and history remount', async ({
  page,
}, testInfo) => {
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(async (content) => {
    const { replaceLog } = await import('/src/stores/conversations.ts');
    replaceLog('introduction', [{ role: 'user', content }]);
  }, reported);

  const prompt = page.locator('[data-message-index="0"] .prose');
  await expect(prompt).toHaveText(reported);
  await expect(prompt.locator('em, i, strong')).toHaveCount(0);

  await page.evaluate(async () => {
    const { addMessage } = await import('/src/stores/conversations.ts');
    addMessage('introduction', {
      role: 'assistant',
      content: 'goldfish.search',
      isComplete: false,
    });
  });
  for (const chunk of ['_', 'memory and foo_', 'bar_baz. _Real emphasis_ and `code_span`.']) {
    await page.evaluate(async (chunk) => {
      const { conversations$ } = await import('/src/stores/conversations.ts');
      const message$ = conversations$.get('introduction').data.log[1];
      message$.content.set(message$.content.peek() + chunk);
    }, chunk);
  }
  await page.evaluate(async () => {
    const { conversations$ } = await import('/src/stores/conversations.ts');
    conversations$.get('introduction').data.log[1].isComplete.set(true);
  });
  const reply = page.locator('[data-message-index="1"] .prose');
  await expect(reply).toHaveText(
    'goldfish.search_memory and foo_bar_baz. Real emphasis and code_span.'
  );
  await expect(reply.locator('em')).toHaveText('Real emphasis');
  await expect(reply.locator('code')).toHaveText('code_span');
  await page.screenshot({ path: testInfo.outputPath('completed-underscores.png') });

  // An opener that never closes is shown literally once the message completes.
  await page.evaluate(async () => {
    const { addMessage } = await import('/src/stores/conversations.ts');
    addMessage('introduction', { role: 'assistant', content: 'call _private', isComplete: false });
  });
  const unpaired = page.locator('[data-message-index="2"] .prose');
  // Provisionally italic while streaming (the last character is parser lookahead).
  await expect(unpaired.locator('em')).toHaveText(/^privat/);
  await page.evaluate(async () => {
    const { conversations$ } = await import('/src/stores/conversations.ts');
    const message$ = conversations$.get('introduction').data.log[2];
    message$.content.set('call _private and [_hidden](https://example.com) then _stop_');
    message$.isComplete.set(true);
  });
  await expect(unpaired).toHaveText('call _private and _hidden then stop');
  await expect(unpaired.locator('em')).toHaveText('stop');
  await expect(unpaired.locator('a')).toHaveAttribute('href', 'https://example.com');
  await page.screenshot({ path: testInfo.outputPath('unpaired-underscores.png') });

  // Replace from serialized history: this increments the log revision and
  // remounts ChatMessage with completed messages and a fresh parser.
  await page.evaluate(async () => {
    const { conversations$, replaceLog } = await import('/src/stores/conversations.ts');
    const log = JSON.parse(JSON.stringify(conversations$.get('introduction').data.log.peek()));
    replaceLog('introduction', log);
  });
  await expect(prompt).toHaveText(reported);
  await expect(prompt.locator('em, i, strong')).toHaveCount(0);
  await expect(reply.locator('em')).toHaveText('Real emphasis');
  await expect(unpaired).toHaveText('call _private and _hidden then stop');
});
