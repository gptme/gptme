import { test, expect, type Locator } from '@playwright/test';

const direction = (locator: Locator) => locator.evaluate((el) => getComputedStyle(el).direction);

const reply = [
  '<thinking>أفكر في الأمر.</thinking> حسنا، سأفعل.',
  'افتح الملف notes.txt ثم شغل الأمر.',
  '`list.md` هذا هو الملف:',
  'https://example.com هو الموقع',
  '$x$ هو عدد الملفات',
  '- حليب\n- خبز\n  - خبز أسمر',
  '> اقتباس قصير',
  '| الاسم | العدد |\n|---|---|\n| حليب | 2 |',
  'Das ist ein deutscher Satz.',
  '```sh\nls -la\necho one\necho two\n```',
].join('\n\n');

test('right-to-left text runs from right to left, code and other text do not', async ({
  page,
}, testInfo) => {
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(async (content) => {
    const { replaceLog } = await import('/src/stores/conversations.ts');
    replaceLog('introduction', [
      { role: 'assistant', content },
      { role: 'user', content: 'https://example.com هو الموقع' },
    ]);
  }, reply);

  const message = page.locator('[data-message-index="0"] .prose');
  const german = message.getByText('Das ist ein deutscher Satz.');
  await expect(german).toBeVisible();
  expect(await direction(german)).toBe('ltr');
  for (const text of ['افتح الملف', 'هذا هو الملف', 'هو الموقع', 'هو عدد', 'اقتباس قصير']) {
    expect(await direction(message.getByText(text)), text).toBe('rtl');
  }
  // The label "Thinking" is Latin, the reasoning and the answer after it are not.
  await message.getByText('Thinking').click();
  expect(await direction(message.getByText('أفكر في الأمر'))).toBe('rtl');
  expect(await direction(message.locator('p', { hasText: 'سأفعل' }))).toBe('rtl');
  // The first column is on the right.
  const cells = message.locator('th');
  expect((await cells.nth(0).boundingBox())!.x).toBeGreaterThan(
    (await cells.nth(1).boundingBox())!.x
  );
  // The bullets are on the right, also in the nested list.
  expect(await direction(message.locator('li').first())).toBe('rtl');
  expect(await direction(message.locator('li li'))).toBe('rtl');
  for (const code of ['pre', 'p > code']) {
    expect(await direction(message.locator(code).first()), code).toBe('ltr');
  }
  const typed = page.locator('[data-message-index="1"]').getByText('هو الموقع');
  expect(await direction(typed), 'a typed message').toBe('rtl');
  const table = (await message.locator('table').boundingBox())!;
  const paragraph = (await german.boundingBox())!;
  expect(table.x + table.width).toBeCloseTo(paragraph.x + paragraph.width, 0);
  await page.screenshot({ path: testInfo.outputPath('right-to-left.png') });

  // Demo conversations have fixed names, so only check that titles follow their text.
  await expect(page.getByTestId('conversation-title-bar-name')).toHaveAttribute('dir', 'auto');
  await expect(page.getByTestId('conversation-title').first()).toHaveAttribute('dir', 'auto');
});
