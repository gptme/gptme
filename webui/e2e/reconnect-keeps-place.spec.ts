import { test, expect, type Page } from '@playwright/test';

// After a gap in the event stream the whole history replaces the last page of it.
// Somebody who reads further up must still see the same message at the same height.

interface Scenario {
  /** Sentences per message; 'mixed' varies them, 'steps' adds folded tool calls. */
  size: number | 'mixed' | 'steps';
  /** Index of the first message in the log that arrives. */
  logOffset: number;
  /** How far the reader is above the end, in pixels. */
  up: number;
  /** What happens in the moment the log is replaced. */
  meanwhile?: 'wheel' | 'streaming';
}

async function replaceWhileReading(page: Page, scenario: Scenario) {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();

  return page.evaluate(async ({ size, logOffset, up, meanwhile }) => {
    const { replaceLogWindow, addMessage, setGenerating, conversations$ } =
      await import('/src/stores/conversations.ts');
    const viewport = document.querySelector('[data-testid="message-scroll-viewport"]')!;
    const frames = async (count: number) => {
      for (let i = 0; i < count; i++) {
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }
    };
    // The first message in view, and how far it is from the top of the view.
    const place = () => {
      const top = viewport.getBoundingClientRect().top;
      for (const row of viewport.querySelectorAll<HTMLElement>('[data-message-index]')) {
        const rect = row.getBoundingClientRect();
        if (rect.bottom > top) {
          return { message: row.dataset.messageIndex, y: Math.round(rect.top - top) };
        }
      }
      return null;
    };
    const timestamp = '2026-01-01T00:00:00Z';
    const log = Array.from({ length: meanwhile === 'streaming' ? 86 : 85 }, (_, i) => {
      const sentences = typeof size === 'number' ? size : (i * 7) % 40;
      const text = `Message ${i}. ${'We talked about the budget. '.repeat(sentences)}`;
      if (size === 'steps' && i % 5 !== 0) {
        return i % 5 === 4
          ? { role: 'assistant' as const, content: text, timestamp }
          : i % 5 === 2
            ? { role: 'system' as const, content: `Ran command: \`ls ${i}\``, timestamp }
            : { role: 'assistant' as const, content: `\`\`\`shell\nls ${i}\n\`\`\``, timestamp };
      }
      const role = i % (size === 'steps' ? 5 : 2) ? ('assistant' as const) : ('user' as const);
      return { role, content: text, timestamp };
    });
    replaceLogWindow('introduction', log.slice(35), 35, true);
    await frames(40);
    for (let left = up; left > 0; left -= 400) {
      viewport.scrollTop -= Math.min(left, 400);
      await frames(5);
    }
    if (meanwhile === 'streaming') setGenerating('introduction', true);
    await frames(20);
    const before = place();
    replaceLogWindow('introduction', log.slice(logOffset), logOffset, logOffset > 0);
    if (meanwhile === 'wheel') {
      await frames(2);
      viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -300, bubbles: true }));
      viewport.scrollTop -= 300;
    } else if (meanwhile === 'streaming') {
      // The reply goes on while the rows of the new log are being measured.
      const reply = conversations$.get('introduction')!.data.log[85 - logOffset].content;
      for (let i = 0; i < 20; i++) {
        reply.set((text) => `${text} And on.`);
        await Promise.resolve();
        reply.set((text) => `${text} And on.`);
        await frames(1);
      }
      setGenerating('introduction', false);
    }
    await frames(40);
    const after = place();
    // A message that arrives later must not pull the reader to the end either.
    addMessage('introduction', { role: 'user', content: 'One more.', timestamp });
    await frames(20);
    return { before, after, later: place() };
  }, scenario);
}

for (const [size, name] of [
  [20, 'long'],
  [0, 'short'],
  ['mixed', 'mixed'],
  ['steps', 'folded steps and'],
] as const) {
  for (const [logOffset, replacement] of [
    [0, 'the whole history'],
    [20, 'a longer page'],
    [35, 'the same page'],
  ] as const) {
    for (const up of [100, 1600]) {
      test(
        `a reader ${up}px above the end keeps their place: ${name} messages, ${replacement}`,
        { tag: '@dev-only' },
        async ({ page }) => {
          const { before, after, later } = await replaceWhileReading(page, { size, logOffset, up });
          expect(before).not.toBeNull();
          expect(after).toEqual(before);
          expect(later).toEqual(before);
        }
      );
    }
  }
}

for (const up of [100, 300, 1600]) {
  test(
    `a reader ${up}px above the end keeps their place while a reply streams in`,
    { tag: '@dev-only' },
    async ({ page }) => {
      const { before, after, later } = await replaceWhileReading(page, {
        size: 20,
        logOffset: 0,
        up,
        meanwhile: 'streaming',
      });
      expect(after).toEqual(before);
      expect(later).toEqual(before);
    }
  );
}

test(
  'a reader who scrolls on right after the replacement is not held back',
  { tag: '@dev-only' },
  async ({ page }) => {
    const { before, after } = await replaceWhileReading(page, {
      size: 20,
      logOffset: 0,
      up: 1600,
      meanwhile: 'wheel',
    });
    expect(Number(after!.message)).toBeLessThan(Number(before!.message));
    expect(Number(after!.message)).toBeGreaterThan(Number(before!.message) - 5);
  }
);
