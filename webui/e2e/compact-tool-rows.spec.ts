import { test, expect } from '@playwright/test';

const ts = (n: number) => `2026-01-01T00:00:${String(n).padStart(2, '0')}Z`;
const out = (n: number) => Array.from({ length: n }, (_, i) => `line ${i + 1}`).join('\n');

const log = [
  { role: 'user', content: 'Inspect this turn.', timestamp: ts(0) },
  {
    role: 'assistant',
    content:
      'First I will list files.\n\n@shell(call_a): {"command": "ls -la"}\n\nand count them\n\n@shell(call_b): {"command": "ls | wc -l"}',
    timestamp: ts(1),
  },
  {
    role: 'system',
    content: `Ran command: \`ls -la\`\n\n\`\`\`stdout\n${out(6)}\n\`\`\``,
    call_id: 'call_a',
    timestamp: ts(2),
  },
  {
    role: 'system',
    content: 'Ran command: `ls | wc -l`\n\n```stdout\n6\n```',
    call_id: 'call_b',
    timestamp: ts(3),
  },
  {
    role: 'assistant',
    content: '@shell(call_d): {"command": "echo d"}',
    timestamp: ts(4),
  },
  {
    role: 'system',
    content: 'Ran command: `echo d`\n\n```stdout\nd\n```',
    call_id: 'call_d',
    timestamp: ts(5),
  },
  {
    role: 'assistant',
    content: '@shell(call_e): {"command": "echo e"}',
    timestamp: ts(6),
  },
  {
    role: 'system',
    content: 'Ran command: `echo e`\n\n```stdout\ne\n```',
    call_id: 'call_e',
    timestamp: ts(7),
  },
  {
    role: 'assistant',
    content: '@read(call_c): {"path": "missing.txt"}',
    timestamp: ts(4),
  },
  {
    role: 'system',
    content: 'Ran command: `read missing.txt`\n\n```stderr\ncat: missing.txt: No such file\n```',
    call_id: 'call_c',
    metadata: { tool: 'read', tool_status: 'failed' },
    timestamp: ts(5),
  },
  // A legacy result with nothing to pair on keeps its full card.
  { role: 'assistant', content: '```shell\npwd\n```', timestamp: ts(6) },
  { role: 'system', content: 'Ran command: LEGACY-UNPAIRED-RESULT', timestamp: ts(7) },
  { role: 'assistant', content: 'FINAL REPLY: done.', timestamp: ts(8) },
];

for (const width of [1280, 390]) {
  test(`tool results pair with their call behind one row (${width}px)`, async ({ page }) => {
    // Size first: resizing after load crosses the mobile breakpoint and remounts the
    // demo loader, which can overwrite the fixture at any later moment.
    await page.setViewportSize({ width, height: 900 });
    // By URL: the conversation list is behind the drawer at phone width.
    await page.goto('/chat/introduction?demo=1');
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await page.evaluate(async (fixture) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', fixture);
    }, log);
    await page
      .getByRole('button', { name: /steps?/ })
      .first()
      .click();
    const panel = page.getByTestId('step-panel');
    await expect(panel).toBeVisible();

    // A message with prose or several calls keeps a result row per call.
    const rows = panel.locator('[data-tool-result-row]');
    await expect(rows).toHaveCount(2);
    await expect(rows.nth(0)).toContainText('ls -la');
    await expect(rows.nth(0)).toContainText('6 lines');
    await expect(rows.nth(1)).toContainText('ls | wc -l');
    await expect(rows.nth(1)).toContainText('1 line');

    // Output stays behind the row until asked for; the row is the only trace.
    await expect(rows.nth(0).getByText('Ran command')).toBeHidden();
    await rows.nth(0).locator('summary').first().click();
    await expect(rows.nth(0).getByText('Ran command')).toBeVisible();

    // A lone call with its result is one row; a failed one stays open, and says so.
    const failed = panel.locator('[data-tool-unit="read"]');
    await expect(failed).toHaveCount(1);
    await expect(failed).toContainText('missing.txt');
    await expect(failed).toContainText('failed');
    await expect(failed).toHaveAttribute('aria-expanded', 'true');
    await expect(
      panel.getByText('Ran command').filter({ hasText: 'read missing.txt' })
    ).toBeVisible();

    // Two consecutive shell calls with nothing between them fold into one run,
    // each still one row. The call that has prose around it stays outside.
    const run = panel.locator('[data-tool-run="shell"]');
    await expect(run).toHaveCount(1);
    await expect(run).toContainText('×2');
    await expect(run).toHaveAttribute('aria-expanded', 'false');
    const members = panel.locator('[data-tool-unit="shell"]');
    await expect(members).toHaveCount(2);
    await expect(members.first()).toBeHidden();
    await run.click();
    await expect(run).toHaveAttribute('aria-expanded', 'true');
    await expect(members.first()).toBeVisible();
    await expect(members.first()).toContainText('echo d');
    await expect(members.first()).toContainText('1 line');
    await expect(members.first()).toHaveAttribute('aria-expanded', 'false');
    await members.first().click();
    await expect(panel.getByText('Ran command').filter({ hasText: 'echo d' })).toBeVisible();

    // The result nothing can pair with is not hidden or relabelled.
    await expect(panel.getByText('LEGACY-UNPAIRED-RESULT')).toBeVisible();
    await expect(panel.getByText('FINAL REPLY: done.')).toBeVisible();

    const overflow = await panel
      .getByTestId('turn-details-scroll')
      .evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(overflow).toBeLessThanOrEqual(1);
  });
}

for (const width of [1280, 390]) {
  test(`an expanded turn in the transcript uses the same result rows (${width}px)`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    // By URL: the conversation list is behind the drawer at phone width.
    await page.goto('/chat/introduction?demo=1');
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await page.evaluate(async (fixture) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', fixture);
    }, log);
    // Shift keeps the turn inline instead of sending it to the side panel.
    await page
      .getByRole('button', { name: /steps?/ })
      .first()
      .click({ modifiers: ['Shift'] });
    // The two consecutive single-call shell units fold into one run row; the
    // failed read stays open under its own row; the call with prose around it and
    // the unpaired result are not folded.
    const run = page.locator('[data-tool-fold="run"][data-tool-fold-tool="shell"]');
    await expect(run).toHaveCount(1);
    await expect(run).toContainText('×2');
    await expect(run).toHaveAttribute('aria-expanded', 'false');
    // The folded calls leave no call row of their own behind.
    await expect(
      page.locator('[data-tool-call-summary]').filter({ hasText: 'echo d' })
    ).toHaveCount(0);

    const failed = page.locator('[data-tool-fold="unit"][data-tool-fold-tool="read"]');
    await expect(failed).toContainText('missing.txt');
    await expect(failed).toContainText('failed');
    await expect(failed).toHaveAttribute('aria-expanded', 'true');

    const rows = page.locator('[data-message-index] [data-tool-result-row]');
    await expect(rows.nth(0)).toContainText('ls -la');
    await expect(rows.nth(0)).toContainText('6 lines');
    await expect(page.getByText('LEGACY-UNPAIRED-RESULT')).toBeVisible();

    // Opening the run shows one closed row per call; opening a call shows both
    // its call block and its output.
    await run.click();
    await expect(run).toHaveAttribute('aria-expanded', 'true');
    const units = page.locator('[data-tool-fold="unit"][data-tool-fold-tool="shell"]');
    await expect(units).toHaveCount(2);
    await expect(units.first()).toContainText('echo d');
    await expect(units.first()).toHaveAttribute('aria-expanded', 'false');
    await expect(page.getByText('Ran command').filter({ hasText: 'echo d' })).toHaveCount(0);
    await units.first().click();
    await expect(page.getByText('Ran command').filter({ hasText: 'echo d' })).toBeVisible();
    // Neither the rows nor the opened output (visible now) may push the transcript sideways.
    const overflow = await page
      .locator('[data-message-index]')
      .first()
      .evaluate((el) => {
        let node: HTMLElement | null = el;
        while (node && node.scrollWidth <= node.clientWidth + 1) node = node.parentElement;
        return node ? node.scrollWidth - node.clientWidth : 0;
      });
    expect(overflow).toBeLessThanOrEqual(1);

    await run.click();
    await expect(units).toHaveCount(0);
  });
}

test('a second same-tool call joining a run does not close an opened result', async ({ page }) => {
  const unit = (id: string, cmd: string, n: number) => [
    {
      role: 'assistant',
      content: `@shell(${id}): {"command": "${cmd}"}`,
      timestamp: ts(n),
    },
    {
      role: 'system',
      content: `Ran command: \`${cmd}\`\n\n\`\`\`stdout\nout\n\`\`\``,
      call_id: id,
      metadata: { tool: 'shell' },
      timestamp: ts(n + 1),
    },
  ];
  const head = { role: 'user', content: 'Run two things.', timestamp: ts(0) };
  const install = (fixture: unknown[]) =>
    page.evaluate(async (f) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', f);
    }, fixture);

  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').first().click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await install([head, ...unit('call_a', 'echo a', 1)]);
  await page
    .getByRole('button', { name: /steps?/ })
    .first()
    .click();
  const panel = page.getByTestId('step-panel');
  const first = panel.locator('[data-tool-unit="shell"]').first();
  await expect(first).toContainText('echo a');
  await first.click();
  const output = panel.getByText('Ran command').filter({ hasText: 'echo a' });
  await expect(output).toBeVisible();

  // Appended like a live stream (no log replacement), so mounted rows persist.
  await page.evaluate(
    async (messages) => {
      const { addMessage } = await import('/src/stores/conversations.ts');
      for (const message of messages) addMessage('introduction', message);
    },
    unit('call_b', 'echo b', 3)
  );
  const run = panel.locator('[data-tool-run="shell"]');
  await expect(run).toContainText('×2');
  // The run forms around output being read: it stays open, with that output in view.
  await expect(run).toHaveAttribute('aria-expanded', 'true');
  await expect(output).toBeVisible();
  await run.click();
  await expect(output).toBeHidden();
});

test('a call watched live folds to its row when its result arrives', async ({ page }) => {
  const call = (id: string, cmd: string, n: number) => ({
    role: 'assistant',
    content: `@shell(${id}): {"command": "${cmd}"}`,
    timestamp: ts(n),
  });
  const done = (id: string, cmd: string, n: number) => ({
    role: 'system',
    content: `Ran command: \`${cmd}\`\n\n\`\`\`stdout\nout\n\`\`\``,
    call_id: id,
    metadata: { tool: 'shell' },
    timestamp: ts(n),
  });
  const append = (messages: unknown[]) =>
    page.evaluate(async (ms) => {
      const { addMessage } = await import('/src/stores/conversations.ts');
      for (const message of ms) addMessage('introduction', message);
    }, messages);

  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').first().click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(
    async (f) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', f);
    },
    [
      { role: 'user', content: 'Run two things.', timestamp: ts(0) },
      call('call_a', 'echo a', 1),
      done('call_a', 'echo a', 2),
      call('call_b', 'echo b', 3),
    ]
  );
  await page
    .getByRole('button', { name: /steps?/ })
    .first()
    .click();
  const panel = page.getByTestId('step-panel');
  const units = panel.locator('[data-tool-unit="shell"]');
  await expect(units).toHaveCount(1);
  await expect(units.first()).toHaveAttribute('aria-expanded', 'false');

  // B was on screen as a running call; its result arrives. The unit folds, and the
  // run it forms with A is open because B was shown, with both units closed.
  await append([done('call_b', 'echo b', 4)]);
  const run = panel.locator('[data-tool-run="shell"]');
  await expect(run).toContainText('×2');
  await expect(run).toHaveAttribute('aria-expanded', 'true');
  await expect(units).toHaveCount(2);
  await expect(units.nth(0)).toHaveAttribute('aria-expanded', 'false');
  await expect(units.nth(1)).toHaveAttribute('aria-expanded', 'false');
  await expect(panel.getByText('Ran command')).toHaveCount(2);
  await expect(panel.getByText('Ran command').first()).toBeHidden();
  await expect(panel.getByText('Ran command').nth(1)).toBeHidden();
});

test('a call watched live in an expanded transcript turn keeps its run open when its result arrives', async ({
  page,
}) => {
  const call = (id: string, cmd: string, n: number) => ({
    role: 'assistant',
    content: `@shell(${id}): {"command": "${cmd}"}`,
    timestamp: ts(n),
  });
  const done = (id: string, cmd: string, n: number) => ({
    role: 'system',
    content: `Ran command: \`${cmd}\`\n\n\`\`\`stdout\nout\n\`\`\``,
    call_id: id,
    metadata: { tool: 'shell' },
    timestamp: ts(n),
  });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/chat/introduction?demo=1');
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(
    async (f) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', f);
    },
    [
      { role: 'user', content: 'Run two things.', timestamp: ts(0) },
      call('call_a', 'echo a', 1),
      done('call_a', 'echo a', 2),
      call('call_b', 'echo b', 3),
    ]
  );
  await page
    .getByRole('button', { name: /steps?/ })
    .first()
    .click({ modifiers: ['Shift'] });
  const unitRows = page.locator('[data-tool-fold="unit"][data-tool-fold-tool="shell"]');
  await expect(unitRows).toHaveCount(1);
  // B is on screen as a running call; its result arrives. The run it forms with A
  // stays open because B was shown, with both calls folded to their rows.
  await page.evaluate(
    async (m) => {
      const { addMessage } = await import('/src/stores/conversations.ts');
      addMessage('introduction', m);
    },
    done('call_b', 'echo b', 4)
  );
  const run = page.locator('[data-tool-fold="run"][data-tool-fold-tool="shell"]');
  await expect(run).toContainText('×2');
  await expect(run).toHaveAttribute('aria-expanded', 'true');
  await expect(unitRows).toHaveCount(2);
  await expect(unitRows.nth(0)).toHaveAttribute('aria-expanded', 'false');
  await expect(unitRows.nth(1)).toHaveAttribute('aria-expanded', 'false');
});

for (const width of [1280, 390]) {
  test(`multi-call messages have independent call rows in a mixed run (${width}px)`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/chat/introduction?demo=1');
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await page.evaluate(async () => {
      const { replaceLog, conversations$ } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', [
        { role: 'user', content: 'Run three commands.' },
        {
          role: 'assistant',
          content:
            '@shell(call_a): {"command":"echo FIRST"}\n\n@shell(call_b): {"command":"echo SECOND"}',
        },
        { role: 'system', content: 'FIRST-OUTPUT', call_id: 'call_a' },
        { role: 'system', content: 'SECOND-OUTPUT', call_id: 'call_b' },
        { role: 'assistant', content: '@shell(call_c): {"command":"echo THIRD"}' },
        { role: 'system', content: 'THIRD-OUTPUT', call_id: 'call_c' },
        { role: 'assistant', content: 'Done.' },
      ]);
      conversations$.get('introduction').logOffset.set(10);
    });
    await page
      .getByRole('button', { name: /steps?/ })
      .first()
      .click();
    const panel = page.getByTestId('step-panel');
    const run = panel.locator('[data-tool-run="shell"]');
    await expect(run).toContainText('×3');
    await run.click();
    const units = panel.locator('[data-tool-unit="shell"]');
    await expect(units).toHaveCount(3);
    for (const [i, name] of ['FIRST', 'SECOND', 'THIRD'].entries()) {
      await expect(units.nth(i)).toContainText(`echo ${name}`);
      await expect(units.nth(i)).toHaveAttribute('aria-expanded', 'false');
      await expect(panel.getByText(`${name}-OUTPUT`, { exact: true })).toBeHidden();
      await units.nth(i).click();
      await expect(panel.getByText(`${name}-OUTPUT`, { exact: true })).toBeVisible();
      // Each expanded row shows only its own command and result.
      if (i < 2) {
        await expect(panel.locator('[data-tool-preview="shell"]:visible')).toHaveCount(1);
        await expect(panel.locator('[data-tool-preview="shell"]:visible')).toContainText(
          `echo ${name}`
        );
      } else {
        await expect(panel.locator('[data-tool-call-summary]:visible')).toHaveText('echo THIRD');
      }
      await units.nth(i).click();
    }
    await units.nth(1).click();
    await run.click();
    await expect(panel.getByText('SECOND-OUTPUT', { exact: true })).toBeHidden();
    await run.click();
    await expect(panel.getByText('SECOND-OUTPUT', { exact: true })).toBeVisible();
    await expect(panel.getByText('FIRST-OUTPUT', { exact: true })).toBeHidden();
    await expect(panel.getByText('THIRD-OUTPUT', { exact: true })).toBeHidden();
    expect(
      await panel
        .getByTestId('turn-details-scroll')
        .evaluate((el) => el.scrollWidth - el.clientWidth)
    ).toBeLessThanOrEqual(1);
  });
}

// Unlike LEGACY above, these messages take ResultRow's stable, unpaired path.
test('tagged unpaired results have no extra disclosure control', async ({ page }) => {
  await page.goto('/chat/introduction?demo=1');
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(async () => {
    const { replaceLog } = await import('/src/stores/conversations.ts');
    replaceLog('introduction', [
      { role: 'user', content: 'Inspect unpaired output.' },
      { role: 'assistant', content: '@read(call_a): {"path":"first.txt"}' },
      {
        role: 'system',
        content: 'UNMATCHED-TAGGED-OUTPUT',
        call_id: 'call_missing',
        metadata: { tool: 'read' },
      },
      { role: 'assistant', content: 'Done.' },
    ]);
  });
  await page
    .getByRole('button', { name: /steps?/ })
    .first()
    .click();
  const panel = page.getByTestId('step-panel');
  const output = panel.getByText('UNMATCHED-TAGGED-OUTPUT', { exact: true });
  await expect(output).toBeVisible();
  const wrapper = output.locator('xpath=ancestor::details').last();
  await expect(wrapper).toHaveAttribute('class', 'contents');
  await expect(wrapper).toHaveAttribute('open', '');
  await expect(panel.getByRole('button', { name: 'Details', exact: true })).toHaveCount(0);
  await expect(panel.getByText('Details', { exact: true })).toHaveCount(0);
  // UA-generated summary boxes are absent from layout too, not just DOM text.
  expect(await wrapper.evaluate((el) => el.getBoundingClientRect().height)).toBe(0);
  await expect(panel.locator('[data-tool-result-row]')).toHaveCount(0);
  // `display: contents` has height 0 even while Chromium paints its default
  // "Details" label for a summary-less <details>; an empty hidden summary
  // replaces that label.
  const summary = wrapper.locator(':scope > summary');
  await expect(summary).toHaveCount(1);
  await expect(summary).toBeHidden();
  await expect(summary).toBeEmpty();
});

// An unbroken long command and output line must wrap or scroll inside its own block,
// not widen the Turn details panel or the transcript (Radix's table-sized wrapper
// grows to the widest line).
const LONG = 'x'.repeat(400);
const longLog = [
  { role: 'user', content: 'Inspect long output.', timestamp: ts(0) },
  {
    role: 'assistant',
    content: `@shell(call_l): {"command": "echo ${LONG}"}`,
    timestamp: ts(1),
  },
  {
    role: 'system',
    content: `Ran command: \`echo ${LONG}\`\n\n\`\`\`stdout\n${LONG}\n${out(40)}\n\`\`\``,
    call_id: 'call_l',
    timestamp: ts(2),
  },
  { role: 'assistant', content: 'FINAL REPLY: long.', timestamp: ts(3) },
];

for (const inline of [false, true]) {
  test(`a long unbroken output line stays inside a 390px ${inline ? 'transcript' : 'panel'}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto('/chat/introduction?demo=1');
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await page.evaluate(async (fixture) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', fixture);
    }, longLog);
    await page
      .getByRole('button', { name: /steps?/ })
      .first()
      .click({ modifiers: inline ? ['Shift'] : [] });

    // The single call and its output are one row; open it so the long line is rendered.
    const row = inline
      ? page.locator('[data-tool-fold="unit"][data-tool-fold-tool="shell"]')
      : page.getByTestId('step-panel').locator('[data-tool-unit="shell"]');
    await expect(row).toContainText('41 lines');
    await row.click();
    await expect(page.getByText('Ran command').first()).toBeVisible();

    const overflow = await page
      .locator(inline ? '[data-message-index]' : '[data-testid="turn-details-scroll"]')
      .first()
      .evaluate((el) => {
        let node: HTMLElement | null = el;
        while (node && node.scrollWidth <= node.clientWidth + 1) node = node.parentElement;
        return node ? node.scrollWidth - node.clientWidth : 0;
      });
    expect(overflow).toBeLessThanOrEqual(1);
  });
}
