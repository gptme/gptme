/**
 * Tests for InlineToolConfirmation — gptme/gptme#3440
 *
 * Verifies that the "Accept this turn" button is directly visible (one click, not buried
 * in a dropdown), and that action callbacks fire correctly.
 */
import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { observable } from '@legendapp/state';
import { InlineToolConfirmation } from '../InlineToolConfirmation';
import type { ExecutingTool, PendingTool } from '@/stores/conversations';

function makePendingTool(overrides: Partial<PendingTool['tooluse']> = {}): PendingTool {
  return {
    id: 'tool-1',
    tooluse: {
      tool: 'shell',
      args: [],
      content: 'ls -la',
      ...overrides,
    },
  };
}

function renderConfirmation({
  pendingTool = makePendingTool(),
  onConfirm = jest.fn().mockResolvedValue(undefined),
  onEdit = jest.fn().mockResolvedValue(undefined),
  onSkip = jest.fn().mockResolvedValue(undefined),
  onAuto = jest.fn().mockResolvedValue(undefined),
  onAcceptSession,
  onRemember,
}: {
  pendingTool?: PendingTool | null;
  onConfirm?: jest.Mock;
  onEdit?: jest.Mock;
  onSkip?: jest.Mock;
  onAuto?: jest.Mock;
  onAcceptSession?: jest.Mock;
  onRemember?: jest.Mock;
} = {}) {
  const pendingTool$ = observable<PendingTool | null>(pendingTool);
  const executingTool$ = observable<ExecutingTool | null>(null);
  render(
    <InlineToolConfirmation
      pendingTool$={pendingTool$}
      executingTool$={executingTool$}
      onConfirm={onConfirm}
      onEdit={onEdit}
      onSkip={onSkip}
      onAuto={onAuto}
      onAcceptSession={onAcceptSession}
      onRemember={onRemember}
    />
  );
  return { pendingTool$, executingTool$, onConfirm, onEdit, onSkip, onAuto };
}

describe('InlineToolConfirmation — Accept All UX (gptme#3440)', () => {
  it('renders nothing when pendingTool$ is null', () => {
    renderConfirmation({ pendingTool: null });
    expect(screen.queryByText(/accept this turn/i)).toBeNull();
    expect(screen.queryByText(/execute/i)).toBeNull();
  });

  it.each([{ args: null }, { args: [] as string[] }])(
    'renders content and confirms with args=$args',
    async ({ args }) => {
      const { onConfirm } = renderConfirmation({
        pendingTool: makePendingTool({ args, content: 'regression-content' }),
      });

      expect(screen.getByText('regression-content')).toBeVisible();
      expect(screen.queryByText('Arguments:')).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: /execute/i }));
      await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));
    }
  );

  it('keeps non-empty arguments and content visible', () => {
    renderConfirmation({
      pendingTool: makePendingTool({ args: ['--verbose'], content: 'regression-content' }),
    });

    expect(screen.getByText('Arguments:')).toBeVisible();
    expect(screen.getByText('--verbose')).toBeVisible();
    expect(screen.getByText('regression-content')).toBeVisible();
  });

  it('keeps the confirmation header visible outside the editor and edit payload', async () => {
    const header = 'Memory scope: user — /home/user/memory/preference.md <b>plain text</b>';
    const { onEdit } = renderConfirmation({
      pendingTool: makePendingTool({ confirmation_header: header, content: 'Original preference' }),
    });
    expect(screen.getByText(header)).toBeVisible();
    expect(screen.getByText(header).querySelector('b')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /^edit$/i }));
    expect(screen.getByText(header)).toBeVisible();
    const editor = screen.getByRole('textbox');
    expect(editor).toHaveValue('Original preference');
    expect(editor).not.toContainElement(screen.getByText(header));
    fireEvent.change(editor, { target: { value: 'Edited preference' } });
    fireEvent.click(screen.getByRole('button', { name: /save & execute/i }));
    await waitFor(() => expect(onEdit).toHaveBeenCalledWith('Edited preference'));
  });

  it('shows why the guardrail warns, and nothing when it does not', () => {
    const warning = "Secret path access: shell command references '~/.ssh/id_rsa'.";
    const { pendingTool$ } = renderConfirmation({
      pendingTool: makePendingTool({ guardrail_warning: warning }),
    });
    expect(screen.getByText(`Warning: ${warning}`)).toBeVisible();
    act(() => pendingTool$.set(makePendingTool()));
    expect(screen.queryByText(/^Warning:/)).not.toBeInTheDocument();
  });

  it('shows the tool name in the header', () => {
    renderConfirmation();
    expect(screen.getByText(/shell/i)).toBeInTheDocument();
  });

  it('shows "Accept this turn" as a directly visible button (not buried in dropdown)', () => {
    // The regression: "accept all" was hidden behind a ChevronDown dropdown,
    // requiring 2 clicks. It must now be a first-class visible button.
    renderConfirmation();
    const acceptAllBtn = screen.getByRole('button', { name: /accept this turn/i });
    expect(acceptAllBtn).toBeInTheDocument();
    // It must be visible — not inside a collapsed dropdown
    expect(acceptAllBtn).toBeVisible();
  });

  it('calls onAuto(999999) when "Accept this turn" is clicked', async () => {
    const onAuto = jest.fn().mockResolvedValue(undefined);
    renderConfirmation({ onAuto });

    fireEvent.click(screen.getByRole('button', { name: /accept this turn/i }));

    await waitFor(() => {
      expect(onAuto).toHaveBeenCalledWith(999999);
    });
  });

  it('calls onConfirm when "Execute" is clicked', async () => {
    const onConfirm = jest.fn().mockResolvedValue(undefined);
    renderConfirmation({ onConfirm });

    fireEvent.click(screen.getByRole('button', { name: /execute/i }));

    await waitFor(() => {
      expect(onConfirm).toHaveBeenCalled();
    });
  });

  it('calls onSkip when "Skip" is clicked', async () => {
    const onSkip = jest.fn().mockResolvedValue(undefined);
    renderConfirmation({ onSkip });

    fireEvent.click(screen.getByRole('button', { name: /skip/i }));

    await waitFor(() => {
      expect(onSkip).toHaveBeenCalled();
    });
  });

  it('"Accept this turn" button is absent in edit mode (while editing tool content)', () => {
    renderConfirmation();

    // Switch to edit mode
    fireEvent.click(screen.getByRole('button', { name: /edit/i }));

    // In edit mode the Accept this turn button should disappear (saving & executing has
    // different semantics — accepting all after an edit would be confusing)
    expect(screen.queryByRole('button', { name: /accept this turn/i })).toBeNull();
    // The primary button changes to "Save & Execute"
    expect(screen.getByRole('button', { name: /save & execute/i })).toBeInTheDocument();
  });

  it('calls onEdit with edited content when "Save & Execute" is clicked', async () => {
    const onEdit = jest.fn().mockResolvedValue(undefined);
    renderConfirmation({ onEdit });

    // Enter edit mode
    fireEvent.click(screen.getByRole('button', { name: /edit/i }));

    // Edit the content
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'echo hello' } });

    fireEvent.click(screen.getByRole('button', { name: /save & execute/i }));

    await waitFor(() => {
      expect(onEdit).toHaveBeenCalledWith('echo hello');
    });
  });

  it('shows the hint that Enter key executes the tool', () => {
    renderConfirmation();
    expect(screen.getByText(/press enter to execute/i)).toBeInTheDocument();
  });

  it('prevents duplicate submissions between POST resolve and pendingTool SSE clear', async () => {
    // Regression guard for Greptile P1: "Confirmation lock releases too early".
    // The POST may resolve before the SSE event clears pendingTool. Without the
    // fix, a second click in that window would submit the already-confirmed tool.
    const onAuto = jest.fn().mockResolvedValue(undefined);
    renderConfirmation({ onAuto });

    const acceptAllBtn = screen.getByRole('button', { name: /accept this turn/i });
    fireEvent.click(acceptAllBtn);
    await waitFor(() => expect(onAuto).toHaveBeenCalledTimes(1));

    // Second click before pendingTool clears (SSE hasn't fired yet) — must be ignored
    fireEvent.click(acceptAllBtn);
    expect(onAuto).toHaveBeenCalledTimes(1);
  });

  it('retains the lock when reconnect restores the same pending tool (same id)', async () => {
    // Regression guard for Greptile P1: "Reconnect releases confirmation lock".
    // When SSE reconnects and the backend restores the same pending tool with a
    // fresh object reference, the lock must NOT be released — otherwise a second
    // click can submit the already-confirmed tool before the backend clears it.
    const onConfirm = jest.fn().mockResolvedValue(undefined);
    const { pendingTool$ } = renderConfirmation({ onConfirm });

    fireEvent.click(screen.getByRole('button', { name: /execute/i }));
    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));

    // Simulate reconnect restoring the same tool with a fresh object (same id = 'tool-1')
    act(() => {
      pendingTool$.set(makePendingTool());
    });

    // Lock must NOT be released — buttons still disabled
    expect(screen.getByRole('button', { name: /execute/i })).toBeDisabled();
  });

  it('retains the lock across a transient null after a confirm (gptme#6887)', async () => {
    const onConfirm = jest.fn().mockResolvedValue(undefined);
    const { pendingTool$ } = renderConfirmation({ onConfirm });

    fireEvent.click(screen.getByRole('button', { name: /execute/i }));
    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));

    // A reconnect snapshot clears the card and then restores the same tool.
    act(() => pendingTool$.set(null));
    act(() => pendingTool$.set(makePendingTool()));

    const execute = screen.getByRole('button', { name: /execute/i });
    expect(execute).toBeDisabled();
    fireEvent.click(execute);
    expect(onConfirm).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['with the null', true],
    ['after the null', false],
  ])('releases the lock when the tool starts executing %s (gptme#6887)', async (_, together) => {
    const onConfirm = jest.fn().mockResolvedValue(undefined);
    const { pendingTool$, executingTool$ } = renderConfirmation({ onConfirm });

    fireEvent.click(screen.getByRole('button', { name: /execute/i }));
    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));

    const { id, tooluse } = makePendingTool();
    const start = () => executingTool$.set({ id, tooluse, startedAt: 0, partialOutput: '' });
    act(() => {
      pendingTool$.set(null);
      if (together) start();
    });
    if (!together) act(start);
    act(() => pendingTool$.set(makePendingTool()));

    expect(screen.getByRole('button', { name: /execute/i })).not.toBeDisabled();
  });

  it('releases the lock after 15 s when tool_executing SSE is missed (safety timeout)', async () => {
    // Regression guard for Greptile P1: "Missed SSE leaves controls locked".
    // If the POST succeeds but the tool_executing SSE is lost during a disconnect,
    // the lock must eventually release so the UI doesn't stay frozen indefinitely.
    jest.useFakeTimers();
    try {
      const onConfirm = jest.fn().mockResolvedValue(undefined);
      renderConfirmation({ onConfirm });

      act(() => {
        fireEvent.click(screen.getByRole('button', { name: /execute/i }));
      });

      // Flush the Promise microtask chain so onConfirm's await resolves
      await act(async () => {
        await Promise.resolve();
      });

      expect(onConfirm).toHaveBeenCalledTimes(1);
      // Lock is held — button disabled while waiting for SSE
      expect(screen.getByRole('button', { name: /execute/i })).toBeDisabled();

      // Advance past the 15 s safety timeout (pendingTool never cleared = SSE missed)
      act(() => {
        jest.advanceTimersByTime(15_000);
      });

      // After timeout: action buttons are replaced by a "Confirmed — waiting for server" banner
      // so the UI doesn't appear interactive-but-broken (Greptile P1: "Timeout leaves inert controls").
      expect(screen.queryByRole('button', { name: /execute/i })).not.toBeInTheDocument();
      expect(screen.getByText(/confirmed.*waiting for server/i)).toBeInTheDocument();
    } finally {
      jest.useRealTimers();
    }
  });

  it('shows confirmed banner and blocks re-submission after timeout when SSE was missed (Greptile P1: Timeout leaves inert controls)', async () => {
    // After the 15 s timeout, the action buttons are replaced by a "Confirmed — waiting"
    // banner. This prevents the card from looking interactive when clicks would silently
    // no-op (confirmedToolId guard). No second POST is possible.
    jest.useFakeTimers();
    try {
      const onConfirm = jest.fn().mockResolvedValue(undefined);
      renderConfirmation({ onConfirm });

      act(() => {
        fireEvent.click(screen.getByRole('button', { name: /execute/i }));
      });

      // Flush Promise microtasks so onConfirm's await resolves and the timeout is scheduled
      await act(async () => {
        await Promise.resolve();
      });

      expect(onConfirm).toHaveBeenCalledTimes(1);

      // Advance past the safety timeout (pendingTool never cleared = SSE missed)
      act(() => {
        jest.advanceTimersByTime(15_000);
      });

      // Action buttons replaced by banner — no interactive-but-broken state
      expect(screen.queryByRole('button', { name: /execute/i })).not.toBeInTheDocument();
      expect(screen.getByText(/confirmed.*waiting for server/i)).toBeInTheDocument();

      // No second POST possible — buttons are gone
      expect(onConfirm).toHaveBeenCalledTimes(1);
    } finally {
      jest.useRealTimers();
    }
  });
});

describe('InlineToolConfirmation — server-declared editability (gptme#7261)', () => {
  it('hides Edit for a call the server marks not editable (e.g. gh)', () => {
    renderConfirmation({
      pendingTool: makePendingTool({
        tool: 'gh',
        args: ['repo', 'view', 'acme/prod'],
        content: '',
        editable: false,
      }),
    });

    expect(screen.queryByRole('button', { name: /^edit$/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /execute/i })).toBeEnabled();
  });

  it('keeps Edit for an editable shell call', () => {
    renderConfirmation({ pendingTool: makePendingTool({ editable: true }) });

    expect(screen.getByRole('button', { name: /^edit$/i })).toBeVisible();
  });

  it('keeps Edit when an older server sends no flag', () => {
    renderConfirmation();

    expect(screen.getByRole('button', { name: /^edit$/i })).toBeVisible();
  });
});

describe('InlineToolConfirmation — native kwargs preview', () => {
  const kwargs = { command: 'sleep 8; printf packaged-null-args-ac2e' };

  it('shows the command when args and content are null', () => {
    renderConfirmation({
      pendingTool: makePendingTool({ args: null, content: null, kwargs }),
    });

    expect(document.querySelector('pre')?.textContent).toBe(kwargs.command);
    expect(screen.getByRole('button', { name: 'Copy command' })).toBeVisible();
    expect(screen.getByRole('button', { name: /execute/i })).toBeEnabled();
    expect(screen.queryByRole('button', { name: /^edit$/i })).not.toBeInTheDocument();
  });

  it('prefers markdown content over kwargs when both are present', () => {
    renderConfirmation({
      pendingTool: makePendingTool({ args: null, content: 'regression-content', kwargs }),
    });

    expect(screen.getByText('regression-content')).toBeVisible();
    expect(document.querySelector('pre')?.textContent).toBe('regression-content');
    // The server refuses to edit native (kwargs) calls, so Edit is not offered
    expect(screen.queryByRole('button', { name: /^edit$/i })).not.toBeInTheDocument();
  });

  it('shows the destination path of a native save call', () => {
    renderConfirmation({
      pendingTool: makePendingTool({
        tool: 'save',
        args: null,
        content: 'file body',
        kwargs: { path: '/tmp/elsewhere/notes.txt', content: 'file body' },
      }),
    });

    const label = screen.getByText('Arguments:');
    expect(label).toBeVisible();
    expect(label.parentElement?.textContent).toContain('/tmp/elsewhere/notes.txt');
  });

  it('shows newline and bidi characters in a native path escaped, wrapped in full', () => {
    renderConfirmation({
      pendingTool: makePendingTool({
        tool: 'save',
        args: null,
        content: 'file body',
        kwargs: { path: '/tmp/a\n/etc/\u202epasswd' },
      }),
    });

    const text = screen.getByText('Arguments:').parentElement?.textContent ?? '';
    expect(text).toContain('/tmp/a\\n/etc/\\u{202e}passwd');
    expect(text).not.toContain('\u202e');
    expect(document.querySelector('pre')?.className).toContain('whitespace-pre-wrap');
  });

  it.each(
    [
      [
        'Unicode tags',
        '\u{e0001}\u{e0068}\u{e0069}\u{e007f}',
        '\\u{e0001}\\u{e0068}\\u{e0069}\\u{e007f}',
      ],
      ['variation selectors', '\ufe00\ufe0f', '\\u{fe00}\\u{fe0f}'],
      ['supplementary variation selectors', '\u{e0100}\u{e01ef}', '\\u{e0100}\\u{e01ef}'],
      ['Mongolian vowel separator', '\u180e', '\\u{180e}'],
      ['interlinear annotation marks', '\ufff9\ufffa\ufffb', '\\u{fff9}\\u{fffa}\\u{fffb}'],
      ['combining grapheme joiner', '\u034f', '\\u{34f}'],
    ].flatMap(([name, hidden, escaped]) =>
      ['native', 'positional'].map((source) => ({ name, hidden, escaped, source }))
    )
  )(
    'shows $name visibly in a $source path without altering the pending call',
    ({ hidden, escaped, source }) => {
      const path = `/tmp/notes${hidden}.txt`;
      const { pendingTool$ } = renderConfirmation({
        pendingTool: makePendingTool({
          tool: 'save',
          args: source === 'positional' ? [path] : null,
          content: 'file body',
          ...(source === 'native' ? { kwargs: { path, content: 'file body' } } : {}),
        }),
      });

      const preview = screen.getByText('Arguments:').parentElement?.querySelector('pre');
      expect(preview?.textContent).toBe(`/tmp/notes${escaped}.txt`);
      expect(preview?.textContent).not.toContain(hidden);
      const tooluse = pendingTool$.peek()!.tooluse;
      expect(source === 'native' ? tooluse.kwargs?.path : tooluse.args?.[0]).toBe(path);
    }
  );

  it.each(['native', 'positional'])(
    'distinguishes literal escapes from invisible characters in %s paths',
    (source) => {
      const path = '/tmp/literal\\n\\u{202e}-actual\t\u202e.txt';
      renderConfirmation({
        pendingTool: makePendingTool({
          tool: 'save',
          args: source === 'positional' ? [path] : null,
          content: 'file body',
          ...(source === 'native' ? { kwargs: { path, content: 'file body' } } : {}),
        }),
      });
      const preview = screen.getByText('Arguments:').parentElement?.querySelector('pre');
      expect(preview?.textContent).toBe('/tmp/literal\\\\n\\\\u{202e}-actual\\t\\u{202e}.txt');
    }
  );

  it('shows args, not kwargs.path, when a call carries both', () => {
    renderConfirmation({
      pendingTool: makePendingTool({
        tool: 'save',
        args: ['/tmp/from-args.txt'],
        content: 'file body',
        kwargs: { path: '/tmp/from-kwargs.txt' },
      }),
    });

    const text = screen.getByText('Arguments:').parentElement?.textContent ?? '';
    expect(text).toContain('/tmp/from-args.txt');
    expect(text).not.toContain('from-kwargs');
  });

  it('offers "Accept for this session" only when the host can save the policy', async () => {
    renderConfirmation();
    expect(screen.queryByRole('button', { name: /accept for this session/i })).toBeNull();
  });

  it('calls onAcceptSession (not the transient counter) for "Accept for this session"', async () => {
    const onAcceptSession = jest.fn().mockResolvedValue(undefined);
    const { onAuto } = renderConfirmation({ onAcceptSession });

    fireEvent.click(screen.getByRole('button', { name: /accept for this session/i }));

    await waitFor(() => expect(onAcceptSession).toHaveBeenCalledTimes(1));
    expect(onAuto).not.toHaveBeenCalled();
  });
});

it('does not execute when Enter activates a preview control', () => {
  const { onConfirm } = renderConfirmation();
  fireEvent.keyPress(screen.getByRole('checkbox', { name: 'Wrap lines' }), {
    key: 'Enter',
    charCode: 13,
  });
  fireEvent.keyPress(screen.getByRole('button', { name: 'Copy command' }), {
    key: 'Enter',
    charCode: 13,
  });
  expect(onConfirm).not.toHaveBeenCalled();
});

it.each([
  ['', 1],
  ['wait, not that file', 0],
])('Enter in a composer holding %j approves %i time(s)', async (value, times) => {
  const { onConfirm } = renderConfirmation();
  render(<textarea data-chat-composer="" aria-label="composer" defaultValue={value} />);
  await act(async () => {
    fireEvent.keyPress(screen.getByLabelText('composer'), { key: 'Enter', charCode: 13 });
  });
  expect(onConfirm).toHaveBeenCalledTimes(times);
});

// A held Enter key sends repeated keypress events. The first approves; a repeat
// must not approve the next tool the moment it arrives.
it('a held Enter key approves one tool, not the next one', async () => {
  const pending$ = observable<PendingTool | null>({ ...makePendingTool(), id: 'tool-a' });
  const onConfirm = jest.fn().mockResolvedValue(undefined);
  render(
    <InlineToolConfirmation
      pendingTool$={pending$}
      onConfirm={onConfirm}
      onEdit={jest.fn().mockResolvedValue(undefined)}
      onSkip={jest.fn().mockResolvedValue(undefined)}
      onAuto={jest.fn().mockResolvedValue(undefined)}
    />
  );
  await act(async () => {
    fireEvent.keyPress(document.body, { key: 'Enter', charCode: 13 });
  });
  expect(onConfirm).toHaveBeenCalledTimes(1);

  await act(async () => {
    pending$.set(null);
  });
  await act(async () => {
    pending$.set({ ...makePendingTool(), id: 'tool-b' });
  });
  await act(async () => {
    fireEvent.keyPress(document.body, { key: 'Enter', charCode: 13, repeat: true });
  });
  expect(onConfirm).toHaveBeenCalledTimes(1);

  // Releasing and pressing again approves it.
  await act(async () => {
    fireEvent.keyPress(document.body, { key: 'Enter', charCode: 13 });
  });
  expect(onConfirm).toHaveBeenCalledTimes(2);
});

// gptme/gptme#6166: in split view the window-wide Enter handler approved the
// pending tool in every pane, not only the active one.
it('Enter approves only the tool in the active pane', async () => {
  const confirmActive = jest.fn().mockResolvedValue(undefined);
  const confirmOther = jest.fn().mockResolvedValue(undefined);
  const pane = (id: string, active: boolean, onConfirm: jest.Mock) => (
    <InlineToolConfirmation
      pendingTool$={observable<PendingTool | null>({ ...makePendingTool(), id })}
      onConfirm={onConfirm}
      onEdit={jest.fn().mockResolvedValue(undefined)}
      onSkip={jest.fn().mockResolvedValue(undefined)}
      onAuto={jest.fn().mockResolvedValue(undefined)}
      isActivePane={() => active}
    />
  );
  render(
    <>
      {pane('tool-a', true, confirmActive)}
      {pane('tool-b', false, confirmOther)}
    </>
  );
  await act(async () => {
    fireEvent.keyPress(document.body, { key: 'Enter', code: 'Enter', charCode: 13 });
  });
  expect(confirmActive).toHaveBeenCalledTimes(1);
  expect(confirmOther).not.toHaveBeenCalled();
});

describe('InlineToolConfirmation — re-delivery of the same tool (gptme#6167)', () => {
  const original = 'rm -rf /tmp/project/*';
  const edited = 'rm -rf /tmp/project/build';
  const placeholder = 'Edit the code to be executed...';

  function startEditing() {
    const ctx = renderConfirmation({ pendingTool: makePendingTool({ content: original }) });
    fireEvent.click(screen.getByRole('button', { name: /^Edit$/ }));
    fireEvent.change(screen.getByPlaceholderText(placeholder), { target: { value: edited } });
    return ctx;
  }

  async function expectEditSubmitted(onConfirm: jest.Mock, onEdit: jest.Mock) {
    expect(screen.getByPlaceholderText(placeholder)).toHaveValue(edited);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /Execute/ }));
    });
    expect(onConfirm).not.toHaveBeenCalled();
    expect(onEdit).toHaveBeenCalledWith(edited);
  }

  it('keeps the user edit when reconnect restores the same pending tool', async () => {
    const { pendingTool$, onConfirm, onEdit } = startEditing();
    // onReconnectState / onToolState: setPendingTool(null) then the same tool again.
    act(() => {
      pendingTool$.set(null);
      pendingTool$.set(makePendingTool({ content: original }));
    });
    await expectEditSubmitted(onConfirm, onEdit);
  });

  it('keeps the user edit when the transient null renders before the same tool', async () => {
    const { pendingTool$, onConfirm, onEdit } = startEditing();
    act(() => {
      pendingTool$.set(null);
    });
    act(() => {
      pendingTool$.set(makePendingTool({ content: original }));
    });
    await expectEditSubmitted(onConfirm, onEdit);
  });

  it('does not show the Confirmed banner when a failed Skip leaves the tool pending', async () => {
    // Skip clears pendingTool optimistically (releasing the lock), Skip resolves, and
    // only then does the refresh restore the same tool. Order guard for the sibling
    // test below, where the restore lands before Skip resolves.
    jest.useFakeTimers();
    try {
      let resolveSkip: () => void = () => {};
      const onSkip = jest.fn(
        () =>
          new Promise<void>((resolve) => {
            resolveSkip = resolve;
          })
      );
      const { pendingTool$ } = renderConfirmation({ onSkip });
      act(() => {
        fireEvent.click(screen.getByRole('button', { name: /^Skip$/ }));
      });
      act(() => {
        pendingTool$.set(null);
      });
      await act(async () => {
        resolveSkip();
        await Promise.resolve();
      });
      act(() => {
        pendingTool$.set(makePendingTool());
      });
      act(() => {
        jest.advanceTimersByTime(15_000);
      });
      expect(screen.queryByText(/confirmed.*waiting for server/i)).toBeNull();
      expect(screen.getByRole('button', { name: /Execute/ })).toBeEnabled();
    } finally {
      jest.useRealTimers();
    }
  });

  it('does not show the Confirmed banner when the tool is restored before Skip resolves', async () => {
    // The host's onSkip awaits a refresh that restores the tool before onSkip resolves,
    // so the safety timeout would be armed after the lock was already released.
    jest.useFakeTimers();
    try {
      let resolveSkip: () => void = () => {};
      const onSkip = jest.fn(
        () =>
          new Promise<void>((resolve) => {
            resolveSkip = resolve;
          })
      );
      const { pendingTool$ } = renderConfirmation({ onSkip });
      act(() => {
        fireEvent.click(screen.getByRole('button', { name: /^Skip$/ }));
      });
      act(() => {
        pendingTool$.set(null);
      });
      act(() => {
        pendingTool$.set(makePendingTool());
      });
      await act(async () => {
        resolveSkip();
        await Promise.resolve();
      });
      act(() => {
        jest.advanceTimersByTime(15_000);
      });
      expect(screen.queryByText(/confirmed.*waiting for server/i)).toBeNull();
      expect(screen.getByRole('button', { name: /Execute/ })).toBeEnabled();
    } finally {
      jest.useRealTimers();
    }
  });

  it('still resets the editor when a different tool arrives', () => {
    const { pendingTool$ } = startEditing();
    act(() => {
      pendingTool$.set({ id: 'tool-2', tooluse: { tool: 'shell', args: [], content: 'pwd' } });
    });
    expect(screen.queryByPlaceholderText(placeholder)).toBeNull();
  });
});

describe('InlineToolConfirmation — stale request ownership (gptme#6887)', () => {
  it('a stale rejected request does not release a newer request lock', async () => {
    let rejectFirst: (e: Error) => void = () => {};
    const onSkip = jest.fn(
      () =>
        new Promise<void>((_, reject) => {
          rejectFirst = reject;
        })
    );
    const onConfirm = jest.fn(() => new Promise<void>(() => {}));
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      const { pendingTool$ } = renderConfirmation({ onConfirm, onSkip });
      fireEvent.click(screen.getByRole('button', { name: /Skip/ }));
      // Skip's optimistic null + same-tool restore releases request 1's lock.
      act(() => {
        pendingTool$.set(null);
      });
      act(() => {
        pendingTool$.set(makePendingTool());
      });
      fireEvent.click(screen.getByRole('button', { name: /Execute/ }));
      await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));

      await act(async () => {
        rejectFirst(new Error('stale'));
        await Promise.resolve();
      });

      // Request 2 is still in flight and still owns the lock.
      expect(screen.getByRole('button', { name: /Execute/ })).toBeDisabled();
      fireEvent.click(screen.getByRole('button', { name: /Execute/ }));
      await act(async () => {
        await Promise.resolve();
      });
      expect(onConfirm).toHaveBeenCalledTimes(1);
    } finally {
      errorSpy.mockRestore();
    }
  });

  it('a stale resolved request does not arm the safety timeout for a newer request', async () => {
    jest.useFakeTimers();
    try {
      let resolveFirst: () => void = () => {};
      const onSkip = jest.fn(
        () =>
          new Promise<void>((resolve) => {
            resolveFirst = resolve;
          })
      );
      const onConfirm = jest.fn(() => new Promise<void>(() => {}));
      const { pendingTool$ } = renderConfirmation({ onConfirm, onSkip });
      fireEvent.click(screen.getByRole('button', { name: /Skip/ }));
      // Skip's optimistic null + same-tool restore releases request 1's lock.
      act(() => {
        pendingTool$.set(null);
      });
      act(() => {
        pendingTool$.set(makePendingTool());
      });
      fireEvent.click(screen.getByRole('button', { name: /Execute/ }));
      expect(onConfirm).toHaveBeenCalledTimes(1);

      // Request 1 succeeds late while request 2 is still pending.
      await act(async () => {
        resolveFirst();
        await Promise.resolve();
      });
      act(() => {
        jest.advanceTimersByTime(15_000);
      });

      expect(screen.queryByText(/confirmed.*waiting for server/i)).toBeNull();
      expect(screen.getByRole('button', { name: /Execute/ })).toBeDisabled();
    } finally {
      jest.useRealTimers();
    }
  });
});

describe("InlineToolConfirmation — don't ask again", () => {
  const button = () => screen.queryByRole('button', { name: /don't ask again for `pytest` here/i });

  it('keeps the answer for this very call, once', async () => {
    const onRemember = jest.fn().mockResolvedValue(undefined);
    const { onConfirm } = renderConfirmation({
      onRemember,
      pendingTool: makePendingTool({ content: 'pytest -q', remember: '`pytest`' }),
    });
    fireEvent.click(button()!);
    fireEvent.click(button()!);
    await waitFor(() => expect(onRemember).toHaveBeenCalledWith('tool-1', '`pytest`'));
    expect(onRemember).toHaveBeenCalledTimes(1);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it('is not shown when the server does not offer it', () => {
    renderConfirmation({ onRemember: jest.fn() });
    expect(button()).toBeNull();
  });

  it('says why it could not be kept and lets the user answer again', async () => {
    jest.spyOn(console, 'error').mockImplementation(() => {});
    renderConfirmation({
      onRemember: jest.fn().mockRejectedValue(new Error('disk full')),
      pendingTool: makePendingTool({ remember: '`pytest`' }),
    });
    fireEvent.click(button()!);
    await waitFor(() => expect(button()).toBeEnabled());
    expect(screen.getByRole('alert')).toHaveTextContent('disk full');
  });
});

describe('InlineToolConfirmation — focus after an answer', () => {
  const setup = () => {
    const pendingTool$ = observable<PendingTool | null>(makePendingTool({ remember: '`pytest`' }));
    render(
      <main data-conversation-pane>
        <InlineToolConfirmation
          pendingTool$={pendingTool$}
          onConfirm={jest.fn().mockResolvedValue(undefined)}
          onEdit={jest.fn()}
          onSkip={jest.fn().mockResolvedValue(undefined)}
          onAuto={jest.fn().mockResolvedValue(undefined)}
          onRemember={jest.fn().mockResolvedValue(undefined)}
        />
        <textarea data-chat-composer aria-label="Chat message" />
      </main>
    );
    return userEvent.setup();
  };
  const composer = () => screen.getByRole('textbox', { name: 'Chat message' });

  it.each(['Execute', 'Skip', "Don't ask again for `pytest` here"])(
    'goes to the message field after %s by keyboard',
    async (name) => {
      const user = setup();
      // Tab, not focus(): only a keyboard focus counts.
      while (document.activeElement !== screen.getByRole('button', { name })) await user.tab();
      await user.keyboard('{Enter}');
      expect(composer()).toHaveFocus();
      expect(composer()).toHaveValue('');
    }
  );

  it('goes there after a choice from the menu by keyboard', async () => {
    const user = setup();
    const menu = screen.getByTitle('Auto-confirm multiple tools');
    while (document.activeElement !== menu) await user.tab();
    await user.keyboard('{Enter}');
    await user.keyboard('{Enter}');
    await waitFor(() => expect(composer()).toHaveFocus());
  });
  it('goes there when the mouse opened the menu and the keyboard chose', async () => {
    const user = setup();
    await user.click(screen.getByTitle('Auto-confirm multiple tools'));
    await user.keyboard('{ArrowDown}{Enter}');
    await waitFor(() => expect(composer()).toHaveFocus());
  });

  it('still sends the answer in an engine that has no :focus-visible', async () => {
    const real = Element.prototype.querySelector;
    const spy = jest.spyOn(Element.prototype, 'querySelector').mockImplementation(function (
      this: Element,
      selector: string
    ) {
      if (selector.includes(':focus-visible')) throw new SyntaxError(`'${selector}' is not valid`);
      return real.call(this, selector);
    });
    try {
      const pendingTool$ = observable<PendingTool | null>(makePendingTool());
      const onConfirm = jest.fn().mockResolvedValue(undefined);
      render(
        <main data-conversation-pane>
          <InlineToolConfirmation
            pendingTool$={pendingTool$}
            onConfirm={onConfirm}
            onEdit={jest.fn()}
            onSkip={jest.fn().mockResolvedValue(undefined)}
            onAuto={jest.fn().mockResolvedValue(undefined)}
          />
          <textarea data-chat-composer aria-label="Chat message" />
        </main>
      );
      const user = userEvent.setup();
      while (document.activeElement !== screen.getByRole('button', { name: 'Execute' })) {
        await user.tab();
      }
      await user.keyboard('{Enter}');
      await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1));
      expect(composer()).toHaveFocus();
    } finally {
      spy.mockRestore();
    }
  });
});
