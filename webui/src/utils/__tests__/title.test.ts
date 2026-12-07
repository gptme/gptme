import {
  applyWindowTitle,
  formatSessionMarker,
  formatWindowTitle,
  parseSessionMarker,
  resetNativeTitleStateForTests,
  type WindowSessionDescriptor,
} from '../title';

const session: WindowSessionDescriptor = {
  harness: 'gptme',
  sessionId: '2026-12-07-flying-red-fox',
  serverId: 'server_1765000000000_abc1234',
  title: 'Fix the title bar',
};

describe('formatSessionMarker', () => {
  it('encodes harness, full id and server in a fixed, versioned order', () => {
    expect(formatSessionMarker(session)).toBe(
      '[gptme-session:v1 harness=gptme id=2026-12-07-flying-red-fox server=server_1765000000000_abc1234]'
    );
  });

  it('omits server when absent', () => {
    expect(formatSessionMarker({ harness: 'codex', sessionId: 'abc' })).toBe(
      '[gptme-session:v1 harness=codex id=abc]'
    );
  });

  it('escapes delimiters and control characters so the marker stays unambiguous', () => {
    const marker = formatSessionMarker({
      harness: 'claude code',
      sessionId: 'a]b [c=d\ne%f(g)',
    });
    expect(marker).toBe(
      '[gptme-session:v1 harness=claude%20code id=a%5Db%20%5Bc%3Dd%0Ae%25f%28g%29]'
    );
    expect(marker.slice(1, -1)).not.toMatch(/[[\]\n]/);
  });

  it('round-trips through parseSessionMarker, including inside a longer title', () => {
    const tricky: WindowSessionDescriptor = {
      harness: 'claude-code',
      sessionId: 'id with ] and = and \u0007',
      serverId: 'srv 1',
    };
    const title = `gptme ${formatSessionMarker(tricky)} some [bracketed] title`;
    expect(parseSessionMarker(title)).toEqual({
      harness: 'claude-code',
      sessionId: 'id with ] and = and \u0007',
      serverId: 'srv 1',
    });
  });

  it('parses nothing from a title without a marker', () => {
    expect(parseSessionMarker('gptme - [gptme-session:v1] nope')).toBeNull();
    expect(parseSessionMarker('gptme')).toBeNull();
  });
});

describe('formatWindowTitle', () => {
  it('app mode never exposes the session', () => {
    expect(formatWindowTitle('app', session)).toBe('gptme');
    expect(formatWindowTitle('app', null, 'Task: x')).toBe('gptme');
  });

  it('title mode keeps the historical "gptme - <title>" format without a marker', () => {
    expect(formatWindowTitle('title', session)).toBe('gptme - Fix the title bar');
  });

  it('id mode exposes the marker but never the human title', () => {
    const title = formatWindowTitle('id', session);
    expect(title).toBe(`gptme ${formatSessionMarker(session)}`);
    expect(title).not.toContain('Fix the title bar');
  });

  it('title-id mode places the marker before a long human title', () => {
    const long = { ...session, title: 'x'.repeat(500) };
    const title = formatWindowTitle('title-id', long);
    expect(title.startsWith(`gptme ${formatSessionMarker(session)} `)).toBe(true);
    expect(parseSessionMarker(title)?.sessionId).toBe(session.sessionId);
  });

  it('collapses newlines and control characters in titles', () => {
    expect(formatWindowTitle('title', { ...session, title: 'a\nb\t\u0000c' })).toBe(
      'gptme - a b c'
    );
  });

  it('non-session views get no marker in any mode', () => {
    expect(formatWindowTitle('id', null)).toBe('gptme');
    // 'id' mode never shows human-readable labels, even for non-session views.
    expect(formatWindowTitle('id', null, 'Task: private prompt')).toBe('gptme');
    expect(formatWindowTitle('title-id', null, 'Task: deploy')).toBe('gptme - Task: deploy');
  });

  it('a missing title falls back to the marker or the app name', () => {
    const untitled = { ...session, title: undefined };
    expect(formatWindowTitle('title', untitled)).toBe('gptme');
    expect(formatWindowTitle('title-id', untitled)).toBe(`gptme ${formatSessionMarker(session)}`);
  });

  it('distinguishes the same session id on different servers and harnesses', () => {
    const a = formatWindowTitle('id', session);
    const b = formatWindowTitle('id', { ...session, serverId: 'server_other' });
    const c = formatWindowTitle('id', { ...session, harness: 'codex' });
    expect(new Set([a, b, c]).size).toBe(3);
  });
});

describe('applyWindowTitle', () => {
  afterEach(() => {
    delete window.__TAURI_INTERNALS__;
    resetNativeTitleStateForTests();
    jest.restoreAllMocks();
  });

  it('sets only document.title outside Tauri', async () => {
    await applyWindowTitle('gptme - browser');
    expect(document.title).toBe('gptme - browser');
  });

  it('sets the native title through the Tauri window plugin', async () => {
    const invoke = jest.fn().mockResolvedValue(undefined);
    window.__TAURI_INTERNALS__ = { invoke, metadata: { currentWindow: { label: 'main' } } };
    await applyWindowTitle('gptme - native');
    expect(document.title).toBe('gptme - native');
    expect(invoke).toHaveBeenCalledWith('plugin:window|set_title', {
      label: 'main',
      value: 'gptme - native',
    });
  });

  it('a slow earlier native update never wins over a later one', async () => {
    const calls: string[] = [];
    let releaseFirst: () => void = () => {};
    const invoke = jest.fn((_cmd: string, args: { value: string }) => {
      calls.push(args.value);
      if (calls.length === 1) {
        return new Promise<void>((resolve) => {
          releaseFirst = resolve;
        });
      }
      return Promise.resolve();
    });
    window.__TAURI_INTERNALS__ = { invoke };
    const first = applyWindowTitle('first');
    void applyWindowTitle('second');
    void applyWindowTitle('third');
    releaseFirst();
    await first;
    // 'second' was superseded while 'first' was in flight; the last call is 'third'.
    expect(calls).toEqual(['first', 'third']);
    expect(document.title).toBe('third');
  });

  it('native failures do not throw and still update document.title', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    window.__TAURI_INTERNALS__ = { invoke: jest.fn().mockRejectedValue(new Error('denied')) };
    await expect(applyWindowTitle('gptme - failing')).resolves.toBeUndefined();
    expect(document.title).toBe('gptme - failing');
    expect(warn).toHaveBeenCalledTimes(1);
  });
});
