import { describe, it, expect, beforeEach } from '@jest/globals';
import {
  conversations$,
  initConversation,
  updateConversationData,
  replaceLog,
  prependLogPage,
  setCurrentBranch,
  addMessage,
  setConnected,
  setConnectionStatus,
  toAbsoluteIndex,
  toLocalIndex,
} from '../conversations';
import type { ConversationResponse } from '@/types/api';
import type { Message } from '@/types/conversation';

function makeResponse(overrides: Partial<ConversationResponse> = {}): ConversationResponse {
  return {
    id: 'test-conv',
    name: 'Test',
    log: [],
    logfile: 'test-conv',
    branches: {},
    workspace: '/workspace',
    ...overrides,
  };
}

function msg(role: Message['role'], content = ''): Message {
  return { role, content };
}

describe('index translation helpers', () => {
  it('toAbsoluteIndex adds offset to local index', () => {
    expect(toAbsoluteIndex(150, 0)).toBe(150);
    expect(toAbsoluteIndex(150, 5)).toBe(155);
    expect(toAbsoluteIndex(0, 3)).toBe(3);
  });

  it('toLocalIndex subtracts offset from absolute index', () => {
    expect(toLocalIndex(150, 150)).toBe(0);
    expect(toLocalIndex(150, 155)).toBe(5);
    expect(toLocalIndex(0, 3)).toBe(3);
  });

  it('round-trips: toLocalIndex(offset, toAbsoluteIndex(offset, local)) === local', () => {
    const offset = 42;
    for (const local of [0, 1, 10, 99]) {
      expect(toLocalIndex(offset, toAbsoluteIndex(offset, local))).toBe(local);
    }
  });
});

describe('updateConversationData window metadata', () => {
  const id = 'test-conv';

  beforeEach(() => {
    initConversation(id);
  });

  it('sets logOffset=0 and hasMoreBefore=false for full-log response', () => {
    const data = makeResponse({ log: [msg('user', 'hi'), msg('assistant', 'hello')] });
    updateConversationData(id, data);

    const conv = conversations$.get(id);
    expect(conv?.logOffset.get()).toBe(0);
    expect(conv?.hasMoreBefore.get()).toBe(false);
    expect(conv?.isWindowHydrated.get()).toBe(true);
  });

  it('extracts logOffset from "before" cursor when has_more=true', () => {
    // Server returns has_more=true, before=150 (start of the window).
    // log[0] is at absolute index 150.
    const data = makeResponse({
      log: [msg('user', 'page start')],
      has_more: true,
      before: 150,
      total_messages: 200,
    });
    updateConversationData(id, data);

    const conv = conversations$.get(id);
    expect(conv?.logOffset.get()).toBe(150);
    expect(conv?.hasMoreBefore.get()).toBe(true);
    expect(conv?.isWindowHydrated.get()).toBe(true);
  });

  it('sets logOffset=0 when has_more=false (no cursor needed)', () => {
    const data = makeResponse({
      log: [msg('user', 'first message')],
      has_more: false,
      total_messages: 1,
    });
    updateConversationData(id, data);

    const conv = conversations$.get(id);
    expect(conv?.logOffset.get()).toBe(0);
    expect(conv?.hasMoreBefore.get()).toBe(false);
  });

  it('marks conversation as hydrated after update', () => {
    initConversation(id); // isWindowHydrated starts false for placeholder
    expect(conversations$.get(id)?.isWindowHydrated.get()).toBe(false);

    updateConversationData(id, makeResponse());
    expect(conversations$.get(id)?.isWindowHydrated.get()).toBe(true);
  });

  it('increments logRevision for same-size full-log replacements', () => {
    const first = makeResponse({ log: [msg('user', 'first')] });
    const replacement = makeResponse({ log: [msg('assistant', 'replacement')] });

    updateConversationData(id, first);
    const revision = conversations$.get(id)?.logRevision.get();
    updateConversationData(id, replacement);

    expect(conversations$.get(id)?.logRevision.get()).toBe((revision ?? 0) + 1);
  });
});

describe('replaceLog window metadata reset', () => {
  const id = 'test-conv-2';

  beforeEach(() => {
    initConversation(id);
    // Simulate a windowed state (e.g., after paginated open)
    updateConversationData(id, makeResponse({ has_more: true, before: 100, total_messages: 200 }));
  });

  it('resets logOffset and hasMoreBefore to full-log defaults after server mutation', () => {
    const fullLog = [msg('user', 'hi'), msg('assistant', 'hello')];
    const revision = conversations$.get(id)?.logRevision.get();
    replaceLog(id, fullLog);

    const conv = conversations$.get(id);
    expect(conv?.logOffset.get()).toBe(0);
    expect(conv?.hasMoreBefore.get()).toBe(false);
    expect(conv?.isWindowHydrated.get()).toBe(true);
    expect(conv?.logRevision.get()).toBe((revision ?? 0) + 1);
  });
});

describe('prependLogPage', () => {
  const id = 'test-conv-3';

  beforeEach(() => {
    initConversation(id);
    // Start with last 50 messages loaded (logOffset=150, total=200)
    const currentPage = [msg('user', 'page 2')];
    updateConversationData(
      id,
      makeResponse({ log: currentPage, has_more: true, before: 150, total_messages: 200 })
    );
  });

  it('prepends older messages and updates logOffset', () => {
    const olderPage = [msg('system', 'old message')];
    const olderOffset = 100; // absolute index of olderPage[0]
    prependLogPage(id, olderPage, olderOffset, true);

    const conv = conversations$.get(id);
    const log = conv?.data.log.get();
    expect(log?.length).toBe(2); // 1 older + 1 current
    expect(log?.[0].role).toBe('system'); // older first
    expect(log?.[1].role).toBe('user'); // current second
    expect(conv?.logOffset.get()).toBe(100);
    expect(conv?.hasMoreBefore.get()).toBe(true);
  });

  it('sets hasMoreBefore=false when prepending the first page', () => {
    const firstPage = [msg('system', 'very first message')];
    prependLogPage(id, firstPage, 0, false);

    const conv = conversations$.get(id);
    expect(conv?.logOffset.get()).toBe(0);
    expect(conv?.hasMoreBefore.get()).toBe(false);
  });
});

describe('setCurrentBranch window metadata reset', () => {
  const id = 'test-conv-4';

  beforeEach(() => {
    // Initialize with windowed state and a branch available
    const mainLog = [msg('user', 'hi'), msg('assistant', 'hello')];
    const altLog = [msg('user', 'alt start'), msg('assistant', 'alt reply')];
    initConversation(id, {
      id,
      name: 'Test',
      log: mainLog,
      logfile: id,
      branches: { main: mainLog, alt: altLog },
      workspace: '/workspace',
    });
    // Simulate windowed state: logOffset=100, hasMoreBefore=true
    conversations$.get(id)?.logOffset.set(100);
    conversations$.get(id)?.hasMoreBefore.set(true);
  });

  it('resets window metadata when switching branches', () => {
    const revision = conversations$.get(id)?.logRevision.get();
    setCurrentBranch(id, 'alt');

    const conv = conversations$.get(id);
    expect(conv?.currentBranch.get()).toBe('alt');
    // Branch logs are always full logs — window must be reset to avoid stale offset
    expect(conv?.logOffset.get()).toBe(0);
    expect(conv?.hasMoreBefore.get()).toBe(false);
    expect(conv?.isWindowHydrated.get()).toBe(true);
    expect(conv?.logRevision.get()).toBe((revision ?? 0) + 1);
  });

  it('does not switch to a non-existent branch', () => {
    setCurrentBranch(id, 'nonexistent');

    const conv = conversations$.get(id);
    // Branch unchanged, window metadata unchanged
    expect(conv?.currentBranch.get()).toBe('main');
    expect(conv?.logOffset.get()).toBe(100); // still the windowed offset
  });
});

describe('branch snapshots stay in sync with live messages', () => {
  const m = (role: Message['role'], content: string, ts: string): Message => ({
    role,
    content,
    timestamp: ts,
  });
  const A = m('user', 'A', '2026-01-01T00:00:00Z');
  const B = m('assistant', 'B', '2026-01-01T00:00:02Z');
  const X = m('assistant', 'X', '2026-01-01T00:00:01Z');

  function load(id: string) {
    conversations$.set(new Map());
    initConversation(id, {
      id,
      name: id,
      log: [A, B],
      logfile: id,
      workspace: '.',
      branches: { main: [A, B], backup: [A, X] },
    });
  }

  it('keeps messages sent after load when peeking at a backup branch and returning', () => {
    load('c2');
    addMessage('c2', m('user', 'new prompt', '2026-01-01T00:01:00Z'));
    addMessage('c2', m('assistant', 'new reply', '2026-01-01T00:01:05Z'));

    setCurrentBranch('c2', 'backup');
    setCurrentBranch('c2', 'main');

    expect(
      conversations$
        .get('c2')!
        .data.log.get()
        .map((x) => x.content)
    ).toEqual(['A', 'B', 'new prompt', 'new reply']);
  });

  it('does not rewrite the viewed branch snapshot when a reply streams in', () => {
    load('c3');
    setCurrentBranch('c3', 'backup');
    addMessage('c3', m('assistant', 'streamed reply', '2026-01-01T00:00:05Z'));

    expect(
      conversations$
        .get('c3')!
        .data.branches.get()!
        .backup.map((x) => x.content)
    ).toEqual(['A', 'X']);
    // The server wrote the streamed reply to main, so main advances in the
    // background even while the user is looking at another branch.
    expect(
      conversations$
        .get('c3')!
        .data.branches.get()!
        .main.map((x) => x.content)
    ).toEqual(['A', 'B', 'streamed reply']);
  });
});

describe('connection status transitions', () => {
  const id = 'test-conv';

  beforeEach(() => {
    initConversation(id);
  });

  it('starts in idle, not disconnected (so the banner never flashes on open)', () => {
    const conv = conversations$.get(id);
    expect(conv?.connectionStatus.get()).toBe('idle');
    expect(conv?.isConnected.get()).toBe(false);
  });

  it('setConnected(true) marks the stream connected', () => {
    setConnected(id, true);
    const conv = conversations$.get(id);
    expect(conv?.connectionStatus.get()).toBe('connected');
    expect(conv?.isConnected.get()).toBe(true);
  });

  it('setConnected(false) is an intentional teardown → idle, not disconnected', () => {
    setConnected(id, true);
    setConnected(id, false);
    const conv = conversations$.get(id);
    // A background eviction / page-unload teardown must not surface as a failure.
    expect(conv?.connectionStatus.get()).toBe('idle');
    expect(conv?.isConnected.get()).toBe(false);
  });

  it('setConnectionStatus reports a genuine disconnect with its error', () => {
    setConnectionStatus(id, 'disconnected', { error: 'stream failed after 5 retries' });
    const conv = conversations$.get(id);
    expect(conv?.connectionStatus.get()).toBe('disconnected');
    expect(conv?.isConnected.get()).toBe(false);
    expect(conv?.connectionError.get()).toBe('stream failed after 5 retries');
  });

  it('setConnectionStatus tracks reconnecting attempts', () => {
    setConnectionStatus(id, 'reconnecting', { attempt: 2, maxAttempts: 5, retryInMs: 1000 });
    const conv = conversations$.get(id);
    expect(conv?.connectionStatus.get()).toBe('reconnecting');
    expect(conv?.reconnectAttempt.get()).toBe(2);
    expect(conv?.reconnectMaxAttempts.get()).toBe(5);
  });
});
