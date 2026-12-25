import { describe, it, expect } from '@jest/globals';
import {
  conversations$,
  initConversation,
  setCurrentBranch,
  selectBranch,
  addMessage,
  setMessageStatus,
  removeMessage,
} from '@/stores/conversations';
import type { Message } from '@/types/conversation';

const m = (role: Message['role'], content: string, ts: string): Message => ({
  role,
  content,
  timestamp: ts,
});
const A = m('user', 'A', '2026-01-01T00:00:00Z');
const B = m('assistant', 'B', '2026-01-01T00:00:02Z');
const X = m('assistant', 'X', '2026-01-01T00:00:01Z');

function load(id: string, log: Message[] = [A, B]) {
  conversations$.set(new Map());
  initConversation(id, {
    id,
    name: id,
    log,
    logfile: id,
    workspace: '.',
    branches: { main: [A, B], backup: [A, X] },
  });
}

const contents = (log: Message[] | undefined) => (log ?? []).map((x) => x.content);

describe('branch switching keeps messages added after load (gptme#6148)', () => {
  it('messages exchanged after load survive a peek at a backup branch and back', () => {
    load('c2');
    addMessage('c2', m('user', 'new prompt', '2026-01-01T00:01:00Z'));
    addMessage('c2', m('assistant', 'new reply', '2026-01-01T00:01:05Z'));
    setCurrentBranch('c2', 'backup');
    setCurrentBranch('c2', 'main');
    expect(contents(conversations$.get('c2')!.data.log.get())).toEqual([
      'A',
      'B',
      'new prompt',
      'new reply',
    ]);
  });

  it('a reply streamed while viewing a branch does not rewrite that branch snapshot', () => {
    load('c3');
    setCurrentBranch('c3', 'backup');
    addMessage('c3', m('assistant', 'streamed reply', '2026-01-01T00:00:05Z'));
    expect(contents(conversations$.get('c3')!.data.branches.get()!.backup)).toEqual(['A', 'X']);
  });

  it('a windowed main log keeps the older messages before logOffset', () => {
    load('c4', [B]);
    const conv = conversations$.get('c4')!;
    conv.logOffset.set(1);
    conv.hasMoreBefore.set(true);
    addMessage('c4', m('user', 'new prompt', '2026-01-01T00:01:00Z'));
    setCurrentBranch('c4', 'backup');
    setCurrentBranch('c4', 'main');
    expect(contents(conv.data.log.get())).toEqual(['A', 'B', 'new prompt']);
  });

  it('re-selecting the shown main branch keeps messages added after load', () => {
    load('c5');
    addMessage('c5', m('user', 'new prompt', '2026-01-01T00:01:00Z'));
    selectBranch('c5', 'main');
    expect(contents(conversations$.get('c5')!.data.log.get())).toEqual(['A', 'B', 'new prompt']);
  });

  it('editing a field of a shown branch message does not rewrite the branch snapshot', () => {
    load('c6');
    setCurrentBranch('c6', 'backup');
    conversations$.get('c6')!.data.log[1].content.set('X [INTERRUPTED]');
    expect(contents(conversations$.get('c6')!.data.log.get())).toEqual(['A', 'X [INTERRUPTED]']);
    expect(contents(conversations$.get('c6')!.data.branches.get()!.backup)).toEqual(['A', 'X']);
  });
});

describe('status and removal writers return to main first (gptme#6800)', () => {
  // hasLiveLogWrites() is a proxy for "something may still write to data.log".
  // The writers must not depend on it being complete: a write that lands while
  // a backup is shown would look its row up in the wrong branch and be lost.
  const pending = m('user', 'P', '2026-01-01T00:01:00Z');

  function loadWithBackupShown(id: string) {
    load(id);
    addMessage(id, { ...pending, _status: 'pending' });
    // Settle the turn so the branch switch is allowed, then re-arm a late write.
    setMessageStatus(id, pending.timestamp!, 'sent');
    setCurrentBranch(id, 'backup');
    expect(conversations$.get(id)!.currentBranch.get()).toBe('backup');
  }

  it('setMessageStatus shows main and updates the main row', () => {
    loadWithBackupShown('w1');
    setMessageStatus('w1', pending.timestamp!, 'failed', 'boom');
    const conv = conversations$.get('w1')!;
    expect(conv.currentBranch.get()).toBe('main');
    const row = conv.data.log.get().find((x) => x.timestamp === pending.timestamp);
    expect(row?._status).toBe('failed');
    expect(row?._error).toBe('boom');
  });

  it('removeMessage shows main and removes the main row', () => {
    loadWithBackupShown('w2');
    removeMessage('w2', pending.timestamp!);
    const conv = conversations$.get('w2')!;
    expect(conv.currentBranch.get()).toBe('main');
    expect(contents(conv.data.log.get())).toEqual(['A', 'B']);
  });
});
