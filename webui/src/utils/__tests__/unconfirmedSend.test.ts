import { conversations$, initConversation, updateConversationData } from '@/stores/conversations';
import type { ConversationResponse } from '@/types/api';
import type { Message } from '@/types/conversation';
import { ApiClientError, mergeReconnectSnapshot, SAVED_BUT_UNFINISHED } from '@/utils/api';
import { adoptOwnPrompt, isKnownSaved, isRejectedSend } from '@/utils/unconfirmedSend';

const ID = 'own-prompt';
const old: Message = { role: 'user', content: 'old', timestamp: '2026-12-24T10:00:00Z' };
const own: Message = {
  role: 'user',
  content: 'yes',
  timestamp: '2026-12-24T10:00:05Z',
  _sendId: 'mine',
  _status: 'failed',
  _error: 'Failed to fetch',
  _retry: { persistence: 'unknown', options: {} },
};
const event: Message = { role: 'user', content: 'yes', timestamp: '2026-12-24T10:00:06Z' };
const state = () => conversations$.get(ID)!;

function load(log: Message[]) {
  conversations$.set(new Map());
  initConversation(ID);
  updateConversationData(ID, {
    id: ID,
    name: 'c',
    log,
    logfile: ID,
    branches: {},
    workspace: '.',
    has_more: true,
    before: 40,
  } as ConversationResponse);
}

describe('adoptOwnPrompt', () => {
  it('leaves the same words from another window alone', () => {
    load([old, own]);
    expect(adoptOwnPrompt(ID, event, 'theirs')).toBe(false);
    expect(state().data.log.get()).toEqual([old, own]);
  });

  it.each([
    ['last', [old, own]],
    ['above another failed one', [own, old]],
  ])('marks our own as saved and keeps the place in a long chat (%s)', (_, log) => {
    load(log);
    expect(adoptOwnPrompt(ID, event, 'mine')).toBe(true);
    expect(state().data.log.get()[1]).toMatchObject({
      content: 'yes',
      _error: SAVED_BUT_UNFINISHED,
      _retry: { persistence: 'saved' },
    });
    expect(state().logOffset.get()).toBe(40);
    expect(state().hasMoreBefore.get()).toBe(true);
  });

  it('corrects a row that was given up before the server saved it', () => {
    load([old, { ...own, _retry: { persistence: 'rejected', options: {} } }]);
    expect(adoptOwnPrompt(ID, event, 'mine')).toBe(true);
    expect(state().data.log.get()[1]).toMatchObject({
      _error: SAVED_BUT_UNFINISHED,
      _retry: { persistence: 'saved' },
    });
  });

  it('keeps Retry when the history is read again, though the server has its own time', () => {
    load([old, own]);
    adoptOwnPrompt(ID, event, 'mine');
    const { log } = mergeReconnectSnapshot(state().data.log.get() as Message[], [old, event], {
      generating: false,
      localOffset: 40,
      snapshotOffset: 40,
      snapshotHasMore: true,
      arrivedCount: 0,
    });
    expect(log).toHaveLength(2);
    expect(log[1]).toMatchObject({ _status: 'failed', _retry: { persistence: 'saved' } });
  });
});

describe('isKnownSaved', () => {
  it('knows no row without a timestamp as saved', () => {
    const saved: Message = {
      role: 'user',
      content: 'yes',
      _retry: { persistence: 'saved', options: {} },
    };
    load([old, saved]);
    expect(isKnownSaved(ID, undefined)).toBe(false);
  });
});

describe('isRejectedSend', () => {
  it.each([402, 429])('treats a %i refusal as a definite answer', (status) => {
    expect(isRejectedSend(new ApiClientError('refused', status))).toBe(true);
  });

  it.each([500, 502, 503, 504])('keeps a %i as ambiguous', (status) => {
    expect(isRejectedSend(new ApiClientError('proxy', status))).toBe(false);
  });
});
