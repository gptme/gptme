import { act, renderHook } from '@testing-library/react';
import { useState } from 'react';
import { serverRegistry$ } from '@/stores/servers';
import { useSteerSubmission } from '@/hooks/useSteerSubmission';
import {
  conversations$,
  initConversation,
  prependLogPage,
  setGenerating,
} from '@/stores/conversations';
import { conversationTurnActions } from '@/utils/conversationTurnActions';
import { ApiClientError, type IApiClient } from '@/utils/api';

jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: jest.fn() }) }));

const lost = new TypeError('Failed to fetch');
const options = {} as never;

// Each test gets its own conversation: unconfirmed steers outlive the store reset.
let chat = 'steer-chat';
let chats = 0;

function arrive(content: string) {
  conversations$
    .get(chat)!
    .data.log.push({ role: 'user', content, timestamp: '2026-12-26T08:00:00Z' });
}

describe('a steer whose answer was lost', () => {
  const steerConversation = jest.fn();
  let steer: ReturnType<typeof conversationTurnActions>['steerMessage'];

  beforeEach(() => {
    jest.spyOn(console, 'error').mockImplementation(() => {});
    steerConversation.mockReset();
    chat = `steer-chat-${++chats}`;
    initConversation(chat);
    steer = conversationTurnActions(
      { baseUrl: 'https://one.test', steerConversation } as unknown as IApiClient,
      chat
    ).steerMessage;
  });

  const ids = () => steerConversation.mock.calls.map((call) => call[2]);

  const renderComposer = () =>
    renderHook(() => {
      const [text, setText] = useState('be brief');
      const [revision] = useState({ current: 0 });
      const { submitSteer } = useSteerSubmission(
        'key',
        setText,
        jest.fn(() => true) as never,
        () => true,
        revision
      );
      return { text, setText, revision, submitSteer };
    });

  it('keeps its id when the same text is sent again', async () => {
    steerConversation.mockRejectedValueOnce(lost).mockResolvedValue(undefined);
    await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
    await expect(steer('be brief')).resolves.toBe(true);
    // Asking for the same thing later is a new message.
    await expect(steer('be brief')).resolves.toBe(true);
    expect(ids()[0]).toBeTruthy();
    expect(ids()[1]).toBe(ids()[0]);
    expect(ids()[2]).not.toBe(ids()[0]);
  });

  it.each([true, false])(
    'only shows a pending steer on retry while a turn is running (running: %s)',
    async (running) => {
      setGenerating(chat, true);
      steerConversation.mockRejectedValueOnce(lost).mockResolvedValueOnce(undefined);
      await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
      setGenerating(chat, running);
      await expect(steer('be brief')).resolves.toBe(true);
      expect(conversations$.get(chat)!.pendingSteers.peek() ?? []).toEqual(
        running ? [{ clientId: ids()[0], content: 'be brief' }] : []
      );
    }
  );

  it('keeps the id of a newer message when an older retry finishes late', async () => {
    let delivered!: () => void;
    steerConversation
      .mockRejectedValueOnce(lost) // A
      .mockReturnValueOnce(new Promise<void>((resolve) => (delivered = resolve))) // A again
      .mockRejectedValueOnce(lost) // B, while A's retry is in flight
      .mockResolvedValue(undefined);
    await expect(steer('A')).rejects.toThrow();
    const retry = steer('A');
    await expect(steer('B')).rejects.toThrow();
    delivered();
    await expect(retry).resolves.toBe(true);
    await steer('B');
    expect(ids()[3]).toBe(ids()[2]);
  });

  it('keeps the id of a newer message when an older retry fails late', async () => {
    let fail!: () => void;
    steerConversation
      .mockRejectedValueOnce(lost) // A
      .mockReturnValueOnce(new Promise<void>((_, reject) => (fail = () => reject(lost)))) // A again
      .mockRejectedValueOnce(lost) // B, while A's retry is in flight
      .mockResolvedValue(undefined);
    await expect(steer('A')).rejects.toThrow();
    const retry = steer('A');
    await expect(steer('B')).rejects.toThrow();
    fail();
    await expect(retry).rejects.toThrow();
    await steer('B');
    expect(ids()[3]).toBe(ids()[2]);
  });

  it('keeps the id of a newer message when a first send fails late', async () => {
    let fail!: () => void;
    steerConversation
      .mockReturnValueOnce(new Promise<void>((_, reject) => (fail = () => reject(lost)))) // A, from another pane
      .mockRejectedValueOnce(lost) // A again, from this pane
      .mockResolvedValue(undefined);
    const first = steer('A');
    await expect(steer('A')).rejects.toThrow();
    fail();
    await expect(first).rejects.toThrow();
    await steer('A');
    expect(ids()[2]).toBe(ids()[1]);
  });

  it('keeps the id of an earlier message when another one is lost after it', async () => {
    steerConversation
      .mockRejectedValueOnce(lost) // A
      .mockRejectedValueOnce(lost) // B
      .mockResolvedValue(undefined);
    await expect(steer('A')).rejects.toThrow();
    await expect(steer('B')).rejects.toThrow();
    await steer('A');
    await steer('B');
    expect(ids()[2]).toBe(ids()[0]);
    expect(ids()[3]).toBe(ids()[1]);
    expect(ids()[0]).not.toBe(ids()[1]);
  });

  it.each([
    { id: 'two', baseUrl: 'https://two.test', authToken: null, late: false },
    { id: 'one', baseUrl: 'https://one.test', authToken: 'other-account', late: false },
    { id: 'one', baseUrl: 'https://one.test', authToken: 'other-account', late: true },
  ])('isolates a lost steer ($baseUrl, late failure: $late)', async (other) => {
    const servers = serverRegistry$.servers.peek();
    const first = { ...servers[0], id: 'one', baseUrl: 'https://one.test', useAuthToken: false };
    const { id, baseUrl, authToken } = other;
    const second = { ...first, id, baseUrl, authToken, useAuthToken: !!authToken };
    const switchTo = (server: typeof first) => {
      serverRegistry$.servers.set([server]);
      if (conversations$.get(chat)!.serverId.peek() !== server.id) initConversation(chat);
      conversations$.get(chat)!.serverId.set(server.id);
    };
    try {
      switchTo(first);
      let fail!: () => void;
      steerConversation
        .mockReturnValueOnce(new Promise<void>((_, reject) => (fail = () => reject(lost))))
        .mockResolvedValue(undefined);
      const original = steer('be brief');
      if (!other.late) {
        fail();
        await expect(original).rejects.toThrow();
      }
      switchTo(second);
      const authHeader = authToken ? `Bearer ${authToken}` : null;
      await conversationTurnActions(
        { baseUrl, authHeader, steerConversation } as unknown as IApiClient,
        chat
      ).steerMessage('be brief');
      await act(async () => arrive('be brief'));
      switchTo(first);
      await act(async () => arrive('another task'));
      if (other.late) {
        fail();
        await expect(original).rejects.toThrow();
      }
      await steer('be brief');
      expect(ids()[1]).not.toBe(ids()[0]);
      expect(ids()[2]).toBe(ids()[0]);
    } finally {
      serverRegistry$.servers.set(servers);
    }
  });

  it('forgets the id when the server says it has not queued it', async () => {
    steerConversation
      .mockRejectedValueOnce(lost)
      .mockRejectedValueOnce(new ApiClientError('no turn', 409))
      .mockResolvedValue(undefined);
    await expect(steer('be brief')).rejects.toThrow();
    await expect(steer('be brief')).resolves.toBe(false);
    await steer('be brief');
    expect(ids()[2]).not.toBe(ids()[0]);
  });

  it('stays in the composer when older history has the same text', async () => {
    steerConversation.mockRejectedValue(lost);
    conversations$.get(chat)!.logOffset.set(1);
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    await act(async () => prependLogPage(chat, [{ role: 'user', content: 'be brief' }], 0, false));
    expect(result.current.text).toBe('be brief');
    await act(async () => arrive('be brief'));
    expect(result.current.text).toBe('');
  });

  it('leaves the composer once the message shows up in the conversation', async () => {
    steerConversation.mockRejectedValue(lost);
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    expect(result.current.text).toBe('be brief');
    await act(async () => arrive('something else'));
    expect(result.current.text).toBe('be brief');
    await act(async () => arrive('be brief'));
    expect(result.current.text).toBe('');
  });

  it('leaves the composer if the message arrived before the request failed', async () => {
    steerConversation.mockImplementation(async () => {
      arrive('be brief');
      throw lost;
    });
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    expect(result.current.text).toBe('');
  });

  it('leaves the composer of another pane when a retry is answered', async () => {
    steerConversation.mockRejectedValueOnce(lost).mockResolvedValue(undefined);
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    expect(result.current.text).toBe('be brief');
    // The same text sent again from a second pane is answered.
    await act(async () => {
      await steer('be brief');
    });
    expect(result.current.text).toBe('');
  });

  it('still clears the first pane when a retry from another pane also loses its answer', async () => {
    steerConversation.mockRejectedValue(lost);
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    // A second caller sends the same text again and loses the answer too.
    await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
    expect(ids()[1]).toBe(ids()[0]);
    expect(result.current.text).toBe('be brief');
    // The message arrives: the first pane is told, not only the retry.
    await act(async () => arrive('be brief'));
    expect(result.current.text).toBe('');
    // Its retry identity is gone, so asking again is a new message.
    await expect(steer('be brief')).rejects.toThrow();
    expect(ids()[2]).not.toBe(ids()[0]);
  });

  it('forgets the replacement id when an earlier retry is the one answered', async () => {
    let answer: () => void = () => {};
    steerConversation
      .mockRejectedValueOnce(lost) // the original send
      .mockReturnValueOnce(new Promise<void>((resolve) => (answer = resolve))) // retry 1, slow
      .mockRejectedValueOnce(lost) // retry 2 fails and replaces the entry
      .mockResolvedValue(undefined);
    await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
    const slow = steer('be brief');
    await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
    await act(async () => {
      answer();
      await slow;
    });
    // The server has the message; asking again is a new one.
    await expect(steer('be brief')).resolves.toBe(true);
    expect(ids()[3]).not.toBe(ids()[0]);
  });

  it('does not settle a newer message with the same text when an old retry is answered', async () => {
    let answer: () => void = () => {};
    steerConversation
      .mockRejectedValueOnce(lost) // the original send
      .mockReturnValueOnce(new Promise<void>((resolve) => (answer = resolve))) // retry, slow
      .mockRejectedValueOnce(lost) // the same text typed again once it had arrived
      .mockResolvedValue(undefined);
    await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
    const slow = steer('be brief');
    await act(async () => arrive('be brief'));
    await expect(steer('be brief')).rejects.toThrow('Failed to fetch');
    expect(ids()[2]).not.toBe(ids()[0]);
    await act(async () => {
      answer();
      await slow;
    });
    // The new message is still unconfirmed, so sending it again keeps its id.
    await expect(steer('be brief')).resolves.toBe(true);
    expect(ids()[3]).toBe(ids()[2]);
  });

  it('matches a lost steer by ID when another sender uses the same text', async () => {
    steerConversation.mockRejectedValueOnce(lost);
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    const log = conversations$.get(chat)!.data.log;
    const saved = (id: string) => {
      log.push({ role: 'user', content: 'be brief', metadata: { client_id: id } });
    };
    await act(async () => saved('someone-else'));
    expect(result.current.text).toBe('be brief');
    await act(async () => saved(ids()[0]));
    expect(result.current.text).toBe('');
  });

  it('keeps a lost steer when a log reset restores an older copy', async () => {
    steerConversation.mockRejectedValueOnce(lost).mockResolvedValue(undefined);
    arrive('be brief');
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    initConversation(chat);
    await act(async () => arrive('be brief'));
    expect(result.current.text).toBe('be brief');
    await act(async () => {
      await steer('be brief');
    });
    expect(ids()[1]).toBe(ids()[0]);
  });

  it('does not attach a failed queued confirmation to a new draft', async () => {
    steerConversation
      .mockRejectedValueOnce(lost)
      .mockRejectedValueOnce(lost)
      .mockResolvedValue(undefined);
    await expect(steer('be brief')).rejects.toThrow();
    await act(async () => arrive('be brief'));
    await expect(steer('be brief', ids()[0])).rejects.toThrow('Failed to fetch');
    await steer('be brief');
    expect(ids()[1]).toBe(ids()[0]);
    expect(ids()[2]).not.toBe(ids()[0]);
  });

  it('resolves a queued ID without taking over a newer steer with the same text', async () => {
    steerConversation
      .mockRejectedValueOnce(lost)
      .mockRejectedValueOnce(lost)
      .mockResolvedValue(undefined);
    await expect(steer('be brief')).rejects.toThrow();
    await act(async () => arrive('be brief'));
    await expect(steer('be brief')).rejects.toThrow();
    await expect(steer('be brief', ids()[0])).resolves.toBe(true);
    expect(conversations$.get(chat)!.pendingSteers.peek() ?? []).toEqual([]);
    await steer('be brief');
    expect(ids()[0]).not.toBe(ids()[1]);
    expect(ids().slice(2)).toEqual(ids().slice(0, 2));
  });

  it('stops waiting for a message that never got to the server', async () => {
    jest.useFakeTimers();
    try {
      steerConversation.mockRejectedValue(lost);
      const { result } = renderComposer();
      await act(() => result.current.submitSteer('be brief', options, steer));
      act(() => {
        jest.advanceTimersByTime(31 * 60_000);
      });
      await act(async () => arrive('be brief'));
      expect(result.current.text).toBe('be brief');
      await expect(steer('be brief')).rejects.toThrow();
      expect(ids()[1]).not.toBe(ids()[0]);
    } finally {
      jest.useRealTimers();
    }
  });

  it('keeps its id past the wait while the turn is still running', async () => {
    jest.useFakeTimers();
    try {
      steerConversation.mockRejectedValueOnce(lost).mockResolvedValue(undefined);
      setGenerating(chat, true);
      await expect(steer('be brief')).rejects.toThrow();
      act(() => {
        jest.advanceTimersByTime(95 * 60_000);
      });
      await expect(steer('be brief')).resolves.toBe(true);
      expect(ids()[1]).toBe(ids()[0]);
      // The turn is over and the answer came: the next one is a new message.
      setGenerating(chat, false);
      await expect(steer('be brief')).resolves.toBe(true);
      expect(ids()[2]).not.toBe(ids()[0]);
    } finally {
      jest.useRealTimers();
    }
  });

  it('does not erase what was typed since', async () => {
    steerConversation.mockRejectedValue(lost);
    const { result } = renderComposer();
    await act(() => result.current.submitSteer('be brief', options, steer));
    act(() => {
      result.current.revision.current++;
      result.current.setText('be brief, and kind');
    });
    await act(async () => arrive('be brief'));
    expect(result.current.text).toBe('be brief, and kind');
  });
});
