import { observable } from '@legendapp/state';
import { act, render, renderHook, screen, fireEvent, waitFor } from '@testing-library/react';
import { InlineElicitation } from '@/components/InlineElicitation';
import { useApi } from '@/contexts/ApiContext';
import { EmbeddedContextProvider } from '@/contexts/EmbeddedContext';
import { getClientForServer } from '@/stores/serverClients';
import { getActiveServer, serverRegistry$ } from '@/stores/servers';
import {
  conversations$,
  initConversation,
  replaceLog,
  setConnectionStatus,
  type PendingElicitation,
} from '@/stores/conversations';
import { useConversation } from '../useConversation';
import { HOST_ANALYTICS_EVENT, type HostAnalyticsDetail } from '@/lib/hostAnalytics';
import { ApiClient, ApiClientError, type ToolConfirmResult } from '@/utils/api';
import type { Message, GenerationRetry } from '@/types/conversation';
import { request } from 'node:http';
import { readFileSync, writeFileSync } from 'node:fs';

jest.mock('@/contexts/ApiContext', () => ({
  useApi: jest.fn(),
}));

jest.mock('@/stores/serverClients', () => ({
  getClientForServer: jest.fn(),
}));

const mockToast = jest.fn();

jest.mock('@/components/ui/use-toast', () => ({
  useToast: () => ({ toast: mockToast }),
}));

jest.mock('@/utils/audio', () => ({
  playChime: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn().mockResolvedValue(undefined),
}));

describe('useConversation', () => {
  const mockedUseApi = useApi as jest.MockedFunction<typeof useApi>;
  const mockedGetClientForServer = getClientForServer as jest.MockedFunction<
    typeof getClientForServer
  >;
  const subscribeToEvents = jest.fn().mockResolvedValue(undefined);
  const step = jest.fn().mockResolvedValue(undefined);
  const sendMessageApi = jest.fn().mockResolvedValue(undefined);
  const interruptGenerationApi = jest.fn().mockResolvedValue(undefined);
  const editMessageApi = jest.fn();
  const rerunTools = jest.fn().mockResolvedValue(undefined);
  const confirmed: ToolConfirmResult = {
    alreadyHandled: false,
    continuationStarted: true,
    pendingTools: [],
  };
  const duplicate: ToolConfirmResult = {
    ...confirmed,
    alreadyHandled: true,
    continuationStarted: false,
  };
  const confirmToolApi = jest.fn().mockResolvedValue(confirmed);
  const respondToElicitationApi = jest.fn().mockResolvedValue(undefined);
  const closeEventStream = jest.fn();
  const getChatConfig = jest.fn().mockResolvedValue(null);
  let eventHandlers:
    | {
        onConnected?: () => void;
        onToolState?: (state: {
          generating: boolean;
          pendingTools: ToolConfirmResult['pendingTools'];
          executingTools?: string[];
        }) => void;
        onReconnectState?: (state: {
          generating: boolean;
          latestUserTimestamp?: string;
          reconnectAttempt?: number;
          resumed?: boolean;
          executingTools?: string[];
          pendingTools: {
            tool_id: string;
            tooluse: { tool: string; content: string };
            auto_confirm: boolean;
          }[];
          pendingElicitations?: { id: string; type: string; prompt: string; options?: string[] }[];
        }) => void;
        onMessageStart?: () => void;
        onGenerationRetry?: (info: GenerationRetry) => void;
        onToken?: (token: string) => void;
        onMessageComplete?: (message: Message) => void;
        onMessageAdded?: (message: Message, sendId?: string) => void;
        onStepComplete?: () => void;
        onConversationEdited?: (data: {
          index: number;
          truncated: boolean;
          log: Message[];
          branches: Record<string, Message[]>;
        }) => void;
        onToolPending?: (
          id: string,
          tooluse: any,
          auto: boolean,
          approvalSource?: 'turn' | 'session_policy' | null
        ) => void;
        onToolExecuting?: (id: string) => void;
        onToolOutput?: (id: string, output: string) => void;
        onElicitPending?: (elicitation: PendingElicitation) => void;
        onInterrupted?: () => void;
        onToolComplete?: (id: string, duration: number, success: boolean) => void;
        onError?: (error: string, message?: Message) => void;
      }
    | undefined;
  // A pooled client is a stable object for a server's lifetime (the pool keys
  // clients on the auth header); the mock must return the same object so the
  // hook's client-generation check is stable across renders.
  let primaryClient: Record<string, unknown>;

  const makeClient = (subscribeImpl: jest.Mock) => ({
    baseUrl: getActiveServer()!.baseUrl,
    subscribeToEvents: subscribeImpl,
    step,
    sendMessage: sendMessageApi,
    interruptGeneration: interruptGenerationApi,
    editMessage: editMessageApi,
    rerunTools,
    confirmTool: confirmToolApi,
    respondToElicitation: respondToElicitationApi,
    closeEventStream,
    refreshEventState: jest.fn(),
    getConversation: jest.fn(),
    reconcileLateUploadOrder: jest.fn().mockResolvedValue(undefined),
    resyncLogAfterReconnect: jest.fn().mockResolvedValue(undefined),
    getChatConfig,
    retryConversationCreation: jest.fn(() => false),
    waitForConversationCreation: jest.fn().mockResolvedValue(undefined),
  });

  beforeEach(() => {
    mockedGetClientForServer.mockReset().mockReturnValue(null);
    conversations$.set(new Map());
    subscribeToEvents.mockImplementation((_conversationId, handlers) => {
      eventHandlers = handlers;
      return Promise.resolve();
    });
    step.mockReset().mockResolvedValue(undefined);
    sendMessageApi.mockReset().mockResolvedValue(undefined);
    interruptGenerationApi.mockReset().mockResolvedValue(undefined);
    editMessageApi.mockReset().mockResolvedValue({ log: [], branches: {} });
    rerunTools.mockReset().mockResolvedValue(undefined);
    confirmToolApi.mockReset().mockResolvedValue(confirmed);
    respondToElicitationApi.mockReset().mockResolvedValue(undefined);
    closeEventStream.mockClear();
    getChatConfig.mockReset().mockResolvedValue(null);

    initConversation(
      'chat-placeholder',
      {
        id: 'chat-placeholder',
        name: 'New conversation',
        log: [
          {
            role: 'user',
            content: 'What is gptme?',
            timestamp: '2026-06-07T00:00:00.000Z',
          },
        ],
        logfile: 'chat-placeholder',
        branches: {},
        workspace: '.',
      },
      { needsInitialStep: true, initialStepStream: false }
    );

    primaryClient = makeClient(subscribeToEvents);
    mockedUseApi.mockReturnValue({
      getClient: () => primaryClient,
      isConnected$: observable(true),
    } as any);
  });

  afterEach(() => {
    eventHandlers = undefined;
    jest.clearAllMocks();
  });

  it('keeps the turn busy when a steer follows the final reply before its fallback timer', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    jest.useFakeTimers();
    try {
      act(() => eventHandlers!.onMessageStart!());
      act(() => eventHandlers!.onMessageComplete!({ role: 'assistant', content: 'First reply' }));
      act(() =>
        eventHandlers!.onMessageAdded!({
          role: 'user',
          content: 'One more thing',
          timestamp: '2026-12-07T12:00:00Z',
        })
      );
      act(() => jest.advanceTimersByTime(200));
      expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(true);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each(['Steered prompt', '  Steered prompt\n'])(
    'attributes a refused automatic continuation to the delivered steer %j and retries it',
    async (submitted) => {
      conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
      primaryClient.steerConversation = jest.fn().mockResolvedValue(undefined);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      await act(async () => {
        await result.current.sendMessage({ message: 'Original prompt' });
        await result.current.steerMessage(submitted);
        eventHandlers!.onMessageAdded!({
          role: 'user',
          content: 'Steered prompt',
          timestamp: 'steered-ts',
        });
        eventHandlers!.onMessageStart!();
        eventHandlers!.onError!('Error code: 401 - Unauthorized');
      });
      const log = conversations$.get('chat-placeholder')!.data.log.get();
      const steered = log.find((message) => message.content === 'Steered prompt')!;
      expect(steered._status).toBe('failed');
      expect(steered._retry?.persistence).toBe('saved');
      expect(log.find((message) => message.content === 'Original prompt')?._status).toBe('sent');
      await act(async () => result.current.retryMessage(steered));
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(step).toHaveBeenCalledTimes(2);
    }
  );

  it.each(['event', 'message'])(
    'keeps a pending steer when a different %s ID arrives with the same text',
    async (source) => {
      const chat = conversations$.get('chat-placeholder')!;
      chat.needsInitialStep.set(false);
      primaryClient.steerConversation = jest.fn(async (_, content, id) => {
        const other: Message = { role: 'user', content, timestamp: '2026-12-07T12:00:00Z' };
        if (source === 'message') other.metadata = { client_id: 'other' };
        const original = chat.generationPrompt.peek();
        eventHandlers!.onMessageAdded!(other, source === 'event' ? 'other' : undefined);
        expect(chat.pendingSteers.peek()).toHaveLength(1);
        expect(chat.generationPrompt.peek()).toBe(original);
        expect(other._retry).toBeUndefined();
        expect(chat.data.log.peek().at(-1)?.metadata?.client_id).toBe('other');

        const own: Message = {
          role: 'user',
          content,
          timestamp: '2026-12-07T12:00:01Z',
          metadata: { client_id: id },
        };
        eventHandlers!.onMessageAdded!(own);
        expect(chat.pendingSteers.peek()).toEqual([]);
        expect(chat.generationPrompt.peek()).toBe(own.timestamp);
        expect(own._retry?.persistence).toBe('saved');
      });
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      await act(async () => {
        await expect(result.current.steerMessage('use tabs')).resolves.toBe(true);
      });
    }
  );

  it('keeps adjacent steers with distinct IDs but ignores a replay', async () => {
    const chat = conversations$.get('chat-placeholder')!;
    chat.needsInitialStep.set(false);
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const post = (id: string) =>
      eventHandlers!.onMessageAdded!({
        role: 'user',
        content: 'use tabs',
        timestamp: '2026-12-07T12:00:00Z',
        metadata: { client_id: id },
      });
    act(() => {
      post('first');
      post('second');
      post('second');
    });
    const ids = chat.data.log.peek().map((row) => row.metadata?.client_id);
    expect(ids.slice(-2)).toEqual(['first', 'second']);
  });

  it.each([401, 403])('keeps an HTTP %s steer rejection retryable', async (status) => {
    primaryClient.steerConversation = jest
      .fn()
      .mockRejectedValue(new ApiClientError('Unauthorized', status));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await expect(result.current.steerMessage('use the other file')).resolves.toBe(false);
    });
    expect(conversations$.get('chat-placeholder')!.pendingSteers.get()).toEqual([]);
  });

  it('leaves auto-confirm scheduling to the server and clears pending on execution', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => {
      eventHandlers!.onToolPending!('auto-tool', { tool: 'shell', content: 'echo ok' }, true);
    });
    expect(confirmToolApi).not.toHaveBeenCalled();
    act(() => eventHandlers!.onToolExecuting!('auto-tool'));
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
    expect(conversations$.get('chat-placeholder')!.executingTool.get()?.id).toBe('auto-tool');
  });

  it.each(['onToolState', 'onReconnectState'] as const)(
    '%s restores auto tools without an approval card and finds a later manual approval',
    async (handler) => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const state$ = conversations$.get('chat-placeholder')!;
      const auto = {
        tool_id: 'auto',
        tooluse: { tool: 'shell', args: [], content: 'echo ok' },
        auto_confirm: true,
      };
      act(() => eventHandlers![handler]!({ generating: true, pendingTools: [auto] }));
      expect(state$.pendingTool.get()).toBeNull();
      expect(state$.isGenerating.get()).toBe(true);
      expect(state$.announcedTools.get()?.map((tool) => tool.id)).toEqual(['auto']);
      act(() => eventHandlers!.onToolExecuting!('auto'));
      expect(state$.executingTool.get()?.id).toBe('auto');
      act(() => eventHandlers!.onToolComplete!('auto', 20, true));
      const manual = { ...auto, tool_id: 'manual', auto_confirm: false };
      act(() => eventHandlers![handler]!({ generating: true, pendingTools: [auto, manual] }));
      expect(state$.pendingTool.get()?.id).toBe('manual');
      expect(state$.isGenerating.get()).toBe(false);
      expect(confirmToolApi).not.toHaveBeenCalled();
    }
  );

  it('holds an elicit request until answered, then sends the response', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const elicitation = { id: 'el-1', type: 'choice', prompt: 'Pick', options: ['a', 'b'] };
    act(() => eventHandlers!.onElicitPending!(elicitation));
    expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toEqual(elicitation);
    await act(async () => {
      await result.current.respondToElicitation({ action: 'accept', value: 'a' });
    });
    expect(respondToElicitationApi).toHaveBeenCalledWith('chat-placeholder', 'el-1', {
      action: 'accept',
      value: 'a',
    });
    expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toBeNull();
  });

  it('ignores a second answer while one is in flight (split-pane guard)', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() =>
      eventHandlers!.onElicitPending!({
        id: 'el-guard',
        type: 'choice',
        prompt: 'Pick',
        options: ['a', 'b'],
      })
    );
    let release!: () => void;
    respondToElicitationApi.mockImplementationOnce(
      () => new Promise<void>((done) => (release = done))
    );
    let first!: Promise<void>;
    act(() => {
      first = result.current.respondToElicitation({ action: 'accept', value: 'a' });
    });
    // The flag lives in the store, so a second pane reading the same
    // conversation sees the in-flight answer and must not POST again.
    expect(conversations$.get('chat-placeholder')!.elicitationSubmitting.get()).toBe(true);
    await act(async () => {
      await result.current.respondToElicitation({ action: 'accept', value: 'b' });
    });
    expect(respondToElicitationApi).toHaveBeenCalledTimes(1);
    await act(async () => {
      release();
      await first;
    });
    expect(conversations$.get('chat-placeholder')!.elicitationSubmitting.get()).toBe(false);
  });

  it.each([false, true])(
    'keeps the new question locked when an older answer settles (success=%s)',
    async (succeeds) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onElicitPending!({ id: 'old', type: 'text', prompt: 'Old?' }));
      let resolveOld!: () => void;
      let rejectOld!: (error: Error) => void;
      let resolveNew!: () => void;
      respondToElicitationApi
        .mockImplementationOnce(
          () =>
            new Promise<void>((resolve, reject) => {
              resolveOld = resolve;
              rejectOld = reject;
            })
        )
        .mockImplementationOnce(() => new Promise<void>((resolve) => (resolveNew = resolve)));
      let oldAnswer!: Promise<void>;
      let newAnswer!: Promise<void>;
      act(() => {
        oldAnswer = result.current.respondToElicitation({ action: 'accept', value: 'old' });
      });
      act(() => eventHandlers!.onElicitPending!({ id: 'new', type: 'text', prompt: 'New?' }));
      act(() => {
        newAnswer = result.current.respondToElicitation({ action: 'accept', value: 'new' });
      });
      expect(respondToElicitationApi).toHaveBeenCalledTimes(2);
      await act(async () => {
        if (succeeds) resolveOld();
        else rejectOld(new Error('late failure'));
        await oldAnswer;
      });
      // The old request must not unlock the new question in either pane.
      expect(conversations$.get('chat-placeholder')!.elicitationSubmitting.get()).toBe(true);
      await act(async () => {
        await result.current.respondToElicitation({ action: 'accept', value: 'duplicate' });
      });
      expect(respondToElicitationApi).toHaveBeenCalledTimes(2);
      await act(async () => {
        resolveNew();
        await newAnswer;
      });
      expect(conversations$.get('chat-placeholder')!.elicitationSubmitting.get()).toBe(false);
      expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toBeNull();
    }
  );

  it('restores the elicit request when the response fails', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const elicitation = { id: 'el-2', type: 'text', prompt: 'Name?' };
    act(() => eventHandlers!.onElicitPending!(elicitation));
    respondToElicitationApi.mockRejectedValueOnce(new Error('offline'));
    jest.spyOn(console, 'error').mockImplementation(() => {});
    await act(async () => {
      await expect(
        result.current.respondToElicitation({ action: 'accept', value: 'x' })
      ).rejects.toThrow('offline');
    });
    expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toEqual(elicitation);
  });

  it.each(
    ['new question', 'interrupt', 'local stop', 'generation', 'tool', 'error'].flatMap((event) =>
      [false, true].map((succeeds) => ({ event, succeeds }))
    )
  )(
    'does not overwrite $event when an older elicit response settles (success=$succeeds)',
    async ({ event, succeeds }) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onElicitPending!({ id: 'old', type: 'text', prompt: 'Old?' }));
      let reject!: (reason: Error) => void;
      let resolve!: () => void;
      respondToElicitationApi.mockImplementationOnce(
        () =>
          new Promise<void>((done, fail) => {
            resolve = done;
            reject = fail;
          })
      );
      let response!: Promise<void>;
      act(() => {
        response = result.current.respondToElicitation({ action: 'accept', value: 'x' });
      });
      act(() => {
        if (event === 'new question') {
          eventHandlers!.onElicitPending!({ id: 'new', type: 'text', prompt: 'New?' });
        } else if (event === 'interrupt') eventHandlers!.onInterrupted!();
        else if (event === 'local stop') void result.current.interruptGeneration();
        else if (event === 'generation') eventHandlers!.onMessageStart!();
        else if (event === 'tool') eventHandlers!.onToolExecuting!('next-tool');
        else eventHandlers!.onError!('stopped');
      });
      const state = conversations$.get('chat-placeholder')!.peek();
      const expectedPending = state.pendingElicitation ? { ...state.pendingElicitation } : null;
      const expectedGenerating = state.isGenerating;
      await act(async () => {
        if (succeeds) resolve();
        else reject(new Error('late failure'));
        await response.catch(() => {});
      });
      expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toEqual(
        expectedPending
      );
      expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(expectedGenerating);
    }
  );

  it.each(['text', 'multi_choice', 'form'])(
    'preserves the entered %s answer when a send fails, then retries it',
    async (type) => {
      function Question() {
        const { conversation$, respondToElicitation } = useConversation('chat-placeholder');
        return (
          <InlineElicitation
            pendingElicitation$={conversation$.pendingElicitation}
            onRespond={respondToElicitation}
          />
        );
      }
      render(<Question />);
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() =>
        eventHandlers!.onElicitPending!({
          id: 'retry',
          type,
          prompt: 'Details',
          options: ['alpha', 'beta'],
          fields: [{ name: 'name', prompt: 'Name', type: 'text' }],
        })
      );
      if (type === 'multi_choice') fireEvent.click(screen.getByLabelText('beta'));
      else fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Bob' } });
      respondToElicitationApi.mockRejectedValueOnce(new Error('offline'));
      fireEvent.click(screen.getByText('Submit'));
      await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Try again'));
      if (type === 'multi_choice')
        expect((screen.getByLabelText('beta') as HTMLInputElement).checked).toBe(true);
      else expect((screen.getByRole('textbox') as HTMLInputElement).value).toBe('Bob');
      fireEvent.click(screen.getByText('Submit'));
      await waitFor(() => expect(respondToElicitationApi).toHaveBeenCalledTimes(2));
      expect(respondToElicitationApi.mock.calls[1]).toEqual(respondToElicitationApi.mock.calls[0]);
      await waitFor(() => expect(screen.queryByTestId('inline-elicitation')).toBeNull());
    }
  );

  it('starts the reply over when a cut-off one is asked again', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const reply = () => conversations$.get('chat-placeholder')!.data.log.get().at(-1);
    act(() => eventHandlers!.onMessageStart!());
    act(() => eventHandlers!.onToken!('Day 1: Al'));
    act(() =>
      eventHandlers!.onGenerationRetry!({ attempt: 1, maxAttempts: 11, delay: 1, reason: 'Lost' })
    );
    expect(reply()?.content).toBe('');
    act(() => eventHandlers!.onToken!('Day 1: Belém'));
    expect(reply()?.content).toBe('Day 1: Belém');
  });

  it('ignores a retry notice that arrives after Stop', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const retry = { attempt: 1, maxAttempts: 11, delay: 4, reason: 'Error code: 500' };
    const notice = () => conversations$.get('chat-placeholder')!.generationRetry.get();
    act(() => eventHandlers!.onMessageStart!());
    act(() => eventHandlers!.onGenerationRetry!(retry));
    expect(notice()).toEqual(retry);

    await act(async () => {
      await result.current.interruptGeneration();
    });
    act(() => eventHandlers!.onGenerationRetry!(retry));

    expect(notice()).toBeFalsy();
  });

  it('clears a pending elicit request on interrupt', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onElicitPending!({ id: 'el-3', type: 'text', prompt: 'Q' }));
    act(() => eventHandlers!.onInterrupted!());
    expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toBeNull();
  });

  it('fetches full history when the reconnect cursor cannot be replayed', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const resync = primaryClient.resyncLogAfterReconnect as jest.Mock;
    const snapshot = { generating: false, pendingTools: [], resumed: false };
    act(() => eventHandlers!.onReconnectState!(snapshot));
    expect(resync).not.toHaveBeenCalled();

    act(() =>
      eventHandlers!.onReconnectState!({ ...snapshot, resumed: true, reconnectAttempt: 1 })
    );
    expect(resync).toHaveBeenLastCalledWith('chat-placeholder');

    act(() => eventHandlers!.onReconnectState!({ ...snapshot, reconnectAttempt: 1 }));
    expect(resync).toHaveBeenCalledWith('chat-placeholder', { full: true });
  });

  it('restores an unanswered elicit request from the reconnect snapshot', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const older = { id: 'el-old', type: 'text', prompt: 'Older' };
    const latest = { id: 'el-new', type: 'choice', prompt: 'Pick', options: ['a', 'b'] };
    act(() =>
      eventHandlers!.onReconnectState!({
        generating: true,
        pendingTools: [],
        pendingElicitations: [older, latest],
      })
    );
    const conversation = conversations$.get('chat-placeholder')!;
    expect(conversation.pendingElicitation.get()).toEqual(latest);
    expect(conversation.isGenerating.get()).toBe(false);

    // Same request again: keep it (and its revision) so an in-flight answer stays valid.
    const revision = conversation.elicitationRevision.get();
    act(() =>
      eventHandlers!.onReconnectState!({
        generating: false,
        pendingTools: [],
        pendingElicitations: [latest],
      })
    );
    expect(conversation.elicitationRevision.get()).toBe(revision);

    // Answered elsewhere during the outage.
    act(() =>
      eventHandlers!.onReconnectState!({
        generating: true,
        pendingTools: [],
        pendingElicitations: [],
      })
    );
    expect(conversation.pendingElicitation.get()).toBeNull();
  });

  it.each([false, true])(
    'keeps an in-flight answer valid after snapshot-then-live delivery (success=%s)',
    async (succeeds) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const elicitation = { id: 'replayed', type: 'text', prompt: 'Name?' };
      act(() =>
        eventHandlers!.onReconnectState!({
          generating: true,
          pendingTools: [],
          pendingElicitations: [elicitation],
        })
      );
      let resolve!: () => void;
      let reject!: (error: Error) => void;
      respondToElicitationApi.mockImplementationOnce(
        () =>
          new Promise<void>((done, fail) => {
            resolve = done;
            reject = fail;
          })
      );
      let response!: Promise<void>;
      act(() => {
        response = result.current.respondToElicitation({ action: 'accept', value: 'Bob' });
      });
      const conversation = conversations$.get('chat-placeholder')!;
      const revision = conversation.elicitationRevision.get();
      act(() => eventHandlers!.onElicitPending!(elicitation));
      expect(conversation.elicitationRevision.get()).toBe(revision);
      expect(conversation.isGenerating.get()).toBe(true);
      await act(async () => {
        if (succeeds) {
          resolve();
          await response;
        } else {
          reject(new Error('offline'));
          await expect(response).rejects.toThrow('offline');
        }
      });
      expect(conversation.pendingElicitation.get()).toEqual(succeeds ? null : elicitation);
      expect(conversation.isGenerating.get()).toBe(succeeds);
    }
  );

  it('leaves the elicit request alone when the server sends no elicitation snapshot', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const elicitation = { id: 'el-4', type: 'text', prompt: 'Q' };
    act(() => eventHandlers!.onElicitPending!(elicitation));
    act(() => eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] }));
    expect(conversations$.get('chat-placeholder')!.pendingElicitation.get()).toEqual(elicitation);
  });

  it('re-syncs the log on reconnect handshakes but not the first one (#5145)', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const resync = primaryClient.resyncLogAfterReconnect as jest.Mock;
    act(() => eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] }));
    expect(resync).not.toHaveBeenCalled();
    act(() => eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] }));
    expect(resync).toHaveBeenCalledTimes(1);
    expect(resync).toHaveBeenCalledWith('chat-placeholder');
  });

  it('loads enough older messages to reach a search hit', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.logOffset.set(242);
    conv$.hasMoreBefore.set(true);
    (primaryClient.getConversation as jest.Mock).mockResolvedValueOnce({
      log: [],
      has_more: false,
    });
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.loadOlderMessages(0);
    });
    expect(primaryClient.getConversation).toHaveBeenCalledWith('chat-placeholder', {
      limit: 242,
      before: 242,
    });
  });

  it('lets a second caller wait for the older page already on its way', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.logOffset.set(10);
    conv$.hasMoreBefore.set(true);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    let resolvePage!: (data: unknown) => void;
    (primaryClient.getConversation as jest.Mock).mockImplementationOnce(
      () => new Promise((resolve) => (resolvePage = resolve))
    );
    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = result.current.loadOlderMessages();
      second = result.current.loadOlderMessages(0);
    });
    let secondDone = false;
    void second.then(() => (secondDone = true));
    await act(async () => {
      await Promise.resolve();
    });
    // Not "done" while the page is still loading: a caller that counts it as an
    // attempt would otherwise run out of retries.
    expect(secondDone).toBe(false);
    expect(primaryClient.getConversation).toHaveBeenCalledTimes(1);
    await act(async () => {
      resolvePage({
        log: [{ role: 'user', content: 'older', timestamp: '2026-06-06T00:00:00.000Z' }],
        has_more: false,
      });
      await Promise.all([first, second]);
    });
    expect(secondDone).toBe(true);
    expect(conv$.logOffset.get()).toBe(0);
  });

  it('keeps an older page fetched while a provider error saves the streamed reply', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.logOffset.set(10);
    conv$.hasMoreBefore.set(true);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    let resolvePage!: (data: unknown) => void;
    (primaryClient.getConversation as jest.Mock).mockImplementationOnce(
      () => new Promise((resolve) => (resolvePage = resolve))
    );
    let loading!: Promise<void>;
    act(() => {
      loading = result.current.loadOlderMessages();
      eventHandlers!.onMessageStart!();
      eventHandlers!.onToken!('Once upon a time');
    });
    const saved: Message = {
      role: 'assistant',
      content: 'Once upon a time [INTERRUPTED]',
      timestamp: '2026-06-07T00:00:01.123456Z',
    };
    act(() => {
      eventHandlers!.onMessageAdded!({
        role: 'system',
        content: 'Error: Error code: 402 - Payment required',
        timestamp: '2026-06-07T00:00:02Z',
      });
      eventHandlers!.onError!('Error code: 402 - Payment required', saved);
    });
    const older: Message = {
      role: 'user',
      content: 'valid older history',
      timestamp: '2026-06-06T00:00:00Z',
    };
    await act(async () => {
      resolvePage({ log: [older], has_more: false });
      await loading;
    });
    expect(conv$.data.log.peek()[0]).toEqual(older);
    expect(conv$.logOffset.peek()).toBe(0);
    expect(conv$.hasMoreBefore.peek()).toBe(false);
    expect(conv$.data.log.peek().filter((message) => message.role === 'assistant')).toEqual([
      { ...saved, isComplete: true },
    ]);
  });

  it('discards an older page fetched before a reconnect resync replaced the window', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.logOffset.set(10);
    conv$.hasMoreBefore.set(true);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    let resolvePage!: (data: unknown) => void;
    (primaryClient.getConversation as jest.Mock).mockImplementationOnce(
      () => new Promise((resolve) => (resolvePage = resolve))
    );
    let loading!: Promise<void>;
    act(() => {
      loading = result.current.loadOlderMessages();
    });
    // Resync replaced the window (bumping logRevision) while the page was in flight.
    act(() => conv$.logRevision.set((revision) => revision + 1));
    await act(async () => {
      resolvePage({
        log: [{ role: 'user', content: 'stale older', timestamp: '2026-06-06T00:00:00.000Z' }],
        has_more: false,
      });
      await loading;
    });
    expect(conv$.data.log.get().map((message) => message.content)).not.toContain('stale older');
    expect(conv$.logOffset.get()).toBe(10);
  });

  it('re-syncs when the first handshake follows a failed connection attempt (#5145)', async () => {
    // The load succeeded but the first EventSource attempt failed before its
    // handshake, so events persisted in between are never replayed.
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const resync = primaryClient.resyncLogAfterReconnect as jest.Mock;
    act(() =>
      eventHandlers!.onReconnectState!({
        generating: false,
        pendingTools: [],
        reconnectAttempt: 1,
      })
    );
    expect(resync).toHaveBeenCalledTimes(1);
    expect(resync).toHaveBeenCalledWith('chat-placeholder');
  });

  it('rebinds streaming to the surviving reply when a merge drops the partial (#5158)', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onMessageStart!());
    const conversation = conversations$.get('chat-placeholder')!;
    const withPlaceholder = conversation.data.log.get();
    expect(withPlaceholder.at(-1)?.role).toBe('assistant');

    // A reconnect merge dropped or replaced the partial (its saved copy had
    // already finished), so the tracked timestamp is gone from the log. Later
    // tokens still belong to the reply being written.
    act(() => {
      replaceLog('chat-placeholder', [
        withPlaceholder[0],
        {
          role: 'assistant',
          content: 'Hello',
          timestamp: '2026-11-25T00:00:05Z',
          isComplete: false,
        },
      ]);
    });
    act(() => eventHandlers!.onToken!(' world'));

    const log = conversations$.get('chat-placeholder')!.data.log.get();
    expect(log.at(-1)?.content).toBe('Hello world');
  });

  it('does not append to a completed row that shares the tracked timestamp (#5158)', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onMessageStart!());
    const conversation = conversations$.get('chat-placeholder')!;
    const prompt = conversation.data.log.get()[0];
    const placeholder = conversation.data.log.get().at(-1)!;
    // The server finished the partial during the outage (a complete saved row
    // now carries the same timestamp) and started a new generation whose
    // generation_started was lost. The tracked timestamp still matches, but the
    // row is complete, so tokens must not be appended to it.
    const saved: Message = {
      role: 'assistant',
      content: 'Hel',
      timestamp: String(placeholder.timestamp),
    };
    act(() => replaceLog('chat-placeholder', [prompt, saved]));

    act(() => eventHandlers!.onToken!('Next'));
    const rows = conversation.data.log.get();
    expect(rows[1].content).toBe('Hel');
    expect(rows.at(-1)?.content).toBe('Next');
  });

  it('completes the folded saved row instead of duplicating it (#5158)', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onMessageStart!());
    const conversation = conversations$.get('chat-placeholder')!;
    const prompt = conversation.data.log.get()[0];
    const placeholder = conversation.data.log.get().at(-1)!;
    // A reconnect fold merged the live partial into its saved copy, which drops
    // `isComplete: false`. A late generation_complete for that same reply must
    // complete the existing row, not add a second one.
    const saved: Message = {
      role: 'assistant',
      content: 'Hello',
      timestamp: String(placeholder.timestamp),
    };
    act(() => replaceLog('chat-placeholder', [prompt, saved]));
    act(() =>
      eventHandlers!.onMessageComplete!({
        role: 'assistant',
        content: 'Hello world',
        timestamp: String(placeholder.timestamp),
      })
    );
    const rows = conversation.data.log.get();
    expect(rows.filter((row) => row.role === 'assistant')).toHaveLength(1);
    expect(rows.at(-1)?.content).toBe('Hello world');
  });

  it.each([true, false])(
    'recovers a stream row with a prior start event=%s (#5158)',
    async (sawStart) => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      if (sawStart) act(() => eventHandlers!.onMessageStart!());
      const conversation = conversations$.get('chat-placeholder')!;
      const prompt = conversation.data.log.get()[0];
      const saved: Message = {
        role: 'assistant',
        content: 'Hello world',
        timestamp: '2026-11-25T00:00:05Z',
      };
      const output: Message = {
        role: 'system',
        content: 'tool output',
        timestamp: '2026-11-25T00:00:06Z',
      };
      // The old partial was superseded; the next generation_started was lost
      // during the outage. Neither tokens nor completion may mutate saved.
      act(() => replaceLog('chat-placeholder', [prompt, saved, output]));
      act(() => eventHandlers!.onToken!('Next reply'));
      expect(conversation.data.log.get().map((row) => row.content)).toEqual([
        prompt.content,
        saved.content,
        output.content,
        'Next reply',
      ]);
      act(() =>
        eventHandlers!.onMessageComplete!({
          role: 'assistant',
          content: 'Next reply complete',
          timestamp: '2026-11-25T00:00:07Z',
        })
      );
      expect(conversation.data.log.get().map((row) => row.content)).toEqual([
        prompt.content,
        saved.content,
        output.content,
        'Next reply complete',
      ]);
    }
  );

  it('keeps distinct saved prompts sharing a timestamp and dedupes their replay (#5158)', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const prompt = (content: string): Message => ({
      role: 'user',
      content,
      timestamp: '2026-11-25T00:00:00.000Z',
    });
    act(() => {
      eventHandlers!.onMessageAdded!(prompt('A'));
      eventHandlers!.onMessageAdded!(prompt('B'));
      eventHandlers!.onMessageAdded!(prompt('A'));
    });
    expect(
      conversations$
        .get('chat-placeholder')!
        .data.log.get()
        .slice(-2)
        .map((row) => row.content)
    ).toEqual(['A', 'B']);
  });

  it('keeps synthetic notices that share a timestamp but differ in content (#5158)', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const timestamp = '2026-11-25T00:00:00.000Z';
    const notice = (content: string): Message => ({
      role: 'system',
      content,
      timestamp,
      _synthetic: true,
    });
    act(() => {
      eventHandlers!.onMessageAdded!(notice('subagent A finished'));
      eventHandlers!.onMessageAdded!(notice('subagent B finished'));
      // An identical replay (e.g. after a reconnect resync restored the row)
      // still dedupes.
      eventHandlers!.onMessageAdded!(notice('subagent A finished'));
    });
    const synthetic = conversations$
      .get('chat-placeholder')!
      .data.log.get()
      .filter((message) => message._synthetic)
      .map((message) => message.content);
    expect(synthetic).toEqual(['subagent A finished', 'subagent B finished']);
  });

  it('re-syncs on the first handshake when re-subscribing a cached conversation (#5145)', async () => {
    // Evicted by the connection cap or moved to a replacement client: the
    // cached window is reused (no load), so the stream outage is unrecovered.
    conversations$.get('chat-placeholder')!.streamClientGeneration.set(999);
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const resync = primaryClient.resyncLogAfterReconnect as jest.Mock;
    act(() => eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] }));
    expect(resync).toHaveBeenCalledTimes(1);
    expect(resync).toHaveBeenCalledWith('chat-placeholder');
  });

  it('clears stale pending approval when reconnect reports no pending tools', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => {
      eventHandlers!.onToolPending!('done-tool', { tool: 'shell', content: 'echo ok' }, false);
      eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] });
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
  });

  it('asks for each approval of a batch in order', async () => {
    // Hiding the first card left the server waiting for it: the turn never continued.
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => {
      eventHandlers!.onToolPending!('first', { tool: 'shell', content: 'git status' }, false);
      eventHandlers!.onToolPending!('second', { tool: 'shell', content: 'ls' }, false);
    });
    expect(conv$.pendingTool.get()?.id).toBe('first');
    act(() => eventHandlers!.onToolExecuting!('first'));
    expect(conv$.executingTool.get()?.tooluse.content).toBe('git status');
    act(() => eventHandlers!.onToolComplete!('first', 1, true));
    expect(conv$.pendingTool.get()?.id).toBe('second');
    act(() => eventHandlers!.onToolExecuting!('second'));
    act(() => eventHandlers!.onToolComplete!('second', 1, true));
    expect(conv$.pendingTool.get()).toBeNull();
    expect(conv$.announcedTools!.get()).toEqual([]);
  });

  it('asks for the rest of a batch restored on reconnect', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const tool = (tool_id: string) => ({
      tool_id,
      tooluse: { tool: 'shell', args: [], content: tool_id },
      auto_confirm: false,
    });
    act(() =>
      eventHandlers!.onReconnectState!({
        generating: false,
        pendingTools: [tool('first'), tool('second')],
      })
    );
    act(() => {
      eventHandlers!.onToolExecuting!('first');
      eventHandlers!.onToolComplete!('first', 1, true);
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('second');
  });

  it('forgets a batch when a new generation starts', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => {
      eventHandlers!.onToolPending!('first', { tool: 'shell' }, false);
      eventHandlers!.onToolPending!('second', { tool: 'shell' }, false);
      eventHandlers!.onToolExecuting!('first');
      eventHandlers!.onMessageStart!();
      eventHandlers!.onToolComplete!('first', 1, true);
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
  });

  it('shows a new approval after local Stop without waiting for a snapshot', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => eventHandlers!.onToolPending!('canceled', { tool: 'shell' }, false));
    await act(async () => {
      await result.current.interruptGeneration();
    });
    act(() => eventHandlers!.onToolPending!('live', { tool: 'shell' }, false));
    expect(conv$.pendingTool.get()?.id).toBe('live');
    expect(conv$.announcedTools!.get()?.map((tool) => tool.id)).toEqual(['live']);
  });

  it('does not reveal a canceled sibling when a tool completes during Stop', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => {
      eventHandlers!.onToolPending!('running', { tool: 'shell' }, false);
      eventHandlers!.onToolPending!('canceled', { tool: 'shell' }, false);
      eventHandlers!.onToolExecuting!('running');
    });
    let finish!: () => void;
    interruptGenerationApi.mockReturnValueOnce(new Promise<void>((resolve) => (finish = resolve)));
    let stopping!: Promise<void>;
    act(() => {
      stopping = result.current.interruptGeneration();
      eventHandlers!.onToolComplete!('running', 1, true);
    });
    expect(conv$.pendingTool.get()).toBeNull();
    expect(conv$.announcedTools!.get()).toEqual([]);
    await act(async () => {
      finish();
      await stopping;
    });
  });

  it('replaces the old approval batch when rerunning without generation_started', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => eventHandlers!.onToolPending!('old', { tool: 'shell' }, false));
    rerunTools.mockImplementationOnce(async () => {
      eventHandlers!.onToolPending!('first', { tool: 'shell' }, false);
      eventHandlers!.onToolPending!('second', { tool: 'shell' }, false);
    });
    await act(async () => {
      await result.current.rerunFromMessage(0);
    });
    expect(rerunTools).toHaveBeenCalledTimes(1);
    expect(conv$.pendingTool.get()?.id).toBe('first');
    act(() => {
      eventHandlers!.onToolExecuting!('first');
      eventHandlers!.onToolComplete!('first', 1, true);
    });
    expect(conv$.pendingTool.get()?.id).toBe('second');
    expect(conv$.announcedTools!.get()?.map((tool) => tool.id)).toEqual(['second']);
  });

  it('stays busy while a rerun replaces the approval batch', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => eventHandlers!.onToolPending!('old', { tool: 'shell' }, false));
    let finish!: () => void;
    rerunTools.mockReturnValueOnce(new Promise<void>((resolve) => (finish = resolve)));
    let rerunning!: Promise<void>;
    act(() => {
      rerunning = result.current.rerunFromMessage(0);
    });
    // ChatInput flushes its queued prompt when all three of these are absent.
    expect(conv$.pendingTool.get()).toBeNull();
    expect(conv$.executingTool.get()).toBeNull();
    expect(conv$.isGenerating.get()).toBe(true);
    await act(async () => {
      eventHandlers!.onToolPending!('replacement', { tool: 'shell' }, false);
      finish();
      await rerunning;
    });
    expect(conv$.pendingTool.get()?.id).toBe('replacement');
    expect(interruptGenerationApi).not.toHaveBeenCalled();
  });

  it('reconciles outstanding approvals when Stop fails', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('still-pending', { tool: 'shell' }, false));
    let failStop!: (error: Error) => void;
    interruptGenerationApi.mockReturnValueOnce(
      new Promise<void>((_resolve, reject) => (failStop = reject))
    );
    let stopping!: Promise<void>;
    act(() => {
      stopping = result.current.interruptGeneration();
      // The original step can finish its approval pause after local Stop hid
      // the card. That completion is not an acknowledgment of the Stop request.
      eventHandlers!.onStepComplete!();
    });
    await act(async () => {
      failStop(new Error('Network error'));
      await stopping;
    });
    expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
    act(() =>
      eventHandlers!.onToolState!({
        generating: false,
        pendingTools: [
          {
            tool_id: 'still-pending',
            tooluse: { tool: 'shell', args: [], content: 'pwd' },
            auto_confirm: false,
          },
        ],
      })
    );
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('still-pending');
    await act(async () => {
      await result.current.confirmTool('confirm');
    });
    act(() => {
      eventHandlers!.onToolExecuting!('still-pending');
      eventHandlers!.onToolComplete!('still-pending', 1, true);
      eventHandlers!.onMessageStart!();
    });
    // The failed Stop must not cancel the recovered turn's continuation.
    expect(interruptGenerationApi).toHaveBeenCalledTimes(1);
  });

  it('reconciles outstanding approvals when rerun and its fallback fail', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('still-pending', { tool: 'shell' }, false));
    rerunTools.mockRejectedValueOnce(new Error('Network error'));
    step.mockRejectedValueOnce(new Error('Network error'));
    await act(async () => {
      await result.current.rerunFromMessage(0);
    });
    expect(step).toHaveBeenCalledTimes(1);
    expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
    act(() =>
      eventHandlers!.onToolState!({
        generating: false,
        pendingTools: [
          {
            tool_id: 'still-pending',
            tooluse: { tool: 'shell', args: [], content: 'pwd' },
            auto_confirm: false,
          },
        ],
      })
    );
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('still-pending');
  });

  it('shows no approval card for auto tools and runs each from its announcement', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    const warn = jest.spyOn(console, 'warn');
    act(() => {
      eventHandlers!.onToolPending!('auto-1', { tool: 'shell', content: 'pwd' }, true);
      eventHandlers!.onToolPending!('auto-2', { tool: 'shell', content: 'ls' }, true);
    });
    expect(conv$.pendingTool.get()).toBeNull();
    act(() => eventHandlers!.onToolExecuting!('auto-1'));
    expect(conv$.executingTool.get()?.tooluse.content).toBe('pwd');
    act(() => eventHandlers!.onToolComplete!('auto-1', 5, true));
    act(() => eventHandlers!.onToolExecuting!('auto-2'));
    expect(conv$.executingTool.get()?.tooluse.content).toBe('ls');
    act(() => eventHandlers!.onToolComplete!('auto-2', 5, true));
    expect(conv$.executingTool.get()).toBeNull();
    expect(conv$.announcedTools.get()).toEqual([]);
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  it('leaves the shown tool alone when a sibling completes', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    const warn = jest.spyOn(console, 'warn');
    act(() => {
      eventHandlers!.onToolPending!('auto-1', { tool: 'shell', content: 'sleep 9' }, true);
      eventHandlers!.onToolPending!('auto-2', { tool: 'read', content: 'a.txt' }, true);
      eventHandlers!.onToolExecuting!('auto-1');
      eventHandlers!.onToolExecuting!('auto-2');
    });
    // auto-1 holds the execution slot; auto-2 finishes first.
    act(() => eventHandlers!.onToolComplete!('auto-2', 700, true));
    expect(conv$.executingTool.get()?.id).toBe('auto-1');
    expect(conv$.lastCompletedTool.get()).toBeNull();
    act(() => eventHandlers!.onToolComplete!('auto-1', 900, true));
    expect(conv$.executingTool.get()).toBeNull();
    expect(conv$.lastCompletedTool.get()?.toolName).toBe('shell');
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  it.each(['running', 'sibling'])(
    'keeps the result of the shown tool after replayed reconnect when %s finishes first',
    async (first) => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() => {
        eventHandlers!.onToolPending!('running', { tool: 'shell', content: 'sleep 9' }, true);
        eventHandlers!.onToolExecuting!('running');
        eventHandlers!.onReconnectState!({
          generating: true,
          resumed: true,
          reconnectAttempt: 1,
          pendingTools: [
            {
              tool_id: 'sibling',
              tooluse: { tool: 'read', content: 'a.txt' },
              auto_confirm: true,
            },
          ],
        });
        eventHandlers!.onToolExecuting!('sibling');
      });
      expect(conv$.executingTool.get()?.id).toBe('running');
      const second = first === 'running' ? 'sibling' : 'running';
      for (const id of [first, second]) {
        act(() => eventHandlers!.onToolComplete!(id, 700, true));
        const siblingFirst = id === 'sibling' && first === 'sibling';
        expect(conv$.executingTool.get()?.id ?? null).toBe(siblingFirst ? 'running' : null);
        // The card looks its result up by tool id: the sibling must not replace it.
        expect(conv$.lastCompletedTool.get()?.toolId).toBe(siblingFirst ? undefined : 'running');
      }
    }
  );

  it('keeps the approval on screen when an auto tool starts', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => {
      eventHandlers!.onToolPending!('auto', { tool: 'shell', content: 'pwd' }, true);
      eventHandlers!.onToolPending!('manual', { tool: 'shell', content: 'ls' }, false);
      eventHandlers!.onToolExecuting!('auto');
    });
    expect(conv$.pendingTool.get()?.id).toBe('manual');
  });

  it('replaces execution missed during an outage when the next restored auto tool starts', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    const warn = jest.spyOn(console, 'warn');
    act(() => {
      eventHandlers!.onToolPending!('old', { tool: 'shell', args: [], content: 'old' }, true);
      eventHandlers!.onToolExecuting!('old');
      // The old tool completed while disconnected; only its successor is pending.
      eventHandlers!.onReconnectState!({
        generating: true,
        pendingTools: [
          {
            tool_id: 'next',
            tooluse: { tool: 'shell', content: 'next' },
            auto_confirm: true,
          },
        ],
      });
      eventHandlers!.onToolExecuting!('next');
    });
    expect(conv$.executingTool.get()?.id).toBe('next');
    act(() => eventHandlers!.onToolComplete!('next', 20, true));
    expect(conv$.executingTool.get()).toBeNull();
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  describe('reconnect snapshot with executing tools', () => {
    const autoTool = (tool_id: string) => ({
      tool_id,
      tooluse: { tool: 'shell', content: tool_id },
      auto_confirm: true,
    });

    it.each([undefined, false, true])(
      'keeps a running tool when an overlapping sibling finishes first with resumed=%s (#5764)',
      async (resumed) => {
        renderHook(() => useConversation('chat-placeholder'));
        await waitFor(() => expect(eventHandlers).toBeDefined());
        const conv$ = conversations$.get('chat-placeholder')!;
        act(() => {
          eventHandlers!.onToolPending!('a', { tool: 'shell', content: 'a' }, false);
          eventHandlers!.onToolExecuting!('a');
          eventHandlers!.onReconnectState!({
            generating: true,
            pendingTools: [autoTool('b')],
            executingTools: ['a'],
            resumed,
          });
          eventHandlers!.onToolExecuting!('b');
        });
        expect(conv$.executingTool.get()?.id).toBe('a');
        act(() => {
          eventHandlers!.onToolOutput!('a', 'still going');
          eventHandlers!.onToolComplete!('b', 5, true);
        });
        // B finishing must not clear A's card, and A's own completion is accepted.
        expect(conv$.executingTool.get()?.id).toBe('a');
        act(() => eventHandlers!.onToolComplete!('a', 20, true));
        expect(conv$.executingTool.get()).toBeNull();
      }
    );

    it('retires a card whose tool finished while offline (explicit empty set)', async () => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() => {
        eventHandlers!.onToolPending!('a', { tool: 'shell', content: 'a' }, true);
        eventHandlers!.onToolExecuting!('a');
      });
      expect(conv$.executingTool.get()?.id).toBe('a');
      act(() =>
        eventHandlers!.onReconnectState!({
          generating: false,
          pendingTools: [],
          executingTools: [],
        })
      );
      expect(conv$.executingTool.get()).toBeNull();
    });

    it('does not invent a card for an executing tool it never saw', async () => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() =>
        eventHandlers!.onReconnectState!({
          generating: true,
          pendingTools: [],
          executingTools: ['unseen'],
        })
      );
      expect(conv$.executingTool.get()).toBeNull();
    });

    it('lets replayed execution and completion settle against the snapshot', async () => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() => {
        eventHandlers!.onToolPending!('a', { tool: 'shell', content: 'a' }, true);
        eventHandlers!.onToolPending!('b', { tool: 'shell', content: 'b' }, true);
        // Replay precedes the snapshot: a is replayed as started, then b.
        eventHandlers!.onToolExecuting!('a');
        eventHandlers!.onToolExecuting!('b');
        eventHandlers!.onReconnectState!({
          generating: true,
          pendingTools: [],
          executingTools: ['a'],
        });
      });
      // b was never shown over a, and the snapshot confirms a is still running.
      expect(conv$.executingTool.get()?.id).toBe('a');
    });

    it('reconciles from a tool_state snapshot too', async () => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() => {
        eventHandlers!.onToolPending!('a', { tool: 'shell', content: 'a' }, true);
        eventHandlers!.onToolExecuting!('a');
        eventHandlers!.onToolState!({ generating: true, pendingTools: [], executingTools: ['a'] });
      });
      expect(conv$.executingTool.get()?.id).toBe('a');
      act(() =>
        eventHandlers!.onToolState!({ generating: false, pendingTools: [], executingTools: [] })
      );
      expect(conv$.executingTool.get()).toBeNull();
    });

    it('leaves the card alone when a tool_state snapshot omits the field', async () => {
      renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() => {
        eventHandlers!.onToolPending!('a', { tool: 'shell', content: 'a' }, true);
        eventHandlers!.onToolExecuting!('a');
        eventHandlers!.onToolState!({ generating: true, pendingTools: [] });
      });
      expect(conv$.executingTool.get()?.id).toBe('a');
    });
  });
  it('keeps a running tool when an announced sibling starts', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => {
      eventHandlers!.onToolPending!('running', { tool: 'shell', content: 'make' }, false);
      eventHandlers!.onToolExecuting!('running');
      eventHandlers!.onToolPending!('auto', { tool: 'shell', content: 'pwd' }, true);
      eventHandlers!.onToolPending!('manual', { tool: 'shell', content: 'ls' }, false);
      eventHandlers!.onToolExecuting!('auto');
    });
    expect(conv$.executingTool.get()?.id).toBe('running');
    expect(conv$.pendingTool.get()?.id).toBe('manual');
  });

  it('shows the rest of a batch after a Skip another viewer already made', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => {
      eventHandlers!.onToolPending!('a', { tool: 'shell' }, false);
      eventHandlers!.onToolPending!('b', { tool: 'shell' }, false);
    });
    primaryClient.getSessions = jest.fn().mockResolvedValue([]);
    confirmToolApi.mockResolvedValueOnce(duplicate);
    await act(async () => {
      await result.current.confirmTool('skip');
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('b');
  });

  it('keeps the whole batch a deferred Skip reports', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const tool = (tool_id: string) => ({
      tool_id,
      tooluse: { tool: 'shell', args: [], content: tool_id },
      auto_confirm: false,
    });
    act(() => eventHandlers!.onToolPending!('a', { tool: 'shell' }, false));
    confirmToolApi.mockResolvedValueOnce({ ...deferredSkip, pendingTools: [tool('b'), tool('c')] });
    await act(async () => {
      await result.current.confirmTool('skip');
    });
    act(() => {
      eventHandlers!.onToolExecuting!('b');
      eventHandlers!.onToolComplete!('b', 1, true);
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('c');
  });

  it('asks again for a tool whose Skip failed after a sibling card appeared', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => {
      eventHandlers!.onToolPending!('a', { tool: 'shell', content: 'a' }, false);
      eventHandlers!.onToolPending!('b', { tool: 'shell', content: 'b' }, false);
    });
    let fail!: (error: Error) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise((_, reject) => {
        fail = reject;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    act(() => eventHandlers!.onToolComplete!('auto-sibling', 1, true));
    expect(conv$.pendingTool.get()?.id).toBe('b');
    await act(async () => {
      fail(new Error('offline'));
      await skipping;
    });
    // The client cannot tell whether another viewer ran "a" meanwhile.
    expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
    expect(conv$.pendingTool.get()?.id).toBe('b');
    const tool = (tool_id: string) => ({
      tool_id,
      tooluse: { tool: 'shell', args: [], content: tool_id },
      auto_confirm: false,
    });
    act(() =>
      eventHandlers!.onToolState!({ generating: false, pendingTools: [tool('a'), tool('b')] })
    );
    act(() => {
      eventHandlers!.onToolExecuting!('a');
      eventHandlers!.onToolComplete!('a', 1, true);
    });
    expect(conv$.pendingTool.get()?.id).toBe('b');
  });

  it('shows a tool another tab started while Skip is in flight', async () => {
    primaryClient.getSessions = jest.fn().mockResolvedValue([]);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('tool', { tool: 'shell', content: 'pwd' }, false));
    confirmToolApi.mockImplementationOnce(async () => {
      eventHandlers!.onToolExecuting!('tool');
      return duplicate;
    });
    await act(async () => {
      await result.current.confirmTool('skip');
    });
    const conv$ = conversations$.get('chat-placeholder')!;
    expect(conv$.executingTool.get()).toMatchObject({ id: 'tool', tooluse: { content: 'pwd' } });
    expect(conv$.pendingTool.get()).toBeNull();
  });

  it.each(['confirm', 'skip'] as const)(
    'shows a tool another tab started, after %s here',
    async (action) => {
      primaryClient.getSessions = jest.fn().mockResolvedValue([]);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      const conv$ = conversations$.get('chat-placeholder')!;
      act(() => eventHandlers!.onToolPending!('tool', { tool: 'shell', content: 'pwd' }, false));
      // The "already handled" answer can arrive before the tool's start event.
      confirmToolApi.mockResolvedValueOnce(duplicate);
      await act(async () => {
        await result.current.confirmTool(action);
      });
      expect(conv$.pendingTool.get()).toBeNull();
      // Nothing is left to wait for if the other tab chose Skip and no start follows.
      expect(conv$.announcedTools!.get()).toEqual([]);
      act(() => eventHandlers!.onToolExecuting!('tool'));
      expect(conv$.executingTool.get()).toMatchObject({ id: 'tool', tooluse: { content: 'pwd' } });
      expect(conv$.pendingTool.get()).toBeNull();
      expect(conv$.announcedTools!.get()).toEqual([]);
    }
  );

  it('clears a duplicate approval without clearing a newer pending tool', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('done', { tool: 'shell' }, false));
    confirmToolApi.mockResolvedValue(duplicate);
    await act(async () => {
      await result.current.confirmTool('confirm');
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
    act(() => eventHandlers!.onToolPending!('old', { tool: 'shell' }, false));
    confirmToolApi.mockImplementationOnce(async () => {
      eventHandlers!.onToolPending!('new', { tool: 'shell' }, false);
      return duplicate;
    });
    await act(async () => {
      await result.current.confirmTool('confirm');
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('new');
  });

  it('clears a stale duplicate confirmation after sibling completion', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('done', { tool: 'shell' }, false));
    let finish!: (value: ToolConfirmResult) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      })
    );
    let confirming!: Promise<void>;
    act(() => {
      confirming = result.current.confirmTool('confirm');
    });
    act(() => eventHandlers!.onToolComplete!('sibling', 1, true));
    await act(async () => {
      finish(duplicate);
      await confirming;
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
    expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
  });

  it.each(['progress', 'stop', 'generation'])(
    'reconciles a failed Skip overtaken by %s',
    async (event) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onToolPending!('approval', { tool: 'shell' }, false));
      let fail!: (error: Error) => void;
      confirmToolApi.mockReturnValueOnce(
        new Promise((_, reject) => {
          fail = reject;
        })
      );
      let skipping!: Promise<void>;
      act(() => {
        skipping = result.current.confirmTool('skip');
      });
      await act(async () => {
        if (event === 'progress') eventHandlers!.onToolExecuting!('sibling');
        if (event === 'stop') await result.current.interruptGeneration();
        if (event === 'generation') eventHandlers!.onMessageStart!();
      });
      await act(async () => {
        fail(new ApiClientError('Busy', 409));
        await skipping;
      });
      if (event === 'progress') {
        expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
        act(() =>
          eventHandlers!.onToolState!({
            generating: true,
            pendingTools: [
              {
                tool_id: 'approval',
                tooluse: { tool: 'shell', args: [], content: 'pwd' },
                auto_confirm: false,
              },
            ],
          })
        );
        expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('approval');
        expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(false);
      } else {
        expect(primaryClient.refreshEventState).not.toHaveBeenCalled();
      }
    }
  );

  it('reports a genuine missing approval without blind retries', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('missing', { tool: 'shell' }, false));
    confirmToolApi.mockRejectedValue(new ApiClientError('Tool not found: missing', 404));
    await act(async () => {
      await expect(result.current.confirmTool('confirm')).rejects.toThrow('Tool not found');
    });
    expect(confirmToolApi).toHaveBeenCalledTimes(1);
  });

  it('rejects failed approval even when a sibling event overtakes it', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('approval', { tool: 'shell' }, false));
    let reject!: (error: Error) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise((_, fail) => {
        reject = fail;
      })
    );
    let confirming!: Promise<void>;
    act(() => {
      confirming = result.current.confirmTool('confirm');
    });
    act(() => eventHandlers!.onToolComplete!('sibling', 1, true));
    await act(async () => {
      const rejected = expect(confirming).rejects.toThrow('Approval failed');
      reject(new ApiClientError('Approval failed', 500));
      await rejected;
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('approval');
  });

  it('does not start a new task that was stopped while its history loads', async () => {
    initConversation('task-1-0', undefined, { needsInitialStep: true });
    conversations$.get('task-1-0')!.isGenerating.set(true);
    let load!: (data: unknown) => void;
    primaryClient.getConversation = jest.fn(() => new Promise((resolve) => (load = resolve)));
    const { result } = renderHook(() => useConversation('task-1-0'));
    await waitFor(() => expect(primaryClient.getConversation).toHaveBeenCalled());

    await act(async () => result.current.interruptGeneration());
    expect(conversations$.get('task-1-0')!.isGenerating.get()).toBe(false);
    await act(async () =>
      load({
        id: 'task-1-0',
        name: 'Task',
        log: [{ role: 'user', content: 'ship it', timestamp: '2026-12-25T12:00:00Z' }],
        logfile: 'task-1-0',
        branches: {},
        workspace: '.',
      })
    );
    await waitFor(() => expect(subscribeToEvents).toHaveBeenCalled());
    act(() => eventHandlers!.onConnected!());

    expect(step).not.toHaveBeenCalled();
    expect(conversations$.get('task-1-0')!.isGenerating.get()).toBe(false);
  });

  it.each([
    ['is left', 1, 1],
    ['is left and opened again', 1, 2],
    ['is left in both panes and opened again', 2, 3],
  ])(
    'starts a new task once when its page %s while its history loads',
    async (_, panes, opened) => {
      const id = `task-left-${opened}`;
      initConversation(id, undefined, { needsInitialStep: true });
      const loads: ((data: unknown) => void)[] = [];
      primaryClient.getConversation = jest.fn(() => new Promise((resolve) => loads.push(resolve)));
      const first = Array.from({ length: panes }, () => renderHook(() => useConversation(id)));
      await waitFor(() => expect(loads).toHaveLength(panes));
      first.forEach((pane) => pane.unmount());
      if (opened > panes) {
        renderHook(() => useConversation(id));
        await waitFor(() => expect(loads).toHaveLength(opened));
      }

      await act(async () =>
        loads.forEach((load) =>
          load({
            id,
            name: 'Task',
            log: [{ role: 'user', content: 'ship it', timestamp: '2026-12-25T12:00:00Z' }],
            logfile: id,
            branches: {},
            workspace: '.',
          })
        )
      );
      await waitFor(() => expect(subscribeToEvents).toHaveBeenCalledTimes(1));
      act(() => eventHandlers!.onConnected!());

      expect(step).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['history', 'config'])(
    'does not connect to a new chat that is deleted after its page was left, while its %s loads',
    async (loading) => {
      const id = `left-deleted-${loading}`;
      initConversation(id, undefined, { needsInitialStep: true });
      conversations$.get(id)!.isWindowHydrated.set(loading === 'config');
      let fail!: (error: Error) => void;
      const load = jest.fn(() => new Promise<never>((_, reject) => (fail = reject)));
      if (loading === 'config') getChatConfig.mockImplementationOnce(load);
      else primaryClient.getConversation = load;
      const { unmount } = renderHook(() => useConversation(id));
      await waitFor(() => expect(load).toHaveBeenCalled());
      unmount();
      conversations$.delete(id);

      await act(async () => fail(new Error('404')));

      expect(subscribeToEvents).not.toHaveBeenCalled();
      expect(conversations$.get().has(id)).toBe(false);
    }
  );

  it('does not connect to a chat that could not be created after its page was left', async () => {
    let fail!: (error: Error) => void;
    getChatConfig.mockImplementationOnce(() => new Promise<never>((_, reject) => (fail = reject)));
    const { unmount } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(getChatConfig).toHaveBeenCalled());
    unmount();
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);

    await act(async () => fail(new Error('404')));

    expect(subscribeToEvents).not.toHaveBeenCalled();
  });

  it('does not show a new task as running when its history fails to load', async () => {
    initConversation('task-2-0', undefined, { needsInitialStep: true });
    conversations$.get('task-2-0')!.isGenerating.set(true);
    primaryClient.getConversation = jest.fn().mockRejectedValue(new Error('offline'));
    renderHook(() => useConversation('task-2-0'));

    await waitFor(() => expect(conversations$.get('task-2-0')!.loadError.get()).toBe('offline'));
    expect(conversations$.get('task-2-0')!.isGenerating.get()).toBe(false);
    // Retry still starts it
    expect(conversations$.get('task-2-0')!.needsInitialStep.get()).toBe(true);
  });

  it.each([
    ['/skills list', { awaiting_reply: false }, 0],
    ['/skill:demo', { awaiting_reply: true }, 1],
    ['/skills list', { status: 'ok' }, 1], // older server
  ])('steps after %s only when a reply is awaited (%j)', async (message, response, steps) => {
    sendMessageApi.mockResolvedValueOnce(response);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message });
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
    expect(step).toHaveBeenCalledTimes(steps);
  });

  it('retries generation without reposting a saved user message', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    step.mockRejectedValueOnce(new Error('generation unavailable'));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    const options = {
      model: 'test/model',
      stream: false,
      maxTokens: 123,
      temperature: 0.4,
      topP: 0.8,
      reasoningEffort: 'high',
      files: ['attached.txt'],
    };
    await act(async () => {
      await result.current.sendMessage({ message: 'Retry me once', options });
    });
    const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
    expect(failed._status).toBe('failed');
    await act(async () => {
      await result.current.retryMessage(failed);
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
    expect(step).toHaveBeenCalledTimes(2);
    expect(step).toHaveBeenLastCalledWith(
      'chat-placeholder',
      'test/model',
      false,
      'main',
      123,
      0.4,
      0.8,
      'high'
    );
    expect(
      conversations$
        .get('chat-placeholder')!
        .data.log.get()
        .filter((message) => message.content === 'Retry me once')
    ).toHaveLength(1);
  });

  it.each(['user', 'assistant', 'system'] as const)(
    'withholds saved Retry when a newer %s message exists',
    async (role) => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      step.mockRejectedValueOnce(new Error('generation unavailable'));
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Earlier failed turn' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const failed = log$.get().at(-1)!;
      act(() => {
        log$.push({ role, content: 'Newer history', timestamp: '2026-10-19T12:00:00Z' });
      });
      await act(async () => {
        await result.current.retryMessage(failed);
      });
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(step).toHaveBeenCalledTimes(1);
      expect(log$.get().find((message) => message.timestamp === failed.timestamp)?._status).toBe(
        'failed'
      );
    }
  );

  it.each(['backoff', 'deferred'])(
    'rechecks saved Retry history after %s waiting',
    async (waiting) => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      step.mockRejectedValueOnce(new Error('generation unavailable'));
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Earlier failed turn' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const failed = log$.get().at(-1)!;
      step.mockRejectedValue(new ApiClientError('Busy', 409));
      jest.useFakeTimers();
      try {
        let retrying: Promise<void>;
        await act(async () => {
          retrying = result.current.retryMessage(failed);
        });
        if (waiting === 'deferred') {
          for (const delay of [250, 500, 1000, 2000]) {
            await act(async () => {
              await jest.advanceTimersByTimeAsync(delay);
            });
          }
          await act(async () => {
            await retrying;
          });
        }
        const attempts = step.mock.calls.length;
        act(() => {
          log$.push({ role: 'assistant', content: 'Reply arrived while waiting' });
        });
        await act(async () => {
          if (waiting === 'backoff') await jest.runAllTimersAsync();
          else eventHandlers?.onStepComplete?.();
          await retrying;
        });
        expect(step).toHaveBeenCalledTimes(attempts);
        expect(sendMessageApi).toHaveBeenCalledTimes(1);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('keeps a message that waits for its turn when another one is retried', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    sendMessageApi.mockRejectedValueOnce(new ApiClientError('Invalid request', 400));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Rejected' });
    });
    const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
    // The time names a message. Nobody sends two within a millisecond, but a test can.
    await waitFor(() => expect(new Date().toISOString()).not.toBe(failed.timestamp));
    let release: () => void = () => {};
    sendMessageApi.mockReturnValueOnce(new Promise<void>((resolve) => (release = resolve)));
    await act(async () => {
      const actions = [
        result.current.sendMessage({ message: 'Slow' }),
        result.current.sendMessage({ message: 'Waiting' }),
        result.current.retryMessage(failed),
      ];
      release();
      await Promise.all(actions);
    });
    expect(sendMessageApi.mock.calls.map(([, message]) => message.content)).toEqual([
      'Rejected',
      'Slow',
      'Waiting',
      'Rejected',
    ]);
  });

  it('resends a definitely rejected save with the original settings and files', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    sendMessageApi.mockRejectedValueOnce(new ApiClientError('Invalid request', 400));
    primaryClient.uploadFiles = jest.fn().mockResolvedValue({ files: [{ path: 'uploaded.txt' }] });
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({
        message: 'Rejected once',
        options: {
          model: 'test/model',
          maxTokens: 50,
          temperature: 0,
          topP: 1,
          pendingFiles: [new File(['data'], 'upload.txt')],
        },
      });
    });
    expect(step).not.toHaveBeenCalled();
    const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
    await act(async () => {
      await result.current.retryMessage(failed);
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(2);
    expect(sendMessageApi.mock.calls[1][1]).toMatchObject({
      content: 'Rejected once',
      files: ['uploaded.txt'],
      timestamp: failed.timestamp,
    });
    expect(primaryClient.uploadFiles).toHaveBeenCalledTimes(1);
    expect(step).toHaveBeenLastCalledWith(
      'chat-placeholder',
      'test/model',
      undefined,
      'main',
      50,
      0,
      1,
      undefined
    );
  });

  it.each([
    new TypeError('Failed to fetch'),
    new ApiClientError('Gateway timeout', 504),
    new ApiClientError('Request aborted', 499),
  ])('withholds Retry after an ambiguous save: %s', async (error) => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    sendMessageApi.mockRejectedValueOnce(error);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Unknown save' });
    });
    const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
    await act(async () => {
      await result.current.retryMessage(failed);
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
    expect(step).not.toHaveBeenCalled();
    expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)!._status).toBe('failed');
  });

  it('rethrows a rejected POST 409 for the input queue without starting generation', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    const busy = new ApiClientError('Busy', 409);
    sendMessageApi.mockRejectedValueOnce(busy);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await expect(result.current.sendMessage({ message: 'Queue me' })).rejects.toBe(busy);
    });
    expect(step).not.toHaveBeenCalled();
    expect(conversations$.get('chat-placeholder')!.data.log.get()).toHaveLength(1);
  });

  it('retries a busy generation without another POST', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    step.mockRejectedValueOnce(new ApiClientError('Busy', 409));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Busy step' });
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
    expect(step).toHaveBeenCalledTimes(2);
    expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)!._status).toBe('sent');
  });

  it('cancels a deferred Retry step when Stop is pressed', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    step.mockRejectedValueOnce(new Error('Unavailable'));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Deferred retry' });
    });
    const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
    step.mockRejectedValue(new ApiClientError('Busy', 409));
    jest.useFakeTimers();
    try {
      let retrying: Promise<void>;
      await act(async () => {
        retrying = result.current.retryMessage(failed);
      });
      for (const delay of [250, 500, 1000, 2000]) {
        await act(async () => {
          await jest.advanceTimersByTimeAsync(delay);
        });
      }
      await act(async () => {
        await retrying;
        await result.current.interruptGeneration();
      });
      const attempts = step.mock.calls.length;
      await act(async () => {
        eventHandlers?.onStepComplete?.();
      });
      expect(step).toHaveBeenCalledTimes(attempts);
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
    } finally {
      jest.useRealTimers();
    }
  });

  it('sends every message when three quick sends race a slow POST', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    conv$.data.log.set([]);
    let releaseFirst!: () => void;
    sendMessageApi
      .mockImplementationOnce(() => new Promise<void>((resolve) => (releaseFirst = resolve)))
      .mockResolvedValue(undefined);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());

    let sendA!: Promise<void>;
    let sendB!: Promise<void>;
    let sendC!: Promise<void>;
    await act(async () => {
      sendA = result.current.sendMessage({ message: 'A' });
      sendB = result.current.sendMessage({ message: 'B' });
      sendC = result.current.sendMessage({ message: 'C' });
      releaseFirst();
      await Promise.all([sendA, sendB, sendC]);
    });

    const posted = sendMessageApi.mock.calls.map((call) => call[1].content);
    const contents = conv$.data.log.get().map((message) => message.content);
    expect(mockToast).not.toHaveBeenCalled();
    expect(posted).toEqual(['A', 'B', 'C']);
    expect(contents).toEqual(['A', 'B', 'C']);
  });

  it('does not start generation when Stop races a successful save', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    let finishSave: () => void = () => {};
    sendMessageApi.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        finishSave = resolve;
      })
    );
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    let sending: Promise<void>;
    await act(async () => {
      sending = result.current.sendMessage({ message: 'Stop after save' });
    });
    await act(async () => {
      await result.current.interruptGeneration();
      finishSave();
      await sending;
    });
    expect(step).not.toHaveBeenCalled();
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
  });

  it('keeps queued sends canceled if the Stop request fails', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    let releaseFirst!: () => void;
    sendMessageApi.mockImplementationOnce(
      () => new Promise<void>((resolve) => (releaseFirst = resolve))
    );
    interruptGenerationApi.mockRejectedValueOnce(new Error('Offline'));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());

    await act(async () => {
      const sendA = result.current.sendMessage({ message: 'A' });
      const sendB = result.current.sendMessage({ message: 'B' });
      await result.current.interruptGeneration();
      expect(primaryClient.refreshEventState).toHaveBeenCalledTimes(1);
      releaseFirst();
      await Promise.all([sendA, sendB]);
    });

    expect(sendMessageApi.mock.calls.map(([, message]) => message.content)).toEqual(['A']);
    expect(step).not.toHaveBeenCalled();
  });

  it('keeps retry state across hook instances and preserves ordinary successful send', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    step.mockRejectedValueOnce(new Error('Unavailable'));
    const first = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await first.result.current.sendMessage({ message: 'Shared retry' });
    });
    const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
    first.unmount();
    const second = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await second.result.current.retryMessage(failed);
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
    expect(step).toHaveBeenCalledTimes(2);
    await act(async () => {
      await second.result.current.sendMessage({ message: 'Ordinary send' });
    });
    expect(sendMessageApi).toHaveBeenCalledTimes(2);
    expect(step).toHaveBeenCalledTimes(3);
    expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)!._status).toBe('sent');
  });

  // Opt-in contract integration: a real server with only the LLM boundary stubbed.
  // Start tests/fixtures/retry_server.py and set GPTME_RETRY_TEST_SERVER plus
  // GPTME_RETRY_TEST_ROOT to its URL and scratch directory. No paid inference.
  (process.env.GPTME_RETRY_TEST_SERVER ? it : it.skip)(
    'persists exactly one user message through mounted-hook Retry on a real server',
    async () => {
      const root = process.env.GPTME_RETRY_TEST_ROOT!;
      const id = `retry-hook-${Date.now()}`;
      const http = (method: string, path: string, body?: unknown): Promise<any> =>
        new Promise((resolve, reject) => {
          const req = request(
            new URL(path, process.env.GPTME_RETRY_TEST_SERVER),
            {
              method,
              headers: { 'Content-Type': 'application/json' },
            },
            (response) => {
              let data = '';
              response.on('data', (chunk) => {
                data += chunk;
              });
              response.on('end', () => {
                const value = JSON.parse(data);
                if (response.statusCode! >= 400)
                  reject(new ApiClientError(value.error, response.statusCode));
                else resolve(value);
              });
            }
          );
          req.on('error', reject);
          req.end(body === undefined ? undefined : JSON.stringify(body));
        });
      const created = await http('PUT', `/api/v2/conversations/${id}`, {
        messages: [],
        config: { model: 'openai/mock-model' },
      });
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      sendMessageApi.mockImplementation((_id, message) =>
        http('POST', `/api/v2/conversations/${id}`, message)
      );
      step.mockImplementation(() =>
        http('POST', `/api/v2/conversations/${id}/step`, {
          session_id: created.session_id,
          stream: false,
        })
      );
      writeFileSync(`${root}/step_mode.txt`, 'fail');
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Real persisted retry' });
      });
      const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
      expect(failed._status).toBe('failed');
      writeFileSync(`${root}/step_mode.txt`, 'ok');
      await act(async () => {
        await result.current.retryMessage(failed);
      });
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(step).toHaveBeenCalledTimes(2);
      const history = await http('GET', `/api/v2/conversations/${id}`);
      expect(
        history.log.filter((m: { content: string }) => m.content === 'Real persisted retry')
      ).toHaveLength(1);
      const persisted = readFileSync(`${root}/logs/${id}/conversation.jsonl`, 'utf8')
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line));
      expect(
        persisted.filter((m) => m.role === 'user' && m.content === 'Real persisted retry')
      ).toHaveLength(1);
      expect(persisted.some((m) => m.role === 'assistant')).toBe(true);
    },
    30000
  );

  it('publishes loaded messages while optional chat config is still pending', async () => {
    const data = {
      id: 'chat-loading',
      name: 'Synthetic history',
      log: [
        {
          role: 'assistant',
          content: 'Synthetic visible history',
          timestamp: '2026-12-08T00:00:00Z',
        },
      ],
      logfile: 'chat-loading',
      branches: {},
      workspace: '.',
    };
    (primaryClient.getConversation as jest.Mock).mockResolvedValue(data);
    let resolveConfig!: (value: null) => void;
    getChatConfig.mockReturnValueOnce(
      new Promise<null>((resolve) => {
        resolveConfig = resolve;
      })
    );
    renderHook(() => useConversation('chat-loading'));
    await waitFor(() => expect(getChatConfig).toHaveBeenCalledWith('chat-loading'));
    const publishedBeforeConfig = conversations$
      .get('chat-loading')
      ?.data.log.peek()
      ?.some((message) => message.content === 'Synthetic visible history');
    await act(async () => resolveConfig(null));
    expect(publishedBeforeConfig).toBe(true);
    expect(conversations$.get('chat-loading')?.chatConfig.peek()).toBeNull();
  });

  it.each(['edit', 'rerun', 'regenerate'])(
    'preserves visible history when %s is clicked before config permits subscription',
    async (action) => {
      const log: Message[] = [
        { role: 'user', content: 'Original prompt', timestamp: 'prompt' },
        { role: 'assistant', content: 'Saved reply', timestamp: 'reply' },
        { role: 'system', content: 'Saved tool output', timestamp: 'output' },
      ];
      (primaryClient.getConversation as jest.Mock).mockResolvedValue({
        id: 'chat-loading',
        name: 'History',
        log,
        logfile: 'chat-loading',
        branches: {},
        workspace: '.',
      });
      let resolveConfig!: (value: null) => void;
      getChatConfig.mockReturnValueOnce(
        new Promise<null>((resolve) => {
          resolveConfig = resolve;
        })
      );
      // Exercise the real transport preflight rather than a permissive edit mock.
      const client = new ApiClient('http://127.0.0.1:5700');
      client.setConnected(true);
      primaryClient.editMessage = client.editMessage.bind(client);
      const originalFetch = global.fetch;
      const fetchMock = jest.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ log: [log[0]], branches: {} }),
      });
      global.fetch = fetchMock;
      const { result } = renderHook(() => useConversation('chat-loading'));
      try {
        await waitFor(() => expect(getChatConfig).toHaveBeenCalledWith('chat-loading'));
        expect(conversations$.get('chat-loading')!.data.log.peek()).toEqual(log);
        expect(subscribeToEvents).not.toHaveBeenCalled();
        await act(async () => {
          if (action === 'edit') await result.current.editMessage(0, 'Revised prompt', true);
          else if (action === 'rerun') await result.current.rerunFromMessage(1);
          else await result.current.regenerateMessage(1);
        });
        expect(fetchMock).not.toHaveBeenCalled();
        expect(step).not.toHaveBeenCalled();
        expect(rerunTools).not.toHaveBeenCalled();
        expect(conversations$.get('chat-loading')!.data.log.peek()).toEqual(log);
        expect(mockToast).toHaveBeenCalledWith(
          expect.objectContaining({
            description: 'Conversation is still connecting — retry when connected',
          })
        );
      } finally {
        await act(async () => resolveConfig(null));
        global.fetch = originalFetch;
      }
    }
  );

  it('does not apply chat config after switching conversations', async () => {
    // Already started: one that still waits for its first step goes on loading.
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    let resolveChatConfig: (value: null) => void = () => {};
    getChatConfig.mockReturnValueOnce(
      new Promise<null>((resolve) => {
        resolveChatConfig = resolve;
      })
    );

    const { rerender } = renderHook(({ conversationId }) => useConversation(conversationId), {
      initialProps: { conversationId: 'chat-placeholder' },
    });

    await waitFor(() => {
      expect(getChatConfig).toHaveBeenCalledWith('chat-placeholder');
    });

    initConversation(
      'chat-other',
      {
        id: 'chat-other',
        name: 'Other conversation',
        log: [],
        logfile: 'chat-other',
        branches: {},
        workspace: '.',
      },
      {}
    );
    rerender({ conversationId: 'chat-other' });

    await act(async () => {
      resolveChatConfig(null);
      await Promise.resolve();
    });

    expect(conversations$.get('chat-placeholder')?.chatConfig.peek()).toBeUndefined();
  });

  it('keeps Stop available when an idle handshake starts the initial step', async () => {
    conversations$.get('chat-placeholder')?.isGenerating.set(true);
    // Hold the request open to expose the interval before generation_started.
    step.mockReturnValueOnce(new Promise(() => {}));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());

    act(() => {
      eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] });
      eventHandlers!.onConnected!();
    });

    expect(step).toHaveBeenCalledTimes(1);
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(true);
    await act(async () => {
      await result.current.interruptGeneration();
    });
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);
    expect(interruptGenerationApi).toHaveBeenCalledWith('chat-placeholder');
  });

  it('clears placeholder initial-step state after subscription connects', async () => {
    renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      eventHandlers?.onConnected?.();
      await Promise.resolve();
    });

    expect(step).toHaveBeenCalledWith(
      'chat-placeholder',
      undefined,
      false,
      'main',
      undefined,
      undefined,
      undefined,
      undefined
    );
    expect(conversations$.get('chat-placeholder')?.needsInitialStep.get()).toBe(false);
    expect(conversations$.get('chat-placeholder')?.initialStepStream.get()).toBeUndefined();
    expect(
      Object.prototype.hasOwnProperty.call(
        conversations$.get('chat-placeholder')?.peek() ?? {},
        'initialStepStream'
      )
    ).toBe(false);
  });

  it('re-subscribes on the replacement client after a credential swap', async () => {
    const { rerender } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    // The stream established successfully on the first client.
    act(() => {
      setConnectionStatus('chat-placeholder', 'connected');
    });
    expect(conversations$.get('chat-placeholder')?.isConnected.get()).toBe(true);

    // A credential refresh swaps the pooled client: serverClients.ts disposes the
    // old one, closing its event stream, while the conversation still reports
    // "connected". The hook must re-subscribe on the replacement instead of
    // returning early and leaving the open chat without events (gptme#4028).
    const newSubscribeToEvents = jest.fn().mockResolvedValue(undefined);
    mockedUseApi.mockReturnValue({
      getClient: () => makeClient(newSubscribeToEvents),
      isConnected$: observable(true),
    } as any);

    rerender();

    await waitFor(() => {
      expect(newSubscribeToEvents).toHaveBeenCalledTimes(1);
    });
    // Only the replacement client subscribes; the disposed one is not re-used.
    expect(subscribeToEvents).toHaveBeenCalledTimes(1);
  });

  it('does not restart a live stream when a second instance mounts (split view)', async () => {
    const first = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });
    act(() => {
      setConnectionStatus('chat-placeholder', 'connected');
    });

    // Split view renders the same conversation twice on one client. The second
    // instance must see the shared subscription generation and return early
    // instead of re-subscribing and restarting the live stream.
    const second = renderHook(() => useConversation('chat-placeholder'));

    await act(async () => {
      await Promise.resolve();
    });

    expect(subscribeToEvents).toHaveBeenCalledTimes(1);

    first.unmount();
    second.unmount();
  });

  it('uses the latest generation settings for the initial step', async () => {
    renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    // Regression for gptme/gptme#3903: settings can change while the event
    // subscription is connecting; the initial step must read the store at
    // connection time instead of using values captured at subscription time.
    act(() => {
      conversations$.get('chat-placeholder')?.maxTokens.set(64);
      conversations$.get('chat-placeholder')?.temperature.set(0.2);
      conversations$.get('chat-placeholder')?.topP.set(0.8);
    });

    await act(async () => {
      eventHandlers?.onConnected?.();
      await Promise.resolve();
    });

    expect(step).toHaveBeenCalledWith(
      'chat-placeholder',
      undefined,
      false,
      'main',
      64,
      0.2,
      0.8,
      undefined
    );
  });

  it('honors Stop before the SSE session exists by cancelling the pending initial step', async () => {
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    const { result } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      await result.current.interruptGeneration();
    });

    expect(conversations$.get('chat-placeholder')?.needsInitialStep.get()).toBe(false);
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);
    expect(interruptGenerationApi).toHaveBeenCalledWith('chat-placeholder');

    await act(async () => {
      eventHandlers?.onConnected?.();
      await Promise.resolve();
    });

    expect(step).not.toHaveBeenCalled();
  });

  it('hides Stop even after onConnected already consumed the pending initial step', async () => {
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    const { result } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      eventHandlers?.onConnected?.();
      await Promise.resolve();
    });
    expect(step).toHaveBeenCalledTimes(1);

    await act(async () => {
      await result.current.interruptGeneration();
    });

    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);

    await act(async () => {
      eventHandlers?.onMessageStart?.();
    });

    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);
    expect(interruptGenerationApi).toHaveBeenCalledTimes(2);
  });

  it('clears generating when the initial step request fails', async () => {
    step.mockRejectedValueOnce(new Error('step failed'));
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      eventHandlers?.onConnected?.();
    });

    await waitFor(() => {
      expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);
    });
    expect(step).toHaveBeenCalled();
  });

  it.each([
    [
      'edit with truncation',
      async (result: { current: ReturnType<typeof useConversation> }) => {
        await result.current.editMessage(0, 'What is gptme?', true);
      },
    ],
    [
      'rerun',
      async (result: { current: ReturnType<typeof useConversation> }) => {
        rerunTools.mockRejectedValueOnce(new Error('no tools'));
        await result.current.rerunFromMessage(0);
      },
    ],
    [
      'regenerate',
      async (result: { current: ReturnType<typeof useConversation> }) => {
        conversations$.get('chat-placeholder')?.data.log.set([
          {
            role: 'user',
            content: 'What is gptme?',
            timestamp: '2026-06-07T00:00:00.000Z',
          },
          {
            role: 'assistant',
            content: 'An agent.',
            timestamp: '2026-06-07T00:00:01.000Z',
          },
        ]);
        await result.current.regenerateMessage(1);
      },
    ],
  ])('does not interrupt a later %s after Stop', async (_label, startGeneration) => {
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    const { result } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      await result.current.interruptGeneration();
    });
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);

    await act(async () => {
      await startGeneration(result);
    });
    expect(step).toHaveBeenCalled();

    await act(async () => {
      eventHandlers?.onMessageStart?.();
    });

    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(true);
    expect(interruptGenerationApi).toHaveBeenCalledTimes(1);
  });

  it.each([
    [
      'edit-with-truncation',
      (result: { current: ReturnType<typeof useConversation> }) =>
        result.current.editMessage(0, 'What is gptme?', true),
    ],
    [
      'rerun-of-a-non-last-message',
      (result: { current: ReturnType<typeof useConversation> }) =>
        result.current.rerunFromMessage(0),
    ],
    [
      'regenerate',
      (result: { current: ReturnType<typeof useConversation> }) =>
        result.current.regenerateMessage(1),
    ],
  ])('honors a Stop pressed while the %s request is in flight', async (_label, startGeneration) => {
    conversations$.get('chat-placeholder')?.data.log.set([
      {
        role: 'user',
        content: 'What is gptme?',
        timestamp: '2026-06-07T00:00:00.000Z',
      },
      {
        role: 'assistant',
        content: 'An agent.',
        timestamp: '2026-06-07T00:00:01.000Z',
      },
    ]);
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    // Hold the truncation request open so Stop lands while it is in flight.
    let resolveEdit: (value: { log: []; branches: Record<string, never> }) => void = () => {};
    editMessageApi.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveEdit = resolve;
      })
    );

    const { result } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    let pending: Promise<unknown> | undefined;
    act(() => {
      pending = startGeneration(result);
    });

    await act(async () => {
      await result.current.interruptGeneration();
    });

    await act(async () => {
      resolveEdit({ log: [], branches: {} });
      await pending;
    });

    await act(async () => {
      eventHandlers?.onMessageStart?.();
    });

    // The Stop is newer than the request: do not start generation, and do
    // not let a late onMessageStart resume it.
    expect(step).not.toHaveBeenCalled();
    expect(rerunTools).not.toHaveBeenCalled();
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);
    expect(interruptGenerationApi).toHaveBeenCalledTimes(2);
  });

  it('re-interrupts after a successful rerunTools that raced with Stop', async () => {
    conversations$.get('chat-placeholder')?.data.log.set([
      {
        role: 'user',
        content: 'What is gptme?',
        timestamp: '2026-06-07T00:00:00.000Z',
      },
      {
        role: 'assistant',
        content: 'An agent.',
        timestamp: '2026-06-07T00:00:01.000Z',
      },
    ]);
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    // Hold rerunTools itself open. Unlike the truncation-request race, a
    // successful rerun can start auto-confirm execution before it returns.
    let resolveRerun: (value: { status: string; tool_ids: string[] }) => void = () => {};
    rerunTools.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveRerun = resolve;
      })
    );

    const { result } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    let pending: Promise<unknown> | undefined;
    act(() => {
      // Last message: skip truncation and go straight to rerunTools.
      pending = result.current.rerunFromMessage(1);
    });

    await act(async () => {
      await result.current.interruptGeneration();
    });

    await act(async () => {
      resolveRerun({ status: 'ok', tool_ids: ['tool-1'] });
      await pending;
    });

    await act(async () => {
      eventHandlers?.onMessageStart?.();
    });

    expect(step).not.toHaveBeenCalled();
    expect(rerunTools).toHaveBeenCalledTimes(1);
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(false);
    // 1: user Stop while rerunTools is in flight
    // 2: post-success re-interrupt of the execution rerun started
    // 3: late onMessageStart still sees the stop flag
    expect(interruptGenerationApi).toHaveBeenCalledTimes(3);
  });

  it('re-interrupts leftover rerun tools before a later action that started in flight', async () => {
    conversations$.get('chat-placeholder')?.data.log.set([
      {
        role: 'user',
        content: 'What is gptme?',
        timestamp: '2026-06-07T00:00:00.000Z',
      },
      {
        role: 'assistant',
        content: 'An agent.',
        timestamp: '2026-06-07T00:00:01.000Z',
      },
    ]);
    conversations$.get('chat-placeholder')?.isGenerating.set(true);

    let resolveRerun: (value: { status: string; tool_ids: string[] }) => void = () => {};
    rerunTools.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveRerun = resolve;
      })
    );

    const { result } = renderHook(() => useConversation('chat-placeholder'));

    await waitFor(() => {
      expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    });

    let pendingRerun: Promise<unknown> | undefined;
    act(() => {
      pendingRerun = result.current.rerunFromMessage(1);
    });

    await act(async () => {
      await result.current.interruptGeneration();
    });

    let pendingEdit: Promise<unknown> | undefined;
    act(() => {
      pendingEdit = result.current.editMessage(0, 'What is gptme?', true);
    });

    await act(async () => {
      resolveRerun({ status: 'ok', tool_ids: ['tool-1'] });
      await pendingRerun;
      await pendingEdit;
    });

    await act(async () => {
      eventHandlers?.onMessageStart?.();
    });

    expect(rerunTools).toHaveBeenCalledTimes(1);
    expect(step).toHaveBeenCalledTimes(1);
    expect(conversations$.get('chat-placeholder')?.isGenerating.get()).toBe(true);
    // 1: user Stop while rerunTools is in flight
    // 2: old rerun re-interrupts leftover auto-confirm tools before the edit steps
    // Late onMessageStart belongs to the edit, so it must not interrupt again.
    expect(interruptGenerationApi).toHaveBeenCalledTimes(2);
  });

  it('updates implicit ownership when startup switches the primary server', async () => {
    const previousActiveServer = serverRegistry$.activeServerId.peek();
    const connected$ = observable(false);
    let client = primaryClient;
    mockedUseApi.mockReturnValue({
      getClient: () => client,
      isConnected$: connected$,
    } as any);
    const fleetClient = makeClient(jest.fn().mockResolvedValue(undefined));
    fleetClient.getConversation.mockResolvedValue({
      id: 'startup-chat',
      name: 'Fleet chat',
      log: [],
      logfile: 'startup-chat',
      branches: {},
      workspace: '.',
    });
    initConversation('startup-chat');
    serverRegistry$.activeServerId.set('local');
    const { rerender, unmount } = renderHook(() => useConversation('startup-chat'));
    try {
      expect(conversations$.get('startup-chat')!.serverId.get()).toBe('local');
      act(() => {
        client = fleetClient;
        serverRegistry$.activeServerId.set('fleet');
        connected$.set(true);
      });
      rerender();
      await waitFor(() =>
        expect(conversations$.get('startup-chat')!.data.name.get()).toBe('Fleet chat')
      );
      expect(conversations$.get('startup-chat')!.serverId.get()).toBe('fleet');
    } finally {
      unmount();
      serverRegistry$.activeServerId.set(previousActiveServer);
    }
  });

  it('ignores a previous owner’s delayed load after switching the same ID to another server', async () => {
    let resolveOldLoad!: (data: object) => void;
    const oldClient = makeClient(jest.fn().mockResolvedValue(undefined));
    oldClient.getConversation.mockReturnValue(
      new Promise((resolve) => {
        resolveOldLoad = resolve;
      })
    );
    const newClient = makeClient(jest.fn().mockResolvedValue(undefined));
    const payload = (name: string) => ({
      id: 'shared-id',
      name,
      log: [],
      logfile: 'shared-id',
      branches: {},
      workspace: '.',
    });
    newClient.getConversation.mockResolvedValue(payload('Server B chat'));
    mockedUseApi.mockReturnValue({
      getClient: (id: string) => (id === 'server-a' ? oldClient : newClient),
      isConnected$: observable(true),
    } as any);
    mockedGetClientForServer.mockImplementation(
      (id: string) => (id === 'server-a' ? oldClient : newClient) as never
    );
    initConversation('shared-id');
    const { rerender } = renderHook(({ owner }) => useConversation('shared-id', owner), {
      initialProps: { owner: 'server-a' },
    });
    await waitFor(() => expect(oldClient.getConversation).toHaveBeenCalled());
    rerender({ owner: 'server-b' });
    await waitFor(() =>
      expect(conversations$.get('shared-id')!.data.name.get()).toBe('Server B chat')
    );

    await act(async () => {
      resolveOldLoad(payload('Server A stale chat'));
    });

    expect(conversations$.get('shared-id')!.data.name.get()).toBe('Server B chat');
    expect(conversations$.get('shared-id')!.serverId.get()).toBe('server-b');
    expect(oldClient.subscribeToEvents).not.toHaveBeenCalled();
  });

  it('reloads a same-ID entry that was loaded from another server', async () => {
    initConversation('shared-id', {
      id: 'shared-id',
      name: 'Server A chat',
      log: [
        {
          role: 'user',
          content: 'Only on server A',
          timestamp: '2026-06-07T00:00:00.000Z',
        },
      ],
      logfile: 'shared-id',
      branches: {},
      workspace: '.',
    });
    conversations$.get('shared-id')!.serverId.set('server-a');
    // The previous owner's pooled client must have its live stream closed
    // before the reset, or its callbacks keep writing into the shared entry.
    const oldOwnerClose = jest.fn();
    mockedGetClientForServer.mockImplementation((id: string) =>
      id === 'server-a' ? ({ closeEventStream: oldOwnerClose } as never) : null
    );
    (primaryClient.getConversation as jest.Mock).mockResolvedValue({
      id: 'shared-id',
      name: 'Server B chat',
      log: [],
      logfile: 'shared-id',
      branches: {},
      workspace: '.',
    });

    renderHook(() => useConversation('shared-id', 'server-b'));

    await waitFor(() =>
      expect(conversations$.get('shared-id')!.data.name.get()).toBe('Server B chat')
    );
    expect(conversations$.get('shared-id')!.serverId.get()).toBe('server-b');
    expect(primaryClient.getConversation).toHaveBeenCalledWith(
      'shared-id',
      { limit: 50 },
      { detached: true }
    );
    expect(oldOwnerClose).toHaveBeenCalledWith('shared-id');
  });

  it('shows a retried message once, though a failed one is below it', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    jest.useFakeTimers({ now: new Date('2026-11-18T15:59:00Z') });
    await act(async () => {
      await result.current.sendMessage({ message: 'First' });
    });
    for (const [second, message] of ['A', 'B'].entries()) {
      jest.setSystemTime(new Date(`2026-11-18T15:59:1${second}Z`));
      sendMessageApi.mockRejectedValueOnce(new TypeError('Failed to fetch'));
      await act(async () => {
        await result.current.sendMessage({ message });
      });
    }
    // A arrived after all, with the server's own time.
    act(() =>
      eventHandlers!.onMessageAdded!(
        {
          role: 'user',
          content: 'A',
          timestamp: '2026-11-18T16:00:00Z',
        },
        sendMessageApi.mock.calls.at(-2)![1]._sendId
      )
    );
    const log = conversations$.get('chat-placeholder')!.data.log.get();
    expect(log.slice(-2).map((m) => [m.content, m._retry?.persistence])).toEqual([
      ['B', 'unknown'],
      ['A', 'saved'],
    ]);
    expect(log.filter((m) => m.content === 'A')).toHaveLength(1);
  });

  it('looks on the server whether an unconfirmed message was saved', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    jest.useFakeTimers();
    sendMessageApi.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Hello' });
    });
    const resync = primaryClient.resyncLogAfterReconnect as jest.Mock;
    resync.mockClear();
    act(() => void jest.advanceTimersByTime(3000));
    expect(resync).toHaveBeenCalledWith('chat-placeholder');
  });

  it.each(['before', 'after'])(
    'knows a message is saved when only the answer to its POST got lost (event %s the error)',
    async (order) => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      // The first send subscribes to the event stream.
      jest.useFakeTimers({ now: new Date('2026-11-18T15:59:00Z') });
      await act(async () => {
        await result.current.sendMessage({ message: 'First' });
      });
      jest.setSystemTime(new Date('2026-11-18T15:59:01Z'));
      const saved = () =>
        eventHandlers!.onMessageAdded!(
          {
            role: 'user',
            content: 'Hello',
            timestamp: '2026-11-18T16:00:00Z', // The server's own time
          },
          sendMessageApi.mock.calls.at(-1)![1]._sendId
        );
      sendMessageApi.mockImplementationOnce(async () => {
        if (order === 'before') saved();
        throw new TypeError('Failed to fetch');
      });
      await act(async () => {
        await result.current.sendMessage({ message: 'Hello' });
      });
      if (order === 'after') act(saved);

      const rows = conversations$
        .get('chat-placeholder')!
        .data.log.get()
        .filter((message) => message.content === 'Hello');
      expect(rows).toHaveLength(1);
      expect(rows[0]._retry?.persistence).toBe('saved');
      expect(rows[0]._status).toBe(order === 'before' ? 'sent' : 'failed');
      if (order === 'after') await act(async () => result.current.retryMessage(rows[0]));
      expect(sendMessageApi).toHaveBeenCalledTimes(2); // First, Hello
      expect(step).toHaveBeenCalledTimes(2);
    }
  );

  it.each([false, true])(
    'keeps a refusal retryable after a system error event (%s)',
    async (systemError) => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));

      // The event stream is subscribed when a message starts a generation, so
      // send once first; onError then covers the failure that arrives mid-turn.
      jest.useFakeTimers({ now: new Date('2026-11-18T15:59:00Z') });
      await act(async () => {
        await result.current.sendMessage({ message: 'Hello' });
      });
      jest.setSystemTime(new Date('2026-11-18T15:59:01Z'));
      mockToast.mockClear();

      // What the server forwards for an HTTP 402 from the LLM gateway: the
      // provider string, with no hint about what the user should do next.
      const providerError = 'Error code: 402 - Payment required';

      expect(eventHandlers).toBeDefined();
      act(() => {
        eventHandlers!.onMessageStart!();
        if (systemError) {
          eventHandlers!.onMessageAdded!({
            role: 'system',
            content: `Error: ${providerError}`,
            timestamp: '2026-11-18T16:00:00Z',
          });
        }
        eventHandlers!.onError!(providerError);
      });

      const log = conversations$.get('chat-placeholder')!.data.log.get();
      const last = log.find((message) => message.content === 'Hello')!;
      // The failure stays attached to the message that triggered it, so it
      // survives toast dismissal and a reload, instead of vanishing with the
      // discarded empty assistant bubble.
      expect(last.role).toBe('user');
      expect(last._status).toBe('failed');
      expect(last._error).toBe(providerError);

      // The toast is classified rather than labelled a generic "Error".
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          variant: 'destructive',
          title: 'Payment required',
          description: providerError,
        })
      );
      await act(async () => {
        await result.current.retryMessage(last);
      });
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(step).toHaveBeenCalledTimes(2);
      expect(
        conversations$
          .get('chat-placeholder')!
          .data.log.get()
          .map((message) => message.content)
      ).toEqual(log.map((message) => message.content));
      expect(
        conversations$
          .get('chat-placeholder')!
          .data.log.get()
          .find((message) => message.content === 'Hello')?._status
      ).toBe('sent');
      jest.useRealTimers();
    }
  );

  describe('with a host that explains its own credit refusals', () => {
    const outOfCredits = 'Error code: 402 - Your free daily allowance is used up.';
    const renderInHost = () =>
      renderHook(() => useConversation('chat-placeholder'), {
        wrapper: ({ children }) => (
          <EmbeddedContextProvider
            getCreditPurchaseUrl={(error, serverUrl) =>
              error === outOfCredits && serverUrl === getActiveServer()!.baseUrl
                ? '/account/credits'
                : undefined
            }
          >
            {children}
          </EmbeddedContextProvider>
        ),
      });
    const prompts = () =>
      conversations$
        .get('chat-placeholder')!
        .data.log.get()
        .filter((message) => message.role === 'user');

    it('raises no toast for a refusal kept on the message, and one for anything else', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderInHost();
      await act(async () => {
        await result.current.sendMessage({ message: 'Draw a chart' });
      });
      mockToast.mockClear();

      act(() => eventHandlers!.onError!(outOfCredits));
      expect(prompts().at(-1)).toMatchObject({ _status: 'failed', _error: outOfCredits });
      expect(mockToast).not.toHaveBeenCalled();

      await act(async () => {
        await result.current.sendMessage({ message: 'Try another model' });
      });
      mockToast.mockClear();
      act(() => eventHandlers!.onError!('Error code: 402 - Key limit exceeded'));
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ title: 'Payment required' })
      );
    });

    it.each([false, true])(
      'finds the prompt again after the server edited the log, truncated: %s',
      async (truncated) => {
        conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
        const { result } = renderInHost();
        await act(async () => {
          await result.current.sendMessage({ message: 'Draw a chart' });
        });
        mockToast.mockClear();
        const sent = prompts().at(-1)!;
        // The server writes the same instant as +00:00, and adds the answer of a tool call.
        const log: Message[] = [
          {
            role: 'user',
            content: sent.content,
            timestamp: sent.timestamp!.replace('Z', '000+00:00'),
          },
          { role: 'assistant', content: 'Drawing', timestamp: '2027-01-02T13:36:55.000000+00:00' },
          { role: 'system', content: 'saved', timestamp: '2027-01-02T13:36:59.000000+00:00' },
        ];
        act(() =>
          eventHandlers!.onConversationEdited!({
            index: 2,
            truncated,
            log,
            branches: { main: log },
          })
        );
        expect(conversations$.get('chat-placeholder')!.data.log.get()).toHaveLength(3);

        act(() => eventHandlers!.onError!(outOfCredits));
        // Truncation does not remove the identity of a surviving, unchanged prompt.
        expect(mockToast).not.toHaveBeenCalled();
        expect(prompts().at(-1)?._error).toBe(outOfCredits);
      }
    );

    it('clears server-owned fields omitted by an edit without losing local Retry', async () => {
      const conv$ = conversations$.get('chat-placeholder')!;
      conv$.needsInitialStep.set(false);
      const { result } = renderInHost();
      await act(async () => {
        await result.current.sendMessage({ message: 'Draw a chart' });
      });
      act(() => eventHandlers!.onError!(outOfCredits));
      const sent = prompts().at(-1)!;
      conv$.data.log.set([
        {
          ...sent,
          files: ['chart.csv'],
          file_hashes: { 'chart.csv': 'old-hash' },
          hide: true,
          metadata: { model: 'old-model' },
        },
      ]);
      // Message.to_dict() omits empty files/hashes and false flags.
      const log: Message[] = [{ role: 'user', content: sent.content, timestamp: sent.timestamp }];
      act(() =>
        eventHandlers!.onConversationEdited!({
          index: 0,
          truncated: false,
          log,
          branches: { main: log },
        })
      );
      expect(prompts().at(-1)).toMatchObject({
        _status: 'failed',
        _error: outOfCredits,
        _retry: sent._retry,
        _sendId: sent._sendId,
      });
      for (const field of ['files', 'file_hashes', 'hide', 'metadata']) {
        expect(prompts().at(-1)).not.toHaveProperty(field);
      }
    });

    it.each(
      (['earlier message', 'failed prompt attachments'] as const).flatMap((target) =>
        (['before', 'after'] as const).map((order) => [target, order] as const)
      )
    )(
      'keeps failed prompt state when editing %s with SSE %s the HTTP response',
      async (target, order) => {
        const conv$ = conversations$.get('chat-placeholder')!;
        conv$.needsInitialStep.set(false);
        const { result } = renderInHost();
        await act(async () => result.current.sendMessage({ message: 'Draw a chart' }));
        act(() => eventHandlers!.onError!(outOfCredits));
        const failed = prompts().at(-1)!;
        const index = target === 'earlier message' ? 0 : conv$.data.log.peek().length - 1;
        if (target === 'failed prompt attachments') {
          conv$.data.log[index].files.set(['chart.csv']);
        }
        // Independent, serialized HTTP/SSE snapshots contain no window-local fields.
        const log: Message[] = conv$.data.log.peek().map(({ role, content, timestamp }) => ({
          role,
          content,
          timestamp,
        }));
        if (target === 'earlier message') log[index].content = 'Explain gptme';
        const emitEdit = () =>
          eventHandlers!.onConversationEdited!({
            index,
            truncated: false,
            log: structuredClone(log),
            branches: { main: structuredClone(log) },
          });
        editMessageApi.mockImplementation(async () => {
          if (order === 'before') emitEdit();
          return { log: structuredClone(log), branches: { main: structuredClone(log) } };
        });
        await act(async () => {
          await result.current.editMessage(index, log[index].content, false, []);
        });
        const expectPreserved = () => {
          expect(prompts().at(-1)).toMatchObject({
            _status: 'failed',
            _error: outOfCredits,
            _retry: failed._retry,
          });
          expect(prompts().at(-1)).not.toHaveProperty('files');
          expect(conv$.data.branches.main.peek().at(-1)?._retry).toEqual(failed._retry);
        };
        expectPreserved();
        if (order === 'after') act(emitEdit);
        expectPreserved();
        await act(async () => result.current.retryMessage(prompts().at(-1)!));
        expect(sendMessageApi).toHaveBeenCalledTimes(1); // only the original send
        expect(step).toHaveBeenCalledTimes(2);
      }
    );

    it.each(
      (['edit', 'regenerate', 'rerun', 'rerun fallback'] as const).flatMap((action) =>
        (['before', 'after'] as const).map((order) => [action, order] as const)
      )
    )(
      'keeps the new Retry when a truncating %s event arrives %s its HTTP response',
      async (action, order) => {
        const conv$ = conversations$.get('chat-placeholder')!;
        conv$.needsInitialStep.set(false);
        const prompt: Message = {
          role: 'user',
          content: 'Draw a chart',
          timestamp: '2027-01-02T13:36:50.000000+00:00',
        };
        const reply: Message = {
          role: 'assistant',
          content: 'Drawing',
          timestamp: '2027-01-02T13:36:55.000000+00:00',
        };
        conv$.data.log.set([
          prompt,
          reply,
          { role: 'system', content: 'old output', timestamp: '2027-01-02T13:36:59Z' },
        ]);
        const editedPrompt = action === 'edit' ? { ...prompt, content: 'Draw a table' } : prompt;
        const rerun = action.startsWith('rerun');
        const log = rerun ? [editedPrompt, reply] : [editedPrompt];
        const emitEdit = () =>
          eventHandlers!.onConversationEdited!({
            index: rerun ? 1 : 0,
            truncated: true,
            log: structuredClone(log),
            branches: { main: structuredClone(log) },
          });
        // HTTP and SSE carry the same log_dict, but are deserialized independently.
        editMessageApi.mockImplementation(async () => {
          if (order === 'before') emitEdit();
          return { log: structuredClone(log), branches: { main: structuredClone(log) } };
        });
        if (action === 'rerun fallback') rerunTools.mockRejectedValueOnce(new Error('No tools'));
        const { result } = renderInHost();
        await waitFor(() => expect(eventHandlers).toBeDefined());
        await act(async () => {
          if (action === 'edit') await result.current.editMessage(0, editedPrompt.content, true);
          else if (action === 'regenerate') await result.current.regenerateMessage(1);
          else await result.current.rerunFromMessage(1);
        });
        expect(prompts().at(-1)?._retry).toBeDefined();
        mockToast.mockClear();
        act(() => {
          if (order === 'after') emitEdit();
          eventHandlers!.onError!(outOfCredits);
        });
        expect(prompts().at(-1)).toMatchObject({
          _status: 'failed',
          _error: outOfCredits,
          _retry: { persistence: 'saved' },
        });
        expect(mockToast).not.toHaveBeenCalled();
        await act(async () => result.current.retryMessage(prompts().at(-1)!));
        expect(sendMessageApi).not.toHaveBeenCalled();
        expect(step).toHaveBeenCalledTimes(action === 'rerun' ? 1 : 2);
      }
    );

    it.each([false, true])(
      'drops state from a rewritten prompt, truncated: %s',
      async (truncated) => {
        conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
        const { result } = renderInHost();
        await act(async () => {
          await result.current.sendMessage({ message: 'Draw a chart' });
        });
        act(() => eventHandlers!.onError!(outOfCredits));
        expect(prompts().at(-1)).toMatchObject({ _status: 'failed', _retry: expect.anything() });
        const timestamp = prompts().at(-1)!.timestamp;
        const log: Message[] = [{ role: 'user', content: 'Draw a table', timestamp }];
        act(() =>
          eventHandlers!.onConversationEdited!({
            index: 0,
            truncated,
            log,
            branches: { main: log },
          })
        );
        expect(prompts()).toEqual(log); // neither the error nor the Retry of the old text
      }
    );

    it('raises a toast when no message shows the refusal', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      renderInHost();
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onError!(outOfCredits));
      expect(prompts().at(-1)?._error).toBeUndefined();
      expect(mockToast).toHaveBeenCalledTimes(1);
    });

    it('raises no toast when the step request itself is refused', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderInHost();
      step.mockImplementationOnce(async () => {
        eventHandlers!.onError!(outOfCredits);
        throw new ApiClientError(outOfCredits, 500);
      });
      await act(async () => {
        await result.current.sendMessage({ message: 'Draw a chart' });
      });
      expect(prompts().at(-1)).toMatchObject({ _status: 'failed', _error: outOfCredits });
      expect(mockToast).not.toHaveBeenCalled();
    });

    it('raises no toast when a regenerated reply is refused', async () => {
      const conv$ = conversations$.get('chat-placeholder')!;
      conv$.needsInitialStep.set(false);
      const prompt: Message = { role: 'user', content: 'Draw a chart', timestamp: 'prompt' };
      conv$.data.log.set([prompt, { role: 'assistant', content: 'Done', timestamp: 'reply' }]);
      editMessageApi.mockResolvedValue({ log: [prompt], branches: {} });
      step.mockRejectedValueOnce(new ApiClientError(outOfCredits, 500));
      const { result } = renderInHost();
      await waitFor(() => expect(eventHandlers).toBeDefined());
      await act(async () => {
        await result.current.regenerateMessage(1);
      });
      expect(prompts().at(-1)).toMatchObject({ _status: 'failed', _error: outOfCredits });
      expect(mockToast).not.toHaveBeenCalled();
    });

    it('raises no toast when a step that waited for a busy server is refused', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderInHost();
      await waitFor(() => expect(eventHandlers).toBeDefined());
      jest.useFakeTimers();
      try {
        step.mockRejectedValue(new ApiClientError('Busy', 409));
        await act(async () => {
          const sent = result.current.sendMessage({ message: 'Draw a chart' });
          await jest.advanceTimersByTimeAsync(10_000);
          await sent;
        });
        step.mockReset();
        step.mockRejectedValueOnce(new ApiClientError(outOfCredits, 500));
        await act(async () => {
          eventHandlers!.onStepComplete!();
          await jest.advanceTimersByTimeAsync(0);
        });
      } finally {
        jest.useRealTimers();
      }
      expect(step).toHaveBeenCalledTimes(1);
      expect(prompts().at(-1)).toMatchObject({ _status: 'failed', _error: outOfCredits });
      expect(mockToast).not.toHaveBeenCalled();
    });

    it('raises no toast when the first step of a new chat is refused', async () => {
      step.mockRejectedValueOnce(new ApiClientError(outOfCredits, 500));
      renderInHost();
      await waitFor(() => expect(eventHandlers).toBeDefined());
      await act(async () => eventHandlers!.onConnected!());
      expect(prompts().at(-1)).toMatchObject({ _status: 'failed', _error: outOfCredits });
      act(() => eventHandlers!.onError!(outOfCredits)); // its event can come after the response
      expect(mockToast).not.toHaveBeenCalled();
    });
  });

  it.each([
    ['', 'streamed'],
    [' after a reconnect completed its row', 'folded'],
    [' without generation_started or tokens', 'missing'],
    [' after a reconnected reply finished and the next stream was missed', 'rebound'],
  ])(
    'replaces the streamed text with its saved copy when the provider fails%s',
    async (_, delivery) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      if (delivery === 'rebound') {
        act(() => {
          const initial = conversations$.get('chat-placeholder')!.data.log.peek()[0];
          replaceLog('chat-placeholder', [
            initial,
            {
              role: 'assistant',
              content: 'Earlier',
              timestamp: '2026-06-07T00:00:01Z',
              isComplete: false,
            } as Message,
          ]);
          eventHandlers!.onToken!(' reply');
          eventHandlers!.onMessageComplete!({
            role: 'assistant',
            content: 'Earlier reply',
            timestamp: '2026-06-07T00:00:01Z',
          });
        });
      }
      await act(async () => {
        await result.current.sendMessage({ message: 'A story' });
      });
      const error = 'Error code: 402 - Payment required';
      const saved: Message = {
        role: 'assistant',
        content: 'Once upon a time [INTERRUPTED]',
        timestamp: '2026-11-18T16:00:00.123456Z',
      };
      const system = (content: string, hide: boolean): Message => ({
        role: 'system',
        content,
        hide,
        timestamp: `2026-11-18T16:00:0${hide ? 1 : 2}Z`,
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const shown = () =>
        log$
          .get()
          .filter((message) => message.role === 'assistant')
          .map((message) => message.content);
      const earlier = delivery === 'rebound' ? ['Earlier reply'] : [];
      if (delivery !== 'missing' && delivery !== 'rebound') {
        act(() => {
          eventHandlers!.onMessageStart!();
          eventHandlers!.onToken!('Once upon a time\n\n```shell\nls');
        });
        await waitFor(() => expect(shown()).toEqual(['Once upon a time\n\n```shell\nls']));
      }
      act(() => {
        if (delivery === 'folded') {
          const row$ = log$[log$.length - 1];
          const { role, content, timestamp } = row$.peek();
          row$.set({ role, content, timestamp });
        }
        eventHandlers!.onMessageAdded!(system('LLM request failed: it broke off.', true));
        eventHandlers!.onMessageAdded!(system(`Error: ${error}`, false));
        eventHandlers!.onError!(error, saved);
      });
      expect(shown()).toEqual([...earlier, saved.content]);
      const roles = log$.get().map((message) => message.role);
      expect(roles.slice(-4)).toEqual(['user', 'assistant', 'system', 'system']);

      // A replay of the event after a reconnect adds nothing.
      act(() => eventHandlers!.onError!(error, saved));
      expect(shown()).toEqual([...earlier, saved.content]);

      const prompt = log$.get().find((message) => message.content === 'A story')!;
      expect(prompt._status).toBe('failed');
      (step as jest.Mock).mockClear();
      await act(async () => {
        await result.current.retryMessage(prompt);
      });
      expect(step).toHaveBeenCalledTimes(1);
    }
  );

  it('allows successive refusal diagnostics but does not blame a late upload', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Active prompt' });
    });
    const log$ = conversations$.get('chat-placeholder')!.data.log;
    const owner = log$.get().at(-1)!;
    for (const [index, error] of [
      'Error code: 402 - Payment required',
      'Error code: 401 - Unauthorized',
    ].entries()) {
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'system',
          content: `Error: ${error}`,
          timestamp: `error-${index}`,
        });
        eventHandlers!.onError!(error);
      });
      await act(async () => {
        await result.current.retryMessage(
          log$.get().find((message) => message.timestamp === owner.timestamp)!
        );
      });
    }
    expect(step).toHaveBeenCalledTimes(3);
    act(() => {
      log$.push({
        role: 'user',
        content: 'Late upload',
        timestamp: 'late-upload',
        _status: 'sent',
      });
      eventHandlers!.onError!('Error code: 402 - Payment required');
    });
    expect(log$.get().find((message) => message.timestamp === owner.timestamp)?._status).toBe(
      'failed'
    );
    expect(log$.get().at(-1)?._status).toBe('sent');
  });

  it('attributes a split-view refusal to the prompt sent by the second hook', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(subscribeToEvents).toHaveBeenCalledTimes(1));
    act(() => setConnectionStatus('chat-placeholder', 'connected'));
    const second = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await second.result.current.sendMessage({ message: 'Split-view prompt' });
    });
    expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
    expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)).toMatchObject({
      content: 'Split-view prompt',
      _status: 'failed',
    });
  });

  it.each(['backoff', 'deferred'])(
    'keeps active ownership while another step is %s',
    async (waiting) => {
      conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Active A' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const owner = log$.get().at(-1)!;
      jest.useFakeTimers({ now: new Date('2026-11-18T22:05:00Z') });
      act(() => eventHandlers!.onMessageStart!());
      jest.setSystemTime(new Date('2026-11-18T22:05:01Z'));
      try {
        step.mockRejectedValue(new ApiClientError('Busy', 409));
        let sending: Promise<void>;
        await act(async () => {
          sending = result.current.sendMessage({ message: 'Pending B' });
        });
        if (waiting === 'deferred') {
          for (const delay of [250, 500, 1000, 2000]) {
            await act(async () => {
              await jest.advanceTimersByTimeAsync(delay);
            });
          }
          await sending!;
        }
        act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
        expect(log$.get().find((message) => message.timestamp === owner.timestamp)?._status).toBe(
          'failed'
        );
        expect(log$.get().find((message) => message.content === 'Pending B')?._status).toBe('sent');
        step.mockResolvedValue(undefined);
        await act(async () => {
          if (waiting === 'backoff') await jest.runAllTimersAsync();
          else eventHandlers!.onStepComplete!();
          await sending!;
        });
        act(() => eventHandlers!.onError!('Error code: 401 - Unauthorized'));
        expect(log$.get().find((message) => message.content === 'Pending B')?._status).toBe(
          'failed'
        );
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('keeps a newly accepted prompt after the previous completion arrives during HTTP', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      await result.current.sendMessage({ message: 'Old turn' });
    });
    await new Promise((resolve) => setTimeout(resolve, 2));
    step.mockImplementationOnce(async () => {
      eventHandlers!.onStepComplete!();
    });
    await act(async () => {
      await result.current.sendMessage({ message: 'New turn' });
    });
    act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
    const log = conversations$.get('chat-placeholder')!.data.log.get();
    expect(log.find((m) => m.content === 'Old turn')?._status).toBe('sent');
    expect(log.find((m) => m.content === 'New turn')?._status).toBe('failed');
  });

  it('does not retain a rejected candidate when the previous completion races a 409', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      await result.current.sendMessage({ message: 'Old turn' });
    });
    await new Promise((resolve) => setTimeout(resolve, 2));
    jest.useFakeTimers();
    try {
      step.mockImplementationOnce(async () => {
        eventHandlers!.onStepComplete!();
        throw new ApiClientError('Busy', 409);
      });
      let sending!: Promise<void>;
      await act(async () => {
        sending = result.current.sendMessage({ message: 'Busy candidate' });
      });
      act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
      expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)?._status).toBe('sent');
      await act(async () => {
        await jest.runAllTimersAsync();
        await sending;
      });
    } finally {
      jest.useRealTimers();
    }
  });

  it('leaves no thinking bubble when a step ends without a reply', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      await result.current.sendMessage({ message: 'Run ls and nothing else' });
    });
    act(() => eventHandlers!.onMessageStart!());
    expect(conv$.data.log.get().at(-1)).toMatchObject({ role: 'assistant', content: '' });

    act(() => eventHandlers!.onStepComplete!());

    expect(conv$.data.log.get().at(-1)?.content).toBe('Run ls and nothing else');
    expect(conv$.isGenerating.get()).toBe(false);
  });

  it('leaves no thinking bubble when a steer follows an empty reply', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      await result.current.sendMessage({ message: 'Run ls and nothing else' });
    });
    const at = (second: number) => `2030-01-01T00:00:0${second}.000Z`;
    act(() => {
      eventHandlers!.onMessageStart!();
      eventHandlers!.onMessageAdded!({
        role: 'system',
        content: 'Model ended the turn with an empty reply.',
        timestamp: at(1),
        hide: true,
        metadata: { empty_reply: true },
      });
      // No step_complete: the queued steer goes on with a step of its own.
      eventHandlers!.onMessageAdded!({ role: 'user', content: 'And pwd', timestamp: at(2) });
      eventHandlers!.onMessageStart!();
      eventHandlers!.onMessageComplete!({ role: 'assistant', content: 'Done', timestamp: at(3) });
      eventHandlers!.onStepComplete!();
    });

    const replies = conv$.data.log.get().filter((message) => message.role === 'assistant');
    expect(replies.map((message) => message.content)).toEqual(['Done']);
  });

  it('releases a skipped tool turn before its confirmation HTTP response', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      await result.current.sendMessage({ message: 'Skip turn' });
    });
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell', content: 'pwd' }, false));
    (primaryClient.confirmTool as jest.Mock).mockImplementationOnce(async () => {
      eventHandlers!.onStepComplete!();
      return confirmed;
    });
    await act(async () => {
      await result.current.confirmTool('skip');
    });
    await new Promise((resolve) => setTimeout(resolve, 2));
    step.mockImplementationOnce(async () => {
      eventHandlers!.onError!('Error code: 402 - Payment required');
    });
    await act(async () => {
      await result.current.sendMessage({ message: 'After skip' });
    });
    const log = conversations$.get('chat-placeholder')!.data.log.get();
    expect(log.find((m) => m.content === 'Skip turn')?._status).toBe('sent');
    expect(log.find((m) => m.content === 'After skip')?._status).toBe('failed');
  });

  it('keeps the queue busy while Skip reserves its continuation', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell', content: 'pwd' }, false));
    let finish!: (value: ToolConfirmResult) => void;
    (primaryClient.confirmTool as jest.Mock).mockReturnValueOnce(
      new Promise<ToolConfirmResult>((resolve) => {
        finish = resolve;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    // Same busy predicate as ChatInput: clearing pendingTool must not flush its queue.
    expect(conv$.pendingTool.get()).toBeNull();
    expect(
      conv$.isGenerating.get() || !!conv$.executingTool.get() || !!conv$.pendingTool.get()
    ).toBe(true);
    act(() => eventHandlers!.onStepComplete!());
    expect(conv$.isGenerating.get()).toBe(false);
    await act(async () => {
      finish(confirmed);
      await skipping;
    });
    expect(conv$.isGenerating.get()).toBe(false);
  });

  it.each([false, true])(
    'reconciles duplicate Skip with server generating=%s',
    async (generating) => {
      const conv$ = conversations$.get('chat-placeholder')!;
      conv$.needsInitialStep.set(false);
      primaryClient.getSessions = jest.fn().mockResolvedValue([
        { conversation_id: 'chat-placeholder', generating },
        { conversation_id: 'another-chat', generating: true },
      ]);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() =>
        eventHandlers!.onToolPending!('skip-tool', { tool: 'shell', content: 'pwd' }, false)
      );
      confirmToolApi.mockResolvedValueOnce(duplicate);
      await act(async () => {
        await result.current.confirmTool('skip');
      });
      expect(conv$.isGenerating.get()).toBe(generating);
      expect(conv$.pendingTool.get()).toBeNull();
    }
  );

  const deferredSkip: ToolConfirmResult = {
    alreadyHandled: false,
    continuationStarted: false,
    pendingTools: [
      {
        tool_id: 'sibling',
        tooluse: { tool: 'shell', args: [], content: 'pwd' },
        auto_confirm: false,
      },
    ],
  };

  it('restores the next manual approval when Skip defers the reply', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
    confirmToolApi.mockResolvedValueOnce(deferredSkip);
    await act(async () => {
      await result.current.confirmTool('skip');
    });
    const conv$ = conversations$.get('chat-placeholder')!;
    expect(conv$.pendingTool.get()?.id).toBe('sibling');
    expect(conv$.isGenerating.get()).toBe(false);
  });

  it.each([
    'interrupt',
    'local stop',
    'generation',
    'tool pending',
    'tool executing',
    'tool complete',
    'message complete',
    'reconnect',
    'error',
  ])('does not restore a deferred Skip snapshot after newer %s', async (event) => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
    let finish!: (value: ToolConfirmResult) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise<ToolConfirmResult>((resolve) => {
        finish = resolve;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    await act(async () => {
      if (event === 'interrupt') eventHandlers!.onInterrupted!();
      if (event === 'local stop') await result.current.interruptGeneration();
      if (event === 'generation') eventHandlers!.onMessageStart!();
      if (event === 'tool pending')
        eventHandlers!.onToolPending!('new-tool', { tool: 'shell' }, false);
      if (event === 'tool executing') eventHandlers!.onToolExecuting!('sibling');
      if (event === 'tool complete') eventHandlers!.onToolComplete!('sibling', 1, true);
      if (event === 'message complete') {
        eventHandlers!.onMessageComplete!({ role: 'assistant', content: 'Finished' });
        eventHandlers!.onStepComplete!();
      }
      if (event === 'reconnect')
        eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] });
      if (event === 'error') eventHandlers!.onError!('Disconnected');
    });
    const conv$ = conversations$.get('chat-placeholder')!;
    const before = {
      pendingId: conv$.pendingTool.peek()?.id,
      generating: conv$.isGenerating.peek(),
    };
    await act(async () => {
      finish(deferredSkip);
      await skipping;
    });
    expect(conv$.pendingTool.get()?.id).toBe(before.pendingId);
    expect(conv$.isGenerating.get()).toBe(before.generating);
  });

  it.each(['executing', 'complete'])(
    'refreshes hidden approvals after sibling %s overtakes Skip',
    async (event) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
      let finish!: (value: ToolConfirmResult) => void;
      confirmToolApi.mockReturnValueOnce(
        new Promise<ToolConfirmResult>((resolve) => {
          finish = resolve;
        })
      );
      let skipping!: Promise<void>;
      act(() => {
        skipping = result.current.confirmTool('skip');
      });
      act(() => {
        if (event === 'executing') eventHandlers!.onToolExecuting!('running-sibling');
        else eventHandlers!.onToolComplete!('running-sibling', 1, true);
      });
      await act(async () => {
        finish(deferredSkip);
        await skipping;
      });
      expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
      // The old HTTP payload is never restored. The ordered tool snapshot
      // reveals the third tool, without reconnecting or losing live results.
      expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
      act(() =>
        eventHandlers!.onToolState!({
          generating: false,
          pendingTools: [
            {
              tool_id: 'third-tool',
              tooluse: { tool: 'shell', args: [], content: 'pwd' },
              auto_confirm: false,
            },
          ],
        })
      );
      expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('third-tool');
      expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(false);
    }
  );

  it('refreshes approvals when a generation boundary overtakes a deferred Skip', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
    let finish!: (value: ToolConfirmResult) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise<ToolConfirmResult>((resolve) => {
        finish = resolve;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    // Skip clears the card optimistically, so the skipped tool's own
    // step_complete now closes the turn and bumps generationRevision.
    act(() => eventHandlers!.onStepComplete!());
    await act(async () => {
      finish(deferredSkip);
      await skipping;
    });
    // The stale snapshot must not be restored, but the server still holds the
    // remaining approval: without a refresh it stays hidden forever.
    expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
    act(() =>
      eventHandlers!.onToolState!({
        generating: false,
        pendingTools: [
          {
            tool_id: 'elder-tool',
            tooluse: { tool: 'shell', args: [], content: 'pwd' },
            auto_confirm: false,
          },
        ],
      })
    );
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('elder-tool');
  });

  it.each(['interrupted event', 'newer approval'])(
    'applies approval snapshots again after Stop once an %s arrives',
    async (settledBy) => {
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onToolPending!('canceled', { tool: 'shell' }, false));
      await act(async () => {
        await result.current.interruptGeneration();
      });
      const snapshot = (id: string) => ({
        generating: false,
        pendingTools: [
          {
            tool_id: id,
            tooluse: { tool: 'shell', args: [], content: 'pwd' },
            auto_confirm: false,
          },
        ],
      });
      // Queued before the server handled Stop: must not restore a canceled card.
      act(() => eventHandlers!.onToolState!(snapshot('stale')));
      expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
      expect(conversations$.get('chat-placeholder')!.announcedTools!.get()).toEqual([]);

      // Another viewer reruns two tools and skips the one displayed here.
      act(() => {
        if (settledBy === 'interrupted event') eventHandlers!.onInterrupted!();
        else eventHandlers!.onToolPending!('skipped', { tool: 'shell' }, false);
      });
      act(() => eventHandlers!.onToolState!(snapshot('remaining')));
      expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('remaining');
    }
  );

  it('does not reopen a stopped turn from a snapshot taken before the Stop', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const conv$ = conversations$.get('chat-placeholder')!;
    act(() => eventHandlers!.onMessageStart!());
    expect(conv$.toolTurnOpen.get()).toBe(true);
    await act(async () => {
      await result.current.interruptGeneration();
    });
    const running = { generating: true, pendingTools: [] };
    act(() => eventHandlers!.onToolState!(running));
    expect(conv$.toolTurnOpen.get()).toBe(false);
    act(() => eventHandlers!.onReconnectState!({ ...running, resumed: true, reconnectAttempt: 1 }));
    expect(conv$.toolTurnOpen.get()).toBe(false);

    // Another viewer's turn whose end was missed: a snapshot can still close it.
    act(() => eventHandlers!.onMessageStart!());
    act(() => eventHandlers!.onToolExecuting!('theirs'));
    expect(conv$.toolTurnOpen.get()).toBe(true);
    act(() => eventHandlers!.onToolState!({ generating: false, pendingTools: [] }));
    expect(conv$.toolTurnOpen.get()).toBe(false);

    // Once the server has settled the Stop, its snapshots decide again.
    act(() => eventHandlers!.onInterrupted!());
    act(() => eventHandlers!.onToolState!(running));
    expect(conv$.toolTurnOpen.get()).toBe(true);
  });

  it('asks for a snapshot after silence even if the client returns no promise', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    jest.useFakeTimers();
    try {
      act(() => eventHandlers!.onMessageStart!());
      act(() => eventHandlers!.onMessageComplete!({ role: 'assistant', content: 'Reply' }));
      // The stub's refreshEventState returns undefined.
      act(() => jest.advanceTimersByTime(5000));
      expect(primaryClient.refreshEventState).toHaveBeenCalledWith('chat-placeholder');
    } finally {
      jest.useRealTimers();
    }
  });

  it('ignores a late Skip failure after a new approval arrives', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
    let reject!: (error: Error) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise((_, fail) => {
        reject = fail;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    act(() => eventHandlers!.onToolPending!('new-tool', { tool: 'shell' }, false));
    await act(async () => {
      reject(new ApiClientError('Busy', 409));
      await skipping;
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()?.id).toBe('new-tool');
    expect(mockToast).not.toHaveBeenCalled();
  });

  it('ignores duplicate Skip reconciliation overtaken by a new generation', async () => {
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
    confirmToolApi.mockResolvedValueOnce(duplicate);
    let finish!: (sessions: object[]) => void;
    primaryClient.getSessions = jest.fn().mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      })
    );
    let skipping!: Promise<void>;
    await act(async () => {
      skipping = result.current.confirmTool('skip');
    });
    expect(primaryClient.getSessions).toHaveBeenCalledTimes(1);
    act(() => eventHandlers!.onMessageStart!());
    await act(async () => {
      finish([]);
      await skipping;
    });
    expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(true);
  });

  it('ignores a delayed Skip snapshot after switching the same conversation ID to another server', async () => {
    const newClient = makeClient(jest.fn().mockResolvedValue(undefined));
    newClient.getConversation.mockResolvedValue({
      id: 'chat-placeholder',
      name: 'Server B',
      log: [],
      logfile: 'chat-placeholder',
      branches: {},
      workspace: '.',
    });
    mockedUseApi.mockReturnValue({
      getClient: (id: string) => (id === 'server-b' ? newClient : primaryClient),
      isConnected$: observable(true),
    } as unknown as ReturnType<typeof useApi>);
    const { result, rerender } = renderHook(
      ({ owner }) => useConversation('chat-placeholder', owner),
      { initialProps: { owner: 'server-a' } }
    );
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell' }, false));
    let finish!: (value: ToolConfirmResult) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise<ToolConfirmResult>((resolve) => {
        finish = resolve;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    rerender({ owner: 'server-b' });
    await waitFor(() =>
      expect(conversations$.get('chat-placeholder')!.data.name.get()).toBe('Server B')
    );
    await act(async () => {
      finish(deferredSkip);
      await skipping;
    });
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
    expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(false);
  });

  it('uses shared event state when Skip comes from a second hook instance', async () => {
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => setConnectionStatus('chat-placeholder', 'connected'));
    const firstHandlers = eventHandlers!;
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    act(() => firstHandlers.onToolPending!('skip-tool', { tool: 'shell' }, false));
    let finish!: (value: ToolConfirmResult) => void;
    confirmToolApi.mockReturnValueOnce(
      new Promise<ToolConfirmResult>((resolve) => {
        finish = resolve;
      })
    );
    let skipping!: Promise<void>;
    act(() => {
      skipping = result.current.confirmTool('skip');
    });
    act(() => firstHandlers.onMessageStart!());
    await act(async () => {
      finish(deferredSkip);
      await skipping;
    });
    expect(subscribeToEvents).toHaveBeenCalledTimes(1);
    expect(conversations$.get('chat-placeholder')!.pendingTool.get()).toBeNull();
    expect(conversations$.get('chat-placeholder')!.isGenerating.get()).toBe(true);
  });

  it('releases the Skip reservation when confirmation fails', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onToolPending!('skip-tool', { tool: 'shell', content: 'pwd' }, false));
    (primaryClient.confirmTool as jest.Mock).mockRejectedValueOnce(new ApiClientError('Busy', 409));
    await act(async () => {
      await expect(result.current.confirmTool('skip')).rejects.toThrow('Busy');
    });
    expect(conv$.isGenerating.get()).toBe(false);
  });

  it('releases failed rerun ownership before the next early refusal', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const prompt = conv$.data.log.get()[0];
    conv$.data.log.set([
      prompt,
      { role: 'assistant', content: 'Old answer', timestamp: 'old-answer' },
    ]);
    rerunTools.mockRejectedValueOnce(new Error('No tool uses found'));
    step.mockRejectedValueOnce(new ApiClientError('Step failed', 500));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      await result.current.rerunFromMessage(1);
    });
    expect(conv$.generationPrompt.get()).toBeUndefined();
    step.mockImplementationOnce(async () => {
      eventHandlers!.onError!('Error code: 402 - Payment required');
    });
    await act(async () => {
      await result.current.sendMessage({ message: 'After failed rerun' });
    });
    expect(conv$.data.log.get()[0]._status).not.toBe('failed');
    expect(conv$.data.log.get().at(-1)).toMatchObject({
      content: 'After failed rerun',
      _status: 'failed',
    });
  });

  it('attributes an SSE refusal to the pending prompt, not an older accepted one', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(true);
    const prompt = conv$.data.log.get()[0];
    // The initial step (started from the connect handshake, outside the
    // generation chain) owns the conversation while a new prompt's step is
    // still awaiting its HTTP response.
    step.mockImplementation(() => new Promise(() => {}));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    act(() => eventHandlers!.onConnected!());
    await act(async () => {
      void result.current.sendMessage({ message: 'Prompt B' });
    });
    const log = conv$.data.log.get();
    const a = prompt;
    const b = log.find((message) => message.content === 'Prompt B');
    expect(b).toBeDefined();
    expect(conv$.generationPrompt.get()).toBe(a!.timestamp);
    expect(conv$.pendingGenerationPrompt.get()).toBe(b!.timestamp);

    act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));

    const after = conv$.data.log.get();
    expect(after.find((message) => message.timestamp === a!.timestamp)!._status).not.toBe('failed');
    expect(after.find((message) => message.timestamp === b!.timestamp)!._status).toBe('failed');
  });

  it('ignores message_added for rows a reconnect resync already restored', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const prompt = conv$.data.log.get()[0];
    const reply: Message = {
      role: 'assistant',
      content: 'Done',
      timestamp: '2026-11-25T10:00:01Z',
    };
    const output: Message = {
      role: 'system',
      content: 'tool output',
      timestamp: '2026-11-25T10:00:02Z',
    };
    // The resync GET added both saved rows before their events arrived.
    conv$.data.log.set([prompt, reply, output]);
    act(() => {
      eventHandlers!.onMessageAdded!({ ...reply, timestamp: '2026-11-25T10:00:01.000000+00:00' });
      eventHandlers!.onMessageAdded!(output);
    });
    expect(conv$.data.log.get()).toEqual([prompt, reply, output]);
  });

  // The last two are shown in friendlier words than the row the server saves.
  it.each([
    ['Error code: 402 - Payment required', 500],
    ['No model specified and no default model set', 400],
    ["Error code: 402 - {'error': {'message': 'requires more credits', 'code': 402}}", 500],
  ])(
    'keeps Retry when initial HTTP refusal precedes its SSE diagnostic: %s',
    async (text, code) => {
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      log$[0]._retry.set({ persistence: 'saved', options: { stream: false } });
      step.mockRejectedValueOnce(new ApiClientError(text, code));
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      await act(async () => {
        eventHandlers!.onConnected!();
      });
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'system',
          content: `Error: ${text}`,
          timestamp: 'delayed-error',
        });
        eventHandlers!.onError!(text);
      });
      await act(async () => {
        await result.current.retryMessage(log$[0].get());
      });
      expect(step).toHaveBeenCalledTimes(2);
      expect(sendMessageApi).not.toHaveBeenCalled();
    }
  );

  it.each([
    [
      'input box',
      "openai-subscription may have retired gpt-5.4, or your account can't use it.\nCodex API error 400: {}",
    ],
    ['chat settings', 'Error code: 429 - Rate limit reached'],
  ])('retries after the provider answered, with the model from the %s', async (from, text) => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    step.mockRejectedValueOnce(new ApiClientError(text, 500));
    await act(async () => {
      await result.current.sendMessage({ message: 'Hello', options: { model: 'mock/refused' } });
    });
    const prompt = () => conv$.data.log.get().find((message) => message.content === 'Hello')!;
    expect(prompt()._status).toBe('failed');
    act(() => {
      eventHandlers!.onMessageAdded!({
        role: 'system',
        content: '<budget:token_budget>1000000</budget:token_budget>',
        hide: true,
        timestamp: 'budget',
      });
      eventHandlers!.onMessageAdded!({
        role: 'system',
        content: `Error: ${text}`,
        timestamp: 'error',
      });
      eventHandlers!.onError!(text);
      if (from === 'chat settings')
        conv$.chatConfig.set({ chat: { model: 'mock/picked-since' } } as never);
    });
    const picked = from === 'input box' ? { model: 'mock/picked-since' } : undefined;
    await act(async () => {
      await result.current.retryMessage(prompt(), picked);
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(step.mock.calls[1][1]).toBe('mock/picked-since');
    expect(sendMessageApi).toHaveBeenCalledTimes(1);

    // Something newer still withholds it.
    act(() => {
      conv$.data.log.push({ role: 'user', content: 'Another window', timestamp: 'newer' });
    });
    await act(async () => {
      await result.current.retryMessage(prompt());
    });
    expect(step).toHaveBeenCalledTimes(2);
  });

  it.each([
    ['no model was picked', undefined, undefined, undefined, 'high'],
    [
      'only the model was picked since',
      'mock/refused',
      { model: 'mock/picked', reasoningEffort: undefined },
      'mock/picked',
      'high',
    ],
    [
      'the effort was reset too',
      'mock/refused',
      { model: 'mock/picked', reasoningEffort: '' },
      'mock/picked',
      '',
    ],
  ])('retries with the right effort when %s', async (_case, sent, picked, model, effort) => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    conv$.chatConfig.set({ chat: { model: 'mock/refused' } } as never);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    step.mockRejectedValueOnce(new ApiClientError('Error code: 429 - Rate limit reached', 500));
    await act(async () => {
      await result.current.sendMessage({
        message: 'Hello',
        options: { model: sent, reasoningEffort: 'high' },
      });
    });
    const prompt = conv$.data.log.get().find((message) => message.content === 'Hello')!;
    await act(async () => {
      await result.current.retryMessage(prompt, picked);
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(step.mock.calls[1][1]).toBe(model);
    expect(step.mock.calls[1]).toContain(effort);
  });

  it.each(['edit', 'rerun', 'regenerate'])('owns refusals from %s generation', async (action) => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const prompt = conv$.data.log.get()[0];
    conv$.data.log.set([
      prompt,
      { role: 'assistant', content: 'Old answer', timestamp: 'old-answer' },
    ]);
    editMessageApi.mockResolvedValue({ log: [prompt], branches: {} });
    rerunTools.mockRejectedValueOnce(new Error('no tools'));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      if (action === 'edit') await result.current.editMessage(0, prompt.content, true);
      else if (action === 'rerun') await result.current.rerunFromMessage(0);
      else await result.current.regenerateMessage(1);
    });
    act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
    expect(conv$.data.log.get()[0]._status).toBe('failed');
    await act(async () => {
      await result.current.retryMessage(conv$.data.log.get()[0]);
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(sendMessageApi).not.toHaveBeenCalled();
  });

  it('attributes an early SSE refusal before the step HTTP response', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    step.mockImplementationOnce(async () => {
      eventHandlers!.onError!('Error code: 402 - Payment required');
      throw new ApiClientError('Error code: 402 - Payment required', 500);
    });
    await act(async () => {
      await result.current.sendMessage({ message: 'Early refusal' });
    });
    expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)).toMatchObject({
      content: 'Early refusal',
      _status: 'failed',
      _retry: {
        continuation: [],
        diagnostics: ['Error: Error code: 402 - Payment required'],
      },
    });
  });

  it('gives a new prompt ownership after the previous prompt was refused', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    jest.useFakeTimers({ now: new Date('2026-11-18T22:10:00Z') });
    try {
      await act(async () => {
        await result.current.sendMessage({ message: 'Refused A' });
      });
      act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
      jest.setSystemTime(new Date('2026-11-18T22:10:01Z'));
      step.mockImplementationOnce(async () => {
        eventHandlers!.onMessageAdded!({
          role: 'system',
          content: 'Error: Error code: 401 - Unauthorized',
          timestamp: 'b-diagnostic',
        });
        eventHandlers!.onError!('Error code: 401 - Unauthorized');
        throw new ApiClientError('Error code: 401 - Unauthorized', 500);
      });
      await act(async () => {
        await result.current.sendMessage({ message: 'Refused B' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const b = log$.get().find((message) => message.content === 'Refused B')!;
      expect(b._retry?.diagnostics).toContain('Error: Error code: 401 - Unauthorized');
      await act(async () => {
        await result.current.retryMessage(b);
      });
      expect(step).toHaveBeenCalledTimes(3);
      expect(sendMessageApi).toHaveBeenCalledTimes(2);
    } finally {
      jest.useRealTimers();
    }
  });

  it.each(['local', 'server', 'completed'])(
    'does not retain a %s prompt as owner of the next early refusal',
    async (ending) => {
      conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      jest.useFakeTimers({ now: new Date('2026-11-18T22:15:00Z') });
      try {
        let finishStep!: () => void;
        step.mockReturnValueOnce(
          new Promise<void>((resolve) => {
            finishStep = resolve;
          })
        );
        let sending!: Promise<void>;
        await act(async () => {
          sending = result.current.sendMessage({ message: 'Old A' });
        });
        await act(async () => {
          if (ending === 'local') await result.current.interruptGeneration();
          else if (ending === 'server') eventHandlers!.onInterrupted!();
          else eventHandlers!.onStepComplete!();
          finishStep();
          await sending;
        });
        jest.setSystemTime(new Date('2026-11-18T22:15:01Z'));
        const error = 'Error code: 401 - Unauthorized';
        step.mockImplementationOnce(async () => {
          eventHandlers!.onMessageAdded!({
            role: 'system',
            content: `Error: ${error}`,
            timestamp: 'b-error',
          });
          eventHandlers!.onError!(error);
          throw new ApiClientError(error, 500);
        });
        await act(async () => {
          await result.current.sendMessage({ message: 'New B' });
        });
        const log$ = conversations$.get('chat-placeholder')!.data.log;
        expect(log$.get().find((message) => message.content === 'Old A')?._status).toBe('sent');
        const b = log$.get().find((message) => message.content === 'New B')!;
        expect(b._retry?.diagnostics).toContain(`Error: ${error}`);
        await act(async () => {
          await result.current.retryMessage(b);
        });
        expect(step).toHaveBeenCalledTimes(3);
        expect(sendMessageApi).toHaveBeenCalledTimes(2);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it.each(['pending', 'executing'])(
    'keeps ownership across step_complete with a %s manual tool',
    async (toolState) => {
      conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Confirm a tool' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const prompt = log$.get().at(-1)!;
      // Keep the streamed placeholder's timestamp distinct from the sent prompt.
      await new Promise((resolve) => setTimeout(resolve, 2));
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'assistant',
          content: 'Tool call',
          timestamp: 'call',
        });
        eventHandlers!.onToolPending!('tool-1', { tool: 'shell', content: 'pwd' }, false);
      });
      if (toolState === 'executing') {
        await act(async () => {
          await result.current.confirmTool('confirm');
        });
        act(() => {
          eventHandlers!.onToolExecuting!('tool-1');
        });
      }
      act(() => {
        eventHandlers!.onStepComplete!();
      });
      if (toolState === 'pending') {
        await act(async () => {
          await result.current.confirmTool('confirm');
        });
        act(() => {
          eventHandlers!.onToolExecuting!('tool-1');
        });
      }
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'tool',
          content: '/workspace',
          timestamp: 'result',
        });
        eventHandlers!.onToolComplete!('tool-1', 10, true);
        eventHandlers!.onMessageStart!();
        eventHandlers!.onMessageAdded!({
          role: 'system',
          content: 'Error: Error code: 402 - Payment required',
          timestamp: 'error',
        });
        eventHandlers!.onError!('Error code: 402 - Payment required');
      });
      const failed = log$.get().find((message) => message.timestamp === prompt.timestamp)!;
      expect(failed._status).toBe('failed');
      await act(async () => {
        await result.current.retryMessage(failed);
      });
      expect(step).toHaveBeenCalledTimes(2);
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(editMessageApi).not.toHaveBeenCalled();
    }
  );

  it.each([401, 402])('offers Retry for an HTTP-500-wrapped initial %s refusal', async (status) => {
    const log$ = conversations$.get('chat-placeholder')!.data.log;
    log$[0]._retry.set({ persistence: 'saved', options: { stream: false } });
    step.mockRejectedValueOnce(new ApiClientError(`Error code: ${status} - Provider refused`, 500));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      eventHandlers!.onConnected!();
    });
    expect(log$[0]._status.get()).toBe('failed');
    await act(async () => {
      await result.current.retryMessage(log$[0].get());
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(sendMessageApi).not.toHaveBeenCalled();
  });

  it('offers Retry for an HTTP-only initial-step refusal', async () => {
    const log$ = conversations$.get('chat-placeholder')!.data.log;
    log$[0]._retry.set({ persistence: 'saved', options: { stream: false } });
    step.mockRejectedValueOnce(new ApiClientError('Unauthorized', 401));
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    await act(async () => {
      eventHandlers!.onConnected!();
    });
    expect(log$[0]._status.get()).toBe('failed');
    await act(async () => {
      await result.current.retryMessage(log$[0].get());
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(sendMessageApi).not.toHaveBeenCalled();
  });

  it.each(['user', 'assistant', 'system', 'tool'] as const)(
    'withholds continuation Retry after newer %s activity',
    async (role) => {
      conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Refused turn' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const prompt = log$.get().at(-1)!;
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'assistant',
          content: 'Tool call',
          timestamp: 'call',
        });
        eventHandlers!.onMessageAdded!({
          role: 'tool',
          content: 'Tool result',
          timestamp: 'result',
        });
        eventHandlers!.onError!('Error code: 402 - Payment required');
        log$.push({ role, content: 'New activity', timestamp: 'new' });
      });
      await act(async () => {
        await result.current.retryMessage(
          log$.get().find((message) => message.timestamp === prompt.timestamp)!
        );
      });
      expect(step).toHaveBeenCalledTimes(1);
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
    }
  );

  it('retries a refused tool continuation without reposting or truncating the turn', async () => {
    conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Run a tool' });
    });
    const log$ = conversations$.get('chat-placeholder')!.data.log;
    const prompt = log$.get().at(-1)!;
    act(() => {
      eventHandlers!.onMessageAdded!({
        role: 'assistant',
        content: '```shell\npwd\n```',
        timestamp: 'tool-call',
      });
      eventHandlers!.onMessageAdded!({
        role: 'tool',
        content: '/workspace',
        timestamp: 'tool-result',
      });
      eventHandlers!.onMessageAdded!({
        role: 'system',
        content: 'Error: Error code: 402 - Payment required',
        timestamp: 'refusal',
      });
      eventHandlers!.onError!('Error code: 402 - Payment required');
      eventHandlers!.onMessageAdded!({
        role: 'system',
        content: '<budget:token_budget>1000000</budget:token_budget>',
        hide: true,
        timestamp: 'budget',
      });
    });
    const history = log$
      .get()
      .map(({ role, content, timestamp }) => ({ role, content, timestamp }));
    await act(async () => {
      await result.current.retryMessage(
        log$.get().find((message) => message.timestamp === prompt.timestamp)!
      );
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
    expect(
      log$.get().map(({ role, content, timestamp }) => ({ role, content, timestamp }))
    ).toEqual(history);
    expect(log$.get().find((message) => message.timestamp === prompt.timestamp)?._status).toBe(
      'sent'
    );
    expect(editMessageApi).not.toHaveBeenCalled();
  });

  it.each([
    ['equivalent timestamp', '2026-11-21T02:00:00.123456+00:00', '/workspace', 2],
    ['different microsecond', '2026-11-21T02:00:00.123457+00:00', '/workspace', 1],
    ['changed content', '2026-11-21T02:00:00.123456+00:00', '/other', 1],
  ] as const)(
    'revalidates a refused continuation after history refresh: %s',
    async (_scenario, refreshedTimestamp, refreshedContent, stepCount) => {
      conversations$.get('chat-placeholder')!.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Run a tool' });
      });
      const log$ = conversations$.get('chat-placeholder')!.data.log;
      const prompt = log$.get().at(-1)!;
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'tool',
          content: '/workspace',
          timestamp: '2026-11-21T02:00:00.123456Z',
        });
        eventHandlers!.onError!('Error code: 402 - Payment required');
        const index = log$.get().findIndex((message) => message.role === 'tool');
        log$[index].timestamp.set(refreshedTimestamp);
        log$[index].content.set(refreshedContent);
      });
      const history = log$
        .get()
        .map(({ role, content, timestamp }) => ({ role, content, timestamp }));
      await act(async () => {
        await result.current.retryMessage(
          log$.get().find((message) => message.timestamp === prompt.timestamp)!
        );
      });
      expect(step).toHaveBeenCalledTimes(stepCount);
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(
        log$.get().map(({ role, content, timestamp }) => ({ role, content, timestamp }))
      ).toEqual(history);
      expect(editMessageApi).not.toHaveBeenCalled();
    }
  );

  it('does not resurrect a superseded step owner after the newer HTTP acknowledgment', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const first = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const second = renderHook(() => useConversation('chat-placeholder'));
    let acknowledgeOld!: () => void;
    step.mockImplementationOnce(() => new Promise<void>((resolve) => (acknowledgeOld = resolve)));
    let oldSend!: Promise<void>;
    await act(async () => {
      oldSend = first.result.current.sendMessage({ message: 'Superseded step' });
    });
    await new Promise((resolve) => setTimeout(resolve, 2));
    await act(async () => {
      await second.result.current.sendMessage({ message: 'Accepted newer step' });
    });
    await act(async () => {
      acknowledgeOld();
      await oldSend;
    });
    act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
    const log = conv$.data.log.get();
    expect(log.find((message) => message.content === 'Superseded step')?._status).toBe('sent');
    expect(log.find((message) => message.content === 'Accepted newer step')?._status).toBe(
      'failed'
    );
  });

  it.each(['newer peer prompt', 'missing server identity'])(
    'does not restore an old owner after reconnect with %s',
    async (scenario) => {
      const conv$ = conversations$.get('chat-placeholder')!;
      conv$.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Old browser turn' });
      });
      act(() => {
        eventHandlers!.onError!('Connection lost and max reconnects reached');
        // The browser missed the completed old turn and a peer's new prompt.
        eventHandlers!.onReconnectState!({
          generating: true,
          latestUserTimestamp:
            scenario === 'newer peer prompt'
              ? new Date(Date.now() + 1000).toISOString()
              : undefined,
          pendingTools: [],
        });
        eventHandlers!.onError!('Error code: 402 - Payment required');
      });
      const prompt = conv$.data.log.get().at(-1)!;
      expect(prompt._status).toBe('sent');
      expect(prompt._error).toBeFalsy();
      expect(conv$.generationPrompt.peek()).toBeUndefined();
      expect(step).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['confirm', 'skip'] as const)(
    'restores inline Retry when a reconnected tool is %s',
    async (action) => {
      const conv$ = conversations$.get('chat-placeholder')!;
      conv$.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Reconnect this turn' });
      });
      const prompt = conv$.data.log.get().at(-1)!;
      act(() => {
        eventHandlers!.onMessageAdded!({
          role: 'assistant',
          content: 'Tool call',
          timestamp: 'tool-call',
        });
        eventHandlers!.onToolPending!('tool-1', { tool: 'shell', content: 'pwd' }, false);
        eventHandlers!.onStepComplete!();
        eventHandlers!.onError!('Connection lost and max reconnects reached');
        // Repeated connection failures must not discard the recovery candidate.
        eventHandlers!.onError!('Connection lost and max reconnects reached');
        eventHandlers!.onConnected!();
        eventHandlers!.onReconnectState!({
          generating: false,
          latestUserTimestamp: prompt.timestamp,
          pendingTools: [
            {
              tool_id: 'tool-1',
              tooluse: { tool: 'shell', content: 'pwd' },
              auto_confirm: false,
            },
          ],
        });
      });
      (primaryClient.confirmTool as jest.Mock).mockImplementationOnce(async () => {
        if (action === 'confirm') {
          eventHandlers!.onToolExecuting!('tool-1');
          eventHandlers!.onToolComplete!('tool-1', 10, true);
        }
        eventHandlers!.onMessageAdded!({
          role: 'system',
          content: 'Error: Error code: 402 - Payment required',
          timestamp: 'refusal',
        });
        eventHandlers!.onError!('Error code: 402 - Payment required');
        return confirmed;
      });
      await act(async () => {
        await result.current.confirmTool(action);
      });
      const failed = conv$.data.log
        .get()
        .find((message) => message.timestamp === prompt.timestamp)!;
      expect(failed._status).toBe('failed');
      await act(async () => {
        await result.current.retryMessage(failed);
      });
      expect(step).toHaveBeenCalledTimes(2);
      expect(sendMessageApi).toHaveBeenCalledTimes(1);
      expect(editMessageApi).not.toHaveBeenCalled();
    }
  );

  it.each(['stop', 'server interruption', 'idle reconnect', 'newer prompt'])(
    'does not recover a disconnected owner after %s',
    async (supersededBy) => {
      const conv$ = conversations$.get('chat-placeholder')!;
      conv$.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'Disconnected turn' });
      });
      act(() => eventHandlers!.onError!('Connection lost and max reconnects reached'));
      if (supersededBy === 'stop') {
        await act(async () => {
          await result.current.interruptGeneration();
        });
      } else if (supersededBy === 'server interruption') {
        act(() => eventHandlers!.onInterrupted!());
      } else if (supersededBy === 'idle reconnect') {
        act(() => eventHandlers!.onReconnectState!({ generating: false, pendingTools: [] }));
      } else {
        await new Promise((resolve) => setTimeout(resolve, 2));
        await act(async () => {
          await result.current.sendMessage({ message: 'Newer turn' });
        });
      }
      act(() => {
        eventHandlers!.onReconnectState!({ generating: true, pendingTools: [] });
        eventHandlers!.onError!('Error code: 402 - Payment required');
      });
      expect(
        conv$.data.log.get().find((message) => message.content === 'Disconnected turn')?._status
      ).toBe('sent');
      if (supersededBy === 'newer prompt') {
        expect(
          conv$.data.log.get().find((message) => message.content === 'Newer turn')?._status
        ).toBe('failed');
      }
    }
  );

  it('retains a disconnected same-prompt candidate through 409 backoff', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    jest.useFakeTimers();
    try {
      step.mockImplementationOnce(async () => {
        eventHandlers!.onError!('Connection lost and max reconnects reached');
        throw new ApiClientError('Busy', 409);
      });
      step.mockRejectedValueOnce(new ApiClientError('Busy', 409));
      let sending!: Promise<void>;
      await act(async () => {
        sending = result.current.sendMessage({ message: 'Recover during backoff' });
      });
      const prompt = conv$.data.log.peek().at(-1)!;
      await act(async () => {
        await jest.advanceTimersByTimeAsync(250);
      });
      act(() => {
        eventHandlers!.onError!('Connection lost and max reconnects reached');
        eventHandlers!.onReconnectState!({
          generating: true,
          latestUserTimestamp: prompt.timestamp,
          pendingTools: [],
        });
        eventHandlers!.onError!('Error code: 402 - Payment required');
      });
      expect(conv$.data.log.peek().find((m) => m.timestamp === prompt.timestamp)?._status).toBe(
        'failed'
      );
      await act(async () => {
        await jest.runAllTimersAsync();
        await sending;
      });
    } finally {
      jest.useRealTimers();
    }
  });

  it('does not recover a different prompt within the same millisecond', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const timestamp = '2026-11-20T10:00:00.123456Z';
    conv$.data.log.set([
      {
        role: 'user',
        content: 'Old turn',
        timestamp,
        _retry: { persistence: 'saved', options: {} },
      },
    ]);
    conv$.generationPrompt.set(timestamp);
    act(() => {
      eventHandlers!.onError!('Connection lost and max reconnects reached');
      eventHandlers!.onReconnectState!({
        generating: true,
        latestUserTimestamp: '2026-11-20T10:00:00.123457+00:00',
        pendingTools: [],
      });
      eventHandlers!.onError!('Error code: 402 - Payment required');
    });
    expect(conv$.data.log.peek()[0]._status).not.toBe('failed');
    expect(result.current).toBeDefined();
  });

  it('withholds reconnect ownership when two prompts have the exact same timestamp', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    renderHook(() => useConversation('chat-placeholder'));
    await waitFor(() => expect(eventHandlers).toBeDefined());
    const timestamp = '2026-11-20T10:00:00.123Z';
    conv$.data.log.set(
      ['Completed old turn', 'New peer turn'].map((content) => ({
        role: 'user' as const,
        content,
        timestamp,
        _status: 'sent' as const,
        _retry: { persistence: 'saved' as const, options: {} },
      }))
    );
    conv$.generationPrompt.set(timestamp);
    act(() => {
      eventHandlers!.onError!('Connection lost and max reconnects reached');
      eventHandlers!.onReconnectState!({
        generating: true,
        latestUserTimestamp: timestamp,
        pendingTools: [],
      });
    });
    expect(conv$.generationPrompt.peek()).toBeUndefined();
    act(() => eventHandlers!.onError!('Error code: 402 - Payment required'));
    for (const prompt of conv$.data.log.peek()) {
      expect(prompt._status).toBe('sent');
      expect(prompt._error).toBeUndefined();
      expect(prompt._retry?.continuation).toBeUndefined();
    }
    expect(conv$.disconnectedGenerationPrompt.peek()).toBeUndefined();
  });

  it('restores ownership for a still-generating turn after reconnect', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Still active on server' });
    });
    act(() => {
      eventHandlers!.onError!('Connection lost and max reconnects reached');
      eventHandlers!.onReconnectState!({
        generating: true,
        latestUserTimestamp: conv$.data.log.peek().at(-1)!.timestamp,
        pendingTools: [],
      });
      eventHandlers!.onError!('Error code: 401 - Unauthorized');
    });
    const failed = conv$.data.log.get().at(-1)!;
    expect(failed._status).toBe('failed');
    await act(async () => {
      await result.current.retryMessage(failed);
    });
    expect(step).toHaveBeenCalledTimes(2);
    expect(sendMessageApi).toHaveBeenCalledTimes(1);
  });

  it('does not blame a disconnected turn for the next prompt early refusal', async () => {
    const conv$ = conversations$.get('chat-placeholder')!;
    conv$.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Disconnected turn' });
    });
    act(() => eventHandlers!.onError!('Connection lost and max reconnects reached'));
    await new Promise((resolve) => setTimeout(resolve, 2));
    step.mockImplementationOnce(async () => {
      eventHandlers!.onError!('Error code: 402 - Payment required');
    });
    await act(async () => {
      await result.current.sendMessage({ message: 'New refused turn' });
    });
    const log = conv$.data.log.get();
    expect(log.find((message) => message.content === 'Disconnected turn')?._status).toBe('sent');
    expect(log.find((message) => message.content === 'New refused turn')?._status).toBe('failed');
  });

  it('does not mark a saved prompt failed when the event stream loses its connection', async () => {
    conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
    const { result } = renderHook(() => useConversation('chat-placeholder'));
    await act(async () => {
      await result.current.sendMessage({ message: 'Still generating' });
    });
    act(() => {
      eventHandlers!.onError!('Connection lost and max reconnects reached');
    });
    expect(conversations$.get('chat-placeholder')!.data.log.get().at(-1)).toMatchObject({
      content: 'Still generating',
      _status: 'sent',
    });
  });

  describe('host analytics', () => {
    let analytics: HostAnalyticsDetail[];
    const listener = (event: Event) => {
      analytics.push((event as CustomEvent<HostAnalyticsDetail>).detail);
    };
    const toolEvents = () => analytics.filter((a) => a.event === 'tool_confirmation_resolved');
    const messageEvents = () => analytics.filter((a) => a.event === 'user_message_sent');

    beforeEach(() => {
      analytics = [];
      window.addEventListener(HOST_ANALYTICS_EVENT, listener);
    });

    afterEach(() => {
      window.removeEventListener(HOST_ANALYTICS_EVENT, listener);
    });

    // The emitted-once registry is per window, so every test uses its own tool IDs.
    const showPrompt = async (toolId: string) => {
      const hook = renderHook(() => useConversation('chat-placeholder'));
      await waitFor(() => expect(eventHandlers).toBeDefined());
      act(() => eventHandlers!.onToolPending!(toolId, { tool: 'shell', content: 'ls' }, false));
      return hook;
    };

    it.each([
      ['confirm', undefined, 'accept_once'],
      ['auto', { count: 999999 }, 'accept_turn'],
      ['auto', { count: 5 }, 'accept_turn'],
      ['skip', undefined, 'skip'],
      ['edit', { content: 'pwd' }, 'edit'],
    ] as const)('reports a %s answer at a prompt as %s', async (action, options, decision) => {
      const toolId = `analytics-${action}-${JSON.stringify(options ?? {})}`;
      const { result } = await showPrompt(toolId);
      expect(toolEvents()).toEqual([]);
      await act(async () => {
        await result.current.confirmTool(action, options);
      });
      expect(toolEvents()).toEqual([
        {
          event: 'tool_confirmation_resolved',
          properties: {
            conversation_id: 'chat-placeholder',
            tool: 'shell',
            decision,
            approval_source: 'prompt',
          },
        },
      ]);
      // The analytics decision is not sent to the server.
      expect(confirmToolApi.mock.calls[0][3]).not.toHaveProperty('decision');
    });

    it('reports Accept for this session as accept_session', async () => {
      const { result } = await showPrompt('analytics-session');
      await act(async () => {
        await result.current.confirmTool('confirm', { decision: 'accept_session' });
      });
      expect(toolEvents().map((a) => a.properties)).toEqual([
        expect.objectContaining({ decision: 'accept_session', approval_source: 'prompt' }),
      ]);
    });

    it('does not report an approval another viewer already handled', async () => {
      const { result } = await showPrompt('analytics-duplicate');
      confirmToolApi.mockResolvedValueOnce(duplicate);
      await act(async () => {
        await result.current.confirmTool('confirm');
      });
      expect(toolEvents()).toEqual([]);
    });

    it('does not report a failed approval, then reports its successful retry once', async () => {
      const { result } = await showPrompt('analytics-failed');
      confirmToolApi.mockRejectedValueOnce(new ApiClientError('Approval failed', 500));
      await act(async () => {
        await expect(result.current.confirmTool('skip')).rejects.toThrow('Approval failed');
      });
      expect(toolEvents()).toEqual([]);
      await act(async () => {
        await result.current.confirmTool('skip');
      });
      expect(toolEvents()).toHaveLength(1);
    });

    it('reports a sent user message once, with its source and no content', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({
          message: 'secret prompt',
          options: { sendSource: 'queue', files: ['a.txt'] },
        });
      });
      expect(messageEvents()).toEqual([
        {
          event: 'user_message_sent',
          properties: {
            conversation_id: 'chat-placeholder',
            has_files: true,
            new_conversation: false,
            source: 'queue',
          },
        },
      ]);
      expect(JSON.stringify(analytics)).not.toContain('secret prompt');
    });

    it('defaults the source to the composer', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'hi' });
      });
      expect(messageEvents().map((a) => a.properties)).toEqual([
        expect.objectContaining({ source: 'composer', has_files: false }),
      ]);
    });

    it('does not report a rejected send, and reports its Retry as retry', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      sendMessageApi.mockRejectedValueOnce(new ApiClientError('Bad request', 400));
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'try again' });
      });
      expect(messageEvents()).toEqual([]);
      const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
      expect(failed._retry?.persistence).toBe('rejected');
      await act(async () => {
        await result.current.retryMessage(failed);
      });
      expect(messageEvents().map((a) => a.properties)).toEqual([
        expect.objectContaining({ source: 'retry' }),
      ]);
    });

    it('does not report a Retry that only restarts generation for a saved message', async () => {
      conversations$.get('chat-placeholder')?.needsInitialStep.set(false);
      step.mockRejectedValueOnce(new Error('generation unavailable'));
      const { result } = renderHook(() => useConversation('chat-placeholder'));
      await act(async () => {
        await result.current.sendMessage({ message: 'saved once' });
      });
      const failed = conversations$.get('chat-placeholder')!.data.log.get().at(-1)!;
      await act(async () => {
        await result.current.retryMessage(failed);
      });
      expect(messageEvents()).toHaveLength(1);
    });
  });
});
