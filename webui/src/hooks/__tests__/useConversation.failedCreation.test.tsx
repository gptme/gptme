import { act, renderHook, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { useConversation } from '@/hooks/useConversation';
import { ApiClient, ApiClientError } from '@/utils/api';
import { conversations$ } from '@/stores/conversations';

let mockClient: ApiClient;
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: mockClient,
    getClient: () => mockClient,
    isConnected$: observable(true),
    connectionConfig: { baseUrl: 'http://localhost:5700', authToken: null, useAuthToken: false },
  }),
}));
jest.mock('@/components/ui/use-toast', () => ({ useToast: () => ({ toast: jest.fn() }) }));
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({ settings: {}, updateSettings: jest.fn() }),
}));
jest.mock('@/utils/audio', () => ({ playChime: jest.fn().mockResolvedValue(undefined) }));
jest.mock('@/utils/notifications', () => ({
  notifyGenerationComplete: jest.fn().mockResolvedValue(undefined),
  notifyToolConfirmation: jest.fn(),
}));

function connect() {
  mockClient = new ApiClient('http://localhost:5700');
  mockClient.setConnected(true);
  jest.spyOn(mockClient, 'getChatConfig').mockResolvedValue(null as any);
  jest.spyOn(mockClient, 'step').mockResolvedValue(undefined);
  jest.spyOn(mockClient, 'interruptGeneration').mockResolvedValue(undefined);
}

const originalEventSource = global.EventSource;
const eventSource = jest.fn(() => ({ close: jest.fn() }));
beforeEach(() => {
  conversations$.set(new Map());
  localStorage.clear();
  eventSource.mockClear();
  global.EventSource = eventSource as unknown as typeof EventSource;
  jest.spyOn(console, 'warn').mockImplementation(() => {});
  connect();
});
afterEach(() => {
  global.EventSource = originalEventSource;
  jest.restoreAllMocks();
});

it.each([
  ['the disk was full', new ApiClientError('The disk is full.', 507)],
  ['only the response was lost', new ApiClientError('Conversation already exists', 409)],
])('Retry creates a chat again after a failed creation (%s)', async (_, second) => {
  const create = jest
    .spyOn(mockClient, 'createConversation')
    .mockRejectedValueOnce(new ApiClientError('The disk is full.', 507));
  const post = jest.spyOn(mockClient, 'sendMessage');
  jest.spyOn(mockClient, 'subscribeToEvents').mockImplementation(async (id, callbacks) => {
    await mockClient.waitForConversationCreation(id).catch(() => {});
    if (conversations$.get(id)!.data.log[0]._status.get() === 'sent') callbacks.onConnected?.();
  });
  const id = await mockClient.createConversationWithPlaceholder('First', { model: 'test/m' });
  const first = () => conversations$.get(id)!.data.log.get()[0];
  const { result } = renderHook(() => useConversation(id));
  await waitFor(() => expect(first()._status).toBe('failed'));
  expect(first()).toMatchObject({
    _error: 'The disk is full.',
    _retry: { persistence: 'uncreated' },
  });
  expect(conversations$.get(id)!.isGenerating.get()).toBe(false);
  expect(mockClient.step).not.toHaveBeenCalled();

  if (second.status === 409) create.mockRejectedValueOnce(second);
  else create.mockRejectedValueOnce(second).mockResolvedValueOnce({} as any);
  await act(async () => result.current.retryMessage(first()));
  if (second.status !== 409) {
    // Still full: Retry stays available.
    await waitFor(() => expect(first()._status).toBe('failed'));
    await act(async () => result.current.retryMessage(first()));
  }
  await waitFor(() => expect(mockClient.step).toHaveBeenCalledTimes(1));
  expect(first()).toMatchObject({ content: 'First', _status: 'sent' });
  expect(new Set(create.mock.calls.map(([logfile]) => logfile))).toEqual(new Set([id]));
  expect(create.mock.lastCall![1]).toMatchObject([{ content: 'First' }]);
  expect(post).not.toHaveBeenCalled();
});

it.each([
  ['the server refused', new ApiClientError('The disk is full.', 507), 0],
  ['the answer was lost', new TypeError('Failed to fetch'), 1],
  ['a proxy gave up', new ApiClientError('Bad gateway', 502), 1],
  ['it was never sent', null, 0],
])(
  'opens a stream after a failed creation only if the chat may exist (%s)',
  async (_, error, streams) => {
    if (error) jest.spyOn(mockClient, 'createConversation').mockRejectedValue(error);
    else mockClient.setConnected(false);
    const id = await mockClient.createConversationWithPlaceholder('First');
    await mockClient.waitForConversationCreation(id).catch(() => {});
    await waitFor(() => expect(conversations$.get(id)!.data.log[0]._status.get()).toBe('failed'));
    await mockClient.subscribeToEvents(id, {
      onError: jest.fn(),
    } as unknown as Parameters<ApiClient['subscribeToEvents']>[1]);
    expect(eventSource).toHaveBeenCalledTimes(streams);
    mockClient.closeEventStream(id);
  }
);

it.each([
  ['the stream has connected since', async () => {}],
  ['the client was replaced', async () => connect()],
  [
    'Stop was pressed before',
    async (hook: ReturnType<typeof useConversation>) => hook.interruptGeneration(),
  ],
])('Retry still gets an answer when %s', async (_, before) => {
  jest
    .spyOn(mockClient, 'createConversation')
    .mockRejectedValueOnce(new TypeError('Failed to fetch'));
  jest.spyOn(ApiClient.prototype, 'subscribeToEvents').mockImplementation(async function (
    this: ApiClient,
    id,
    callbacks
  ) {
    await this.waitForConversationCreation(id).catch(() => {});
    callbacks.onConnectionState?.({ status: 'connected' });
    callbacks.onConnected?.();
  });
  const id = await mockClient.createConversationWithPlaceholder('First');
  const first = () => conversations$.get(id)!.data.log.get()[0];
  const { result, rerender } = renderHook(() => useConversation(id));
  await waitFor(() => expect(first()._status).toBe('failed'));
  await waitFor(() => expect(conversations$.get(id)!.isConnected.get()).toBe(true));
  await act(async () => before(result.current));
  rerender();

  const create = jest
    .spyOn(mockClient, 'createConversation')
    .mockRejectedValueOnce(new ApiClientError('Conversation already exists', 409));
  await act(async () => result.current.retryMessage(first()));
  await waitFor(() => expect(mockClient.step).toHaveBeenCalledTimes(1));
  expect(create.mock.lastCall![0]).toBe(id);
  expect(first()).toMatchObject({ content: 'First', _status: 'sent' });
});
