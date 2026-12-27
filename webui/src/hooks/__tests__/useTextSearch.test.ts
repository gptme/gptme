import { act, renderHook } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { useTextSearch } from '../useTextSearch';
import { serverRegistry$ } from '@/stores/servers';
import { openHit } from '@/utils/openAtMessage';

const searchMessages = jest.fn();
const makeApi = () => ({ isConnected$: observable(true), searchMessages });
let api = makeApi();
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ api }) }));

const hit = (id: string) => ({ id });
const settle = () => act(async () => void (await jest.advanceTimersByTimeAsync(300)));

describe('useTextSearch', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    searchMessages.mockReset();
    api = makeApi();
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('searches once typing pauses, and goes on with older conversations', async () => {
    searchMessages.mockResolvedValueOnce({ hits: [hit('new')], next_cursor: 'c1' });
    const { result, rerender } = renderHook(({ q }) => useTextSearch(q), {
      initialProps: { q: 'boil' },
    });
    rerender({ q: ' boiler ' });
    expect(result.current.isSearching).toBe(true);
    await settle();
    expect(searchMessages.mock.calls).toEqual([['boiler', undefined]]);
    expect(result.current).toMatchObject({ hits: [hit('new')], hasOlder: true });

    searchMessages.mockResolvedValueOnce({ hits: [hit('old')], next_cursor: null });
    await act(async () => result.current.searchOlder());
    expect(searchMessages).toHaveBeenLastCalledWith('boiler', 'c1');
    expect(result.current).toMatchObject({
      hits: [hit('new'), hit('old')],
      hasOlder: false,
      isSearching: false,
    });
  });

  it('replaces the hit of a conversation that changed and was searched again', async () => {
    const moved = { ...hit('new'), message_index: 1 };
    searchMessages.mockResolvedValueOnce({ hits: [hit('new')], next_cursor: 'c1' });
    searchMessages.mockResolvedValueOnce({ hits: [moved, hit('old')], next_cursor: null });
    const { result } = renderHook(() => useTextSearch('boiler'));
    await settle();
    await act(async () => result.current.searchOlder());
    expect(result.current.hits).toMatchObject([moved, hit('old')]);
  });

  it('opens a hit on its searching server even when another server has the same id', async () => {
    const previous = serverRegistry$.activeServerId.peek();
    serverRegistry$.activeServerId.set('server-a');
    try {
      searchMessages.mockResolvedValueOnce({ hits: [hit('letter')], next_cursor: null });
      const { result } = renderHook(() => useTextSearch('boiler'));
      await settle();
      // A loaded sidebar summary on B must not claim this older result from A.
      const navigate = jest.fn();
      openHit(navigate, result.current.hits[0], result.current.query);
      expect(navigate).toHaveBeenCalledWith(
        '/chat/letter?server=server-a',
        expect.objectContaining({
          state: { openAt: expect.objectContaining({ conversationId: 'letter' }) },
        })
      );
    } finally {
      serverRegistry$.activeServerId.set(previous);
    }
  });

  it('drops an answer to an earlier query', async () => {
    let answer!: (page: unknown) => void;
    searchMessages.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    searchMessages.mockResolvedValueOnce({ hits: [hit('second')], next_cursor: null });
    const { result, rerender } = renderHook(({ q }) => useTextSearch(q), {
      initialProps: { q: 'first' },
    });
    await settle();
    rerender({ q: 'second' });
    await act(async () => answer({ hits: [hit('first')], next_cursor: null }));
    expect(result.current.hits).toEqual([]);
    await settle();
    expect(result.current.hits).toEqual([
      { ...hit('second'), serverId: serverRegistry$.activeServerId.peek() },
    ]);
  });

  it('keeps older loaded hits and cursor across a reconnect that succeeds', async () => {
    searchMessages.mockResolvedValueOnce({ hits: [hit('new')], next_cursor: 'c1' });
    searchMessages.mockResolvedValueOnce({ hits: [hit('old')], next_cursor: 'c2' });
    searchMessages.mockResolvedValueOnce({ hits: [hit('newest'), hit('new')], next_cursor: 'c1' });
    const { result } = renderHook(() => useTextSearch('boiler'));
    await settle();
    await act(async () => result.current.searchOlder());
    expect(result.current).toMatchObject({ hits: [hit('new'), hit('old')], hasOlder: true });

    act(() => api.isConnected$.set(false));
    act(() => api.isConnected$.set(true));
    await settle();
    expect(result.current).toMatchObject({
      hits: [hit('newest'), hit('new'), hit('old')],
      hasOlder: true,
      isSearching: false,
    });

    searchMessages.mockResolvedValueOnce({ hits: [hit('older')], next_cursor: null });
    await act(async () => result.current.searchOlder());
    expect(searchMessages).toHaveBeenLastCalledWith('boiler', 'c2');
    expect(result.current).toMatchObject({
      hits: [hit('newest'), hit('new'), hit('old'), hit('older')],
      hasOlder: false,
    });
  });

  it('keeps query params in openHit even without URLSearchParams.prototype.size', () => {
    const desc = Object.getOwnPropertyDescriptor(URLSearchParams.prototype, 'size');
    Object.defineProperty(URLSearchParams.prototype, 'size', {
      value: undefined,
      configurable: true,
    });
    try {
      const navigate = jest.fn();
      openHit(
        navigate,
        { id: 'letter', message_index: 2, snippet: 'boiler', serverId: 'server-a' } as never,
        'boiler',
        { queryString: 'search=boiler' }
      );
      expect(navigate).toHaveBeenCalledWith(
        '/chat/letter?search=boiler&server=server-a',
        expect.any(Object)
      );
    } finally {
      if (desc) Object.defineProperty(URLSearchParams.prototype, 'size', desc);
    }
  });

  it('keeps what is on screen through a reconnect whose search fails', async () => {
    searchMessages.mockResolvedValueOnce({ hits: [hit('new')], next_cursor: null });
    searchMessages.mockRejectedValueOnce(new Error('dropped'));
    const { result } = renderHook(() => useTextSearch('boiler'));
    await settle();
    act(() => api.isConnected$.set(false));
    act(() => api.isConnected$.set(true));
    await settle();
    expect(searchMessages).toHaveBeenCalledTimes(2);
    expect(result.current).toMatchObject({ hits: [hit('new')], isSearching: false });
  });

  it('keeps what is on screen when the client of the same server is replaced', async () => {
    searchMessages.mockResolvedValueOnce({ hits: [hit('new')], next_cursor: 'c1' });
    searchMessages.mockResolvedValueOnce({ hits: [hit('old')], next_cursor: null });
    const { result, rerender } = renderHook(() => useTextSearch('boiler'));
    await settle();
    await act(async () => result.current.searchOlder());
    expect(result.current.hits).toHaveLength(2);
    // The pooled client is swapped on a credential refresh (hourly on gptme.ai).
    api = makeApi();
    rerender();
    await settle();
    expect(searchMessages).toHaveBeenCalledTimes(2);
    expect(result.current.hits).toHaveLength(2);
  });

  it('clears what is on screen when another server becomes active', async () => {
    const previous = serverRegistry$.activeServerId.peek();
    serverRegistry$.activeServerId.set('server-a');
    try {
      searchMessages.mockResolvedValueOnce({ hits: [hit('a')], next_cursor: null });
      const { result } = renderHook(() => useTextSearch('boiler'));
      await settle();
      expect(result.current.hits).toHaveLength(1);
      searchMessages.mockResolvedValueOnce({ hits: [hit('b')], next_cursor: null });
      api = makeApi();
      act(() => serverRegistry$.activeServerId.set('server-b'));
      expect(result.current.hits).toEqual([]);
      await settle();
      expect(result.current.hits).toEqual([{ ...hit('b'), serverId: 'server-b' }]);
    } finally {
      serverRegistry$.activeServerId.set(previous);
    }
  });

  it('gives no hits from a server without this search', async () => {
    searchMessages.mockRejectedValue(new Error('404'));
    const { result } = renderHook(() => useTextSearch('boiler'));
    await settle();
    expect(result.current).toMatchObject({ hits: [], isSearching: false, hasOlder: false });
  });
});
