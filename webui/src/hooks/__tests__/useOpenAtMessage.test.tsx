import { act, renderHook } from '@testing-library/react';
import { toast } from 'sonner';
import { useOpenAtMessage } from '../useOpenAtMessage';

let location: { key: string; state: unknown };
const navigate = jest.fn();
jest.mock('react-router-dom', () => ({
  useLocation: () => location,
  useNavigate: () => navigate,
}));
jest.mock('sonner', () => ({ toast: { error: jest.fn() } }));

const openAt = { id: '1', conversationId: 'lisbon', messageIndex: 2, query: 'pastry' };
const frames = () => act(async () => void (await jest.advanceTimersByTimeAsync(50)));

describe('useOpenAtMessage', () => {
  const open = jest.fn();
  const loadOlder = jest.fn().mockResolvedValue(undefined);
  const loadNewer = jest.fn().mockResolvedValue(undefined);
  const showMain = jest.fn();
  const base = {
    conversationId: 'lisbon',
    branch: 'main',
    showMain,
    messageCount: 0,
    logOffset: 0,
    loadOlder,
    loadNewer,
    open,
  };

  beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();
    location = { key: 'a', state: { openAt } };
  });
  afterEach(() => jest.useRealTimers());

  it('loads down to an older message, then opens there once', async () => {
    const { rerender } = renderHook((props) => useOpenAtMessage(props), { initialProps: base });
    await frames();
    expect(loadOlder).not.toHaveBeenCalled();
    rerender({ ...base, messageCount: 50, logOffset: 194 });
    expect(loadOlder).toHaveBeenCalledWith(0);
    rerender({ ...base, messageCount: 244 });
    await frames();
    expect(open).toHaveBeenCalledWith(openAt);
    // A reload or Back must not jump there again.
    expect(navigate).toHaveBeenCalledWith(
      expect.anything(),
      expect.objectContaining({ replace: true, state: { openAt: undefined } })
    );
    // A new message, or a rewritten URL with the same state, is no new request.
    location = { key: 'b', state: { openAt: { ...openAt } } };
    rerender({ ...base, messageCount: 245 });
    await frames();
    expect(open).toHaveBeenCalledTimes(1);
    // The same hit clicked again is.
    location = { key: 'c', state: { openAt: { ...openAt, id: '2' } } };
    rerender({ ...base, messageCount: 245 });
    await frames();
    expect(open).toHaveBeenCalledTimes(2);
  });

  it('drops a hit still waiting for its frames when an older one is clicked', async () => {
    // As the real loader: settled only once the page is in the window.
    let finish: () => void = () => {};
    loadOlder.mockImplementationOnce(() => new Promise<void>((resolve) => (finish = resolve)));
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, messageCount: 50, logOffset: 0 },
    });
    // Hit 1 is in the window and waits for its frames; hit 2 is older than it.
    location = { key: 'b', state: { openAt: { ...openAt, id: '2', messageIndex: 3 } } };
    rerender({ ...base, messageCount: 50, logOffset: 10 });
    await frames();
    expect(open).not.toHaveBeenCalledWith(openAt);
    expect(loadOlder).toHaveBeenCalledWith(0);
    rerender({ ...base, messageCount: 60, logOffset: 0 });
    await act(async () => finish());
    await frames();
    expect(open).toHaveBeenCalledTimes(1);
    expect(open).toHaveBeenCalledWith(expect.objectContaining({ id: '2' }));
  });

  it('drops a hit still waiting for its frames when the user leaves its entry', async () => {
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, messageCount: 50 },
    });
    // Back to an entry of the same conversation that has no request.
    location = { key: 'b', state: undefined };
    rerender({ ...base, messageCount: 50 });
    await frames();
    expect(open).not.toHaveBeenCalled();
    expect(navigate).not.toHaveBeenCalled();
  });

  it('opens a hit after the entry was reset while its frames were pending', async () => {
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, messageCount: 50 },
    });
    // The same conversation id on another server: the window empties, then fills.
    rerender({ ...base, messageCount: 0 });
    await frames();
    expect(open).not.toHaveBeenCalled();
    rerender({ ...base, messageCount: 30 });
    await frames();
    expect(open).toHaveBeenCalledTimes(1);
    expect(open).toHaveBeenCalledWith(openAt);
  });

  it('asks again for an older page that did not come, then says so once', async () => {
    renderHook(() => useOpenAtMessage({ ...base, messageCount: 50, logOffset: 194 }));
    await frames();
    await frames();
    expect(loadOlder).toHaveBeenCalledTimes(2);
    expect(open).not.toHaveBeenCalled();
    // A silent click is the bug: the place is out of reach, so say so and drop
    // the request from the entry (a reload or Back must not fetch again).
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(navigate).toHaveBeenCalledWith(
      expect.anything(),
      expect.objectContaining({ replace: true, state: { openAt: undefined } })
    );
  });

  it('fetches a message that the loaded transcript does not hold yet', async () => {
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, messageCount: 2 },
    });
    await frames();
    // Another program wrote it: no live event brings it. Not asked for ever.
    await frames();
    expect(loadNewer).toHaveBeenCalledTimes(2);
    expect(loadOlder).not.toHaveBeenCalled();
    expect(open).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledTimes(1);
    // That ended the request. What the stream brings later is another message, and
    // a switch to a backup branch must not be undone.
    location = { key: 'a', state: { openAt: undefined } };
    rerender({ ...base, messageCount: 3 });
    await frames();
    rerender({ ...base, branch: 'backup-1', messageCount: 3 });
    await frames();
    expect(loadNewer).toHaveBeenCalledTimes(2);
    expect(open).not.toHaveBeenCalled();
    expect(showMain).not.toHaveBeenCalled();
    expect(toast.error).toHaveBeenCalledTimes(1);
  });

  it('opens a message that the fetch brings', async () => {
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, messageCount: 2 },
    });
    expect(loadNewer).toHaveBeenCalledTimes(1);
    rerender({ ...base, messageCount: 3 });
    await frames();
    expect(open).toHaveBeenCalledWith(openAt);
    expect(toast.error).not.toHaveBeenCalled();
  });

  it('does not spend a retry while the page it asked for is on its way', async () => {
    let finish: () => void = () => {};
    loadNewer.mockImplementationOnce(() => new Promise<void>((resolve) => (finish = resolve)));
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, messageCount: 2 },
    });
    await frames();
    expect(loadNewer).toHaveBeenCalledTimes(1);
    // A message streams in while that page is in flight: no second request, and
    // above all no "could not find" for a page still coming.
    rerender({ ...base, messageCount: 3 });
    await frames();
    expect(loadNewer).toHaveBeenCalledTimes(1);
    expect(toast.error).not.toHaveBeenCalled();
    await act(async () => {
      finish();
    });
    await frames();
    expect(open).toHaveBeenCalledWith(openAt);
  });

  it('asks once more when fetching newer messages fails', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => {});
    loadNewer.mockRejectedValueOnce(new Error('offline'));
    renderHook(() => useOpenAtMessage({ ...base, messageCount: 2 }));
    await frames();
    await frames();
    expect(loadNewer).toHaveBeenCalledTimes(2);
  });

  it('shows main before it opens a place, which the search found in the log of main', async () => {
    const { rerender } = renderHook((props) => useOpenAtMessage(props), {
      initialProps: { ...base, branch: 'backup-1', messageCount: 5 },
    });
    await frames();
    expect(showMain).toHaveBeenCalled();
    expect(open).not.toHaveBeenCalled();
    rerender({ ...base, branch: 'main', messageCount: 5 });
    await frames();
    expect(open).toHaveBeenCalledWith(openAt);
  });

  it('ignores a place in another conversation', async () => {
    renderHook(() => useOpenAtMessage({ ...base, conversationId: 'other', messageCount: 5 }));
    await frames();
    expect(open).not.toHaveBeenCalled();
  });
});
