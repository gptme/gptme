/**
 * useVoiceSession unit tests
 *
 * Covers: state machine transitions, WebSocket lifecycle, mic level, commit signal.
 * Uses mocked AudioContext, WebSocket, navigator.mediaDevices, and AudioWorkletNode.
 */
import { toast } from 'sonner';
import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { VoiceCallProvider, useVoiceCall } from '@/contexts/VoiceCallContext';
import type { IApiClient } from '@/utils/api';
import { renderHook, waitFor } from '@testing-library/react';
import { useVoiceSession } from '../useVoiceSession';
import { PCMPlayer } from '@/audio/pcm-player';

// ─── Mock AudioContext ───────────────────────────────────────────────────────

class MockAudioContext {
  state: AudioContextState = 'suspended';
  currentTime = 1;
  destination = {} as AudioDestinationNode;
  closed = false;

  async resume() {
    this.state = 'running';
  }
  async close() {
    this.closed = true;
  }
  createMediaStreamSource() {
    return { connect: jest.fn() } as unknown as MediaStreamAudioSourceNode;
  }
  createAnalyser() {
    return {
      fftSize: 256,
      frequencyBinCount: 128,
      getByteFrequencyData: jest.fn(),
    } as unknown as AnalyserNode;
  }
  createGain() {
    return { gain: { value: 0 }, connect: jest.fn() } as unknown as GainNode;
  }
  audioWorklet = { addModule: jest.fn().mockResolvedValue(undefined) };
}

// ─── Mock AudioWorkletNode (not available in jsdom) ──────────────────────────

let _lastWorkletPort: { onmessage: ((e: MessageEvent) => void) | null } | null = null;

class MockAudioWorkletNode {
  port: { onmessage: ((e: MessageEvent) => void) | null };
  constructor(_context: AudioContext, _name: string) {
    this.port = { onmessage: null };
    _lastWorkletPort = this.port;
  }
  connect() {
    return this;
  }
}

/** Return the worklet port from the last constructed MockAudioWorkletNode. */
function lastWorkletPort(): { onmessage: ((e: MessageEvent) => void) | null } | null {
  return _lastWorkletPort;
}

// ─── Mock WebSocket ──────────────────────────────────────────────────────────

type WSReadyState = 0 | 1 | 2 | 3;
const WS_OPEN = 1 as WSReadyState;

class MockWebSocket {
  static OPEN = 1 as WSReadyState;

  url: string;
  readyState: WSReadyState = WS_OPEN;
  binaryType: ArrayBuffer = new ArrayBuffer(0);

  onopen: (() => void) | null = null;
  onmessage: ((evt: { data: string | ArrayBuffer }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: ((evt: { code: number }) => void) | null = null;
  closedWith: number | undefined;

  sentMessages: (string | ArrayBuffer)[] = [];

  constructor(url: string) {
    this.url = url;
  }

  send(data: string | ArrayBuffer) {
    this.sentMessages.push(data);
  }

  /** Called by the hook in cleanup or by tests to simulate server-side close. */
  close(code?: number) {
    this.closedWith = code;
    // Avoid re-entrant onclose loops: the hook's cleanup nulls onclose then
    // calls close(), and onclose itself also calls cleanup(). Guard by
    // releasing the handler before calling it, similar to real WebSocket.
    this.readyState = 3 as WSReadyState;
    const cb = this.onclose;
    this.onclose = null;
    if (cb) cb({ code: code ?? 1000 });
  }

  // Test helpers — called by tests to simulate server events
  emitReady() {
    if (this.onmessage) {
      this.onmessage({
        data: JSON.stringify({
          type: 'ready',
          input_sample_rate: 16000,
          output_sample_rate: 24000,
        }),
      });
    }
  }

  emit(msg: Record<string, unknown>) {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }

  /** The connection is gone; the browser reports an error, then the close. */
  emitLost(code = 1006) {
    this.readyState = 3 as WSReadyState;
    this.onerror?.();
    this.onclose?.({ code });
  }

  emitAudioEnd() {
    if (this.onmessage) {
      this.onmessage({ data: JSON.stringify({ type: 'audio_end' }) });
    }
  }

  emitClear() {
    if (this.onmessage) {
      this.onmessage({ data: JSON.stringify({ type: 'clear' }) });
    }
  }

  emitAudio(data: ArrayBuffer) {
    if (this.onmessage) this.onmessage({ data });
  }

  emitError() {
    if (this.onerror) this.onerror();
  }
}

// ─── Init / cleanup ─────────────────────────────────────────────────────────

/**
 * Wait for async microtasks (RAF callbacks scheduled via setTimeout(0)) to settle.
 * Must be called inside act() from the test.
 */
async function flushMicrotasks() {
  await act(async () => {
    await new Promise((r) => setTimeout(r, 10));
  });
}

let mockWs: MockWebSocket;
let mockCtx: MockAudioContext;

beforeEach(() => {
  _lastWorkletPort = null;
  mockWs = new MockWebSocket('');
  mockCtx = new MockAudioContext();

  // Mock AudioContext
  Object.defineProperty(window, 'AudioContext', {
    configurable: true,
    writable: true,
    value: jest.fn(() => mockCtx),
  });

  // Mock WebSocket constructor + preserve static OPEN property
  const MockWSConstructor: any = jest.fn(() => mockWs);
  MockWSConstructor.OPEN = MockWebSocket.OPEN;
  MockWSConstructor.CONNECTING = 0;
  MockWSConstructor.CLOSING = 2;
  MockWSConstructor.CLOSED = 3;
  Object.defineProperty(window, 'WebSocket', {
    configurable: true,
    writable: true,
    value: MockWSConstructor,
  });

  // Mock AudioWorkletNode
  Object.defineProperty(window, 'AudioWorkletNode', {
    configurable: true,
    writable: true,
    value: MockAudioWorkletNode,
  });

  jest.mocked(toast.error).mockClear();

  // Mock getUserMedia
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    writable: true,
    value: {
      getUserMedia: jest.fn().mockResolvedValue(new MockMediaStream()),
    },
  });

  // Mock requestAnimationFrame / cancelAnimationFrame via macrotask
  // so calls inside the level-meter tick don't recurse infinitely.
  jest.spyOn(window, 'requestAnimationFrame').mockImplementation((cb) => {
    const id = setTimeout(() => cb(performance.now()), 0);
    return id as unknown as number;
  });
  jest.spyOn(window, 'cancelAnimationFrame').mockImplementation((id) => {
    clearTimeout(id);
  });

  // AudioBuffer constructors
  Object.defineProperty(window, 'AudioBuffer', {
    configurable: true,
    writable: true,
    value: jest.fn(),
  });
  Object.defineProperty(window, 'AudioBufferSourceNode', {
    configurable: true,
    writable: true,
    value: jest.fn(),
  });
});

afterEach(() => {
  delete (window as any).AudioContext;
  delete (window as any).WebSocket;
  delete (window as any).AudioWorkletNode;
  delete (window as any).AudioBuffer;
  delete (window as any).AudioBufferSourceNode;
  jest.restoreAllMocks();
});

// ─── Helpers ────────────────────────────────────────────────────────────────

function pcm16Buffer(samples: number[]): ArrayBuffer {
  return new Int16Array(samples).buffer;
}

// ─── Tests ──────────────────────────────────────────────────────────────────

const draft = {
  type: 'session_draft',
  id: 'draft-1',
  owner: 'operator',
  host: 'build-box',
  target: 'Fix the sidebar',
  message: 'Keep  the spacing.\n<em>Run tests</em>',
};

function CallControls({ page }: { page: string }) {
  const { start, stop } = useVoiceCall();
  const client = {
    createVoiceSession: async () => ({ provider: 'openai' }),
    voiceWebSocketUrl: async () => 'ws://test.local/voice',
  } as unknown as IApiClient;
  return (
    <>
      <input aria-label={page} />
      <button onClick={() => start('operator', { client })}>Call</button>
      <button onClick={stop}>Hang up</button>
    </>
  );
}

jest.mock('sonner', () => ({ toast: { error: jest.fn() } }));

describe('voice session confirmation', () => {
  it.each([true, false])(
    'keeps the original draft across navigation and sends only a click (approve=%s)',
    async (approve) => {
      const view = (page: string) => (
        <VoiceCallProvider>
          <CallControls key={page} page={page} />
        </VoiceCallProvider>
      );
      const { rerender } = render(view('chat'));
      fireEvent.click(screen.getByText('Call'));
      await flushMicrotasks();
      const input = screen.getByRole('textbox');
      input.focus();
      act(() => {
        mockWs.emitReady();
        mockWs.emit(draft);
      });
      expect(input).toHaveFocus();
      fireEvent.keyDown(input, { key: 'Enter' });
      rerender(view('settings'));
      const panel = screen.getByRole('region', { name: 'Voice session message' });
      expect(panel).toHaveTextContent(draft.owner);
      expect(panel).toHaveTextContent(draft.host);
      expect(panel).toHaveTextContent(draft.target);
      expect(panel.textContent).toContain(draft.message);
      expect(mockWs.sentMessages).toEqual([]);

      fireEvent.click(screen.getByRole('button', { name: approve ? 'Queue message' : 'Discard' }));
      expect(screen.queryByText('Queue message')).not.toBeInTheDocument();
      expect(screen.getByRole('status')).toHaveTextContent('Waiting for receipt');
      expect(mockWs.sentMessages).toEqual([
        JSON.stringify({ type: 'session_decision', id: draft.id, approve }),
      ]);
      const status = approve ? 'queued' : 'discarded';
      act(() => mockWs.emit({ type: 'session_receipt', id: draft.id, status }));
      expect(screen.getByRole('status')).toHaveTextContent(approve ? 'Queued' : 'Discarded');
      fireEvent.click(screen.getByText('Dismiss'));
      expect(panel).not.toBeInTheDocument();
    }
  );

  it('ignores malformed and premature drafts, stale decisions, double clicks and replays', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    act(() => result.current.start());
    await flushMicrotasks();
    act(() => {
      mockWs.emit(draft);
      mockWs.emitReady();
      mockWs.emit({ ...draft, host: ' ' });
      mockWs.emit({ ...draft, message: 123 });
    });
    expect(result.current.review).toBeNull();
    act(() => mockWs.emit(draft));
    const first = result.current.review!;
    const next = { ...draft, id: 'draft-2', target: 'Other chat' };
    act(() => {
      mockWs.emit(next);
      result.current.decide(first, true);
      mockWs.emit({ type: 'session_receipt', id: first.id, status: 'queued' });
    });
    expect(mockWs.sentMessages).toEqual([]);
    const current = result.current.review!;
    expect(current.target).toBe(next.target);
    act(() => {
      result.current.decide(current, false);
      result.current.decide(current, true);
      mockWs.emit({ type: 'session_receipt', id: next.id, status: 'invalid' });
    });
    expect(result.current.review?.status).toBe('waiting');
    expect(mockWs.sentMessages).toEqual([
      JSON.stringify({ type: 'session_decision', id: next.id, approve: false }),
    ]);
    act(() => {
      mockWs.emit({ type: 'session_receipt', id: next.id, status: 'unknown' });
      mockWs.emit(next);
    });
    expect(result.current.review?.status).toBe('unknown');
    act(() => result.current.stop());
    expect(result.current.review?.status).toBe('unknown');
    act(() => result.current.dismissReceipt());
    expect(result.current.review).toBeNull();
  });
});

describe('useVoiceSession', () => {
  it('starts in idle state with no error', () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    expect(result.current.state).toBe('idle');
    expect(result.current.error).toBeNull();
    expect(result.current.level).toBe(0);
  });

  it('transitions idle → connecting → recording on start', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    expect(result.current.state).toBe('connecting');

    // Let async setup (getUserMedia, AudioContext, addModule, AudioWorkletNode) resolve
    await flushMicrotasks();

    // Simulate server ready frame
    act(() => {
      mockWs.emitReady();
    });

    await waitFor(() => {
      expect(result.current.state).toBe('recording');
    });
  });

  it('sets error and ends state on WebSocket error', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();

    act(() => {
      mockWs.emitError();
      mockWs.emitLost();
    });

    await waitFor(() => {
      expect(result.current.error).toBe('Voice connection error');
      expect(result.current.state).toBe('ended');
    });
    expect(toast.error).toHaveBeenCalledTimes(1);
  });

  it.each([1000, 1006, 1008, 1011])(
    'shows an error when the socket closes before ready without an error event (%d)',
    async (code) => {
      const stopTrack = jest.spyOn(MockMediaStreamTrack.prototype, 'stop');
      const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
      act(() => result.current.start());
      await flushMicrotasks();
      expect(result.current.state).toBe('connecting');

      // A server close frame need not fire onerror first.
      act(() => mockWs.close(code));

      expect(result.current.state).toBe('ended');
      expect(result.current.error).toBe('Voice connection closed before the call started');
      expect(toast.error).toHaveBeenCalledTimes(1);
      expect(toast.error).toHaveBeenCalledWith('Voice call failed', {
        description: result.current.error,
      });
      expect(stopTrack).toHaveBeenCalled();
      expect(mockCtx.closed).toBe(true);
    }
  );

  it('does not report a failure when the user hangs up before ready', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    act(() => result.current.start());
    await flushMicrotasks();

    act(() => result.current.stop());
    act(() => mockWs.close(1000));

    expect(result.current.state).toBe('ended');
    expect(result.current.error).toBeNull();
    expect(toast.error).not.toHaveBeenCalled();
  });

  it('says that the microphone needs https, again on every try', async () => {
    Object.defineProperty(navigator, 'mediaDevices', {
      writable: true,
      configurable: true,
      value: undefined,
    });
    const { result } = renderHook(() => useVoiceSession('ws://host/voice'));

    for (const tries of [1, 2]) {
      act(() => {
        result.current.start();
      });
      await flushMicrotasks();
      expect(result.current.error).toMatch(/only allows the microphone over https/);
      expect(toast.error).toHaveBeenCalledTimes(tries);
      expect(toast.error).toHaveBeenLastCalledWith('Voice call failed', {
        description: result.current.error,
      });
      await waitFor(() => expect(result.current.state).toBe('idle'), { timeout: 3000 });
    }
  });

  it('closes WebSocket on stop', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    act(() => {
      mockWs.emitReady();
    });
    await waitFor(() => expect(result.current.state).toBe('recording'));

    act(() => {
      result.current.stop();
    });

    await waitFor(() => {
      expect(result.current.state).toBe('ended');
    });
    // stop() → cleanup() → s.ws.close() → readyState becomes 3 (CLOSED)
    expect(mockWs.readyState).toBe(3);
  });

  it('resets state to idle after ended timeout (1500ms)', async () => {
    jest.useFakeTimers();
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await act(async () => {
      jest.advanceTimersByTime(10);
    });
    mockWs.emitReady();
    await waitFor(() => expect(result.current.state).toBe('recording'), { timeout: 1000 });

    act(() => {
      result.current.stop();
    });
    await waitFor(() => expect(result.current.state).toBe('ended'), { timeout: 1000 });

    await act(async () => {
      jest.advanceTimersByTime(1500);
    });
    expect(result.current.state).toBe('idle');
    jest.useRealTimers();
  });

  it('sends {"type":"commit"} when commit() is called during recording', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    mockWs.emitReady();
    await waitFor(() => expect(result.current.state).toBe('recording'));

    act(() => {
      result.current.commit();
    });

    expect(
      mockWs.sentMessages.some((m) => typeof m === 'string' && JSON.parse(m).type === 'commit')
    ).toBe(true);
  });

  it('does not send commit when not connected', () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    act(() => {
      result.current.commit();
    });
    expect(mockWs.sentMessages).toHaveLength(0);
  });

  it('closes WebSocket on server-initiated close', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    mockWs.emitReady();
    await waitFor(() => expect(result.current.state).toBe('recording'));

    act(() => {
      mockWs.close();
    });

    await waitFor(() => {
      expect(result.current.state).toBe('ended');
    });
    expect(mockWs.readyState).toBe(3);
  });

  it('resolves the URL per call when given a resolver', async () => {
    const resolve = jest.fn(async () => 'ws://server.local/api/v2/conversations/c/voice?ticket=t1');
    const { result } = renderHook(() => useVoiceSession(resolve));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();

    expect(resolve).toHaveBeenCalledTimes(1);
    expect(window.WebSocket).toHaveBeenCalledWith(
      'ws://server.local/api/v2/conversations/c/voice?ticket=t1'
    );
    act(() => {
      mockWs.emitReady();
    });
    await waitFor(() => expect(result.current.state).toBe('recording'));
  });

  it('ends with an error and releases the mic when the resolver fails', async () => {
    const resolve = jest.fn(async () => {
      throw new Error('Grok unavailable');
    });
    const { result } = renderHook(() => useVoiceSession(resolve));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();

    expect(window.WebSocket).not.toHaveBeenCalled();
    expect(result.current.error).toBe('Grok unavailable');
    expect(result.current.state).toBe('ended');
  });

  it('keeps playing buffered audio when the provider finishes streaming (audio_end)', async () => {
    // Regression: audio_end arrives as soon as the provider has *sent* the reply,
    // usually long before it has played. Resetting the player on it cut replies
    // off after about a second.
    const reset = jest.spyOn(PCMPlayer.prototype, 'reset');
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    act(() => {
      mockWs.emitReady();
    });
    await waitFor(() => expect(result.current.state).toBe('recording'));

    act(() => {
      mockWs.emitAudioEnd();
    });
    expect(reset).not.toHaveBeenCalled();
  });

  it('decodes sound cues at the advertised rate and ignores malformed clips', async () => {
    const feed = jest.spyOn(PCMPlayer.prototype, 'feed').mockImplementation(() => {});
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    act(() => result.current.start());
    await flushMicrotasks();
    const cue = {
      type: 'sound_cue',
      cue: 'read',
      sample_rate: 8000,
      audio: btoa('\x01\x00\xff\xff'),
    };
    const speech = pcm16Buffer([2, 3]);
    act(() => {
      mockWs.emitReady();
      mockWs.emit({ ...cue, audio: '!' });
      mockWs.emit({ ...cue, audio: btoa('x') });
      mockWs.emit({ ...cue, sample_rate: -1 });
      mockWs.emit(cue);
      mockWs.emitAudio(speech);
    });

    expect(feed).toHaveBeenCalledTimes(2);
    expect(feed).toHaveBeenNthCalledWith(1, pcm16Buffer([1, -1]), 8000);
    expect(feed).toHaveBeenNthCalledWith(2, speech);
    expect(result.current.state).toBe('recording');
  });

  it('drops queued audio when the server signals a barge-in (clear)', async () => {
    const reset = jest.spyOn(PCMPlayer.prototype, 'reset');
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    act(() => {
      mockWs.emitReady();
    });
    await waitFor(() => expect(result.current.state).toBe('recording'));

    act(() => {
      mockWs.emitClear();
    });
    expect(reset).toHaveBeenCalledTimes(1);
  });

  it('sends typed text into a live call and refuses when there is none', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));
    expect(result.current.sendText('too early')).toBe(false);
    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    act(() => {
      mockWs.emitReady();
    });
    await waitFor(() => expect(result.current.state).toBe('recording'));
    expect(result.current.sendText('typed during the call')).toBe(true);
    expect(mockWs.sentMessages).toContain(
      JSON.stringify({ type: 'text', text: 'typed during the call' })
    );
  });

  it('a superseded setup failing later does not close the newer call', async () => {
    let rejectA: (e: Error) => void = () => {};
    const resolveA = () =>
      new Promise<string>((_, reject) => {
        rejectA = reject;
      });
    const { result } = renderHook(() => useVoiceSession(null));
    act(() => {
      result.current.start(resolveA); // call A waits on its ticket
    });
    await flushMicrotasks();
    act(() => {
      result.current.stop();
    });
    act(() => {
      result.current.start('ws://test.local/voice'); // call B
    });
    await flushMicrotasks();
    act(() => {
      mockWs.emitReady();
    });
    await waitFor(() => expect(result.current.state).toBe('recording'));

    await act(async () => {
      rejectA(new Error('ticket request failed'));
      await new Promise((r) => setTimeout(r, 10));
    });
    expect(result.current.state).toBe('recording');
    expect(result.current.error).toBeNull();
    expect(result.current.sendText('still connected')).toBe(true);
  });

  it('ending a call that is still connecting releases the microphone at once', async () => {
    const stopTrack = jest.spyOn(MockMediaStreamTrack.prototype, 'stop');
    const neverResolves = () => new Promise<string>(() => {});
    const { result } = renderHook(() => useVoiceSession(null));
    act(() => {
      result.current.start(neverResolves); // waiting on conversation/ticket
    });
    await flushMicrotasks();
    expect(stopTrack).not.toHaveBeenCalled();
    act(() => {
      result.current.stop();
    });
    expect(stopTrack).toHaveBeenCalled();
    expect(mockCtx.closed).toBe(true);
  });

  it('does not start when the voice target is empty', () => {
    const { result } = renderHook(() => useVoiceSession(''));
    act(() => {
      result.current.start();
    });
    expect(result.current.state).toBe('idle');
    expect(result.current.error).toBeNull();
  });

  it('does not start a second session when one is already active', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();

    const firstState = result.current.state;

    act(() => {
      result.current.start();
    });

    // Should stay in same state, not restart
    expect(result.current.state).toBe(firstState);
  });

  it('forwards mic audio frames to WebSocket via worklet port', async () => {
    const { result } = renderHook(() => useVoiceSession('ws://test.local/voice'));

    act(() => {
      result.current.start();
    });
    await flushMicrotasks();
    mockWs.emitReady();
    await waitFor(() => expect(result.current.state).toBe('recording'));

    // After emitReady, the hook's ws.onmessage handler sets
    // workletNode.port.onmessage = (e) => { ws.send(e.data) }.
    // Our mock captures the port as _lastWorkletPort.
    const port = lastWorkletPort();
    expect(port).not.toBeNull();

    const frameData = pcm16Buffer([1, 2, 3]);
    if (port?.onmessage) {
      (port.onmessage as (e: MessageEvent) => void)({ data: frameData } as MessageEvent);
    }

    expect(mockWs.sentMessages.some((m) => m === frameData)).toBe(true);
  });

  describe('rejoining a gateway call', () => {
    const CALL_URL = 'wss://voice.example/voice?ticket=t1&resumable=1&x=y';
    let sockets: MockWebSocket[];

    beforeEach(() => {
      sockets = [];
      // The level meter would otherwise re-render on every fake millisecond.
      jest.spyOn(window, 'requestAnimationFrame').mockReturnValue(1);
      (window.WebSocket as unknown as jest.Mock).mockImplementation((url: string) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      });
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    const ready = (token: string, extra = {}) => ({
      type: 'ready',
      resume_token: token,
      resume_grace_seconds: 30,
      ...extra,
    });

    async function advance(ms: number) {
      await act(async () => {
        await jest.advanceTimersByTimeAsync(ms);
      });
    }

    async function liveCall(firstReady: Record<string, unknown> = ready('r1')) {
      const hook = renderHook(() => useVoiceSession(CALL_URL));
      act(() => {
        hook.result.current.start();
      });
      await flushMicrotasks();
      jest.useFakeTimers({ doNotFake: ['requestAnimationFrame', 'cancelAnimationFrame'] });
      act(() => sockets[0].emit(firstReady));
      expect(hook.result.current.state).toBe('recording');
      return hook;
    }

    it('carries on over a new connection after losing the first', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emitLost());
      expect(result.current.state).toBe('reconnecting');
      expect(result.current.error).toBeNull();

      await advance(500);
      expect(sockets).toHaveLength(2);
      expect(sockets[1].url).toBe('wss://voice.example/voice?x=y&resume=r1');
      expect(sockets[1].binaryType).toBe('arraybuffer');

      // Open, but not carrying the call yet: nothing may be sent into it.
      lastWorkletPort()!.onmessage!({ data: pcm16Buffer([9]) } as MessageEvent);
      expect(result.current.sendText('too early')).toBe(false);
      result.current.commit();
      expect(sockets[1].sentMessages).toEqual([]);

      act(() => sockets[1].emit(ready('r2', { resumed: true })));
      expect(result.current.state).toBe('recording');

      // Mic and typed text follow the call to its new connection.
      const frame = pcm16Buffer([1, 2]);
      lastWorkletPort()!.onmessage!({ data: frame } as MessageEvent);
      expect(sockets[1].sentMessages).toContain(frame);
      expect(sockets[0].sentMessages).not.toContain(frame);
      expect(result.current.sendText('hi')).toBe(true);

      // The attempt's timeout must not cut off the call it succeeded with.
      await advance(60_000);
      expect(result.current.state).toBe('recording');
      expect(sockets).toHaveLength(2);
    });

    it('never carries an old confirmation over a rejoin or hangup', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emit(draft));
      const first = result.current.review!;
      act(() => sockets[0].emitLost());
      expect(result.current.review).toBeNull();
      await advance(500);
      act(() => {
        sockets[1].emit(ready('r2', { resumed: true }));
        sockets[1].emit(draft);
        result.current.decide(first, true);
      });
      expect(result.current.review).toBeNull();
      const next = { ...draft, id: 'next' };
      act(() => sockets[1].emit(next));
      const pending = result.current.review!;
      act(() => {
        sockets[1].emit({ type: 'session_receipt', id: next.id, status: 'expired' });
        result.current.decide(pending, true);
      });
      expect(result.current.review?.status).toBe('expired');
      act(() => sockets[1].emit({ ...draft, id: 'last' }));
      const last = result.current.review!;
      act(() => {
        result.current.stop();
        result.current.decide(last, true);
      });
      expect(result.current.review).toBeNull();
      expect(sockets[1].sentMessages).toEqual([]);
    });

    it('keeps an uncertain approval visible without resending and accepts a late receipt', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emit(draft));
      const original = result.current.review!;
      act(() => {
        result.current.decide(original, true);
        sockets[0].emitLost();
      });
      expect(result.current.review).toMatchObject({ status: 'unknown', target: draft.target });
      await advance(500);
      act(() => {
        sockets[1].emit(ready('r2', { resumed: true }));
        result.current.decide(original, true);
        sockets[1].emit({ type: 'session_receipt', id: draft.id, status: 'queued' });
      });
      expect(result.current.review?.status).toBe('queued');
      expect(sockets[1].sentMessages).toEqual([]);
    });

    it.each([true, false])(
      'only warns on hangup when approval was pending (approve=%s)',
      async (approve) => {
        const { result } = await liveCall();
        act(() => sockets[0].emit(draft));
        act(() => {
          result.current.decide(result.current.review!, approve);
          result.current.stop();
        });
        if (approve) expect(result.current.review?.status).toBe('unknown');
        else expect(result.current.review).toBeNull();
        act(() => result.current.dismissReceipt());
        expect(result.current.review).toBeNull();
      }
    );

    it('defers a second draft through an approval, disconnect and late receipt', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emit(draft));
      act(() => {
        result.current.decide(result.current.review!, true);
        sockets[0].emit({ ...draft, id: 'later' });
      });
      expect(result.current.review).toMatchObject({ id: draft.id, status: 'waiting' });
      act(() => sockets[0].emitLost());
      await advance(500);
      act(() => {
        sockets[1].emit(ready('r2', { resumed: true }));
        sockets[1].emit({ ...draft, id: 'latest' });
      });
      expect(result.current.review).toMatchObject({ id: draft.id, status: 'unknown' });
      act(() => sockets[1].emit({ type: 'session_receipt', id: draft.id, status: 'queued' }));
      expect(result.current.review).toMatchObject({ id: draft.id, status: 'queued' });
      act(() => result.current.dismissReceipt());
      expect(result.current.review).toMatchObject({ id: 'latest', status: 'draft' });
      expect(sockets[1].sentMessages).toEqual([]);
    });

    it.each([true, false])('bounds waiting on a silent socket (approve=%s)', async (approve) => {
      const { result } = await liveCall();
      act(() => sockets[0].emit(draft));
      act(() => result.current.decide(result.current.review!, approve));
      await advance(15_000);
      if (approve) {
        expect(result.current.review?.status).toBe('unknown');
        act(() => result.current.dismissReceipt());
      }
      expect(result.current.review).toBeNull();
      expect(sockets[0].sentMessages).toHaveLength(1);
    });

    it('keeps an ended call warning separate even if a new call reuses its draft ID', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emit(draft));
      act(() => {
        result.current.decide(result.current.review!, true);
        result.current.stop();
        result.current.start();
      });
      await advance(10);
      act(() => {
        sockets[1].emit(ready('new'));
        sockets[1].emit({ ...draft, target: 'New call' });
      });
      expect(result.current.review).toMatchObject({ status: 'unknown', target: draft.target });
      act(() => result.current.dismissReceipt());
      expect(result.current.review).toMatchObject({ status: 'draft', target: 'New call' });
      expect(sockets[1].sentMessages).toHaveLength(0);
    });

    it.each(['queued', 'discarded', 'expired', 'unknown'])(
      'never promotes a resolved deferred draft (%s)',
      async (status) => {
        const { result } = await liveCall();
        act(() => sockets[0].emit(draft));
        act(() => {
          result.current.decide(result.current.review!, true);
          sockets[0].emit({ ...draft, id: 'later' });
          sockets[0].emit({ type: 'session_receipt', id: draft.id, status: 'queued' });
          sockets[0].emit({ type: 'session_receipt', id: 'later', status });
        });
        act(() => result.current.dismissReceipt());
        expect(result.current.review).toBeNull();
        expect(sockets[0].sentMessages).toHaveLength(1);
      }
    );

    it('uses the next token for the next loss', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emitLost());
      await advance(500);
      act(() => sockets[1].emit(ready('r2', { resumed: true })));
      act(() => sockets[1].emitLost());
      await advance(500);
      expect(sockets[2].url).toContain('resume=r2');
      expect(result.current.state).toBe('reconnecting');
    });

    it('keeps trying within the grace period, then gives up', async () => {
      const stopTrack = jest.spyOn(MockMediaStreamTrack.prototype, 'stop');
      const { result } = await liveCall();
      act(() => sockets[0].emitLost());
      for (let i = 1; i <= 3; i++) {
        await advance(500);
        expect(sockets).toHaveLength(i + 1);
        act(() => sockets[i].emitLost());
        expect(result.current.state).toBe('reconnecting');
      }
      await advance(500);
      jest.setSystemTime(Date.now() + 30_000);
      act(() => sockets[4].emitLost());
      expect(result.current.state).toBe('ended');
      expect(result.current.error).toBe('Voice connection lost');
      expect(stopTrack).toHaveBeenCalled();
      await advance(5_000);
      expect(sockets).toHaveLength(5);
    });

    it('abandons an unanswered attempt without hanging up the call', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emitLost());
      await advance(500);
      await advance(5_000);
      expect(sockets[1].closedWith).toBe(4000);
      expect(result.current.state).toBe('reconnecting');
      await advance(500);
      expect(sockets).toHaveLength(3);
      // A late answer on the abandoned socket changes nothing.
      act(() => sockets[1].emit(ready('stale')));
      expect(result.current.state).toBe('reconnecting');
      act(() => sockets[2].emit(ready('r2', { resumed: true })));
      expect(result.current.state).toBe('recording');
    });

    it('stops when the server refuses the token', async () => {
      const { result } = await liveCall();
      act(() => sockets[0].emitLost());
      await advance(500);
      act(() => sockets[1].close(1008));
      expect(result.current.state).toBe('ended');
      expect(result.current.error).toBe('Voice connection lost');
      await advance(5_000);
      expect(sockets).toHaveLength(2);
    });

    it.each([1000, 1008])('does not rejoin a call the server ended (%d)', async (code) => {
      const { result } = await liveCall();
      act(() => sockets[0].close(code));
      expect(result.current.state).toBe('ended');
      await advance(5_000);
      expect(sockets).toHaveLength(1);
    });

    it('does not rejoin when the server offers no token', async () => {
      const { result } = await liveCall({ type: 'ready' });
      act(() => sockets[0].emitLost());
      expect(result.current.state).toBe('ended');
      expect(result.current.error).toBe('Voice connection error');
      await advance(5_000);
      expect(sockets).toHaveLength(1);
    });

    it('hangs up with 1000, so the server does not hold the call', async () => {
      const { result } = await liveCall();
      act(() => result.current.stop());
      expect(sockets[0].closedWith).toBe(1000);
    });

    it('ending the call while reconnecting stops the attempts and the mic', async () => {
      const stopTrack = jest.spyOn(MockMediaStreamTrack.prototype, 'stop');
      const { result } = await liveCall();
      act(() => sockets[0].emitLost());
      act(() => result.current.stop());
      expect(stopTrack).toHaveBeenCalled();
      await advance(5_000);
      expect(sockets).toHaveLength(1);
    });
  });
});

// ─── Mock MediaStream for getUserMedia ───────────────────────────────────────

class MockMediaStreamTrack implements MediaStreamTrack {
  addEventListener = jest.fn();
  removeEventListener = jest.fn();
  contentHint = '';
  onmute: ((...args: unknown[]) => unknown) | null = null;
  onunmute: ((...args: unknown[]) => unknown) | null = null;
  kind = 'audio' as const;
  id = 'mock-track-id';
  label = 'Mock Microphone';
  enabled = true;
  muted = false;
  readyState = 'live' as MediaStreamTrackState;
  onended: ((...args: unknown[]) => unknown) | null = null;

  stop() {
    /* no-op */
  }
  getSettings() {
    return {} as MediaTrackSettings;
  }
  getCapabilities(): MediaTrackCapabilities {
    return {};
  }
  getConstraints() {
    return {} as MediaTrackConstraints;
  }
  applyConstraints() {
    return Promise.resolve();
  }
  clone() {
    return this as unknown as MediaStreamTrack;
  }
  dispatchEvent() {
    return false;
  }
}

class MockMediaStream implements MediaStream {
  id = 'mock-stream';
  active = true;
  tracks = [new MockMediaStreamTrack()];
  getTracks() {
    return this.tracks;
  }
  getAudioTracks() {
    return this.tracks as unknown as MediaStreamTrack[];
  }
  getVideoTracks() {
    return [] as MediaStreamTrack[];
  }
  addTrack() {
    /* no-op */
  }
  removeTrack() {
    /* no-op */
  }
  getTrackById() {
    return null;
  }
  clone() {
    return this as unknown as MediaStream;
  }
  addEventListener() {
    /* no-op */
  }
  removeEventListener() {
    /* no-op */
  }
  dispatchEvent() {
    return false;
  }
  onaddtrack: ((...args: unknown[]) => unknown) | null = null;
  onremovetrack: ((...args: unknown[]) => unknown) | null = null;
}
