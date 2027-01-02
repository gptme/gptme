import { useState, useRef, useCallback, useEffect } from 'react';
import { toast } from 'sonner';
import { PCMPlayer } from '@/audio/pcm-player';
import { mountUrl } from '@/utils/basePath';

export type VoiceState = 'idle' | 'connecting' | 'recording' | 'reconnecting' | 'ended';

/** A call being set up, running, or waiting to rejoin: one that can be ended. */
export function isVoiceCallActive(state: VoiceState): boolean {
  return state === 'connecting' || state === 'recording' || state === 'reconnecting';
}

// Wait before each rejoin attempt, and give up on one that gets no answer.
const REJOIN_DELAY_MS = 500;
const REJOIN_ATTEMPT_MS = 5_000;
// The gateway treats 1000 as hanging up, so an abandoned attempt, which may
// already carry the call, has to be closed with something else.
const CLOSE_HANGUP = 1000;
const CLOSE_REFUSED = 1008;
const CLOSE_ABANDONED = 4000;

export interface SessionReview {
  id: string;
  owner: string;
  host: string;
  target: string;
  message: string;
  status: 'draft' | 'waiting' | 'queued' | 'discarded' | 'expired' | 'unknown';
}

function nonempty(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

export interface UseVoiceSessionReturn {
  review: SessionReview | null;
  decide: (draft: SessionReview, approve: boolean) => void;
  dismissReceipt: () => void;
  state: VoiceState;
  error: string | null;
  /** Level 0–1 from mic analyser (0 when not recording). */
  level: number;
  /** Whether the microphone is muted for the current call. */
  muted: boolean;
  /** Toggle microphone mute for the current call. */
  toggleMute: () => void;
  /** Start a call; *override* replaces the hook's target for this call only. */
  start: (override?: VoiceTarget) => void;
  stop: () => void;
  /** Flush the server's VAD input buffer (optional push-to-talk signal). */
  commit: () => void;
  /** Send a typed message into the call. Returns false when no call is live. */
  sendText: (text: string) => boolean;
}

interface Session {
  // Draft IDs are single-use across all connections carrying this call.
  seenDrafts: Set<string>;
  awaitingApprovalReceipt: boolean;
  receiptTimer?: ReturnType<typeof setTimeout>;
  deferredDraft: SessionReview | null;
  review: SessionReview | null;
  ws: WebSocket;
  /** Whether *ws* carries the call: its server has said "ready". */
  ready: boolean;
  player: PCMPlayer;
  audioCtx: AudioContext;
  stream: MediaStream;
  rafId: number;
  /** How to rejoin the call after a lost connection, if the server offers it. */
  resume: { token: string; graceMs: number } | null;
  /** Pending rejoin delay or attempt timeout. */
  rejoinTimer: ReturnType<typeof setTimeout> | undefined;
}

/**
 * Where to connect: a fixed WebSocket URL, or a resolver called once per call
 * (e.g. to fetch a single-use ticket from the gptme server). Empty/null disables.
 */
export type VoiceTarget = string | (() => Promise<string>) | null;

/** Whether *session* can be sent to; not true of an unanswered rejoin attempt. */
function isLive(session: Session | null): session is Session {
  return !!session?.ready && session.ws.readyState === WebSocket.OPEN;
}

function detach(ws: WebSocket): void {
  ws.onopen = null;
  ws.onmessage = null;
  ws.onerror = null;
  ws.onclose = null;
}

/** The call's own URL, with the single-use ticket replaced by *token*. */
function resumeUrl(callUrl: string, token: string): string {
  const url = new URL(callUrl);
  url.searchParams.delete('ticket');
  url.searchParams.delete('resumable');
  url.searchParams.set('resume', token);
  return url.toString();
}

function closeAudioContext(ctx: AudioContext | null | undefined): void {
  if (ctx && ctx.state !== 'closed') void ctx.close().catch(() => undefined);
}

export function useVoiceSession(target: VoiceTarget): UseVoiceSessionReturn {
  const [state, setState] = useState<VoiceState>('idle');
  const [error, setError] = useState<string | null>(null);
  // The call button explains an error only in its tooltip, which a touch screen never shows.
  // Called per failure: an effect on `error` would miss a retry that fails the same way.
  const showError = useCallback((message: string) => {
    setError(message);
    toast.error('Voice call failed', { description: message });
  }, []);
  const [level, setLevel] = useState(0);
  const [muted, setMuted] = useState(false);
  const mutedRef = useRef(false);
  const [review, setReview] = useState<SessionReview | null>(null);

  // Once a call ends its warning is display-only: even a matching ID
  // on a different call cannot resolve it or replace it with a new draft.
  const [previousWarning, setPreviousWarning] = useState<SessionReview | null>(null);
  const sessionRef = useRef<Session | null>(null);
  // Incremented on each start/stop call to cancel in-flight async setup.
  const setupGenRef = useRef(0);
  // Mic and audio context of a call that is still connecting (waiting for its
  // conversation or ticket), so stop() can release them at once instead of
  // when the pending request eventually settles.
  const pendingRef = useRef<{ stream: MediaStream; ctx: AudioContext | null } | null>(null);

  const releasePending = useCallback(() => {
    const pending = pendingRef.current;
    pendingRef.current = null;
    pending?.stream.getTracks().forEach((t) => t.stop());
    closeAudioContext(pending?.ctx);
  }, []);

  // A click can reach the server just before a disconnect. Never invite a
  // retry by dropping that decision. Keep its id for a late receipt on rejoin.
  const loseReview = useCallback((session: Session) => {
    clearTimeout(session.receiptTimer);
    session.deferredDraft = null;
    session.review =
      session.review && (session.awaitingApprovalReceipt || session.review.status === 'unknown')
        ? { ...session.review, status: 'unknown' }
        : null;
    setReview(session.review);
  }, []);

  const cleanup = useCallback(() => {
    const s = sessionRef.current;
    if (!s) return;
    sessionRef.current = null;
    loseReview(s);
    if (s.review?.status === 'unknown') {
      const warning = s.review;
      setPreviousWarning((current) => current ?? warning);
      setReview(null);
    }

    cancelAnimationFrame(s.rafId);
    s.stream.getTracks().forEach((t) => t.stop());
    clearTimeout(s.rejoinTimer);
    detach(s.ws);
    // With an explicit code: the gateway cannot tell a bare close() from a lost
    // connection, and would hold the call for a browser that hung up.
    if (s.ws.readyState <= WebSocket.OPEN) s.ws.close(CLOSE_HANGUP);
    s.player.close();
    void s.audioCtx.close();
    setLevel(0);
    mutedRef.current = false;
    setMuted(false);
  }, [loseReview]);

  const start = useCallback(
    (override?: VoiceTarget) => {
      const callTarget = override ?? target;
      if (!callTarget || sessionRef.current) return;

      setError(null);
      mutedRef.current = false;
      setMuted(false);
      setState('connecting');
      const gen = ++setupGenRef.current;

      void (async () => {
        // Declared outside try so catch can release them if setup fails
        // before sessionRef is assigned (cleanup() would be a no-op otherwise).
        let stream: MediaStream | null = null;
        let ctx: AudioContext | null = null;
        let player: PCMPlayer | null = null;
        // This setup's session once created; the shared sessionRef may already
        // belong to a newer call by the time this setup fails.
        let ownSession: Session | null = null;
        try {
          // Browsers leave mediaDevices undefined on a page opened over plain http.
          if (!navigator.mediaDevices) {
            throw new Error(
              'The browser only allows the microphone over https or on localhost. Open this page over https to start a call.'
            );
          }
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          // stop() may have been called while we were awaiting getUserMedia.
          if (setupGenRef.current !== gen) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          pendingRef.current = { stream, ctx: null };

          ctx = new AudioContext();
          if (pendingRef.current?.stream === stream) pendingRef.current.ctx = ctx;
          // Resume immediately — browsers may auto-suspend an AudioContext created
          // after an async getUserMedia() call (outside the user-gesture stack).
          if (ctx.state === 'suspended') await ctx.resume();
          if (setupGenRef.current !== gen) {
            stream.getTracks().forEach((t) => t.stop());
            closeAudioContext(ctx);
            return;
          }

          await ctx.audioWorklet.addModule(mountUrl('/pcm-recorder-worklet.js'));
          if (setupGenRef.current !== gen) {
            stream.getTracks().forEach((t) => t.stop());
            closeAudioContext(ctx);
            return;
          }
          const workletNode = new AudioWorkletNode(ctx, 'pcm-recorder-processor');

          // Level meter
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 256;

          // Route mic → analyser + worklet; mute to speakers
          const silentGain = ctx.createGain();
          silentGain.gain.value = 0;
          const micSource = ctx.createMediaStreamSource(stream);
          micSource.connect(analyser);
          micSource.connect(workletNode);
          workletNode.connect(silentGain);
          silentGain.connect(ctx.destination);

          // Resolve after mic permission, so a slow permission prompt cannot
          // outlive a short-lived ticket.
          const url = typeof callTarget === 'string' ? callTarget : await callTarget();
          if (setupGenRef.current !== gen) {
            stream.getTracks().forEach((t) => t.stop());
            closeAudioContext(ctx);
            return;
          }

          player = new PCMPlayer(24000);

          // Stash session before async events can fire
          const session: Session = {
            ws: new WebSocket(url),
            seenDrafts: new Set(),
            awaitingApprovalReceipt: false,
            deferredDraft: null,
            review: null,
            ready: false,
            player: player!,
            audioCtx: ctx!,
            stream: stream!,
            rafId: 0,
            resume: null,
            rejoinTimer: undefined,
          };
          sessionRef.current = session;
          ownSession = session;
          if (pendingRef.current?.stream === stream) pendingRef.current = null;

          // Mic audio goes to whichever socket carries the call; while none
          // does it is dropped, not queued.
          const onReady = () => {
            void session.player.resume();
            setState('recording');
            if (session.rafId) return; // rejoined: mic and level meter already run

            // Wire worklet output → WebSocket
            workletNode.port.onmessage = (e: MessageEvent<ArrayBuffer>) => {
              if (isLive(session) && !mutedRef.current) session.ws.send(e.data);
            };

            // Start level meter loop
            const levelBuf = new Uint8Array(analyser.frequencyBinCount);
            const tick = () => {
              if (mutedRef.current) {
                setLevel(0);
              } else {
                analyser.getByteFrequencyData(levelBuf);
                const avg = levelBuf.reduce((sum, v) => sum + v, 0) / levelBuf.length;
                setLevel(Math.min(1, avg / 64));
              }
              const id = requestAnimationFrame(tick);
              if (sessionRef.current === session) session.rafId = id;
            };
            session.rafId = requestAnimationFrame(tick);
          };

          const fail = (message: string) => {
            showError(message);
            setState('ended');
            cleanup();
          };

          // Replace a lost connection, trying until the server stops holding
          // the call. *deadline* counts from when the connection was lost.
          const rejoin = (token: string, deadline: number) => {
            clearTimeout(session.rejoinTimer);
            detach(session.ws);
            session.ready = false;
            loseReview(session);
            if (Date.now() + REJOIN_DELAY_MS >= deadline) {
              fail('Voice connection lost');
              return;
            }
            setState('reconnecting');
            session.rejoinTimer = setTimeout(() => {
              const ws = new WebSocket(resumeUrl(url, token));
              session.ws = ws;
              connect(ws, (code) => {
                if (code === CLOSE_HANGUP || code === CLOSE_REFUSED) fail('Voice connection lost');
                else rejoin(token, deadline);
              });
              session.rejoinTimer = setTimeout(
                () => {
                  ws.close(CLOSE_ABANDONED);
                  rejoin(token, deadline);
                },
                Math.min(REJOIN_ATTEMPT_MS, deadline - Date.now())
              );
            }, REJOIN_DELAY_MS);
          };

          // *onLost* handles a close before the socket carries the call.
          const connect = (ws: WebSocket, onLost: (code: number) => void) => {
            let carriesCall = false;
            ws.binaryType = 'arraybuffer';

            ws.onmessage = (evt) => {
              if (sessionRef.current !== session || session.ws !== ws) return;
              if (typeof evt.data !== 'string') {
                // Binary: raw PCM from the model
                session.player.feed(evt.data as ArrayBuffer);
                return;
              }
              try {
                const msg = JSON.parse(evt.data) as {
                  type: string;
                  resume_token?: string;
                  resume_grace_seconds?: number;
                  audio?: string;
                  sample_rate?: number;
                  id?: unknown;
                  owner?: unknown;
                  host?: unknown;
                  target?: unknown;
                  message?: unknown;
                  status?: unknown;
                };
                if (msg.type === 'ready') {
                  carriesCall = true;
                  session.ready = true;
                  clearTimeout(session.rejoinTimer);
                  session.resume =
                    msg.resume_token && msg.resume_grace_seconds
                      ? { token: msg.resume_token, graceMs: msg.resume_grace_seconds * 1000 }
                      : null;
                  onReady();
                } else if (carriesCall && msg.type === 'session_draft') {
                  const { id, owner, host, target, message } = msg;
                  if (
                    !nonempty(id) ||
                    !nonempty(owner) ||
                    !nonempty(host) ||
                    !nonempty(target) ||
                    !nonempty(message) ||
                    session.seenDrafts.has(id)
                  )
                    return;
                  session.seenDrafts.add(id);
                  const proposal: SessionReview = {
                    id,
                    owner,
                    host,
                    target,
                    message,
                    status: 'draft',
                  };
                  // Do not hide an approval in flight or an unresolved outcome.
                  // Only the latest proposal can still be active on the server.
                  if (
                    session.awaitingApprovalReceipt ||
                    session.review?.status === 'unknown' ||
                    session.deferredDraft
                  ) {
                    session.deferredDraft = proposal;
                    return;
                  }
                  session.review = proposal;
                  setReview(session.review);
                } else if (carriesCall && msg.type === 'session_receipt') {
                  const { id, status } = msg;
                  if (
                    status !== 'queued' &&
                    status !== 'discarded' &&
                    status !== 'expired' &&
                    status !== 'unknown'
                  )
                    return;
                  if (session.deferredDraft && session.deferredDraft.id === id) {
                    session.deferredDraft = null;
                    return;
                  }
                  if (!session.review || session.review.id !== id) return;
                  clearTimeout(session.receiptTimer);
                  const receipt: SessionReview = { ...session.review, status };
                  setReview(receipt);
                  session.awaitingApprovalReceipt = false;
                  session.review = session.deferredDraft || status === 'unknown' ? receipt : null;
                } else if (msg.type === 'sound_cue') {
                  // Cues are complete PCM16 clips, usually 8 kHz, sharing the speech queue.
                  const { audio, sample_rate: rate } = msg;
                  if (typeof audio !== 'string' || !rate || !Number.isInteger(rate)) return;
                  if (rate < 8000 || rate > 96000) return;
                  const raw = atob(audio);
                  if (!raw.length || raw.length % 2 !== 0) return;
                  session.player.feed(Uint8Array.from(raw, (c) => c.charCodeAt(0)).buffer, rate);
                } else if (msg.type === 'clear') {
                  // The user started talking over the reply: drop queued audio.
                  // ('audio_end' only means the provider finished streaming the
                  // reply, usually long before playback finishes, so it must not stop it.)
                  session.player.reset();
                }
              } catch {
                // Ignore malformed control frames and unplayable cues.
              }
            };

            ws.onerror = () => {
              // A close always follows; only it says whether the call can go on.
              if (session.resume) return;
              fail('Voice connection error');
            };

            ws.onclose = (evt) => {
              // Guard against double-setState: onerror fires before onclose on errors,
              // and cleanup() already cleared sessionRef. Only act if session is still active.
              if (sessionRef.current !== session) return;
              if (!carriesCall) {
                onLost(evt.code);
              } else if (
                session.resume &&
                evt.code !== CLOSE_HANGUP &&
                evt.code !== CLOSE_REFUSED
              ) {
                rejoin(session.resume.token, Date.now() + session.resume.graceMs);
              } else {
                setState('ended');
                cleanup();
              }
            };
          };

          connect(session.ws, () => {
            fail('Voice connection closed before the call started');
          });
        } catch (err) {
          if (ownSession && sessionRef.current === ownSession) {
            cleanup();
          } else {
            // Release only this setup's own mic, context and player: the shared
            // session (if any) belongs to a newer call, which must keep running.
            stream?.getTracks().forEach((t) => t.stop());
            player?.close();
            closeAudioContext(ctx);
            if (stream && pendingRef.current?.stream === stream) pendingRef.current = null;
          }
          // Don't update UI state if this setup was already cancelled by stop().
          if (setupGenRef.current === gen) {
            showError(err instanceof Error ? err.message : 'Voice setup failed');
            setState('ended');
          }
        }
      })();
    },
    [target, cleanup, loseReview, showError]
  );

  const stop = useCallback(() => {
    setupGenRef.current++; // cancel any in-flight async setup IIFE
    setState('ended');
    releasePending(); // a connecting call's mic must stop now, not when its request settles
    cleanup();
  }, [cleanup, releasePending]);

  const decide = useCallback((draft: SessionReview, approve: boolean) => {
    const session = sessionRef.current;
    // The rendered object must still be the one on this socket. Consume it
    // synchronously: a second click can arrive before React re-renders.
    if (!isLive(session) || session.review !== draft || draft.status !== 'draft') return;
    session.awaitingApprovalReceipt = approve;
    const waiting: SessionReview = { ...draft, status: 'waiting' };
    session.review = waiting;
    setReview(waiting);
    clearTimeout(session.receiptTimer);
    session.receiptTimer = setTimeout(() => {
      if (sessionRef.current !== session || session.review !== waiting) return;
      // A discarded draft cannot send. An approval may have queued the
      // message: show uncertainty, never retry, and accept a late receipt.
      session.review = approve ? { ...draft, status: 'unknown' } : null;
      setReview(session.review);
    }, 15_000);
    session.ws.send(JSON.stringify({ type: 'session_decision', id: draft.id, approve }));
  }, []);

  const dismissReceipt = useCallback(() => {
    if (previousWarning) {
      setPreviousWarning((current) => (current === previousWarning ? null : current));
      return;
    }
    const session = sessionRef.current;
    if (
      session &&
      session.review === review &&
      review &&
      review.status !== 'draft' &&
      review.status !== 'waiting'
    ) {
      session.review = session.deferredDraft;
      session.deferredDraft = null;
      session.awaitingApprovalReceipt = false;
      setReview(session.review);
      return;
    }
    setReview((current) => (current === review ? null : current));
  }, [review, previousWarning]);

  const toggleMute = useCallback(() => {
    const next = !mutedRef.current;
    mutedRef.current = next;
    setMuted(next);
    if (next) setLevel(0);
    const stream = sessionRef.current?.stream ?? pendingRef.current?.stream;
    stream?.getAudioTracks().forEach((t) => {
      t.enabled = !next;
    });
  }, []);

  const commit = useCallback(() => {
    const session = sessionRef.current;
    if (isLive(session)) session.ws.send(JSON.stringify({ type: 'commit' }));
  }, []);

  const sendText = useCallback((text: string) => {
    const session = sessionRef.current;
    if (!isLive(session)) return false;
    session.ws.send(JSON.stringify({ type: 'text', text }));
    return true;
  }, []);

  // Auto-reset ended → idle so the button becomes clickable again
  useEffect(() => {
    if (state !== 'ended') return;
    const t = setTimeout(() => setState('idle'), 1500);
    return () => clearTimeout(t);
  }, [state]);

  // Cleanup on unmount — call stop() not cleanup() so setupGenRef is incremented,
  // which cancels any in-flight async setup that is still awaiting getUserMedia/addModule.
  useEffect(() => () => stop(), [stop]);

  return {
    state,
    error,
    level,
    muted,
    toggleMute,
    start,
    stop,
    commit,
    sendText,
    review: previousWarning ?? review,
    decide,
    dismissReceipt,
  };
}
