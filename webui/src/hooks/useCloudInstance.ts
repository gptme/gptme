import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { ApiClientError, type IApiClient } from '@/utils/api';
import { streamTokenUrl } from '@/utils/cloudSession';

const POLL_MS = 3000;
const GIVE_UP_MS = 180_000;
/** After that: it may still finish booting, so look on, only less often. */
const LATE_POLL_MS = 30_000;

export type CloudInstanceState = 'asleep' | 'waking' | 'failed';

const isAsleep = (status: string | null) => status === 'sleeping' || status === 'terminated';
const isPermanentRefusal = (err: unknown) =>
  err instanceof ApiClientError &&
  err.status !== undefined &&
  err.status >= 400 &&
  err.status < 500 &&
  err.status !== 408 &&
  err.status !== 429;

/**
 * Why the app can't reach its gptme.ai instance, if the reason is that it sleeps:
 * gptme.ai puts one to sleep when it was idle for an hour, and its address is gone.
 * Null for every other server and reason.
 *
 * `trouble` names the current connection problem (null if there is none). The
 * instance is looked up again whenever it changes. Looking doesn't wake it.
 */
export function useCloudInstance(client: IApiClient, trouble: string | null) {
  const queryClient = useQueryClient();
  const [state, setState] = useState<CloudInstanceState | null>(null);
  const isInstance = streamTokenUrl(client) !== null;

  // What was said about one server doesn't hold for the next. A wake request
  // may still be in flight when the app changes servers (or unmounts).
  const clientGeneration = useRef(0);
  const wakeAttempt = useRef(0);
  // 'failed' because the time was up, not because gptme.ai refused or reported an error.
  const timedOut = useRef(false);
  useEffect(() => {
    const generation = clientGeneration.current;
    setState(null);
    return () => {
      clientGeneration.current = generation + 1;
    };
  }, [client]);

  useEffect(() => {
    if (!isInstance || !trouble) {
      setState(null);
      return;
    }
    let current = true;
    let timer: number;
    const look = () => {
      if (!current || client.signInEnded$.get()) return;
      client.getCloudInstanceStatus().then(
        (status) => {
          if (!current) return;
          // Don't take back what a click on "Wake it up" has started meanwhile.
          if (isAsleep(status)) setState((now) => now ?? 'asleep');
          else if (status === 'creating') setState('waking');
          // It woke up after all, such as from another tab: 'waking' connects to it.
          else if (status === 'ready') setState((now) => now && 'waking');
        },
        (err) => {
          // A permanent refusal needs changed credentials or an instance, not polling.
          if (isPermanentRefusal(err)) return;
          // The operator may have been unreachable when the app started. Keep
          // looking without waking it, even when `trouble` stays unchanged.
          if (current && !client.signInEnded$.get()) timer = window.setTimeout(look, POLL_MS);
        }
      );
    };
    look();
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [client, isInstance, trouble]);

  useEffect(() => {
    if (state === 'waking') timedOut.current = false;
    else if (state !== 'failed' || !timedOut.current) return;
    const pollMs = state === 'waking' ? POLL_MS : LATE_POLL_MS;
    let current = true;
    let timer: number;
    // The limit must also fire while a lookup or connection probe is awaiting a body.
    const giveUp = window.setTimeout(() => {
      timedOut.current = true;
      setState('failed');
    }, GIVE_UP_MS);
    const look = async () => {
      const status = await client
        .getCloudInstanceStatus()
        .catch((err) => (isPermanentRefusal(err) ? 'error' : null));
      if (!current) return;
      if (status === 'ready' && (await client.checkConnection())) {
        if (!current) return;
        client.reviveDeadStreams();
        await queryClient.invalidateQueries();
        if (current) setState(null);
        return;
      }
      if (!current) return;
      if (status === 'error') setState('failed');
      else timer = window.setTimeout(look, pollMs);
    };
    timer = window.setTimeout(look, pollMs);
    return () => {
      current = false;
      window.clearTimeout(timer);
      window.clearTimeout(giveUp);
    };
  }, [client, queryClient, state]);

  const wake = useCallback(async () => {
    const generation = clientGeneration.current;
    const attempt = ++wakeAttempt.current;
    setState('waking');
    const status = await client
      .getCloudInstanceStatus({ wake: true })
      // No answer in time: the request may have arrived, so keep looking.
      .catch((err: Error) => (err.name === 'AbortError' ? 'creating' : null));
    if (clientGeneration.current !== generation || wakeAttempt.current !== attempt) return;
    // Somebody it was only shared with may not wake it. This answer can come after
    // the instance was already reached: then there is nothing left to fail.
    if (status === null || isAsleep(status) || status === 'error')
      setState((now) => (now === 'waking' ? 'failed' : now));
  }, [client]);

  return { state, wake };
}
