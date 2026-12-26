import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
  type RefObject,
} from 'react';
import type { ChatOptions } from '@/components/ChatInput';
import { type useMessageQueue } from '@/hooks/useMessageQueue';
import { useToast } from '@/components/ui/use-toast';
import { SteerUnconfirmedError } from '@/utils/conversationTurnActions';

/** Track parent updates and edit events, including batched identical retypes. */
export function useControlledDraftRevision(
  value: string | undefined,
  onChange: Dispatch<SetStateAction<string>> | undefined
) {
  const revision = useRef(0);
  const previous = useRef(value);
  if (previous.current !== value) {
    previous.current = value;
    revision.current++;
  }
  const setMessage = useCallback(
    (next: SetStateAction<string>) => {
      revision.current++;
      onChange?.(next);
    },
    [onChange]
  );
  return { revision, setMessage };
}

/** A pending POST owns its original queue, never a later conversation's draft. */
export function useSteerSubmission(
  storageKey: string | null,
  setMessage: Dispatch<SetStateAction<string>>,
  setQueue: ReturnType<typeof useMessageQueue>[1],
  clearSubmittedDraft: (text: string) => boolean,
  editRevision: RefObject<number>
) {
  const { toast } = useToast();
  const owner = useRef(0);
  const inFlight = useRef(false);
  const wasBusy = useRef(false);
  const currentKey = useRef(storageKey);
  currentKey.current = storageKey;
  const [isSteering, setIsSteering] = useState(false);
  useEffect(() => {
    owner.current++;
    inFlight.current = false;
    setIsSteering(false);
    return () => {
      owner.current++;
    };
  }, [storageKey]);

  const submitSteer = async (
    text: string,
    options: ChatOptions,
    onSteer: (message: string) => Promise<boolean>
  ) => {
    if (inFlight.current) return;
    inFlight.current = true;
    setIsSteering(true);
    const epoch = owner.current;
    const submittedRevision = editRevision.current;
    try {
      const accepted = await onSteer(text);
      if (!accepted) {
        // step_complete can precede this rejection. Re-arm before enqueueing,
        // or the already-idle composer never observes a busy-to-idle edge.
        if (currentKey.current === storageKey) wasBusy.current = true;
        if (!setQueue((prev) => [...prev, { text, options }])) {
          throw new Error('Queue storage unavailable');
        }
      }
      const cleared = clearSubmittedDraft(text);
      if (cleared && owner.current === epoch && editRevision.current === submittedRevision) {
        // Also support a controlled composer; never erase its newer text.
        setMessage((current) => (current === text ? '' : current));
      }
    } catch (error) {
      console.error('[ChatInput] Steering failed:', error);
      if (error instanceof SteerUnconfirmedError) {
        // It arrived after all: don't leave it in the composer to be sent twice.
        void error.delivered.then(() => {
          if (owner.current === epoch && editRevision.current !== submittedRevision) return;
          const cleared = clearSubmittedDraft(text);
          if (cleared && owner.current === epoch) {
            setMessage((current) => (current === text ? '' : current));
          }
        });
      }
      if (owner.current === epoch) {
        toast({
          variant: 'destructive',
          title: 'Could not steer the running turn',
          description: 'Your message is still in the composer. Use Alt+Enter to queue it.',
        });
      }
    } finally {
      if (owner.current === epoch) {
        inFlight.current = false;
        setIsSteering(false);
      }
    }
  };
  return { submitSteer, isSteering, steerInFlight: inFlight, wasBusy };
}
