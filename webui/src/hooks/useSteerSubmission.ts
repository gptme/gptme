import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import type { ChatOptions } from '@/components/ChatInput';
import { type useMessageQueue } from '@/hooks/useMessageQueue';
import { useToast } from '@/components/ui/use-toast';

/** A pending POST owns its original queue, never a later conversation's draft. */
export function useSteerSubmission(
  storageKey: string | null,
  setMessage: Dispatch<SetStateAction<string>>,
  setQueue: ReturnType<typeof useMessageQueue>[1],
  clearSubmittedDraft: (text: string) => boolean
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
      if (cleared && owner.current === epoch) {
        // Also support a controlled composer; never erase its newer text.
        setMessage((current) => (current === text ? '' : current));
      }
    } catch (error) {
      console.error('[ChatInput] Steering failed:', error);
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
