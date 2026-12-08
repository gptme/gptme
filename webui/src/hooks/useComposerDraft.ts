import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from 'react';

const readDraft = (key: string | null) =>
  key && typeof window !== 'undefined' ? localStorage.getItem(key) || '' : '';

// A revision distinguishes a newly typed draft even when its text is identical.
const revisions = new Map<string, number>();
const deliveredEvent = 'gptme-draft-delivered';

/**
 * The draft text plus who it belongs to.
 *
 * `key` is the persistable localStorage key for the current owner, or null
 * while the owner is unknown (unregistered or not-yet-hydrated server).
 * `owner` is the key the text came from; it survives a null key so text is
 * never handed to a different owner that becomes known later. A null owner
 * means the text was typed while no owner was known; it cannot safely be
 * attributed to any server or account that subsequently resolves.
 */
type DraftState = {
  key: string | null;
  owner: string | null;
  memoryIdentity: string;
  text: string;
};

function nextDraft(
  prev: DraftState,
  storageKey: string | null,
  memoryIdentity: string
): DraftState {
  if (storageKey === null) {
    // Preserve text through registry loss only for the same server/conversation.
    // A null persistence key is not an identity shared by all unknown owners.
    return prev.memoryIdentity === memoryIdentity
      ? { ...prev, key: null }
      : { key: null, owner: null, memoryIdentity, text: '' };
  }
  if (prev.owner === storageKey) {
    // Same owner returning (e.g. after a registry reload): its text is ours.
    return { key: storageKey, owner: storageKey, memoryIdentity, text: prev.text };
  }
  // A different or previously unknown owner: load only its saved draft.
  // Registry hydration alone cannot prove who owned text typed without a key.
  return { key: storageKey, owner: storageKey, memoryIdentity, text: readDraft(storageKey) };
}

/**
 * Unsent composer text persisted in localStorage under `storageKey` (see
 * `composerDraftKey`). A null key keeps the text in memory only, scoped by
 * `memoryIdentity` (the requested server id and conversation).
 *
 * The text is stored together with the key it belongs to, so a key change
 * (conversation, server or account switch) shows the incoming key's draft on
 * its first render and can never write the outgoing text under the incoming
 * key. An emptied draft (e.g. after send) removes its key.
 */
export function useComposerDraft(
  storageKey: string | null,
  memoryIdentity = ''
): [string, Dispatch<SetStateAction<string>>, (submitted: string) => boolean] {
  const [draft, setDraft] = useState<DraftState>(() => ({
    key: storageKey,
    owner: storageKey,
    memoryIdentity,
    text: readDraft(storageKey),
  }));
  let current = draft;
  if (draft.key !== storageKey || draft.memoryIdentity !== memoryIdentity) {
    // Adjust state during render, not in an effect, so no render or effect
    // ever pairs the outgoing text with the incoming key.
    current = nextDraft(draft, storageKey, memoryIdentity);
    setDraft(current);
  }

  const persisted = useRef({
    key: storageKey,
    text: current.text,
    revision: storageKey ? (revisions.get(storageKey) ?? 0) : 0,
  });
  useEffect(() => {
    if (!draft.key || typeof window === 'undefined') return;
    if (draft.text) {
      localStorage.setItem(draft.key, draft.text);
    } else if (
      persisted.current.key === draft.key &&
      (revisions.get(draft.key) ?? 0) === persisted.current.revision &&
      readDraft(draft.key) === persisted.current.text
    ) {
      // Another pane may have saved a different draft while this one sent.
      localStorage.removeItem(draft.key);
    }
    persisted.current = {
      key: draft.key,
      text: draft.text,
      revision: revisions.get(draft.key) ?? 0,
    };
  }, [draft]);

  useEffect(() => {
    const onDelivered = (event: Event) => {
      const { key, submitted } = (event as CustomEvent<{ key: string; submitted: string }>).detail;
      setDraft((prev) =>
        prev.owner === key && prev.text === submitted ? { ...prev, text: '' } : prev
      );
    };
    window.addEventListener(deliveredEvent, onDelivered);
    return () => window.removeEventListener(deliveredEvent, onDelivered);
  }, []);

  const revisionKey = storageKey ?? current.owner;
  const localRevisions = useRef(new Map<string | null, number>());
  const setText: Dispatch<SetStateAction<string>> = useCallback(
    (next) => {
      localRevisions.current.set(revisionKey, (localRevisions.current.get(revisionKey) ?? 0) + 1);
      if (revisionKey) {
        const previousRevision = revisions.get(revisionKey) ?? 0;
        revisions.set(revisionKey, previousRevision + 1);
        if (
          persisted.current.key === revisionKey &&
          persisted.current.revision === previousRevision
        ) {
          persisted.current.revision = previousRevision + 1;
        }
      }
      setDraft((prev) => ({
        ...prev,
        text: typeof next === 'function' ? next(prev.text) : next,
      }));
    },
    [revisionKey]
  );
  // An async delivery owns the captured key even after the composer switches.
  // Clear only matching text; a newer draft belongs to the user, not the POST.
  const revision = revisionKey ? (revisions.get(revisionKey) ?? 0) : 0;
  const localRevision = localRevisions.current.get(revisionKey) ?? 0;
  const clearSubmitted = useCallback(
    (submitted: string) => {
      if ((localRevisions.current.get(revisionKey) ?? 0) !== localRevision) return false;
      if (!revisionKey) return true;
      // The retained owner also owns submissions made during registry loss.
      // A sibling's edit protects shared storage, but not our unchanged composer.
      if ((revisions.get(revisionKey) ?? 0) !== revision) return true;
      if (readDraft(revisionKey) !== submitted) return true;
      localStorage.removeItem(revisionKey);
      window.dispatchEvent(
        new CustomEvent(deliveredEvent, { detail: { key: revisionKey, submitted } })
      );
      return true;
    },
    [revision, revisionKey, localRevision]
  );
  return [current.text, setText, clearSubmitted];
}
