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

// A cross-tab revision beside the text lets a delayed `storage` event be
// recognized as older than this pane's own latest write. Text-only storage
// cannot distinguish that from another tab retyping identical text.
const storageRevisionPrefix = 'gptme:draft-rev:';
const storageRevisionKey = (key: string) => `${storageRevisionPrefix}${key}`;
// Each write gets a fresh id: a per-key counter restarts after removal, so two
// tabs could reach the same number with different lineages.
const readStorageRevision = (key: string) => localStorage.getItem(storageRevisionKey(key));
let revisionSequence = 0;
const writeStorageRevision = (key: string) => {
  revisionSequence += 1;
  const random = Math.random().toString(36).slice(2);
  const revision = `${Date.now().toString(36)}.${revisionSequence.toString(36)}.${random}`;
  localStorage.setItem(storageRevisionKey(key), revision);
  return revision;
};

// A revision distinguishes a newly typed draft even when its text is identical.
const revisions = new Map<string, number>();
// Storage may retain an older sibling's draft after the latest edit is delivered.
const storedRevisions = new Map<string, number>();
// Bind in-window provenance to the value actually written, not another tab's edit.
const storedTexts = new Map<string, string>();
// Immutable revision nodes share history without copying it on every keystroke.
// Object identity distinguishes exact revisions, including forks from the same pane.
type DraftRevision = { readonly parent: DraftRevision | null };
const storedIdentities = new Map<string, DraftRevision>();
// The shared storage revision this pane last wrote, per key.
const writtenRevisions = new Map<string, string>();
// Sidecar observed at load, before this pane has written. A later persist must
// not adopt a replacement sidecar as ours: another tab retyping identical text
// would then look stale, and clearSubmitted would delete that tab's draft.
const loadedRevisions = new Map<string, string | null>();
// A foreign sidecar was observed for this key. Forget is not enough: the next
// persist effect would see empty maps and reclaim provenance (mint a sidecar
// or adopt the foreign one), so a delayed event looks stale and delivery
// deletes the other tab's independent draft. Sticky until this window edits.
const detachedKeys = new Set<string>();
// Sibling mounts on a detached key must still share one identity so an
// unedited pane is superseded on delivery. This is not storedIdentities:
// caching there would restore provenance and let clearSubmitted delete
// another tab's independent draft. Reuse only for the text and sidecar
// that identity was minted for. A later foreign write mints a new sidecar,
// so loadDraft can tell lineages apart without dropping the cache on every
// storage event (a delayed event for the same snapshot must still share).
const detachedIdentities = new Map<string, DraftRevision>();
const detachedTexts = new Map<string, string>();
const detachedRevisions = new Map<string, string | null>();

function forgetStoredDraft(key: string) {
  storedTexts.delete(key);
  storedIdentities.delete(key);
  storedRevisions.delete(key);
  writtenRevisions.delete(key);
  loadedRevisions.delete(key);
}

function forgetDetachedDraft(key: string) {
  detachedKeys.delete(key);
  detachedIdentities.delete(key);
  detachedTexts.delete(key);
  detachedRevisions.delete(key);
}

function detachStoredDraft(key: string) {
  detachedKeys.add(key);
  forgetStoredDraft(key);
}

// Removing a draft also forgets its in-window provenance: identical text written
// later (e.g. by another tab) is a new lineage, not the delivered revision.
function removeStoredDraft(key: string) {
  localStorage.removeItem(key);
  localStorage.removeItem(storageRevisionKey(key));
  forgetStoredDraft(key);
  forgetDetachedDraft(key);
}

function isStaleStorageEvent(key: string): boolean {
  const writtenRevision = writtenRevisions.get(key);
  if (writtenRevision === undefined || !storedIdentities.has(key)) return false;
  // The event is stale only while storage still holds this pane's latest write
  // and no other tab has advanced the shared revision since.
  return storedTexts.get(key) === readDraft(key) && readStorageRevision(key) === writtenRevision;
}

let observingStorage = false;
function observeStorage() {
  if (observingStorage || typeof window === 'undefined') return;
  observingStorage = true;
  // The module caches outlive mounted composers, so this listener must too.
  // Only invalidate storage provenance; active panes keep their own text/history.
  window.addEventListener('storage', (event) => {
    if (event.storageArea !== localStorage) return;
    if (event.key === null) {
      storedTexts.clear();
      storedIdentities.clear();
      storedRevisions.clear();
      writtenRevisions.clear();
      loadedRevisions.clear();
      detachedKeys.clear();
      detachedIdentities.clear();
      detachedTexts.clear();
      detachedRevisions.clear();
    } else {
      // Rewriting identical text fires no draft-key event, only the sidecar's,
      // so a sidecar event must detach the draft it belongs to as well.
      const key = event.key.startsWith(storageRevisionPrefix)
        ? event.key.slice(storageRevisionPrefix.length)
        : event.key;
      if (!isStaleStorageEvent(key)) detachStoredDraft(key);
    }
  });
}

function includesRevision(current: DraftRevision, candidate: DraftRevision): boolean {
  for (let revision: DraftRevision | null = current; revision; revision = revision.parent) {
    if (revision === candidate) return true;
  }
  return false;
}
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
  revision: number;
  identity: DraftRevision;
};

function loadDraft(storageKey: string | null, memoryIdentity: string): DraftState {
  observeStorage();
  const text = readDraft(storageKey);
  if (storageKey !== null && detachedKeys.has(storageKey)) {
    // Another tab owns storage. Show the text, but do not cache it as ours.
    // Sibling mounts in this window still share one identity so delivery
    // supersedes unedited copies without restoring storedIdentities.
    // A later write of different text is a different draft: do not reuse.
    // The sidecar distinguishes an identical rewrite whose storage event
    // has not arrived yet — text equality alone would share identity.
    const revision = readStorageRevision(storageKey);
    const known =
      detachedTexts.get(storageKey) === text && detachedRevisions.get(storageKey) === revision;
    const identity = (known && detachedIdentities.get(storageKey)) || { parent: null };
    detachedIdentities.set(storageKey, identity);
    detachedTexts.set(storageKey, text);
    detachedRevisions.set(storageKey, revision);
    return {
      key: storageKey,
      owner: storageKey,
      memoryIdentity,
      text,
      revision: 0,
      identity,
    };
  }
  const known = storageKey !== null && storedTexts.get(storageKey) === text;
  const identity = (known && storedIdentities.get(storageKey)) || { parent: null };
  if (storageKey !== null && !known) {
    // Cache the observed storage value's identity before effects: sibling mounts
    // in the same commit must load the same revision. This does not write storage.
    // A different value (e.g. another tab's edit) starts an unrelated lineage.
    storedTexts.set(storageKey, text);
    storedIdentities.set(storageKey, identity);
    storedRevisions.set(storageKey, 0);
    loadedRevisions.set(storageKey, readStorageRevision(storageKey));
  }
  return {
    key: storageKey,
    owner: storageKey,
    memoryIdentity,
    text,
    revision: known ? (storedRevisions.get(storageKey) ?? 0) : 0,
    identity,
  };
}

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
      : {
          key: null,
          owner: null,
          memoryIdentity,
          text: '',
          revision: 0,
          identity: { parent: null },
        };
  }
  if (prev.owner === storageKey) {
    // Same owner returning (e.g. after a registry reload): its text is ours.
    return { ...prev, key: storageKey, memoryIdentity };
  }
  // A different or previously unknown owner: load only its saved draft.
  // Registry hydration alone cannot prove who owned text typed without a key.
  return loadDraft(storageKey, memoryIdentity);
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
  const [draft, setDraft] = useState<DraftState>(() => loadDraft(storageKey, memoryIdentity));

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
      if (detachedKeys.has(draft.key)) {
        // Stay detached across sibling effects, StrictMode re-runs, and remounts.
        forgetStoredDraft(draft.key);
      } else {
        // A remount re-persists the loaded text without advancing draft.revision.
        // Reuse the sidecar so another tab does not see a unique-id write and
        // treat this as an independent identical rewrite (which would drop
        // provenance and leave a sent draft in storage). Adopt only a sidecar
        // this window wrote — or none yet, on first load of a saved draft.
        // Copying a foreign sidecar into writtenRevisions makes a delayed
        // sidecar event look stale, and delivering then deletes that tab's
        // independent draft.
        const existingRevision = readStorageRevision(draft.key);
        const writtenRevision = writtenRevisions.get(draft.key);
        const loadedRevision = loadedRevisions.get(draft.key);
        const unchangedFromLoad = draft.revision === (storedRevisions.get(draft.key) ?? 0);
        const storageTextChanged = readDraft(draft.key) !== draft.text;
        const foreignSidecar =
          writtenRevision !== undefined && existingRevision !== writtenRevision;
        // Fresh tabs have no writtenRevision, so foreignSidecar cannot fire.
        // Another tab retyping identical text still replaces the sidecar.
        const sidecarChangedSinceLoad =
          writtenRevision === undefined &&
          loadedRevision !== undefined &&
          existingRevision !== loadedRevision;
        // Validate ownership before writing: another tab may have saved different
        // text and a fresh sidecar after this pane loaded the draft but before
        // this effect ran. Writing first would destroy that tab's unsent text.
        if (
          unchangedFromLoad &&
          (storageTextChanged || foreignSidecar || sidecarChangedSinceLoad)
        ) {
          detachStoredDraft(draft.key);
        } else {
          localStorage.setItem(draft.key, draft.text);
          const loadOnlyPersist =
            existingRevision !== null &&
            unchangedFromLoad &&
            (writtenRevision === undefined || writtenRevision === existingRevision) &&
            (loadedRevision === undefined || existingRevision === loadedRevision);
          const nextRevision = loadOnlyPersist ? existingRevision : writeStorageRevision(draft.key);
          writtenRevisions.set(draft.key, nextRevision);
          // loadDraft only records loadedRevisions on an unknown load. A later
          // remount of known text would otherwise keep the original sidecar and
          // mint a unique-id rewrite (other tabs detach; delivery can leave a
          // sent draft in storage).
          loadedRevisions.set(draft.key, nextRevision);
          storedRevisions.set(draft.key, draft.revision);
          storedTexts.set(draft.key, draft.text);
          storedIdentities.set(draft.key, draft.identity);
        }
      }
    } else if (
      persisted.current.key === draft.key &&
      (revisions.get(draft.key) ?? 0) === persisted.current.revision &&
      readDraft(draft.key) === persisted.current.text &&
      storedIdentities.has(draft.key)
    ) {
      // Another pane may have saved a different draft while this one sent.
      removeStoredDraft(draft.key);
    }
    persisted.current = {
      key: draft.key,
      text: draft.text,
      revision: revisions.get(draft.key) ?? 0,
    };
  }, [draft]);

  const currentDraft = useRef(current);
  currentDraft.current = current;
  useEffect(() => {
    const onDelivered = (event: Event) => {
      const { key, identity } = (
        event as CustomEvent<{
          key: string;
          submitted: string;
          identity: DraftRevision;
        }>
      ).detail;
      const sibling = currentDraft.current;
      const sameDraft = includesRevision(identity, sibling.identity);
      if (sibling.owner === key && sibling.text && !sameDraft) {
        // Independently edited panes own separate drafts, even with identical text.
        // Retain a surviving draft in storage and invalidate the sender's removal effect.
        localStorage.setItem(key, sibling.text);
        const nextRevision = writeStorageRevision(key);
        writtenRevisions.set(key, nextRevision);
        loadedRevisions.set(key, nextRevision);
        storedRevisions.set(key, sibling.revision);
        storedTexts.set(key, sibling.text);
        storedIdentities.set(key, sibling.identity);
        forgetDetachedDraft(key);

        const savedRevision = (revisions.get(key) ?? 0) + 1;
        revisions.set(key, savedRevision);
        persisted.current = { key, text: sibling.text, revision: savedRevision };
      }
      if (sibling.owner === key && sameDraft) {
        // Unedited loaded copies are superseded even if the author changed the text.
        // A second delivery can arrive before React commits this batched update.
        const cleared = { ...sibling, text: '' };
        currentDraft.current = cleared;
        setDraft((prev) =>
          prev.owner === sibling.owner && prev.identity === sibling.identity
            ? { ...prev, text: '' }
            : prev
        );
      }
    };
    window.addEventListener(deliveredEvent, onDelivered);
    return () => window.removeEventListener(deliveredEvent, onDelivered);
  }, []);

  const revisionKey = storageKey ?? current.owner;
  const localRevisions = useRef(new Map<string | null, number>());
  const setText: Dispatch<SetStateAction<string>> = useCallback(
    (next) => {
      localRevisions.current.set(revisionKey, (localRevisions.current.get(revisionKey) ?? 0) + 1);
      const editRevision = revisionKey ? (revisions.get(revisionKey) ?? 0) + 1 : 0;
      if (revisionKey) {
        forgetDetachedDraft(revisionKey);
        const previousRevision = editRevision - 1;
        revisions.set(revisionKey, editRevision);
        if (
          persisted.current.key === revisionKey &&
          (persisted.current.revision === previousRevision ||
            (storedRevisions.get(revisionKey) === currentDraft.current.revision &&
              storedIdentities.get(revisionKey) === currentDraft.current.identity &&
              readDraft(revisionKey) === persisted.current.text))
        ) {
          persisted.current.revision = previousRevision + 1;
        }
      }
      // Delivery listeners run synchronously, before React commits queued edits.
      // Publish the pending draft now so they never preserve text just deleted.
      const prev = currentDraft.current;
      const edited: DraftState = {
        ...prev,
        text: typeof next === 'function' ? next(prev.text) : next,
        revision: editRevision,
        // Deleting and retyping still supersedes loaded copies of this branch.
        identity: { parent: prev.identity },
      };
      currentDraft.current = edited;
      setDraft(edited);
    },
    [revisionKey]
  );
  // An async delivery owns the captured key even after the composer switches.
  // Clear only matching text; a newer draft belongs to the user, not the POST.
  const localRevision = localRevisions.current.get(revisionKey) ?? 0;
  const clearSubmitted = useCallback(
    (submitted: string) => {
      if (
        submitted !== current.text ||
        (localRevisions.current.get(revisionKey) ?? 0) !== localRevision
      )
        return false;
      if (!revisionKey) return true;
      // The retained owner also owns submissions made during registry loss.
      // A sibling's edit protects shared storage, but not our unchanged composer.
      const storedIdentity = storedIdentities.get(revisionKey);
      if (
        storedIdentity &&
        includesRevision(current.identity, storedIdentity) &&
        readDraft(revisionKey) === storedTexts.get(revisionKey)
      ) {
        removeStoredDraft(revisionKey);
      }
      // Replacement composers still need delivery even if a sibling owns storage.
      window.dispatchEvent(
        new CustomEvent(deliveredEvent, {
          detail: {
            key: revisionKey,
            submitted,
            identity: current.identity,
          },
        })
      );
      return true;
    },
    [revisionKey, localRevision, current.text, current.identity]
  );
  return [current.text, setText, clearSubmitted];
}
