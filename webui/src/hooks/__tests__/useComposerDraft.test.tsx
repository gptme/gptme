import { act, renderHook } from '@testing-library/react';
import { useLayoutEffect } from 'react';
import { useComposerDraft } from '../useComposerDraft';

describe('delivered composer drafts', () => {
  beforeEach(() => localStorage.clear());

  it('keeps edits made during temporary registry loss when an earlier steer settles', () => {
    const { result, rerender } = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => result.current[1]('original'));
    const clearSubmitted = result.current[2];
    rerender({ key: null });
    act(() => result.current[1]('new idea'));
    act(() => clearSubmitted('original'));
    expect(result.current[0]).toBe('new idea');
    rerender({ key: 'owner-a' });
    expect(result.current[0]).toBe('new idea');
    expect(localStorage.getItem('owner-a')).toBe('new idea');
  });

  it('removes a delivered draft submitted during temporary registry loss before remount', () => {
    const { result, rerender, unmount } = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => result.current[1]('original'));
    rerender({ key: null });
    const clearSubmitted = result.current[2];

    act(() => expect(clearSubmitted('original')).toBe(true));

    expect(localStorage.getItem('owner-a')).toBeNull();
    expect(result.current[0]).toBe('');
    unmount();
    const replacement = renderHook(() =>
      useComposerDraft('owner-a', 'same-server-and-conversation')
    );
    expect(replacement.result.current[0]).toBe('');
  });

  it('protects edits made after a submission captured during registry loss', () => {
    const { result, rerender } = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => result.current[1]('original'));
    rerender({ key: null });
    const clearSubmitted = result.current[2];
    act(() => result.current[1]('new idea'));
    act(() => expect(clearSubmitted('original')).toBe(false));
    expect(result.current[0]).toBe('new idea');
    rerender({ key: 'owner-a' });
    expect(localStorage.getItem('owner-a')).toBe('new idea');
  });

  it('protects an identical sibling edit after submission during registry loss', () => {
    const paneA = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => paneA.result.current[1]('original'));
    paneA.rerender({ key: null });
    const clearSubmitted = paneA.result.current[2];
    const paneB = renderHook(() => useComposerDraft('owner-a'));
    act(() => paneB.result.current[1]('original'));
    act(() => expect(clearSubmitted('original')).toBe(true));
    act(() => paneA.result.current[1](''));
    expect(paneB.result.current[0]).toBe('original');
    expect(localStorage.getItem('owner-a')).toBe('original');
  });

  it('keeps a different unsent draft in another pane when a steer is delivered', () => {
    const paneA = renderHook(() => useComposerDraft('shared-owner'));
    const paneB = renderHook(() => useComposerDraft('shared-owner'));
    act(() => paneB.result.current[1]('idea for later'));
    act(() => paneA.result.current[1]('steer now'));

    act(() => expect(paneA.result.current[2]('steer now')).toBe(true));

    expect(paneA.result.current[0]).toBe('');
    expect(paneB.result.current[0]).toBe('idea for later');
  });

  it('preserves an independently authored identical sibling draft, including persistence', () => {
    const paneA = renderHook(() => useComposerDraft('shared-owner'));
    const paneB = renderHook(() => useComposerDraft('shared-owner'));
    act(() => paneB.result.current[1]('original'));
    act(() => paneA.result.current[1]('original'));

    act(() => expect(paneA.result.current[2]('original')).toBe(true));
    act(() => paneA.result.current[1](''));

    expect(paneA.result.current[0]).toBe('');
    expect(paneB.result.current[0]).toBe('original');
    expect(localStorage.getItem('shared-owner')).toBe('original');
    paneA.unmount();
    paneB.unmount();
    const replacement = renderHook(() => useComposerDraft('shared-owner'));
    expect(replacement.result.current[0]).toBe('original');
  });

  it('clears a replacement loaded from a surviving sibling draft when that sibling submits', () => {
    const paneA = renderHook(() => useComposerDraft('shared-owner'));
    const paneB = renderHook(() => useComposerDraft('shared-owner'));
    act(() => paneB.result.current[1]('original'));
    act(() => paneA.result.current[1]('original'));
    act(() => paneA.result.current[2]('original'));
    act(() => paneA.result.current[1](''));
    paneA.unmount();
    const replacement = renderHook(() => useComposerDraft('shared-owner'));
    expect(replacement.result.current[0]).toBe('original');

    act(() => paneB.result.current[2]('original'));
    act(() => paneB.result.current[1](''));

    expect(replacement.result.current[0]).toBe('');
    expect(localStorage.getItem('shared-owner')).toBeNull();
  });

  it('clears a remounted submitted draft while preserving a later sibling edit', () => {
    const sender = renderHook(() => useComposerDraft('shared-owner'));
    act(() => sender.result.current[1]('original'));
    const clearSubmitted = sender.result.current[2];
    sender.unmount();
    const replacement = renderHook(() => useComposerDraft('shared-owner'));
    const sibling = renderHook(() => useComposerDraft('shared-owner'));
    act(() => sibling.result.current[1]('new idea'));

    act(() => expect(clearSubmitted('original')).toBe(true));

    expect(replacement.result.current[0]).toBe('');
    expect(sibling.result.current[0]).toBe('new idea');
    expect(localStorage.getItem('shared-owner')).toBe('new idea');
  });

  it('does not restore delivered text when two panes settle in the same batch', () => {
    const paneA = renderHook(() => useComposerDraft('shared-owner'));
    const paneB = renderHook(() => useComposerDraft('shared-owner'));
    act(() => paneA.result.current[1]('first'));
    const clearA = paneA.result.current[2];
    act(() => paneB.result.current[1]('second'));
    const clearB = paneB.result.current[2];

    act(() => {
      clearA('first');
      clearB('second');
    });

    expect(paneA.result.current[0]).toBe('');
    expect(paneB.result.current[0]).toBe('');
    expect(localStorage.getItem('shared-owner')).toBeNull();
    const replacement = renderHook(() => useComposerDraft('shared-owner'));
    expect(replacement.result.current[0]).toBe('');
  });

  it('clears an unedited loaded sibling after the sender retypes the submitted text', () => {
    const sender = renderHook(() => useComposerDraft('loaded-sibling'));
    act(() => sender.result.current[1]('original'));
    const sibling = renderHook(() => useComposerDraft('loaded-sibling'));
    act(() => sender.result.current[1](''));
    act(() => sender.result.current[1]('original'));

    act(() => sender.result.current[2]('original'));
    act(() => sender.result.current[1](''));

    expect(sender.result.current[0]).toBe('');
    expect(sibling.result.current[0]).toBe('');
    expect(localStorage.getItem('loaded-sibling')).toBeNull();
    const replacement = renderHook(() => useComposerDraft('loaded-sibling'));
    expect(replacement.result.current[0]).toBe('');
  });

  it('preserves a loaded copy of another independently authored identical sibling draft', () => {
    const sender = renderHook(() => useComposerDraft('three-panes'));
    const sibling = renderHook(() => useComposerDraft('three-panes'));
    act(() => sibling.result.current[1]('original'));
    const loadedSibling = renderHook(() => useComposerDraft('three-panes'));
    act(() => sender.result.current[1]('original'));

    act(() => sender.result.current[2]('original'));
    act(() => sender.result.current[1](''));

    expect(sender.result.current[0]).toBe('');
    expect(sibling.result.current[0]).toBe('original');
    expect(loadedSibling.result.current[0]).toBe('original');
    expect(localStorage.getItem('three-panes')).toBe('original');
  });

  it('rejects a current callback invoked with text from a different submission', () => {
    const key = 'mismatched-submitted-text';
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('new idea'));
    const sibling = renderHook(() => useComposerDraft(key));

    act(() => expect(sender.result.current[2]('original')).toBe(false));

    expect(sender.result.current[0]).toBe('new idea');
    expect(sibling.result.current[0]).toBe('new idea');
    expect(localStorage.getItem(key)).toBe('new idea');
  });

  it('rejects a stale sender callback before dispatching delivery after newer edits', () => {
    const sender = renderHook(() => useComposerDraft('newer-loaded-edit'));
    act(() => sender.result.current[1]('original'));
    const clearSubmitted = sender.result.current[2];
    act(() => sender.result.current[1]('different'));
    act(() => sender.result.current[1]('original'));
    sender.unmount();
    const replacement = renderHook(() => useComposerDraft('newer-loaded-edit'));

    const onDelivered = jest.fn();
    window.addEventListener('gptme-draft-delivered', onDelivered);
    try {
      act(() => expect(clearSubmitted('original')).toBe(false));
      expect(onDelivered).not.toHaveBeenCalled();
    } finally {
      window.removeEventListener('gptme-draft-delivered', onDelivered);
    }

    expect(replacement.result.current[0]).toBe('original');
    expect(localStorage.getItem('newer-loaded-edit')).toBe('original');
  });

  it('preserves a different cross-tab storage value while delivering during registry loss', () => {
    const key = 'cross-tab-ancestor';
    const sender = renderHook(
      ({ storageKey }: { storageKey: string | null }) => useComposerDraft(storageKey, key),
      { initialProps: { storageKey: key as string | null } }
    );
    act(() => sender.result.current[1]('saved ancestor'));
    sender.rerender({ storageKey: null });
    act(() => sender.result.current[1]('replacement'));
    // Another tab writes storage without updating this window's provenance maps.
    localStorage.setItem(key, 'other tab unsent text');

    act(() => expect(sender.result.current[2]('replacement')).toBe(true));

    expect(sender.result.current[0]).toBe('');
    expect(localStorage.getItem(key)).toBe('other tab unsent text');
  });

  it('preserves a separate branch by the same author after navigation', () => {
    const key = 'same-author-separate-branch';
    const author = renderHook(({ storageKey }) => useComposerDraft(storageKey), {
      initialProps: { storageKey: key },
    });
    act(() => author.result.current[1]('original'));
    const older = renderHook(() => useComposerDraft(key));
    act(() => author.result.current[1]('independent branch'));
    const independent = renderHook(() => useComposerDraft(key));
    act(() => older.result.current[1]('older branch edit'));
    author.rerender({ storageKey: 'other-conversation' });
    author.rerender({ storageKey: key });
    act(() => author.result.current[1]('delivered branch'));

    act(() => expect(author.result.current[2]('delivered branch')).toBe(true));

    expect(older.result.current[0]).toBe('');
    expect(independent.result.current[0]).toBe('independent branch');
    expect(localStorage.getItem(key)).toBe('independent branch');
  });

  it('preserves a separate branch when a further loaded editor delivers after navigation', () => {
    const key = 'same-author-further-loaded-branch';
    const author = renderHook(({ storageKey }) => useComposerDraft(storageKey), {
      initialProps: { storageKey: key },
    });
    act(() => author.result.current[1]('original'));
    const older = renderHook(() => useComposerDraft(key));
    act(() => author.result.current[1]('independent branch'));
    const independent = renderHook(() => useComposerDraft(key));
    act(() => older.result.current[1]('older branch edit'));
    author.rerender({ storageKey: 'other-conversation' });
    author.rerender({ storageKey: key });
    act(() => author.result.current[1]('delivered branch'));
    const loaded = renderHook(() => useComposerDraft(key));
    act(() => loaded.result.current[1]('final delivery'));

    act(() => expect(loaded.result.current[2]('final delivery')).toBe(true));

    expect(author.result.current[0]).toBe('');
    expect(older.result.current[0]).toBe('');
    expect(loaded.result.current[0]).toBe('');
    expect(independent.result.current[0]).toBe('independent branch');
    expect(localStorage.getItem(key)).toBe('independent branch');
    expect(renderHook(() => useComposerDraft(key)).result.current[0]).toBe('independent branch');
  });

  it('preserves a sibling edit queued in the same batch as delivery', () => {
    const key = 'batched-sibling-edit';
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('original'));
    const sibling = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('foo'));
    const clearSubmitted = sender.result.current[2];

    act(() => {
      sibling.result.current[1]('new idea');
      clearSubmitted('foo');
    });

    expect(sender.result.current[0]).toBe('');
    expect(sibling.result.current[0]).toBe('new idea');
    expect(localStorage.getItem(key)).toBe('new idea');
  });

  it('persists the surviving pane when another sibling deletes in the delivery batch', () => {
    const key = 'batched-sibling-delete';
    const sender = renderHook(() => useComposerDraft(key));
    const survivor = renderHook(() => useComposerDraft(key));
    const deleting = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('send'));
    act(() => survivor.result.current[1]('keep'));
    act(() => deleting.result.current[1]('delete'));

    act(() => {
      deleting.result.current[1]('');
      sender.result.current[2]('send');
    });

    expect(sender.result.current[0]).toBe('');
    expect(deleting.result.current[0]).toBe('');
    expect(survivor.result.current[0]).toBe('keep');
    expect(localStorage.getItem(key)).toBe('keep');
    expect(renderHook(() => useComposerDraft(key)).result.current[0]).toBe('keep');
  });

  it('removes a superseded saved ancestor during registry loss after its sender unmounts', () => {
    const key = 'ancestor-registry-loss';
    const original = renderHook(
      ({ storageKey }: { storageKey: string | null }) => useComposerDraft(storageKey, key),
      { initialProps: { storageKey: key as string | null } }
    );
    act(() => original.result.current[1]('original'));
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('foo'));
    const clearSubmitted = sender.result.current[2];
    sender.unmount();
    original.rerender({ storageKey: null });
    original.rerender({ storageKey: key });
    original.rerender({ storageKey: null });
    expect(localStorage.getItem(key)).toBe('original');

    act(() => expect(clearSubmitted('foo')).toBe(true));

    expect(original.result.current[0]).toBe('');
    expect(localStorage.getItem(key)).toBeNull();
    const replacement = renderHook(() => useComposerDraft(key));
    expect(replacement.result.current[0]).toBe('');
  });

  it('clears unedited saved siblings when a loaded pane edits and delivers after reload', () => {
    const key = 'reload-loaded-siblings';
    localStorage.setItem(key, 'saved before reload');
    const sender = renderHook(() => useComposerDraft(key));
    const sibling = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('edited after reload'));

    act(() => expect(sender.result.current[2]('edited after reload')).toBe(true));

    expect(sender.result.current[0]).toBe('');
    expect(sibling.result.current[0]).toBe('');
    expect(localStorage.getItem(key)).toBeNull();
    const replacement = renderHook(() => useComposerDraft(key));
    expect(replacement.result.current[0]).toBe('');
  });

  it.each([false, true])(
    'shares loaded provenance before simultaneous mount effects (edited: %s)',
    (edited) => {
      const key = `simultaneous-reload-${edited}`;
      localStorage.setItem(key, 'saved before reload');
      const panes = renderHook(() => ({
        sender: useComposerDraft(key),
        sibling: useComposerDraft(key),
      }));
      if (edited) act(() => panes.result.current.sender[1]('edited after reload'));
      const submitted = panes.result.current.sender[0];

      act(() => expect(panes.result.current.sender[2](submitted)).toBe(true));

      expect(panes.result.current.sender[0]).toBe('');
      expect(panes.result.current.sibling[0]).toBe('');
      expect(localStorage.getItem(key)).toBeNull();
      panes.unmount();
      expect(renderHook(() => useComposerDraft(key)).result.current[0]).toBe('');
    }
  );

  it('clears superseded loaded siblings across successive changes of author', () => {
    const key = 'successive-loaded-authors';
    const original = renderHook(() => useComposerDraft(key));
    act(() => original.result.current[1]('original'));
    const firstLoaded = renderHook(() => useComposerDraft(key));
    const originalCopy = renderHook(() => useComposerDraft(key));
    act(() => firstLoaded.result.current[1]('first loaded edit'));
    const secondLoaded = renderHook(() => useComposerDraft(key));
    const firstCopy = renderHook(() => useComposerDraft(key));
    act(() => secondLoaded.result.current[1]('second loaded edit'));
    // An independent edit forks the draft and must survive another branch's delivery.
    act(() => original.result.current[1]('independent replacement'));

    act(() => expect(secondLoaded.result.current[2]('second loaded edit')).toBe(true));

    expect(originalCopy.result.current[0]).toBe('');
    expect(firstLoaded.result.current[0]).toBe('');
    expect(firstCopy.result.current[0]).toBe('');
    expect(secondLoaded.result.current[0]).toBe('');
    expect(original.result.current[0]).toBe('independent replacement');
    expect(localStorage.getItem(key)).toBe('independent replacement');
    const replacement = renderHook(() => useComposerDraft(key));
    expect(replacement.result.current[0]).toBe('independent replacement');
  });

  it('clears a superseded loaded sibling even when the delivered text differs', () => {
    const sender = renderHook(() => useComposerDraft('superseded-loaded-sibling'));
    act(() => sender.result.current[1]('original'));
    const sibling = renderHook(() => useComposerDraft('superseded-loaded-sibling'));
    act(() => sender.result.current[1]('foo'));

    act(() => expect(sender.result.current[2]('foo')).toBe(true));
    act(() => sender.result.current[1](''));

    expect(sibling.result.current[0]).toBe('');
    expect(localStorage.getItem('superseded-loaded-sibling')).toBeNull();
    sibling.unmount();
    const replacement = renderHook(() => useComposerDraft('superseded-loaded-sibling'));
    expect(replacement.result.current[0]).toBe('');
  });

  it('preserves a remounted newer identical edit when a loaded pane delivers an older revision', () => {
    const author = renderHook(() => useComposerDraft('remounted-newer-edit'));
    act(() => author.result.current[1]('original'));
    const loaded = renderHook(() => useComposerDraft('remounted-newer-edit'));
    const clearSubmitted = loaded.result.current[2];
    act(() => author.result.current[1]('different'));
    act(() => author.result.current[1]('original'));
    author.unmount();
    const replacement = renderHook(() => useComposerDraft('remounted-newer-edit'));

    const onDelivered = jest.fn();
    window.addEventListener('gptme-draft-delivered', onDelivered);
    try {
      act(() => expect(clearSubmitted('original')).toBe(true));
      expect(onDelivered).toHaveBeenCalledTimes(1);
    } finally {
      window.removeEventListener('gptme-draft-delivered', onDelivered);
    }
    act(() => loaded.result.current[1](''));

    expect(loaded.result.current[0]).toBe('');
    expect(replacement.result.current[0]).toBe('original');
    expect(localStorage.getItem('remounted-newer-edit')).toBe('original');
  });

  it('preserves a newer author edit when a loaded pane delivers an older revision', () => {
    const author = renderHook(() => useComposerDraft('older-loaded-submission'));
    act(() => author.result.current[1]('original'));
    const loaded = renderHook(() => useComposerDraft('older-loaded-submission'));
    const clearSubmitted = loaded.result.current[2];
    act(() => author.result.current[1]('different'));
    act(() => author.result.current[1]('original'));

    act(() => clearSubmitted('original'));
    act(() => loaded.result.current[1](''));

    expect(loaded.result.current[0]).toBe('');
    expect(author.result.current[0]).toBe('original');
    expect(localStorage.getItem('older-loaded-submission')).toBe('original');
  });

  it('removes a preserved replacement draft when its author deletes it after delivery', () => {
    const sender = renderHook(() => useComposerDraft('deleted-replacement'));
    act(() => sender.result.current[1]('original'));
    const clearSubmitted = sender.result.current[2];
    sender.unmount();
    const replacement = renderHook(() => useComposerDraft('deleted-replacement'));
    act(() => replacement.result.current[1]('new idea'));

    act(() => clearSubmitted('original'));
    expect(replacement.result.current[0]).toBe('new idea');
    expect(localStorage.getItem('deleted-replacement')).toBe('new idea');
    act(() => replacement.result.current[1](''));

    expect(localStorage.getItem('deleted-replacement')).toBeNull();
    replacement.unmount();
    const remount = renderHook(() => useComposerDraft('deleted-replacement'));
    expect(remount.result.current[0]).toBe('');
  });

  it.each(['mount', 'navigate'])('does not inherit stale provenance on cross-tab %s', (mode) => {
    const key = `cross-tab-load-${mode}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('delivered original'));
    act(() => sender.result.current[2]('delivered original'));
    const sibling =
      mode === 'navigate'
        ? renderHook(({ storageKey }) => useComposerDraft(storageKey), {
            initialProps: { storageKey: 'other-conversation' },
          })
        : null;
    localStorage.setItem(key, 'other tab draft');
    const loaded =
      sibling ??
      renderHook(({ storageKey }) => useComposerDraft(storageKey), {
        initialProps: { storageKey: key },
      });
    if (sibling) sibling.rerender({ storageKey: key });

    act(() => sender.result.current[1]('next delivery'));
    act(() => expect(sender.result.current[2]('next delivery')).toBe(true));

    expect(loaded.result.current[0]).toBe('other tab draft');
    expect(localStorage.getItem(key)).toBe('other tab draft');
  });

  it.each(['mount', 'navigate'])(
    'does not adopt a delivered identity for identical cross-tab text on %s',
    (mode) => {
      const key = `cross-tab-identical-${mode}`;
      const sender = renderHook(() => useComposerDraft(key));
      act(() => sender.result.current[1]('hello'));
      act(() => expect(sender.result.current[2]('hello')).toBe(true));
      expect(localStorage.getItem(key)).toBeNull();
      const sibling =
        mode === 'navigate'
          ? renderHook(({ storageKey }) => useComposerDraft(storageKey), {
              initialProps: { storageKey: 'other-conversation' },
            })
          : null;
      // Another tab retypes the same text after the delivered draft was removed.
      localStorage.setItem(key, 'hello');
      const loaded =
        sibling ??
        renderHook(({ storageKey }) => useComposerDraft(storageKey), {
          initialProps: { storageKey: key },
        });
      if (sibling) sibling.rerender({ storageKey: key });
      expect(loaded.result.current[0]).toBe('hello');

      act(() => sender.result.current[1]('hello'));
      act(() => expect(sender.result.current[2]('hello')).toBe(true));

      expect(loaded.result.current[0]).toBe('hello');
      expect(localStorage.getItem(key)).toBe('hello');
    }
  );

  it.each([
    ['remove', false],
    ['clear', false],
    ['replace', false],
    ['remove', true],
    ['clear', true],
    ['replace', true],
  ])(
    'forgets cached provenance after cross-tab %s (sender unmounted: %s)',
    (operation, unmounted) => {
      const key = `cross-tab-storage-event-${operation}-${unmounted}`;
      const sender = renderHook(() => useComposerDraft(key));
      act(() => sender.result.current[1]('hello'));
      const clearSubmitted = sender.result.current[2];
      // The cache outlives mounted composers, so invalidation must too.
      if (unmounted) sender.unmount();
      if (operation === 'clear') localStorage.clear();
      else if (operation === 'remove') localStorage.removeItem(key);
      else localStorage.setItem(key, 'different');
      act(() => {
        window.dispatchEvent(
          new StorageEvent('storage', {
            key: operation === 'clear' ? null : key,
            oldValue: operation === 'clear' ? null : 'hello',
            newValue: operation === 'replace' ? 'different' : null,
            storageArea: localStorage,
          })
        );
      });
      // The other tab retypes the original text before a composer mounts here.
      localStorage.setItem(key, 'hello');
      const loaded = renderHook(() => useComposerDraft(key));

      act(() => expect(clearSubmitted('hello')).toBe(true));

      expect(loaded.result.current[0]).toBe('hello');
      expect(localStorage.getItem(key)).toBe('hello');
    }
  );

  it('ignores sessionStorage events without detaching loaded draft provenance', () => {
    const key = 'session-storage-event';
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    act(() => {
      window.dispatchEvent(new StorageEvent('storage', { key: null, storageArea: sessionStorage }));
    });
    const loaded = renderHook(() => useComposerDraft(key));

    act(() => expect(sender.result.current[2]('hello')).toBe(true));

    expect(loaded.result.current[0]).toBe('');
    expect(localStorage.getItem(key)).toBeNull();
  });

  it('removes the saved draft after multiple surviving siblings delete their text', () => {
    const key = 'multiple-preserved-deletions';
    const sender = renderHook(() => useComposerDraft(key));
    const first = renderHook(() => useComposerDraft(key));
    const last = renderHook(() => useComposerDraft(key));
    act(() => first.result.current[1]('first survivor'));
    act(() => last.result.current[1]('last survivor'));
    act(() => sender.result.current[1]('send now'));
    act(() => sender.result.current[2]('send now'));
    expect(localStorage.getItem(key)).toBe('last survivor');

    act(() => first.result.current[1](''));
    expect(localStorage.getItem(key)).toBe('last survivor');
    act(() => last.result.current[1](''));

    expect(localStorage.getItem(key)).toBeNull();
    first.unmount();
    last.unmount();
    expect(renderHook(() => useComposerDraft(key)).result.current[0]).toBe('');
  });

  it('ignores a delayed cross-tab storage event that precedes the latest local write', () => {
    const key = 'stale-cross-tab-event';
    // Another tab writes its draft, but its storage event has not arrived yet.
    localStorage.setItem(key, 'remote');
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('local'));
    const clearSubmitted = sender.result.current[2];
    // The queued event now arrives after this pane saved the newer local draft.
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key,
          oldValue: null,
          newValue: 'remote',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();
    const replacement = renderHook(() => useComposerDraft(key));

    expect(replacement.result.current[0]).toBe('local');
    act(() => expect(clearSubmitted('local')).toBe(true));

    expect(replacement.result.current[0]).toBe('');
    expect(localStorage.getItem(key)).toBeNull();
  });

  it('writes a distinct storage revision after the draft is removed and retyped', () => {
    const key = 'revision-after-remove';
    const revisionKey = `gptme:draft-rev:${key}`;
    const { result } = renderHook(() => useComposerDraft(key));
    act(() => result.current[1]('hello'));
    const first = localStorage.getItem(revisionKey);
    act(() => expect(result.current[2]('hello')).toBe(true));
    expect(localStorage.getItem(revisionKey)).toBeNull();

    act(() => result.current[1]('hello'));

    expect(first).not.toBeNull();
    expect(localStorage.getItem(revisionKey)).not.toBe(first);
  });

  it('forgets provenance on a delayed remove after another tab retyped identical text', () => {
    const key = 'remove-rewrite-same-text';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const clearSubmitted = sender.result.current[2];
    // Another tab removes the draft and retypes identical text. A counter-based
    // revision restarted at 1 there, colliding with this pane's first write.
    localStorage.removeItem(key);
    localStorage.removeItem(revisionKey);
    localStorage.setItem(key, 'hello');
    localStorage.setItem(revisionKey, '1');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key,
          oldValue: 'hello',
          newValue: null,
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();
    const loaded = renderHook(() => useComposerDraft(key));

    act(() => expect(clearSubmitted('hello')).toBe(true));

    // The other tab's draft is independent and must survive this delivery.
    expect(loaded.result.current[0]).toBe('hello');
    expect(localStorage.getItem(key)).toBe('hello');
  });

  it('forgets provenance when another tab rewrites identical text (sidecar event only)', () => {
    const key = 'identical-rewrite-sidecar-only';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const clearSubmitted = sender.result.current[2];
    // Setting an equal value fires no draft-key event; only the sidecar changes.
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();
    const loaded = renderHook(() => useComposerDraft(key));

    act(() => expect(clearSubmitted('hello')).toBe(true));

    expect(loaded.result.current[0]).toBe('hello');
    expect(localStorage.getItem(key)).toBe('hello');
  });

  it('does not adopt a foreign sidecar on load-only persist before the storage event', () => {
    const key = 'load-only-foreign-sidecar';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const clearSubmitted = sender.result.current[2];
    const oldRevision = localStorage.getItem(revisionKey);
    // Another tab rewrites identical text. Only the sidecar changes, and the
    // storage event is delayed until after this window remounts a composer.
    localStorage.setItem(revisionKey, 'other-tab-write');

    sender.unmount();
    const loaded = renderHook(() => useComposerDraft(key));

    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });

    act(() => expect(clearSubmitted('hello')).toBe(true));

    // Replacement shares the sender's identity, so delivery clears it.
    // The other tab's independent draft must still be in storage.
    expect(localStorage.getItem(key)).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe('other-tab-write');
    loaded.unmount();
    const again = renderHook(() => useComposerDraft(key));
    expect(again.result.current[0]).toBe('hello');
  });

  it('does not reclaim provenance when a second load-only persist runs after detaching a foreign sidecar', () => {
    const key = 'dual-mount-foreign-sidecar';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const clearSubmitted = sender.result.current[2];
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');

    // Both composers load the sender's identity before either persist effect
    // runs. The first effect detaches; the second must not mint a sidecar or
    // restore storedIdentities, or a delayed event looks stale and delivery
    // deletes the other tab's independent draft.
    const dual = renderHook(() => {
      useComposerDraft(key);
      useComposerDraft(key);
    });

    expect(localStorage.getItem(revisionKey)).toBe('other-tab-write');

    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });

    act(() => expect(clearSubmitted('hello')).toBe(true));

    expect(localStorage.getItem(key)).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe('other-tab-write');
    dual.unmount();
  });

  it('clears unedited detached siblings when a loaded pane edits and delivers', () => {
    const key = 'detached-sibling-edit-deliver';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();

    const panes = renderHook(() => ({
      editor: useComposerDraft(key),
      sibling: useComposerDraft(key),
    }));
    act(() => panes.result.current.editor[1]('foo'));

    act(() => expect(panes.result.current.editor[2]('foo')).toBe(true));

    expect(panes.result.current.editor[0]).toBe('');
    expect(panes.result.current.sibling[0]).toBe('');
    expect(localStorage.getItem(key)).toBeNull();
    expect(localStorage.getItem(revisionKey)).toBeNull();
  });

  it('does not reuse a detached identity across different texts on the same key', () => {
    const key = 'detached-identity-different-text';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();

    // Detached pane P1 loads hello and caches that identity for the key.
    const pane1 = renderHook(() => useComposerDraft(key));
    expect(pane1.result.current[0]).toBe('hello');

    // Another tab writes different text. Detach does not forget the cached
    // identity; P2 must still mint a new one because the text changed.
    localStorage.setItem(key, 'world');
    localStorage.setItem(revisionKey, 'other-tab-world');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key,
          oldValue: 'hello',
          newValue: 'world',
          storageArea: localStorage,
        })
      );
    });

    const pane2 = renderHook(() => useComposerDraft(key));
    expect(pane2.result.current[0]).toBe('world');

    act(() => expect(pane1.result.current[2]('hello')).toBe(true));

    expect(pane2.result.current[0]).toBe('world');
    expect(localStorage.getItem(key)).toBe('world');
  });

  it('does not reuse a detached identity after another tab retypes identical text', () => {
    const key = 'detached-identity-identical-retype';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();

    const pane1 = renderHook(() => useComposerDraft(key));
    expect(pane1.result.current[0]).toBe('hello');

    // Another tab independently retypes the same text. Only the sidecar
    // changes; the listener must drop the cached detached identity.
    const afterLoadRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-retype');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: afterLoadRevision,
          newValue: 'other-tab-retype',
          storageArea: localStorage,
        })
      );
    });

    const pane2 = renderHook(() => useComposerDraft(key));
    expect(pane2.result.current[0]).toBe('hello');

    act(() => expect(pane1.result.current[2]('hello')).toBe(true));

    expect(pane2.result.current[0]).toBe('hello');
    expect(localStorage.getItem(key)).toBe('hello');
  });

  it('does not reuse a detached identity when a foreign sidecar arrives before the storage event', () => {
    const key = 'detached-identity-delayed-sidecar';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();

    const pane1 = renderHook(() => useComposerDraft(key));
    expect(pane1.result.current[0]).toBe('hello');

    // Another tab retypes identical text. The sidecar is already in storage;
    // the event is delayed until after this pane mounts.
    localStorage.setItem(revisionKey, 'other-tab-retype');

    const pane2 = renderHook(() => useComposerDraft(key));
    expect(pane2.result.current[0]).toBe('hello');

    act(() => expect(pane1.result.current[2]('hello')).toBe(true));

    expect(pane2.result.current[0]).toBe('hello');
    expect(localStorage.getItem(key)).toBe('hello');
  });

  it('shares a detached identity when a delayed sidecar event matches the loaded snapshot', () => {
    const key = 'detached-identity-delayed-same-snapshot';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    const oldRevision = localStorage.getItem(revisionKey);
    localStorage.setItem(revisionKey, 'other-tab-write');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: oldRevision,
          newValue: 'other-tab-write',
          storageArea: localStorage,
        })
      );
    });
    sender.unmount();

    // Foreign identical rewrite is already in storage; its event is delayed.
    localStorage.setItem(revisionKey, 'other-tab-retype');
    const pane2 = renderHook(() => useComposerDraft(key));
    expect(pane2.result.current[0]).toBe('hello');

    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: revisionKey,
          oldValue: 'other-tab-write',
          newValue: 'other-tab-retype',
          storageArea: localStorage,
        })
      );
    });

    const pane3 = renderHook(() => useComposerDraft(key));
    act(() => pane2.result.current[1]('foo'));

    act(() => expect(pane2.result.current[2]('foo')).toBe(true));

    expect(pane2.result.current[0]).toBe('');
    expect(pane3.result.current[0]).toBe('');
    expect(localStorage.getItem(key)).toBeNull();
  });

  it('reuses the storage revision when remounting an unchanged draft', () => {
    const key = 'remount-reuse-revision';
    const revisionKey = `gptme:draft-rev:${key}`;
    const first = renderHook(() => useComposerDraft(key));
    act(() => first.result.current[1]('hello'));
    const revision = localStorage.getItem(revisionKey);
    first.unmount();

    const remount = renderHook(() => useComposerDraft(key));

    expect(remount.result.current[0]).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe(revision);
  });

  it('reuses the storage revision when remounting after this pane edited', () => {
    const key = 'remount-after-edit-reuse-revision';
    const revisionKey = `gptme:draft-rev:${key}`;
    localStorage.setItem(key, 'hello');
    localStorage.setItem(revisionKey, 'original-sidecar');

    const first = renderHook(() => useComposerDraft(key));
    expect(localStorage.getItem(revisionKey)).toBe('original-sidecar');
    act(() => first.result.current[1]('world'));
    const edited = localStorage.getItem(revisionKey);
    expect(edited).not.toBe('original-sidecar');
    first.unmount();

    const remount = renderHook(() => useComposerDraft(key));

    expect(remount.result.current[0]).toBe('world');
    expect(localStorage.getItem(revisionKey)).toBe(edited);
  });

  it('reuses the minted sidecar when a sibling mounts after a sidecar-less load', () => {
    const key = 'sibling-after-null-sidecar';
    const revisionKey = `gptme:draft-rev:${key}`;
    localStorage.setItem(key, 'hello');

    renderHook(() => useComposerDraft(key));
    const minted = localStorage.getItem(revisionKey);
    expect(minted).not.toBeNull();

    const sibling = renderHook(() => useComposerDraft(key));

    expect(sibling.result.current[0]).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe(minted);
  });

  it('reuses an existing storage revision when first mounting a saved draft', () => {
    const key = 'first-mount-saved-draft';
    const revisionKey = `gptme:draft-rev:${key}`;
    localStorage.setItem(key, 'hello');
    localStorage.setItem(revisionKey, 'pre-existing-sidecar');

    const loaded = renderHook(() => useComposerDraft(key));

    expect(loaded.result.current[0]).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe('pre-existing-sidecar');
  });

  it('mints a new storage revision when the same text is retyped', () => {
    const key = 'retype-same-mints-revision';
    const revisionKey = `gptme:draft-rev:${key}`;
    const { result } = renderHook(() => useComposerDraft(key));
    act(() => result.current[1]('hello'));
    const first = localStorage.getItem(revisionKey);

    act(() => result.current[1]('hello'));

    expect(first).not.toBeNull();
    expect(localStorage.getItem(revisionKey)).not.toBe(first);
  });

  it('does not resurrect a delivered draft after temporary registry loss', () => {
    const { result, rerender } = renderHook(
      ({ key }: { key: string | null }) => useComposerDraft(key, 'same-server-and-conversation'),
      { initialProps: { key: 'owner-a' as string | null } }
    );
    act(() => result.current[1]('original'));
    const clearSubmitted = result.current[2];
    rerender({ key: null });
    act(() => clearSubmitted('original'));
    rerender({ key: 'owner-a' });
    expect(result.current[0]).toBe('');
    expect(localStorage.getItem('owner-a')).toBeNull();
  });

  it('does not overwrite a foreign draft written before this pane persists', () => {
    const key = 'foreign-text-before-persist';
    const revisionKey = `gptme:draft-rev:${key}`;
    const sender = renderHook(() => useComposerDraft(key));
    act(() => sender.result.current[1]('hello'));
    sender.unmount();

    const foreignRevision = 'other-tab-write';
    const { result } = renderHook(() => {
      const draft = useComposerDraft(key);
      useLayoutEffect(() => {
        // Another tab saves different text with a fresh sidecar after this pane
        // loaded `hello` but before this pane's persist effect runs.
        localStorage.setItem(key, 'world');
        localStorage.setItem(revisionKey, foreignRevision);
      }, []);
      return draft;
    });

    // The persist effect must validate ownership before writing `hello` again.
    expect(localStorage.getItem(key)).toBe('world');
    expect(localStorage.getItem(revisionKey)).toBe(foreignRevision);
    // Detached: submitting the stale loaded text must not delete `world`.
    act(() => expect(result.current[2]('hello')).toBe(true));
    expect(localStorage.getItem(key)).toBe('world');
    expect(localStorage.getItem(revisionKey)).toBe(foreignRevision);
  });

  it('does not overwrite a foreign draft when this pane has not written a sidecar', () => {
    const key = 'foreign-text-before-persist-no-sender';
    const revisionKey = `gptme:draft-rev:${key}`;
    // Seed storage without a sender hook so writtenRevision is undefined.
    // #5965's test still passes if storageTextChanged is dropped, because that
    // pane already wrote a sidecar and foreignSidecar fires instead.
    localStorage.setItem(key, 'hello');
    localStorage.setItem(revisionKey, 'original-sidecar');

    const { result } = renderHook(() => {
      const draft = useComposerDraft(key);
      useLayoutEffect(() => {
        // Change only the text. A new sidecar would also trip
        // sidecarChangedSinceLoad, so this test would still pass if
        // storageTextChanged were dropped from the persist guard.
        localStorage.setItem(key, 'world');
      }, []);
      return draft;
    });

    expect(localStorage.getItem(key)).toBe('world');
    expect(localStorage.getItem(revisionKey)).toBe('original-sidecar');
    act(() => expect(result.current[2]('hello')).toBe(true));
    expect(localStorage.getItem(key)).toBe('world');
    expect(localStorage.getItem(revisionKey)).toBe('original-sidecar');
  });

  it('does not adopt a foreign sidecar when another tab retypes identical text before persist', () => {
    const key = 'fresh-tab-identical-retype-sidecar';
    const revisionKey = `gptme:draft-rev:${key}`;
    localStorage.setItem(key, 'hello');
    localStorage.setItem(revisionKey, 'original-sidecar');

    const { result } = renderHook(() => {
      const draft = useComposerDraft(key);
      useLayoutEffect(() => {
        // Independent tab retypes the same text with a new sidecar. Text
        // equality hides the write from storageTextChanged; writtenRevision
        // is still undefined, so foreignSidecar does not fire either.
        localStorage.setItem(key, 'hello');
        localStorage.setItem(revisionKey, 'other-tab-retype');
      }, []);
      return draft;
    });

    expect(localStorage.getItem(key)).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe('other-tab-retype');
    act(() => expect(result.current[2]('hello')).toBe(true));
    expect(localStorage.getItem(key)).toBe('hello');
    expect(localStorage.getItem(revisionKey)).toBe('other-tab-retype');
  });
});
