import React, { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import type { ExecutingTool, PendingTool } from '@/stores/conversations';
import {
  Loader2,
  Play,
  Edit,
  SkipForward,
  Settings,
  ChevronDown,
  ChevronsRight,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { type Observable, observable } from '@legendapp/state';
import { use$ } from '@legendapp/state/react';
import { CodeDisplay } from '@/components/CodeDisplay';
import { MessageAvatar } from './MessageAvatar';
import { ToolPreview } from './ToolPreview';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Input } from '@/components/ui/input';
import { escapeInvisibleChars } from '@/utils/invisibleChars';

interface InlineToolConfirmationProps {
  pendingTool$: Observable<PendingTool | null>;
  /** Set on tool_executing: proof that an approved tool left the pending state. */
  executingTool$?: Observable<ExecutingTool | null>;
  onConfirm: () => Promise<void>;
  onEdit: (content: string) => Promise<void>;
  onSkip: () => Promise<void>;
  onAuto: (count: number) => Promise<void>;
  /** Save session-wide approval for this conversation, then run this tool. */
  onAcceptSession?: () => Promise<void>;
  /** Keep "don't ask again" for the project, then run this tool. */
  onRemember?: (toolId: string, label: string) => Promise<void>;
  /** In split view, only the active pane may react to the window-wide Enter key. */
  isActivePane?: () => boolean;
}

export function InlineToolConfirmation({
  pendingTool$,
  executingTool$,
  onConfirm,
  onEdit,
  onSkip,
  onAuto,
  onAcceptSession,
  onRemember,
  isActivePane,
}: InlineToolConfirmationProps) {
  const [editedContent, setEditedContent] = useState('');
  const [isEditing, setIsEditing] = useState(false);
  const [confirmLoading, setConfirmLoading] = useState(false);
  // True when POST succeeded but tool_executing SSE hasn't arrived (missed-SSE timeout path).
  // Replaces action buttons with a status message so the UI never looks interactive-but-broken.
  const [isConfirmed, setIsConfirmed] = useState(false);
  const [customCount, setCustomCount] = useState(10);
  const [showCustomInput, setShowCustomInput] = useState(false);
  // Why "Don't ask again" did not work, for the call with this id.
  const [rememberError, setRememberError] = useState({ toolId: '', text: '' });
  const pendingTool = use$(pendingTool$);
  const executingToolId = use$(() => executingTool$?.get()?.id ?? null);

  // Use a ref to track pending requests synchronously (prevents render-time race conditions)
  const isConfirmingRef = React.useRef(false);
  // Track which tool was being confirmed so reconnect restoring the same tool doesn't
  // prematurely clear the lock (Greptile: "Reconnect releases confirmation lock").
  const confirmedToolId = React.useRef<string | null>(null);
  // Skip has no tool_executing event, so a null releases its lock at once.
  const isSkipLockRef = React.useRef(false);
  // The tool whose content the editor was last reset to. Reconnect and
  // tool_state snapshots re-deliver the same pending tool (often after a
  // transient null); comparing against this, not only confirmedToolId, keeps
  // an in-progress edit instead of silently reverting to the original (#6167).
  const shownToolId = React.useRef<string | null>(null);
  // Safety timeout ref — releases the lock if tool_executing SSE is missed after a
  // successful POST (Greptile: "Missed SSE leaves controls locked").
  const lockTimeoutRef = React.useRef<ReturnType<typeof setTimeout> | null>(null);
  // Ownership token for the lock. Each request takes a fresh token and
  // releaseLock() invalidates it, so a stale request that settles late can
  // neither release a newer request's lock nor arm its timeout (#6887). The
  // tool id alone can't tell them apart: both requests carry the same id.
  const lockTokenRef = React.useRef(0);
  const cardRef = React.useRef<HTMLDivElement>(null);
  const menuByKeyboardRef = React.useRef(false);

  // Answering disables the buttons and then removes the card, which would drop the
  // focus to nothing. Hand a keyboard user back to the message field. Not after a tap
  // or click: there it would open a phone's keyboard.
  const focusComposer = React.useCallback(() => {
    cardRef.current
      ?.closest('[data-conversation-pane]')
      ?.querySelector<HTMLElement>('[data-chat-composer]')
      ?.focus();
  }, []);
  const lockCard = React.useCallback(() => {
    // :focus-visible is a SyntaxError in an engine that lacks it (Safari before 15.4):
    // that must not stop the request, so fall back to any focused button.
    let focused: Element | null | undefined;
    try {
      focused = cardRef.current?.querySelector('button:focus-visible');
    } catch {
      focused = cardRef.current?.querySelector('button:focus');
    }
    if (focused) focusComposer();
    setConfirmLoading(true);
  }, [focusComposer]);

  const releaseLock = React.useCallback(() => {
    if (lockTimeoutRef.current !== null) {
      clearTimeout(lockTimeoutRef.current);
      lockTimeoutRef.current = null;
    }
    lockTokenRef.current += 1;
    isConfirmingRef.current = false;
    confirmedToolId.current = null;
    isSkipLockRef.current = false;
    setConfirmLoading(false);
    setIsConfirmed(false);
  }, []);

  // Timeout-only release: fires when POST succeeded but tool_executing SSE was missed.
  // Unlocks the UI (avoids frozen-forever) and shows isConfirmed banner instead of
  // re-enabling the action buttons — those would appear clickable but silently no-op
  // (Greptile P1: "Timeout leaves inert controls").
  // confirmedToolId is retained so any stray handler still exits early (belt-and-suspenders).
  const releaseOnTimeout = React.useCallback(() => {
    lockTimeoutRef.current = null;
    isConfirmingRef.current = false;
    setConfirmLoading(false);
    setIsConfirmed(true);
  }, []);

  // Arm the safety timeout once a request resolves — but only if that request still
  // owns the lock. A null/restore of the same tool while the request was in flight
  // releases the lock; arming then would later swap the action buttons of a still-pending
  // tool for the "Confirmed" banner.
  const armLockTimeout = React.useCallback(
    (token: number) => {
      if (lockTokenRef.current !== token) return;
      if (lockTimeoutRef.current !== null) clearTimeout(lockTimeoutRef.current);
      lockTimeoutRef.current = setTimeout(releaseOnTimeout, 15_000);
    },
    [releaseOnTimeout]
  );

  // Reset state when the pending tool changes (including when it becomes null after confirmation)
  React.useEffect(() => {
    if (pendingTool) {
      // Only reset when a genuinely new tool arrives (different ID). If reconnect
      // restores the same pending tool with a fresh object reference, keep both the
      // lock (no duplicate submission of a confirmed tool) and any in-progress edit.
      const isNewTool = pendingTool.id !== shownToolId.current;
      if (isNewTool) {
        shownToolId.current = pendingTool.id;
        setEditedContent(pendingTool.tooluse.content ?? '');
        setIsEditing(false);
        setShowCustomInput(false);
        releaseLock();
      } else if (confirmedToolId.current !== pendingTool.id) {
        // Same tool restored, but no confirmation of it is outstanding: the null
        // in between released the lock, and a request still in flight (e.g. a
        // failed Skip) may have armed a safety timeout since. Clear it, or it
        // later swaps the action buttons for the "Confirmed" banner.
        releaseLock();
      }
      // else: same tool restored while its confirmation is outstanding — keep the
      // lock so it cannot be submitted twice.
    } else {
      // A reconnect can null the pending tool briefly and restore it (#6887), so
      // an approval stays locked until that tool is seen executing. A new tool
      // id or the safety timeout also ends the lock.
      const approvedId = isSkipLockRef.current ? null : confirmedToolId.current;
      if (approvedId === null || approvedId === executingToolId) releaseLock();
    }
  }, [pendingTool, executingToolId, releaseLock]);

  const handleConfirm = React.useCallback(async () => {
    // Check synchronously before any async work (prevents render-time race)
    if (isConfirmingRef.current) return;
    // Block re-submission when the same tool was already confirmed but SSE was missed
    if (confirmedToolId.current !== null && confirmedToolId.current === pendingTool?.id) return;
    isConfirmingRef.current = true;
    const requestedId = pendingTool?.id ?? null;
    confirmedToolId.current = requestedId;
    const token = ++lockTokenRef.current;
    lockCard();
    try {
      await onConfirm();
      // Lock intentionally held until pendingTool clears via SSE (useEffect releases it).
      // Safety timeout: if tool_executing SSE is missed during a disconnect, use
      // releaseOnTimeout (not releaseLock) so confirmedToolId is retained and blocks
      // re-submission of the already-confirmed tool.
      armLockTimeout(token);
    } catch (error) {
      console.error('Error confirming tool:', error);
      // A newer request may own the lock by now (#6887).
      if (lockTokenRef.current === token) releaseLock();
    }
  }, [onConfirm, pendingTool, releaseLock, armLockTimeout, lockCard]);

  // Add keyboard handler for Enter key
  React.useEffect(() => {
    const handleKeyPress = async (e: KeyboardEvent) => {
      if (isActivePane && !isActivePane()) return;
      // Preview controls (copy, disclosure, wrapping) must not approve a tool
      // when activated from the keyboard.
      // The empty composer is where the focus is after sending a message, so
      // Enter there does approve; it must not also type a newline.
      const inEmptyComposer =
        e.target instanceof HTMLTextAreaElement &&
        e.target.matches('[data-chat-composer]') &&
        !e.target.value.trim();
      if (inEmptyComposer && pendingTool && e.key === 'Enter' && !e.shiftKey) e.preventDefault();
      if (
        !inEmptyComposer &&
        e.target instanceof Element &&
        e.target.closest('[data-tool-preview], button, input, textarea, summary, a')
      )
        return;
      if (
        pendingTool &&
        !isEditing &&
        !confirmLoading &&
        !isConfirmed &&
        !isConfirmingRef.current &&
        e.key === 'Enter' &&
        // A held key repeats: each repeat would approve the next tool as it arrives.
        !e.repeat &&
        !e.shiftKey &&
        !e.ctrlKey &&
        !e.altKey
      ) {
        e.preventDefault();
        await handleConfirm();
      }
    };

    window.addEventListener('keypress', handleKeyPress);
    return () => window.removeEventListener('keypress', handleKeyPress);
  }, [pendingTool, isEditing, confirmLoading, isConfirmed, handleConfirm, isActivePane]);

  const handleEdit = async () => {
    // Check synchronously before any async work (prevents render-time race)
    if (isConfirmingRef.current) return;
    if (confirmedToolId.current !== null && confirmedToolId.current === pendingTool?.id) return;
    isConfirmingRef.current = true;
    const requestedId = pendingTool?.id ?? null;
    confirmedToolId.current = requestedId;
    const token = ++lockTokenRef.current;
    lockCard();
    try {
      await onEdit(editedContent);
      armLockTimeout(token);
    } catch (error) {
      console.error('Error confirming edited tool:', error);
      // A newer request may own the lock by now (#6887).
      if (lockTokenRef.current === token) releaseLock();
    }
  };

  const handleSkip = async () => {
    // Check synchronously before any async work (prevents render-time race)
    if (isConfirmingRef.current) return;
    if (confirmedToolId.current !== null && confirmedToolId.current === pendingTool?.id) return;
    isConfirmingRef.current = true;
    const requestedId = pendingTool?.id ?? null;
    confirmedToolId.current = requestedId;
    isSkipLockRef.current = true;
    const token = ++lockTokenRef.current;
    lockCard();
    try {
      await onSkip();
      armLockTimeout(token);
    } catch (error) {
      console.error('Error skipping tool:', error);
      // A newer request may own the lock by now (#6887).
      if (lockTokenRef.current === token) releaseLock();
    }
  };

  const handleAcceptAll = async () => {
    // Check synchronously before any async work (prevents render-time race)
    if (isConfirmingRef.current) return;
    if (confirmedToolId.current !== null && confirmedToolId.current === pendingTool?.id) return;
    isConfirmingRef.current = true;
    const requestedId = pendingTool?.id ?? null;
    confirmedToolId.current = requestedId;
    const token = ++lockTokenRef.current;
    lockCard();
    try {
      await onAuto(999999);
      armLockTimeout(token);
    } catch (error) {
      console.error('Error accepting all tools:', error);
      // A newer request may own the lock by now (#6887).
      if (lockTokenRef.current === token) releaseLock();
    }
  };

  const handleAcceptSession = async () => {
    if (!onAcceptSession) return;
    if (isConfirmingRef.current) return;
    if (confirmedToolId.current !== null && confirmedToolId.current === pendingTool?.id) return;
    isConfirmingRef.current = true;
    const requestedId = pendingTool?.id ?? null;
    confirmedToolId.current = requestedId;
    const token = ++lockTokenRef.current;
    lockCard();
    try {
      await onAcceptSession();
      armLockTimeout(token);
    } catch (error) {
      console.error('Error accepting tools for this session:', error);
      // A newer request may own the lock by now (#6887).
      if (lockTokenRef.current === token) releaseLock();
    }
  };

  const handleRemember = async () => {
    const label = pendingTool?.tooluse.remember;
    if (!onRemember || !label) return;
    if (isConfirmingRef.current || confirmedToolId.current === pendingTool.id) return;
    isConfirmingRef.current = true;
    confirmedToolId.current = pendingTool.id;
    const token = ++lockTokenRef.current;
    setConfirmLoading(true);
    setRememberError({ toolId: '', text: '' });
    try {
      await onRemember(pendingTool.id, label);
      armLockTimeout(token);
    } catch (error) {
      console.error('Error keeping the answer:', error);
      if (lockTokenRef.current !== token) return;
      releaseLock();
      setRememberError({
        toolId: pendingTool.id,
        text: error instanceof Error ? error.message : String(error),
      });
    }
  };

  const handleAuto = React.useCallback(
    async (count: number) => {
      // Check synchronously before any async work (prevents render-time race)
      if (isConfirmingRef.current) return;
      if (confirmedToolId.current !== null && confirmedToolId.current === pendingTool?.id) return;
      isConfirmingRef.current = true;
      const requestedId = pendingTool?.id ?? null;
      confirmedToolId.current = requestedId;
      const token = ++lockTokenRef.current;
      lockCard();
      try {
        await onAuto(count);
        armLockTimeout(token);
      } catch (error) {
        console.error('Error auto-confirming tools:', error);
        // A newer request may own the lock by now (#6887).
        if (lockTokenRef.current === token) releaseLock();
      }
    },
    [onAuto, pendingTool, releaseLock, armLockTimeout, lockCard]
  );

  // Format args for display
  const formatArgs = (args: string[] | null) => {
    if (!args || args.length === 0) return 'No arguments';
    if (args.length === 1) return args[0];
    return args.map((arg, i) => `${i + 1}. ${arg}`).join('\n');
  };

  if (!pendingTool) return null;

  // Native calls have no args; their destination is the path kwarg.
  const { args, kwargs, editable } = pendingTool.tooluse;
  // A model-written path may hold newlines or bidi overrides that would push its real
  // tail out of view, so show those characters escaped. Args keep their own newlines.
  const displayArgs = args?.length
    ? args.map((arg) => escapeInvisibleChars(arg, true))
    : typeof kwargs?.path === 'string'
      ? [escapeInvisibleChars(kwargs.path)]
      : null;

  return (
    <div ref={cardRef} className="role-system mb-2 mt-2">
      <div className="mx-auto max-w-3xl px-4">
        <div className="relative">
          <MessageAvatar
            role$={observable('system' as const)}
            isError$={observable(false)}
            isSuccess$={observable(false)}
            chainType$={observable('standalone' as const)}
          />
          <div className="md:px-12">
            <div className="rounded-lg border border-amber-200 bg-amber-50 dark:border-amber-800 dark:bg-amber-950/20">
              {/* Compact header */}
              <div className="flex items-center gap-2 border-b border-amber-200 px-3 py-2 dark:border-amber-800">
                <Settings className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
                <h3 className="text-sm font-medium text-amber-800 dark:text-amber-200">
                  Run{' '}
                  <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-xs dark:bg-amber-900/40">
                    {pendingTool.tooluse.tool}
                  </code>
                  ?
                </h3>
                <span className="ml-auto text-xs text-amber-600 coarse:hidden dark:text-amber-400">
                  Press Enter to execute
                </span>
              </div>

              <div className="space-y-3 p-3">
                {pendingTool.tooluse.confirmation_header && (
                  <div className="whitespace-pre-wrap break-words text-sm text-amber-800 dark:text-amber-200">
                    {pendingTool.tooluse.confirmation_header}
                  </div>
                )}

                {pendingTool.tooluse.guardrail_warning && (
                  <div className="flex items-start gap-1.5 text-sm font-medium text-red-700 dark:text-red-300">
                    <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
                    <span className="min-w-0 whitespace-pre-wrap break-words">
                      Warning: {pendingTool.tooluse.guardrail_warning}
                    </span>
                  </div>
                )}

                {/* Arguments */}
                {(displayArgs?.length ?? 0) > 0 && (
                  <div className="space-y-1">
                    <span className="text-xs font-medium text-muted-foreground">Arguments:</span>
                    <CodeDisplay
                      code={formatArgs(displayArgs)}
                      maxHeight="120px"
                      showLineNumbers={false}
                      wrap
                    />
                  </div>
                )}

                {/* Code */}
                <div className="space-y-1">
                  {isEditing ? (
                    <Textarea
                      value={editedContent}
                      onChange={(e) => setEditedContent(e.target.value)}
                      rows={Math.min(10, editedContent.split('\n').length + 2)}
                      className="resize-none font-mono text-sm"
                      placeholder="Edit the code to be executed..."
                    />
                  ) : (
                    <ToolPreview toolUse={pendingTool.tooluse} />
                  )}
                </div>

                {/* Action buttons */}
                <div className="flex flex-wrap items-center justify-between gap-y-2 border-t border-amber-200 pt-2 dark:border-amber-800">
                  {isConfirmed ? (
                    /* Missed-SSE timeout path: POST succeeded but tool_executing event was lost.
                       Show a status message instead of re-enabling buttons that would silently no-op. */
                    <div className="flex w-full items-center gap-1.5 text-xs text-amber-600 dark:text-amber-400">
                      <Loader2 className="h-3 w-3 animate-spin" />
                      Confirmed — waiting for server… (refresh if this persists)
                    </div>
                  ) : (
                    <>
                      <div className="flex items-center gap-1.5">
                        {/* The server refuses edits of native (kwargs) calls and of tools
                            whose command it cannot replace (e.g. gh); it says so in `editable`. */}
                        {!kwargs && editable !== false && (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setIsEditing(!isEditing)}
                            disabled={confirmLoading}
                            className="h-7 px-2 text-xs coarse:h-11"
                          >
                            <Edit className="mr-1 h-3.5 w-3.5" />
                            {isEditing ? 'Cancel' : 'Edit'}
                          </Button>
                        )}
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={handleSkip}
                          disabled={confirmLoading}
                          className="h-7 px-2 text-xs coarse:h-11"
                        >
                          <SkipForward className="mr-1 h-3.5 w-3.5" />
                          Skip
                        </Button>
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        {/* Accept this turn — ephemeral, resets on the next message */}
                        {!isEditing && (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={handleAcceptAll}
                            disabled={confirmLoading}
                            className="h-7 px-2 text-xs text-amber-700 hover:bg-amber-100 coarse:h-11 dark:text-amber-300 dark:hover:bg-amber-900/30"
                            title="Auto-accept the remaining tool confirmations until you send the next message"
                          >
                            <ChevronsRight className="mr-1 h-3.5 w-3.5" />
                            Accept this turn
                          </Button>
                        )}

                        {/* Accept for this session — saved on the conversation until revoked */}
                        {!isEditing && onAcceptSession && (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={handleAcceptSession}
                            disabled={confirmLoading}
                            className="h-7 px-2 text-xs text-amber-700 hover:bg-amber-100 coarse:h-11 dark:text-amber-300 dark:hover:bg-amber-900/30"
                            title="Auto-accept tool confirmations in this conversation on every turn until you choose Ask again"
                          >
                            <ShieldCheck className="mr-1 h-3.5 w-3.5" />
                            Accept for this session
                          </Button>
                        )}

                        {/* Don't ask again — kept for the project until removed in Settings */}
                        {!isEditing && onRemember && pendingTool.tooluse.remember && (
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={handleRemember}
                            disabled={confirmLoading}
                            className="h-auto min-h-7 whitespace-normal px-2 py-1 text-left text-xs text-amber-700 hover:bg-amber-100 coarse:min-h-11 dark:text-amber-300 dark:hover:bg-amber-900/30"
                            title="Run it, and don't ask again for this in the project. Settings lists what you allowed."
                          >
                            Don&apos;t ask again for {pendingTool.tooluse.remember} here
                          </Button>
                        )}

                        {/* Execute (primary) + dropdown for 5x/10x/custom */}
                        <div className="flex items-center">
                          <Button
                            onClick={isEditing ? handleEdit : handleConfirm}
                            disabled={confirmLoading}
                            size="sm"
                            className="h-7 rounded-r-none border-r-0 bg-amber-600 px-2 text-xs text-white hover:bg-amber-700 coarse:h-11"
                          >
                            {confirmLoading && (
                              <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                            )}
                            <Play className="mr-1 h-3.5 w-3.5" />
                            {isEditing ? 'Save & Execute' : 'Execute'}
                          </Button>

                          {!isEditing && (
                            <DropdownMenu>
                              <DropdownMenuTrigger asChild>
                                <Button
                                  disabled={confirmLoading}
                                  size="sm"
                                  className="h-7 rounded-l-none border-l border-amber-500 bg-amber-600 px-1.5 text-white hover:bg-amber-700 coarse:h-11 coarse:min-w-11"
                                  title="Auto-confirm multiple tools"
                                >
                                  <ChevronDown className="h-3.5 w-3.5" />
                                </Button>
                              </DropdownMenuTrigger>
                              <DropdownMenuContent
                                align="end"
                                className="w-44"
                                // How the choice is made counts, not how the menu was opened.
                                onKeyDownCapture={() => (menuByKeyboardRef.current = true)}
                                onPointerDownCapture={() => (menuByKeyboardRef.current = false)}
                                onCloseAutoFocus={(e) => {
                                  // The trigger is disabled once a choice was made.
                                  if (!isConfirmingRef.current) return;
                                  e.preventDefault();
                                  if (menuByKeyboardRef.current) focusComposer();
                                }}
                              >
                                <DropdownMenuItem onClick={() => handleAuto(5)}>
                                  Auto-confirm 5×
                                </DropdownMenuItem>
                                <DropdownMenuItem onClick={() => handleAuto(10)}>
                                  Auto-confirm 10×
                                </DropdownMenuItem>
                                <DropdownMenuSeparator />
                                <DropdownMenuItem
                                  onClick={() => setShowCustomInput(!showCustomInput)}
                                  className="flex items-center justify-between"
                                >
                                  Custom count
                                  {showCustomInput && (
                                    <div
                                      className="ml-2 flex items-center gap-1.5"
                                      onClick={(e) => e.stopPropagation()}
                                    >
                                      <Input
                                        type="number"
                                        min="1"
                                        max="50"
                                        value={customCount}
                                        onChange={(e) =>
                                          setCustomCount(parseInt(e.target.value, 10) || 1)
                                        }
                                        className="h-6 w-14 px-1 text-xs coarse:h-11 coarse:w-16"
                                        autoFocus
                                      />
                                      <Button
                                        size="sm"
                                        variant="ghost"
                                        className="h-6 px-2 text-xs coarse:h-11"
                                        onClick={() => {
                                          handleAuto(customCount);
                                          setShowCustomInput(false);
                                        }}
                                      >
                                        Go
                                      </Button>
                                    </div>
                                  )}
                                </DropdownMenuItem>
                              </DropdownMenuContent>
                            </DropdownMenu>
                          )}
                        </div>
                      </div>
                      {rememberError.toolId === pendingTool.id && (
                        <p role="alert" className="w-full break-words text-xs text-destructive">
                          {rememberError.text}
                        </p>
                      )}
                      {!isEditing && !confirmLoading && (
                        <p className="w-full text-xs text-muted-foreground">
                          Waiting for your answer. Each tool waits here, also with the tab closed.
                          {onAcceptSession &&
                            ' Accept for this session lets the job go on without you.'}
                        </p>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
