import { forwardRef, useCallback, useLayoutEffect, useRef } from 'react';
import { Textarea } from '@/components/ui/textarea';

export interface PromptTextareaProps {
  value: string;
  /** `cursorPosition` is the caret offset after the change (0 if unavailable). */
  onValueChange: (value: string, cursorPosition: number) => void;
  /** Called on a submit keystroke (Enter without Shift, outside IME composition). */
  onSubmit: () => void;
  /** Called on Escape, after any consumer-specific interception below has run. */
  onEscape?: () => void;
  /**
   * Runs before the default Enter/Escape handling. Return `true` to indicate the
   * keystroke was fully handled (e.g. an autocomplete popup consumed it) — the
   * shell then skips its own submit/escape logic for that keystroke.
   */
  onKeyDownCapture?: (e: React.KeyboardEvent<HTMLTextAreaElement>) => boolean;
  onPaste?: (e: React.ClipboardEvent<HTMLTextAreaElement>) => void;
  placeholder?: string;
  disabled?: boolean;
  autoFocus?: boolean;
  className?: string;
  'data-testid'?: string;
  'aria-label': string;
  'aria-describedby'?: string;
}

/**
 * Presentational textarea shell shared between the connected chat surface
 * (`ChatInput`) and the anonymous landing-page prompt front door. No
 * `useApi`/store dependencies — props in, callback out.
 *
 * Behavior: auto-resize up to 400px (also when the value arrives without a
 * keystroke: mounting with a draft, e.g. opening split view, or a restore), Enter submits (Shift+Enter newlines),
 * IME composition is respected (a composing Enter never submits), Escape is
 * exposed via `onEscape` for the caller to interpret.
 */
export const PromptTextarea = forwardRef<HTMLTextAreaElement, PromptTextareaProps>(
  (
    {
      value,
      onValueChange,
      onSubmit,
      onEscape,
      onKeyDownCapture,
      onPaste,
      placeholder,
      disabled,
      autoFocus,
      className,
      ...rest
    },
    ref
  ) => {
    const innerRef = useRef<HTMLTextAreaElement | null>(null);
    const setRefs = useCallback(
      (el: HTMLTextAreaElement | null) => {
        innerRef.current = el;
        if (typeof ref === 'function') ref(el);
        else if (ref) ref.current = el;
      },
      [ref]
    );

    // Size to content on every value change, not only on typed input: a
    // textarea mounted with a multi-line draft otherwise stays one row tall
    // and its text overlaps the composer toolbar (gptme/gptme-cloud#1474).
    useLayoutEffect(() => {
      const el = innerRef.current;
      if (!el) return;
      el.style.height = 'auto';
      el.style.height = `${Math.min(el.scrollHeight, 400)}px`;
    }, [value]);

    const handleChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
      onValueChange(e.target.value, e.target.selectionStart || 0);
    };

    const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      // Let the IME handle candidate selection before file autocomplete or submit.
      // WebKit sends the Enter that accepts a candidate after compositionend, with
      // isComposing false and keyCode 229, so the flag alone is not enough.
      if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229) return;
      if (onKeyDownCapture?.(e)) return;

      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        onSubmit();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        onEscape?.();
      }
    };

    return (
      <Textarea
        ref={setRefs}
        rows={1}
        value={value}
        onChange={handleChange}
        onKeyDown={handleKeyDown}
        onPaste={onPaste}
        placeholder={placeholder}
        disabled={disabled}
        autoFocus={autoFocus}
        className={className}
        {...rest}
      />
    );
  }
);
PromptTextarea.displayName = 'PromptTextarea';
