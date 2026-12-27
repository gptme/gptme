import { useEffect, useRef, useState, type FC } from 'react';
import { use$ } from '@legendapp/state/react';
import { type Observable } from '@legendapp/state';
import type { ConversationState } from '@/stores/conversations';
import { escapeInvisibleChars } from '@/utils/invisibleChars';
import { isTurnRunning } from '@/utils/turnState';
import { toSpokenText } from '@/utils/tts';

// A live region cannot be paused or read again, so a long answer is cut here.
// The whole of it is in the chat.
const MAX_ANSWER = 1500;
const MAX_ARGUMENT = 200;

function cut(text: string, max: number, rest: string): string {
  return text.length > max ? `${text.slice(0, max).trimEnd()}… ${rest}` : text;
}

function announceAnswer(markdown: string): string {
  const spoken = toSpokenText(
    markdown
      .replace(/```[\s\S]*?```/g, ' (code block) ')
      // Speech leaves out inline code; a screen reader can read it.
      .replace(/(?<!`)`([^`\n]+)`(?!`)/g, '$1')
  );
  return cut(spoken, MAX_ANSWER, 'The rest is in the chat.') || 'Answer ready.';
}

function announceTool({ tooluse }: NonNullable<ConversationState['pendingTool']>): string {
  // Native calls carry their arguments in kwargs. Say every argument, where it goes
  // first, and cut each on its own: nobody should approve one that only the card shows.
  const { path, command, ...others } = tooluse.kwargs ?? {};
  const spoken: string[] = [];
  // Escape before trimming, as the card does: trim() would drop a leading \uFEFF or a
  // line separator that the card shows as \u{feff}.
  const add = (value: unknown, name = '', keepNewlines = true) => {
    if (value === undefined || value === null) return;
    const raw = typeof value === 'string' ? value : JSON.stringify(value);
    const part = cut(
      escapeInvisibleChars(raw, keepNewlines).trim(),
      MAX_ARGUMENT,
      'There is more of it.'
    );
    // A named argument that is empty (`content: ''` writes an empty file) is still said.
    if (part || name) spoken.push(name + (part || '(empty)'));
  };
  // The card shows a path on one line, a newline as `\n`: a break in speech would sound
  // like two arguments.
  add(path, '', false);
  add(command);
  [...(tooluse.args ?? []), tooluse.content].forEach((value) => add(value));
  Object.entries(others).forEach(([key, value]) => {
    // A native call can repeat its content as the keyword argument `content`: say it
    // once. Any other argument is its own, whatever its value equals.
    if (key === 'content' && tooluse.content && value === tooluse.content) return;
    add(value, `${key}: `);
  });
  return [
    `Run ${tooluse.tool}?`,
    // The scope or destination the card shows above the arguments. Never cut.
    tooluse.confirmation_header && escapeInvisibleChars(tooluse.confirmation_header, true).trim(),
    tooluse.guardrail_warning && `Warning: ${tooluse.guardrail_warning}`,
    ...spoken,
    'Press Enter to execute, or Shift+Tab for the other choices.',
  ]
    .filter(Boolean)
    .join(' ');
}

/**
 * Tells a screen reader, in a region nobody sees, what a sighted user sees happen:
 * a tool or a question waits, or the answer is complete. It speaks once for each,
 * not once for each word that streams in.
 */
export const ChatAnnouncer: FC<{
  conversation$: Observable<ConversationState> | undefined;
  // Enter confirms a tool only in the active pane, so another pane stays silent.
  isActivePane?: () => boolean;
}> = ({ conversation$, isActivePane }) => {
  const running = use$(() => {
    const conversation = conversation$?.get();
    return !!conversation && isTurnRunning(conversation);
  });
  const pendingTool = use$(() => conversation$?.pendingTool.get() ?? null);
  const question = use$(() => conversation$?.pendingElicitation.get() ?? null);
  const [text, setText] = useState('');
  const wasRunning = useRef(false);
  // A live region speaks only when its text changes, so a second request that reads
  // the same as the first (another approval of the same command) gets an inaudible
  // character that makes it differ.
  const announce = (next: string) => {
    if (isActivePane && !isActivePane()) return false;
    setText((previous) => (previous === next ? `${next}\u200b` : next));
    return true;
  };

  // A reconnect delivers the same pending tool again as a new object: go by the ids.
  const toolId = pendingTool?.id;
  const questionId = question?.id;
  // The request already spoken: `running` can change while it still waits, and a
  // reconnect can drop it for a moment and bring it back.
  const spokenFor = useRef<string | null>(null);
  // A request that arrived while another pane was active is spoken when this one is.
  const [activation, setActivation] = useState(0);
  const unspoken = useRef(false);
  useEffect(() => {
    if (!isActivePane) return;
    const retry = () => unspoken.current && setActivation((n) => n + 1);
    // After the pane's own focus and pointer handlers have made it the active one.
    document.addEventListener('focusin', retry);
    document.addEventListener('pointerdown', retry);
    return () => {
      document.removeEventListener('focusin', retry);
      document.removeEventListener('pointerdown', retry);
    };
  }, [isActivePane]);
  useEffect(() => {
    const request = pendingTool ? `tool ${toolId}` : question ? `question ${questionId}` : null;
    const isNew = request !== spokenFor.current;
    if (pendingTool) {
      if (isNew && announce(announceTool(pendingTool))) spokenFor.current = request;
    } else if (question) {
      if (isNew && announce(`Question: ${question.prompt}`)) spokenFor.current = request;
    } else if (running) {
      // Emptied, so that the same answer twice in a row is announced twice.
      setText('');
    } else if (wasRunning.current) {
      const last = conversation$?.data.log.peek()?.at(-1);
      if (last?.role === 'assistant') {
        announce(announceAnswer(last.content));
      }
    }
    wasRunning.current = running;
    unspoken.current = request !== null && request !== spokenFor.current;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [toolId, questionId, running, activation]);

  return (
    <div role="status" className="sr-only" data-testid="chat-announcer">
      {text}
    </div>
  );
};
