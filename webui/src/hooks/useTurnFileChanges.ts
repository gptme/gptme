import { useCallback, useEffect, useRef, useState } from 'react';
import type { Message } from '@/types/conversation';
import { isGeneratedPrompt } from '@/utils/conversationSummary';
import { useFileChangesApi, type TurnFileChanges } from '@/utils/fileChangesApi';

/** Like the server's `is_message_command`: `/help` is one, `/home/me/a.py` is not. */
function isCommandMessage(content: string): boolean {
  if (!content.startsWith('/')) return false;
  return content.split(/\s/)[0].split('/').length === 2;
}

function changesOf(
  turns: Map<number, TurnFileChanges>,
  message: Message
): TurnFileChanges | undefined {
  // A message sent from here keeps its own time until a reload; turns have the saved one.
  const savedAt = message._savedAt ?? message.timestamp;
  return savedAt ? turns.get(Date.parse(savedAt)) : undefined;
}

/**
 * Slash commands don't start a turn, nor do prompts gptme wrote itself. Older
 * versions kept files under such a prompt, and those still need their own row.
 */
export function startsTurn(
  turns: Map<number, TurnFileChanges>,
  message: Message | undefined
): boolean {
  if (message?.role !== 'user' || isCommandMessage(message.content)) return false;
  return !isGeneratedPrompt(message) || changesOf(turns, message) !== undefined;
}

/**
 * The turn that ends right before `index` in the log. `fromStart` is false when
 * older messages are not loaded.
 */
export function turnBefore(
  turns: Map<number, TurnFileChanges>,
  log: readonly Message[],
  index: number,
  fromStart = true
): TurnFileChanges | undefined {
  if (turns.size === 0) return undefined;
  for (let i = index - 1; i >= 0; i--) {
    const message = log[i];
    if (startsTurn(turns, message)) return changesOf(turns, message);
  }
  // Nothing ends before the first reply, and a partly loaded log hides the prompt.
  if (!fromStart || !log.slice(0, index).some((message) => message?.role === 'assistant'))
    return undefined;
  return [...turns.values()].find((turn) => turn.prompt_compacted);
}

/** What each turn of a conversation changed in files, reloaded when `version` changes. */
export function useTurnFileChanges(
  conversationId: string,
  serverId: string | undefined,
  enabled: boolean,
  version: string
) {
  const { listFileChanges } = useFileChangesApi(serverId);
  const [turns, setTurns] = useState(new Map<number, TurnFileChanges>());
  const latest = useRef(0);

  const reload = useCallback(async () => {
    const request = ++latest.current;
    let found: TurnFileChanges[] = [];
    try {
      if (enabled) found = await listFileChanges(conversationId);
    } catch {
      // An older server has no such endpoint: show nothing.
    }
    if (request !== latest.current) return;
    setTurns(new Map(found.map((turn) => [Date.parse(turn.message_timestamp), turn])));
  }, [conversationId, enabled, listFileChanges]);

  useEffect(() => {
    void reload();
  }, [reload, version]);

  return { turns, reload };
}
