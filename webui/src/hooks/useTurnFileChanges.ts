import { useCallback, useEffect, useRef, useState } from 'react';
import type { Message } from '@/types/conversation';
import { useFileChangesApi, type TurnFileChanges } from '@/utils/fileChangesApi';

/** Like the server's `is_message_command`: `/help` and `!ls` are, `/home/me/a.py` and `![image](a.png)` are not. */
export function isCommandMessage(content: string): boolean {
  if (content.startsWith('!')) return /^!(?![![])\s*\S/.test(content);
  if (!content.startsWith('/')) return false;
  return content.split(/\s/)[0].split('/').length === 2;
}

/**
 * The turn that ends right before `index` in the log: what the newest user
 * message before it started. Slash commands don't start a turn.
 */
export function turnBefore(
  turns: Map<number, TurnFileChanges>,
  log: readonly Message[],
  index: number
): TurnFileChanges | undefined {
  if (turns.size === 0) return undefined;
  for (let i = index - 1; i >= 0; i--) {
    const message = log[i];
    if (message?.role === 'user' && !isCommandMessage(message.content)) {
      // A message sent from here keeps its own time until a reload; turns have the saved one.
      const savedAt = message._savedAt ?? message.timestamp;
      return savedAt ? turns.get(Date.parse(savedAt)) : undefined;
    }
  }
  return undefined;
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
