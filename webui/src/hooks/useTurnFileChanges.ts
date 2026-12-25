import { useCallback, useEffect, useRef, useState } from 'react';
import type { Message } from '@/types/conversation';
import { useFileChangesApi, type TurnFileChanges } from '@/utils/fileChangesApi';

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
    if (message?.role === 'user' && !message.content.startsWith('/')) {
      return message.timestamp ? turns.get(Date.parse(message.timestamp)) : undefined;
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
