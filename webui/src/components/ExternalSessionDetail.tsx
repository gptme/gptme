/**
 * Standalone external-session detail panel — renders the transcript for one
 * external session (Claude Code, Codex, etc.) and exposes an optional
 * steer_inject input when the session advertises that capability.
 *
 * Used in two contexts:
 *   - The dedicated /external-sessions page (two-panel catalog view)
 *   - Inline inside the native chat layout when a session is selected from the
 *     sidebar (the "native chat view" integration introduced in gptme#3217)
 */

import { type FC, useEffect, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { AlertCircle, Send } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { useApi } from '@/contexts/ApiContext';
import { use$ } from '@legendapp/state/react';
import { SessionReplayMessages } from '@/components/SessionReplayMessages';
import { serverRegistry$ } from '@/stores/servers';
import type { ExternalSessionDetail as ExternalSessionDetailData } from '@/types/api';
import { useSettings } from '@/contexts/SettingsContext';
import { APP_TITLE, applyWindowTitle, formatWindowTitle } from '@/utils/title';
import { conversationsCredentialsScope } from '@/hooks/useConversationsInfiniteQuery';
import { isImeKey } from '@/utils/ime';

/**
 * Detail query for one external session on the active server. Shared by the
 * transcript panel and the window-title owner, so both read one cache entry.
 * The key is scoped by server: catalog IDs are opaque per server, and a
 * transcript cached from one server must never be attributed to another.
 */
export function useExternalSessionDetail(sessionId: string | null | undefined, days?: number) {
  const { api } = useApi();
  const isConnected = use$(api.isConnected$);
  const serverId = use$(serverRegistry$.activeServerId);
  const credentials = conversationsCredentialsScope({
    baseUrl: api.baseUrl,
    useAuthToken: !!api.authHeader,
    authToken: api.authHeader?.replace(/^Bearer /, '') ?? null,
  });
  return useQuery({
    queryKey: ['external-session-detail', serverId, sessionId, days, api.baseUrl, credentials],
    queryFn: () => api.getExternalSession(sessionId as string, days),
    enabled: isConnected && !!sessionId,
  });
}

/**
 * The source identity of an external transcript: the harness that produced it
 * and its full source session ID, never the viewer's opaque catalog ID.
 * Null when the transcript lacks either field.
 */
export function externalSessionSource(
  detail: ExternalSessionDetailData | undefined
): { harness: string; sessionId: string; title?: string } | null {
  const transcript = detail?.transcript;
  const harness = transcript?.harness;
  const sessionId = transcript?.session_id;
  if (typeof harness !== 'string' || !harness || typeof sessionId !== 'string' || !sessionId) {
    return null;
  }
  const name = transcript?.session_name;
  return { harness, sessionId, ...(typeof name === 'string' && name ? { title: name } : {}) };
}

/**
 * Window-title owner for a view whose only session is an external transcript
 * (the standalone external-sessions page). Attributes the selected transcript
 * to its source identity on the active server; no selection, a loading
 * transcript or an incomplete identity gives no marker. The caller passes no
 * session when the panel is hidden or replaced by a catalog error. Resets on unmount.
 */
export function useExternalSessionWindowTitle(sessionId: string | null, days?: number) {
  const { settings } = useSettings();
  const serverId = use$(serverRegistry$.activeServerId);
  const { data, isLoading, error } = useExternalSessionDetail(sessionId, days);
  const source = sessionId && !isLoading && !error ? externalSessionSource(data) : null;
  const title = formatWindowTitle(
    settings.windowTitleMode ?? 'title',
    source && typeof serverId === 'string' && serverId ? { ...source, serverId } : null
  );
  useEffect(() => {
    void applyWindowTitle(title);
  }, [title]);
  useEffect(() => () => void applyWindowTitle(APP_TITLE), []);
}

interface Props {
  sessionId: string;
  /** Discovery window shared with the catalog and title lookup. */
  days?: number;
}

// Isolate local steering drafts and mutation results as well as fetched data.
// This also covers the inline /chat?external= viewer, not only Sessions.
export const ExternalSessionDetail: FC<Props> = (props) => {
  const { api } = useApi();
  const credentials = conversationsCredentialsScope({
    baseUrl: api.baseUrl,
    useAuthToken: !!api.authHeader,
    authToken: api.authHeader?.replace(/^Bearer /, '') ?? null,
  });
  return (
    <ExternalSessionDetailContent
      key={`${api.baseUrl}:${credentials}:${props.sessionId}`}
      {...props}
    />
  );
};

const ExternalSessionDetailContent: FC<Props> = ({ sessionId, days }) => {
  const { api } = useApi();
  const [steerMessage, setSteerMessage] = useState('');

  const { data, isLoading, error } = useExternalSessionDetail(sessionId, days);

  const steerMutation = useMutation({
    mutationFn: (message: string) => api.steerExternalSession(sessionId, message),
    onSuccess: () => setSteerMessage(''),
  });

  if (isLoading) {
    return (
      <div className="flex h-full items-center justify-center text-muted-foreground">
        Loading session…
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-2 text-muted-foreground">
        <AlertCircle className="h-8 w-8" />
        <p className="text-sm">Failed to load session details</p>
      </div>
    );
  }

  const messages = Array.isArray(data.transcript.messages) ? data.transcript.messages : null;
  const capabilities = Array.isArray(data.transcript.capabilities)
    ? (data.transcript.capabilities as string[])
    : [];
  const canSteer = capabilities.includes('steer_inject');

  const handleSteer = () => {
    const msg = steerMessage.trim();
    if (!msg || steerMutation.isPending) return;
    steerMutation.mutate(msg);
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex-1 overflow-y-auto p-4">
        {messages ? (
          <SessionReplayMessages messages={messages} />
        ) : (
          <pre className="whitespace-pre-wrap rounded-md bg-muted p-3 text-xs">
            {JSON.stringify(data.transcript, null, 2)}
          </pre>
        )}
      </div>
      {canSteer && (
        <div className="border-t p-3">
          <div className="flex gap-2">
            <Textarea
              className="min-h-[2.5rem] flex-1 resize-none text-sm"
              placeholder="Steer session — inject a user message…"
              value={steerMessage}
              onChange={(e) => setSteerMessage(e.target.value)}
              onKeyDown={(e) => {
                if (isImeKey(e)) return;
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSteer();
                }
              }}
              rows={2}
              aria-label="Steer message"
            />
            <Button
              size="icon"
              className="h-auto self-end"
              onClick={handleSteer}
              disabled={!steerMessage.trim() || steerMutation.isPending}
              aria-label="Send steer message"
            >
              <Send className="h-4 w-4" />
            </Button>
          </div>
          {steerMutation.isError && (
            <p className="mt-1 text-xs text-destructive">
              {steerMutation.error instanceof Error
                ? steerMutation.error.message
                : 'Failed to send message'}
            </p>
          )}
          {steerMutation.isSuccess && (
            <p className="mt-1 text-xs text-muted-foreground">Message injected.</p>
          )}
        </div>
      )}
    </div>
  );
};
