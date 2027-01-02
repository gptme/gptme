import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { use$ } from '@legendapp/state/react';
import { AudioLines, AudioLinesOff, ChevronDown, Loader2, Mic, MicOff } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { useApi } from '@/contexts/ApiContext';
import { serverRegistry$ } from '@/stores/servers';
import { isCallFor, useVoiceCall } from '@/contexts/VoiceCallContext';
import { isCloudApiBaseUrl } from '@/utils/connectionConfig';
import { isVoiceCallActive, type VoiceState } from '@/hooks/useVoiceSession';
import type { VoiceProviderStatus } from '@/types/api';

// While voice is unavailable (e.g. sidecars still starting), check again this often.
const UNAVAILABLE_REFETCH_MS = 15_000;
// How long after connecting gptme.ai is asked again while voice may still be starting.
const CLOUD_START_MS = 60_000;
// Still poll (slowly) while available: a sidecar can die or the server can
// restart without voice, and the button should then disappear.
const AVAILABLE_REFETCH_MS = 60_000;

interface Props {
  /** Conversation the call is bound to. */
  conversationId?: string;
  /** Server owning the conversation; defaults to the primary server. */
  serverId?: string;
  /** New-chat view: create the conversation (and open it) when a call starts. */
  startConversation?: () => Promise<string>;
}

// Last-used provider is a per-device preference, not server configuration.
const PROVIDER_STORAGE_KEY = 'gptme_voice_provider';

function stateLabel(
  s: VoiceState,
  error: string | null,
  providerLabel: string | undefined,
  elsewhere: boolean
): string {
  if (error) return `Voice call error: ${error}`;
  switch (s) {
    case 'connecting':
      return 'Connecting voice call…';
    case 'reconnecting':
      return 'Reconnecting voice call… Click to end';
    case 'recording':
      return elsewhere
        ? 'Voice call active in another chat. Click to end'
        : 'Voice call active. Click to end';
    case 'ended':
      return 'Ending voice call…';
    default:
      return providerLabel
        ? `Start realtime voice call (${providerLabel})`
        : 'Start realtime voice call';
  }
}

function readStoredProvider(): string | null {
  try {
    return localStorage.getItem(PROVIDER_STORAGE_KEY);
  } catch {
    return null;
  }
}

/**
 * Realtime voice call bound to the current conversation.
 *
 * Voice is configured on the server; the button only renders when the server
 * reports at least one working provider (GET /api/v2/voice).
 */
export function VoiceButton({ conversationId, serverId, startConversation }: Props) {
  const { getClient } = useApi();
  const client = getClient(serverId);
  // Record the concrete owning server, not "the primary": switching the active
  // server during a call must not make another server's same-named chat look
  // like the call's chat.
  const activeServerId = use$(serverRegistry$.activeServerId);
  const owner = serverId ?? activeServerId ?? null;
  const isConnected = use$(client.isConnected$);
  // gptme.ai counts every request as use: asking on a timer keeps an idle instance awake
  // for as long as a window is open. So ask there only when a person opens a chat or comes
  // back to the window, and for a minute after each connect (an instance that just woke up
  // may still be starting voice).
  const isCloud = isCloudApiBaseUrl(client.baseUrl);
  const startingUntil = useRef(0);
  useEffect(() => {
    if (isConnected) startingUntil.current = Date.now() + CLOUD_START_MS;
  }, [isConnected, client.baseUrl]);
  const { data: status } = useQuery({
    queryKey: ['voice-status', client.baseUrl],
    queryFn: () => client.getVoiceStatus(),
    enabled: isConnected,
    staleTime: 30_000,
    retry: false,
    ...(isCloud && { refetchOnMount: true, refetchOnWindowFocus: true }),
    refetchInterval: (query) => {
      if (client.signInEnded$?.get()) return false;
      const available = query.state.data?.available;
      if (isCloud && (available || Date.now() >= startingUntil.current)) return false;
      return available ? AVAILABLE_REFETCH_MS : UNAVAILABLE_REFETCH_MS;
    },
  });

  const providers: VoiceProviderStatus[] = (status?.providers ?? []).filter((p) => p.available);
  const [chosen, setChosen] = useState<string | null>(readStoredProvider);
  const provider =
    providers.find((p) => p.id === chosen) ??
    providers.find((p) => p.id === status?.default_provider) ??
    providers[0];

  const call = useVoiceCall();
  const { state, error, level, stop } = call;

  const isActive = isVoiceCallActive(state);
  const isLoading = state === 'connecting' || state === 'reconnecting';
  const here = isCallFor(call, conversationId, owner);
  // A live call here keeps its stop control even if a status poll says voice
  // is unavailable (e.g. a health check timed out mid-call).
  const liveHere = isActive && here;
  if (!liveHere && (!status?.available || !provider)) return null;
  const target = conversationId ?? startConversation;
  if (!target && !liveHere) return null;
  const elsewhere = isActive && !!call.conversationId && !here;
  // An error belongs to the conversation whose call failed.
  const hasError = !!error && (!call.conversationId || here);
  const label = stateLabel(state, hasError ? error : null, provider?.label ?? 'Voice', elsewhere);

  const handleClick = () => {
    if (isActive) stop();
    else if (target && provider)
      call.start(target, { client, serverId: owner, provider: provider.id });
  };

  const chooseProvider = (id: string) => {
    setChosen(id);
    try {
      localStorage.setItem(PROVIDER_STORAGE_KEY, id);
    } catch {
      // storage unavailable: keep the choice for this session only
    }
  };

  // Mic level ring: scale from 1.0 to 1.3 based on audio level
  const ringScale = 1 + level * 0.3;

  return (
    <div className="flex items-center">
      <Tooltip>
        <TooltipTrigger asChild>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            onClick={handleClick}
            className={[
              'relative h-7 w-7 shrink-0 rounded-full transition-colors coarse:h-11 coarse:w-10',
              hasError ? 'text-destructive' : '',
              isActive && !isLoading ? 'text-red-500 hover:text-red-600' : 'text-muted-foreground',
            ].join(' ')}
            aria-label={label}
            aria-pressed={isActive}
          >
            {/* Level ring behind the icon */}
            {state === 'recording' && !elsewhere && (
              <span
                className="absolute inset-0 rounded-full bg-red-500/20 transition-transform duration-75"
                style={{ transform: `scale(${ringScale})` }}
              />
            )}

            {isLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : isActive ? (
              <AudioLines className="relative h-4 w-4" />
            ) : hasError ? (
              <AudioLinesOff className="h-4 w-4" />
            ) : (
              <AudioLines className="h-4 w-4" />
            )}
          </Button>
        </TooltipTrigger>
        <TooltipContent side="top">
          <p>{label}</p>
        </TooltipContent>
      </Tooltip>

      {isActive && !isLoading && (
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={call.toggleMute}
              className={[
                'h-7 w-7 shrink-0 rounded-full transition-colors coarse:h-11 coarse:w-10',
                call.muted
                  ? 'text-amber-500 hover:text-amber-600'
                  : 'text-muted-foreground hover:text-foreground',
              ].join(' ')}
              aria-label={call.muted ? 'Unmute microphone' : 'Mute microphone'}
              aria-pressed={call.muted}
            >
              {call.muted ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
            </Button>
          </TooltipTrigger>
          <TooltipContent side="top">
            <p>{call.muted ? 'Unmute microphone' : 'Mute microphone'}</p>
          </TooltipContent>
        </Tooltip>
      )}

      {provider && providers.length > 1 && (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              disabled={isActive}
              className="h-7 w-4 shrink-0 text-muted-foreground coarse:h-11 coarse:w-8"
              aria-label="Choose voice provider"
            >
              <ChevronDown className="h-3 w-3" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuLabel>Voice provider</DropdownMenuLabel>
            <DropdownMenuRadioGroup value={provider.id} onValueChange={chooseProvider}>
              {providers.map((p) => (
                <DropdownMenuRadioItem key={p.id} value={p.id}>
                  {p.label}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </div>
  );
}
