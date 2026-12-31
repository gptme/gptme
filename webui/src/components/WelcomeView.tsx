import { Button } from '@/components/ui/button';
import { useState, useEffect, useRef, type CSSProperties } from 'react';
import { useNavigate } from 'react-router-dom';
import { useApi } from '@/contexts/ApiContext';
import { useCloudInstance } from '@/hooks/useCloudInstance';
import { useConnectionStatus } from '@/hooks/useConnectionStatus';
import { useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { use$, useObservable } from '@legendapp/state/react';
import { ChatInput, type ChatOptions, type ChatInputHandle } from '@/components/ChatInput';
import { AlertTriangle, History, Server, Copy, RotateCcw } from 'lucide-react';
import { useSettings } from '@/contexts/SettingsContext';
import { CloudInstanceNotice } from '@/components/CloudInstanceNotice';
import { CloudSignInEndedBanner } from '@/components/CloudSignInEndedBanner';
import { ExamplesSection } from '@/components/ExamplesSection';
import { serverRegistry$, getConnectedServers } from '@/stores/servers';
import { getExamples } from '@/utils/examples';
import { settingsModal$ } from '@/stores/settingsModal';
import { fetchProviderConfigured } from '@/utils/providerStatus';
import { setupWizard$ } from '@/stores/setupWizard';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { isLikelyChromeCorsPna } from '@/utils/api';
import { isDemoMode } from '@/utils/connectionConfig';
import { appRoute, chatRoute } from '@/utils/routes';
import { isTauriEnvironment, invokeTauri } from '@/utils/tauri';
import { formatUnknownError } from '@/utils/errors';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import { conversationsQueryKey } from '@/hooks/useConversationsInfiniteQuery';
import { generateConversationId } from '@/utils/conversationId';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { navigateTo } from '@/utils/navigation';
import { composerDraftKey } from '@/utils/composerDraft';
import { useComposerDraft } from '@/hooks/useComposerDraft';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';

import { isDefaultLocalServerUrl } from '@/utils/localServer';
import { emitUserMessageSent } from '@/lib/hostAnalytics';

export const WelcomeView = () => {
  const { consumeSeedPrompt, hideLocalConnectionHelp } = useEmbeddedContext();
  const {
    api,
    isConnected$,
    isAutoConnecting$,
    connectionConfig,
    switchServer,
    connect,
    retryConnection,
    restartAutoConnect,
  } = useApi();
  // The new-chat draft belongs to the active server and account.
  const draftKey = composerDraftKey(connectionConfig);
  const [inputValue, setInputValue] = useComposerDraft(draftKey);
  const chatInputRef = useRef<ChatInputHandle>(null);
  const [hostedLoopbackReachable, setHostedLoopbackReachable] = useState(false);
  const seedConsumedRef = useRef(false);
  // Set when the host marked the seed as already submitted (auto-send). Fires
  // once the server is connected; until then the text stays pre-filled.
  const pendingAutoSend = useRef<{ prompt: string; owner: string } | null>(null);
  const handleInputChange: typeof setInputValue = (next) => {
    pendingAutoSend.current = null;
    setInputValue(next);
  };
  const mountedRef = useRef(false);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Pick up a seed prompt from the host (e.g. gptme-cloud forwarding a prompt
  // typed on the landing page before login). consumeSeedPrompt is stable-ref
  // while null; it changes identity when a seed arrives, which fires this
  // effect — so we catch both early (seed pre-existed) and late (seed arrives
  // after mount) delivery. Only applied while the input is still empty, so a
  // late seed never clobbers a restored draft or text the user already typed.
  // Always drain the pending seed (even after the first has been consumed) so a
  // second, stale seed never sits in context state to be replayed by a later
  // WelcomeView instance (e.g. after navigating away and back).
  useEffect(() => {
    const seed = consumeSeedPrompt();
    if (!seed || seedConsumedRef.current) return;
    seedConsumedRef.current = true;
    // A seed never clobbers a restored draft or text the user already typed.
    if (inputValue) return;
    setInputValue(seed.prompt);
    if (seed.autoSend) {
      pendingAutoSend.current = { prompt: seed.prompt, owner: draftKey };
    }
  }, [consumeSeedPrompt, draftKey, inputValue, setInputValue]);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isRetryingConnection, setIsRetryingConnection] = useState(false);
  const [isRestartingServer, setIsRestartingServer] = useState(false);
  // Whether the desktop app's bundled server process is alive; null until asked.
  const [sidecarRunning, setSidecarRunning] = useState<boolean | null>(null);
  // Bumped when the answer is dropped, so a status request already in flight
  // cannot write the old process's state back.
  const sidecarEpoch = useRef(0);
  const [providerConfigured, setProviderConfigured] = useState<boolean | null>(null);
  const navigate = useNavigate();
  const serverEpoch = useRef(0);
  const currentServerUrl = useRef(connectionConfig.baseUrl);
  if (currentServerUrl.current !== connectionConfig.baseUrl) {
    currentServerUrl.current = connectionConfig.baseUrl;
    serverEpoch.current++;
  }
  useEffect(() => {
    setIsSubmitting(false);
  }, [connectionConfig.baseUrl]);
  const demoMode = isDemoMode();
  const isTauri = isTauriEnvironment();
  const { managesLocalServer, serverStatus: tauriServerStatus } = useTauriServerStatus();
  const queryClient = useQueryClient();
  const { workspace: selectedWorkspace, replaceWorkspace } = useWorkspaceSelection();
  const isConnected = use$(isConnected$);
  const isAutoConnecting = use$(isAutoConnecting$);
  const connectionStatus = useConnectionStatus();
  const lastConnectionResult = use$(api.lastConnectionResult$);
  const signInEnded = use$(api.signInEnded$);
  const compatibilityWarning = use$(api.compatibilityWarning$);
  const providerStatusVersion = use$(setupWizard$.providerStatusVersion);
  const registry = use$(serverRegistry$);
  const connectedServers = getConnectedServers();
  const activeServer = registry.servers.find((s) => s.id === registry.activeServerId);
  const showServerPicker = connectedServers.length > 1;
  const quickSuggestions = getExamples('welcome-suggestions', 'mixed', 4);
  const activeServerBaseUrl = (activeServer?.baseUrl || connectionConfig.baseUrl).replace(
    /\/+$/,
    ''
  );
  const isDefaultLocalServer = isDefaultLocalServerUrl(activeServerBaseUrl);
  const hostHandlesConnection = hideLocalConnectionHelp && isDefaultLocalServer;

  const installCommand = `pipx install --force 'gptme[server]'`;
  const serverCommand = `gptme-server --cors-origin='${window.location.origin}'`;
  // Chrome 142+ Local Network Access only gates requests from a non-local page
  // origin to a loopback/local server, so the permission hint below is only
  // relevant when the web UI itself is served from a hosted (non-local) origin.
  const isHostedOrigin = !/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])([:/]|$)/.test(
    window.location.origin
  );
  // True when the configured server URL points at a loopback address (any port),
  // not just the two well-known defaults — used to show the LNA hint for custom ports.
  const isActiveServerLoopback = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])([:/]|$)/.test(
    activeServerBaseUrl
  );

  // The bundled server can take longer to boot than the connection grace period,
  // so a failed probe alone does not mean it failed to start. Ask the app while
  // auto-connect retries (useTauriServerStatus caches its first answer). Poll:
  // a repeated identical failure does not notify lastConnectionResult$ observers.
  // GPTME_SERVER_PORT can move the server off the default port.
  const usesBundledServer =
    isTauri &&
    !!managesLocalServer &&
    isActiveServerLoopback &&
    activeServerBaseUrl.endsWith(`:${tauriServerStatus?.port ?? 5700}`);
  const awaitsBundledServer =
    usesBundledServer && isAutoConnecting && connectionStatus === 'disconnected';
  useEffect(() => {
    if (!awaitsBundledServer) return;
    let cancelled = false;
    const check = () => {
      const epoch = sidecarEpoch.current;
      const isCurrent = () => !cancelled && epoch === sidecarEpoch.current;
      return invokeTauri<{ running: boolean }>('get_server_status')
        .then((status) => {
          if (isCurrent()) setSidecarRunning(status.running);
        })
        .catch(() => {
          // A status we cannot read is not proof the process is alive: don't keep
          // saying "starting". The next successful poll corrects this.
          if (isCurrent()) setSidecarRunning(false);
        });
    };
    void check();
    const timer = setInterval(check, 1000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [awaitsBundledServer]);
  // Once the retry loop gives up, a live but silent process counts as failed.
  const isServerStarting = usesBundledServer && isAutoConnecting && sidecarRunning !== false;

  // Stable observable for ChatInput autoFocus — must not be recreated on re-renders
  const autoFocus$ = useObservable(true);

  const handleServerSwitch = async (serverId: string) => {
    try {
      await switchServer(serverId);
    } catch {
      const server = registry.servers.find((s) => s.id === serverId);
      toast.error(`Failed to switch to "${server?.name || 'server'}"`);
    }
  };

  // The chat list shows only chats whose folder equals the selected one. The
  // server resolves `~` and links, so take its path for a folder that was typed.
  const selectResolvedWorkspace = async (
    conversationId: string,
    chosen: string | undefined,
    listRefreshed: Promise<void>
  ) => {
    // '@log' gives every chat a folder of its own, so there is none to share.
    if (!chosen || chosen === '@log' || chosen !== selectedWorkspace) return;
    try {
      const { workspace_path } = await api.getChatConfig(conversationId);
      // Until then the list has the new chat under the typed path.
      await listRefreshed;
      if (workspace_path) replaceWorkspace(chosen, workspace_path);
    } catch (error) {
      // The chat itself is fine; only the list stays filtered by the typed path.
      console.warn('Failed to read the folder of the new conversation:', error);
    }
  };

  const handleSend = async (message: string, options?: ChatOptions) => {
    if ((!message.trim() && !options?.pendingFiles?.length) || !isConnected) return;

    setIsSubmitting(true);
    const owner = serverEpoch.current;
    const isCurrent = () => mountedRef.current && serverEpoch.current === owner;

    try {
      // Text-only chats navigate immediately. Attached files keep this composer
      // mounted until upload and message persistence finish.
      const conversationId = await api.createConversationWithPlaceholder(message, {
        model: options?.model,
        reasoningEffort: options?.reasoningEffort,
        stream: options?.stream,
        workspace: options?.workspace || '.',
        pendingFiles: options?.pendingFiles,
        onFilesUploaded: () => {
          if (isCurrent()) options?.onFilesUploaded?.();
        },
        onMessageSaved: (conversationId) =>
          emitUserMessageSent({
            conversationId,
            hasFiles: !!options?.pendingFiles?.length,
            newConversation: true,
            source: options?.sendSource ?? 'composer',
          }),
        maxTokens: options?.maxTokens,
        temperature: options?.temperature,
        topP: options?.topP,
      });

      // The placeholder's initial step starts after the chat view subscribes.
      if (isCurrent()) navigate(chatRoute(conversationId));

      // Text-only creation returns a placeholder before the server PUT finishes.
      // Navigate first, but don't refetch the sidebar until the new chat exists.
      // Keep this running after unmount: navigating away must not skip refresh.
      await api.waitForConversationCreation(conversationId);
      const listRefreshed = queryClient.invalidateQueries({
        queryKey: conversationsQueryKey(connectionConfig.baseUrl),
      });
      void selectResolvedWorkspace(conversationId, options?.workspace, listRefreshed);
    } catch (error) {
      // Propagate attachment failures so ChatInput retains the unsent draft.
      console.error('Failed to create conversation:', error);
      if (isCurrent()) toast.error('Failed to start conversation. Please try again.');
      throw error;
    } finally {
      if (isCurrent()) setIsSubmitting(false);
    }
  };

  // Start a realtime voice call from the new-chat view: create an empty
  // conversation with the composer's settings and open it. The call itself
  // lives in VoiceCallProvider, so it survives this navigation.
  const handleStartVoice = async (options: ChatOptions): Promise<string> => {
    const conversationId = generateConversationId();
    await api.createConversation(conversationId, [], {
      chat: {
        model: options.model,
        reasoning_effort: options.reasoningEffort,
        // '.' means no choice; sent as is, the server would take its own directory.
        workspace: options.workspace === '.' ? undefined : options.workspace,
      },
    });
    if (mountedRef.current) navigate(chatRoute(conversationId));
    const listRefreshed = queryClient.invalidateQueries({
      queryKey: conversationsQueryKey(connectionConfig.baseUrl),
    });
    void selectResolvedWorkspace(conversationId, options.workspace, listRefreshed);
    return conversationId;
  };

  // Auto-send a seed the host flagged as already submitted — gptme.ai's landing
  // hero forwards the prompt a visitor typed before signing in, so they should
  // not have to press Enter a second time. Waits for a connection so the send
  // is not dropped while an instance is still starting; until then the text is
  // pre-filled and an ordinary Enter works.
  //
  // Bind the request to its server/account and cancel permanently on a switch
  // or text replacement. Clear the ref before submission (including StrictMode
  // effect replay), then let ChatInput preserve settings and clear its draft.
  useEffect(() => {
    const pending = pendingAutoSend.current;
    if (!pending) return;
    if (pending.owner !== draftKey) {
      pendingAutoSend.current = null;
      return;
    }
    if (inputValue !== pending.prompt) return;
    if (!isConnected || isSubmitting) return;
    pendingAutoSend.current = null;
    chatInputRef.current?.submitSeed(pending.prompt);
  }, [draftKey, inputValue, isConnected, isSubmitting]);

  const handleRetryConnection = async () => {
    setIsRetryingConnection(true);
    try {
      await retryConnection();
      // retryConnection() reports success/failure and returns silently on no-op
    } catch {
      // The direct-connect fallback already shows toast.error; avoid double-toast
    } finally {
      setIsRetryingConnection(false);
    }
  };

  const handleCopyServerCommand = async () => {
    try {
      await navigator.clipboard.writeText(serverCommand);
      toast.success('Start command copied to clipboard');
    } catch {
      toast.error('Failed to copy start command');
    }
  };

  const handleTauriRestartServer = async () => {
    setIsRestartingServer(true);
    try {
      await invokeTauri('start_server');
    } catch (error) {
      const msg = formatUnknownError(error, 'Failed to start the server');
      if (!msg.includes('already running')) {
        toast.error('Failed to start the server. Please restart the app.');
        setIsRestartingServer(false);
        return;
      }
      // Server is already running — just retry the connection below
    }
    // Drop the answer about the process this one replaces, including any
    // status request that was already sent.
    sidecarEpoch.current += 1;
    setSidecarRunning(null);
    try {
      // Not connect(): the server may not accept requests yet, so keep retrying.
      // Not retryConnection() either: it can wait on a probe sent before launch.
      await restartAutoConnect();
    } finally {
      setIsRestartingServer(false);
    }
  };

  useEffect(() => {
    if (!isConnected) {
      setProviderConfigured(null);
      return;
    }

    const controller = new AbortController();

    const fetchProviderStatus = async () => {
      try {
        setProviderConfigured(
          await fetchProviderConfigured(connectionConfig.baseUrl, api.authHeader, controller.signal)
        );
      } catch (error) {
        if (error instanceof Error && error.name === 'AbortError') {
          return;
        }
        setProviderConfigured(null);
      }
    };

    void fetchProviderStatus();

    return () => controller.abort();
  }, [api.authHeader, connectionConfig.baseUrl, isConnected, providerStatusVersion]);

  const { settings } = useSettings();
  // First-time users on the default local server (typically chat.gptme.org) get a
  // guided "Get started" CTA into the setup wizard instead of the raw install/
  // settings path. Users on a custom server have already chosen their setup, so
  // their disconnected banner is left unchanged.
  const isFirstVisit = !settings.hasCompletedSetup;
  const showGuidedSetup = isDefaultLocalServer && isFirstVisit && !demoMode;
  // Wizard CTA stays available after setup was skipped/completed so onboarding
  // remains reachable, and on remote-only Tauri (mobile) where the wizard is the
  // primary way to configure a server URL. Desktop Tauri manages its own server
  // and keeps the CTA hidden (#3407).
  const isRemoteOnlyTauri = isTauri && managesLocalServer === false;
  // The mobile app cannot run a server, so advice on starting a local one is no use there.
  const isLocalServerImpossible = isRemoteOnlyTauri && isDefaultLocalServer;
  // Until the app says whether it runs a server, any advice may be the wrong one.
  const tauriStatusPending = isTauri && managesLocalServer === null;
  const showDisconnected =
    connectionStatus === 'disconnected' && !hostHandlesConnection && !tauriStatusPending;
  const cloudInstance = useCloudInstance(
    api,
    showDisconnected && !signInEnded ? 'unreachable' : null
  );
  const showWizardCta = isDefaultLocalServer && !demoMode && (!isTauri || isRemoteOnlyTauri);

  // Classify the last connection failure into actionable buckets for targeted guidance.
  const errorBucket = (() => {
    if (!lastConnectionResult || lastConnectionResult.ok) return 'unknown';
    const { reason, url, blocker } = lastConnectionResult;
    if (blocker === 'insecure_content') return 'insecure';
    if (blocker === 'cross_origin') return 'cors';
    if (reason === 'cors') return isLikelyChromeCorsPna(url) ? 'pna' : 'cors';
    return reason; // 'network' | 'timeout' | 'http_error' | 'parse_error'
  })();
  // The server answered, so "Cannot reach" would be wrong: it refused the key.
  // With no key stored there is none to refuse; the probe also answers 401 for that.
  const hasKey = !!(activeServer ? activeServer.authToken : connectionConfig.authToken);
  const keyRefused =
    hasKey && errorBucket === 'http_error' && !!lastConnectionResult && !lastConnectionResult.ok
      ? lastConnectionResult.status === 401
      : false;
  const showHostedLoopbackCorsHint =
    errorBucket === 'unknown' && isDefaultLocalServer && isHostedOrigin && hostedLoopbackReachable;

  useEffect(() => {
    if (
      demoMode ||
      isConnected ||
      isFirstVisit ||
      !isDefaultLocalServer ||
      hostHandlesConnection ||
      !isHostedOrigin ||
      errorBucket !== 'unknown'
    ) {
      setHostedLoopbackReachable(false);
      return;
    }

    const probeUrl = `${activeServerBaseUrl}/api/v2`;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 2500);
    let cancelled = false;

    const runProbe = async () => {
      try {
        // First try a regular CORS fetch. If it succeeds, CORS is already configured
        // and the hint would be a false positive — connect directly instead.
        try {
          await fetch(probeUrl, { cache: 'no-store', signal: controller.signal });
          if (!cancelled) void connect(); // CORS is already configured; auto-connect
          return;
        } catch {
          if (controller.signal.aborted || cancelled) return;
        }
        // CORS fetch failed; probe with no-cors to confirm the server is running at all.
        // If this succeeds the server is up but not yet allowing cross-origin requests.
        await fetch(
          probeUrl,
          withLocalAddressSpace(probeUrl, {
            mode: 'no-cors',
            cache: 'no-store',
            signal: controller.signal,
          })
        );
        if (!cancelled) setHostedLoopbackReachable(true);
      } catch {
        if (!cancelled) setHostedLoopbackReachable(false);
      } finally {
        window.clearTimeout(timeoutId);
      }
    };

    runProbe();

    return () => {
      cancelled = true;
      window.clearTimeout(timeoutId);
      controller.abort();
    };
  }, [
    activeServerBaseUrl,
    connect,
    demoMode,
    errorBucket,
    hostHandlesConnection,
    isConnected,
    isDefaultLocalServer,
    isFirstVisit,
    isHostedOrigin,
  ]);

  const disconnectedDesc = (() => {
    if (isTauri && managesLocalServer) {
      // Desktop app: the bundled server is managed by the app — no CLI commands needed.
      if (isServerStarting && (errorBucket === 'network' || errorBucket === 'timeout')) {
        return 'The built-in server is starting. This can take a few seconds.';
      }
      if (errorBucket === 'network' || errorBucket === 'timeout' || errorBucket === 'unknown') {
        return 'The built-in server failed to start. Click "Restart server" to try again.';
      }
    }
    if (isLocalServerImpossible) {
      // Name the button that is on screen next to this text.
      const setupButton = isFirstVisit ? 'Get started' : 'Run setup';
      return `This app cannot run a gptme server itself. Use "${setupButton}" to sign in to gptme.ai or connect to your own gptme-server.`;
    }
    if (errorBucket === 'insecure') {
      return lastConnectionResult && !lastConnectionResult.ok ? lastConnectionResult.message : '';
    }
    if (errorBucket === 'network') {
      return isDefaultLocalServer
        ? 'The gptme server is not running. Start one with the command below.'
        : 'Connection refused — check that the server is running and the URL is correct.';
    }
    if (errorBucket === 'pna') {
      return `Chrome blocked this connection (Local Network Access). Click Allow if a permission prompt appeared, then retry. If no prompt appeared, try opening ${activeServerBaseUrl} directly in your browser first. If gptme-server is not running, start it first.`;
    }
    if (errorBucket === 'cors') {
      // Something answered, but it may be a proxy in front of a stopped server.
      if (
        lastConnectionResult &&
        !lastConnectionResult.ok &&
        lastConnectionResult.blocker === 'cross_origin'
      ) {
        return lastConnectionResult.message;
      }
      return `The server rejected cross-origin requests from ${window.location.origin}. Restart it with --cors-origin to allow this page.`;
    }
    if (errorBucket === 'timeout') {
      return 'The connection timed out — the server may be starting up or unreachable. Retry in a moment.';
    }
    if (showHostedLoopbackCorsHint) {
      return `The local gptme server appears to be running, but it is not allowing requests from ${window.location.origin} yet. Restart it with --cors-origin to allow this page.`;
    }
    if (keyRefused) {
      return 'The server answered but no longer accepts this key: it restarted with a new one, or this device was removed. On the computer running the server, run "gptme-server pair" and open the link it prints (from another device, add --host ADDRESS: the address that device reaches the server on).';
    }
    return isDefaultLocalServer
      ? 'Start a local gptme server or point the app at another server before starting a chat.'
      : 'Check the server URL and auth token, then retry the connection.';
  })();

  const bg = settings.welcomeBackground;
  // Determine if the background is an image URL or a CSS gradient/color
  const isImageBg = bg && (bg.startsWith('http') || bg.startsWith('/') || bg.startsWith('data:'));
  const bgStyle: CSSProperties = bg
    ? isImageBg
      ? { backgroundImage: `url("${bg}")`, backgroundSize: 'cover', backgroundPosition: 'center' }
      : { background: bg }
    : {};
  const hasCustomBg = !!bg;

  return (
    <div className="mx-auto flex h-full w-full flex-col overflow-y-auto" style={bgStyle}>
      <div className="mx-auto flex min-h-full w-full max-w-5xl flex-col items-center pt-12 sm:px-6">
        <div
          className={`mb-auto w-full max-w-4xl border p-6 shadow-[0_30px_120px_-48px_rgba(15,23,42,0.45)] sm:rounded-[3em] sm:p-8 ${
            hasCustomBg
              ? 'border-white/20 bg-background/60 backdrop-blur-xl'
              : 'border-border/70 bg-background/90 backdrop-blur'
          }`}
        >
          <div className="flex flex-col gap-8">
            <div className="space-y-4 text-center">
              <div className="space-y-3">
                <h1 className="text-3xl font-semibold tracking-tight text-foreground/90 sm:text-5xl">
                  What are you working on?
                </h1>
                <p className="mx-auto max-w-2xl text-sm leading-6 text-muted-foreground sm:text-base">
                  Start with a real task, question, or rough idea. gptme is best when you give it
                  something concrete to work on.
                </p>
              </div>
            </div>

            <div className="mx-auto w-full max-w-2xl [&_textarea]:min-h-[80px] [&_textarea]:text-base">
              <ChatInput
                key={draftKey}
                ref={chatInputRef}
                onSend={handleSend}
                onStartVoice={handleStartVoice}
                autoFocus$={autoFocus$}
                value={inputValue}
                onChange={handleInputChange}
              />
            </div>

            {/* Status alerts resolve after first paint. Keep them below the composer
                so inserting one does not move the heading or the input. */}
            {isConnected && compatibilityWarning && (
              <Alert className="mx-auto w-full max-w-2xl border-amber-500/30 bg-amber-500/10 text-left">
                <AlertTriangle className="h-4 w-4 text-amber-700 dark:text-amber-300" />
                <AlertTitle>
                  {compatibilityWarning.kind === 'server_older'
                    ? 'Server update recommended'
                    : 'Server compatibility warning'}
                </AlertTitle>
                <AlertDescription className="space-y-3">
                  <p>
                    {compatibilityWarning.kind === 'server_older'
                      ? `This server uses contract revision ${compatibilityWarning.serverContractRevision}, but this web UI needs revision ${compatibilityWarning.minimumContractRevision}. Some features may be unavailable until the server is updated.`
                      : `This server uses API v${compatibilityWarning.serverApiVersion}, but this web UI expects API v${compatibilityWarning.clientApiVersion}. Some features may not work correctly.`}
                  </p>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      settingsModal$.open.set(true);
                      settingsModal$.category.set('servers');
                    }}
                  >
                    Update server
                  </Button>
                </AlertDescription>
              </Alert>
            )}

            {signInEnded && (
              <div className="mx-auto w-full max-w-2xl text-left">
                <CloudSignInEndedBanner inChat={false} />
              </div>
            )}

            {showDisconnected && !signInEnded && cloudInstance.state && (
              <div className="mx-auto w-full max-w-2xl">
                <CloudInstanceNotice state={cloudInstance.state} onWake={cloudInstance.wake} />
              </div>
            )}

            {showDisconnected && !signInEnded && !cloudInstance.state && (
              <Alert className="mx-auto w-full max-w-2xl border-amber-500/30 bg-amber-500/10 text-left">
                <Server className="h-4 w-4 text-amber-700 dark:text-amber-300" />
                <AlertTitle>
                  {!isLocalServerImpossible &&
                  (showHostedLoopbackCorsHint || (isDefaultLocalServer && errorBucket === 'cors'))
                    ? 'Local gptme server needs browser access'
                    : isDefaultLocalServer
                      ? 'No gptme server connected'
                      : keyRefused
                        ? `${activeServer?.name || 'The server'} no longer accepts this device`
                        : `Cannot reach ${activeServer?.name || 'the configured server'}`}
                </AlertTitle>
                <AlertDescription className="space-y-3">
                  <p>{disconnectedDesc}</p>
                  {!isLocalServerImpossible &&
                    (errorBucket === 'cors' || showHostedLoopbackCorsHint) && (
                      <code className="block rounded-md border border-amber-500/20 bg-background/80 px-3 py-2 font-mono text-xs">
                        {serverCommand}
                      </code>
                    )}
                  {errorBucket !== 'pna' &&
                    errorBucket !== 'insecure' &&
                    !isDefaultLocalServer &&
                    isHostedOrigin &&
                    isActiveServerLoopback && (
                      <p className="text-xs text-muted-foreground">
                        On Chrome 142+ (and other Chromium browsers), connecting from a hosted page
                        to a local server triggers a{' '}
                        <span className="font-medium">Local Network Access</span> permission prompt
                        — click <span className="font-medium">Allow</span> if you see one. The{' '}
                        <code>--cors-origin</code> flag alone is not enough.
                      </p>
                    )}
                  {showGuidedSetup && !isRemoteOnlyTauri && (
                    <p className="text-sm text-muted-foreground">
                      New to gptme? The setup guide walks you through installing a local server or
                      using the managed gptme.ai option — no copy-pasting required.
                    </p>
                  )}
                  {!isTauri &&
                    isDefaultLocalServer &&
                    !isFirstVisit &&
                    errorBucket !== 'cors' &&
                    errorBucket !== 'insecure' &&
                    !showHostedLoopbackCorsHint && (
                      <div className="space-y-2">
                        <p className="text-xs text-muted-foreground">
                          New to gptme? Install it, then start a server:
                        </p>
                        <code className="block rounded-md border border-amber-500/20 bg-background/80 px-3 py-2 font-mono text-xs">
                          {installCommand}
                        </code>
                        <code className="block rounded-md border border-amber-500/20 bg-background/80 px-3 py-2 font-mono text-xs">
                          {serverCommand}
                        </code>
                        {errorBucket !== 'pna' && isHostedOrigin && (
                          <p className="text-xs text-muted-foreground">
                            On Chrome 142+ (and other Chromium browsers), the first connection to a
                            local server also triggers a{' '}
                            <span className="font-medium">Local Network Access</span> permission
                            prompt. Click <span className="font-medium">Allow</span> so this page
                            can reach <code>localhost</code> — the <code>--cors-origin</code> flag
                            alone is not enough.
                          </p>
                        )}
                      </div>
                    )}
                  <div className="flex flex-wrap gap-2">
                    {showWizardCta && (
                      <Button
                        type="button"
                        size="sm"
                        onClick={() => {
                          setupWizard$.step.set('welcome');
                          setupWizard$.open.set(true);
                        }}
                      >
                        {isFirstVisit ? 'Get started' : 'Run setup'}
                      </Button>
                    )}
                    {isTauri && managesLocalServer && (
                      <Button
                        type="button"
                        size="sm"
                        onClick={() => void handleTauriRestartServer()}
                        disabled={isRestartingServer}
                      >
                        <RotateCcw className="mr-2 h-4 w-4" />
                        {isRestartingServer ? 'Starting...' : 'Restart server'}
                      </Button>
                    )}
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      onClick={() => void handleRetryConnection()}
                      disabled={isRetryingConnection}
                    >
                      <RotateCcw className="mr-2 h-4 w-4" />
                      {isRetryingConnection ? 'Retrying...' : 'Retry connection'}
                    </Button>
                    {!isTauri &&
                      isDefaultLocalServer &&
                      !isFirstVisit &&
                      errorBucket !== 'insecure' && (
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          onClick={() => void handleCopyServerCommand()}
                        >
                          <Copy className="mr-2 h-4 w-4" />
                          Copy start command
                        </Button>
                      )}
                    {!showGuidedSetup && (
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => settingsModal$.set({ open: true, category: 'servers' })}
                      >
                        Server settings
                      </Button>
                    )}
                  </div>
                  {!isTauri && isDefaultLocalServer && !isFirstVisit && (
                    <p className="text-sm text-muted-foreground">
                      Prefer not to run a local server?{' '}
                      <Button
                        type="button"
                        variant="link"
                        size="sm"
                        className="h-auto p-0 text-sm"
                        onClick={() => {
                          setupWizard$.step.set('cloud');
                          setupWizard$.open.set(true);
                        }}
                      >
                        Use gptme.ai
                      </Button>{' '}
                      for a managed option — no install required.
                    </p>
                  )}
                  {isHostedOrigin && !demoMode && (
                    <p className="text-sm text-muted-foreground">
                      Just want to see what gptme can do?{' '}
                      <Button
                        type="button"
                        variant="link"
                        size="sm"
                        className="h-auto p-0 text-sm"
                        onClick={() => {
                          const url = new URL(window.location.href);
                          url.searchParams.set('demo', '1');
                          navigateTo(url.toString());
                        }}
                      >
                        Try the offline demo
                      </Button>{' '}
                      — no install or account required.
                    </p>
                  )}
                  <p className="text-xs text-muted-foreground">
                    Need help connecting?{' '}
                    <a
                      href="https://gptme.org/docs/server.html"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="font-medium underline underline-offset-2 hover:text-foreground"
                    >
                      Read the server setup guide
                    </a>
                    .
                  </p>
                </AlertDescription>
              </Alert>
            )}

            {isConnected && providerConfigured === false && (
              <Alert className="mx-auto w-full max-w-2xl border-sky-500/30 bg-sky-500/10 text-left">
                <Server className="h-4 w-4 text-sky-700 dark:text-sky-300" />
                <AlertTitle>Provider setup required</AlertTitle>
                <AlertDescription className="space-y-3">
                  <p>
                    This server is reachable, but it does not have an LLM provider configured yet.
                    Finish setup to add an API key or switch to gptme.ai before starting a chat.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      onClick={() => {
                        setupWizard$.step.set('provider');
                        setupWizard$.open.set(true);
                      }}
                    >
                      Finish setup
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      onClick={() => settingsModal$.set({ open: true, category: 'servers' })}
                    >
                      Server settings
                    </Button>
                  </div>
                </AlertDescription>
              </Alert>
            )}

            <div className="space-y-3">
              <p className="text-center text-xs font-medium uppercase tracking-[0.2em] text-muted-foreground">
                Try one of these
              </p>
              <div className="flex flex-wrap justify-center gap-2">
                {quickSuggestions.map((suggestion) => (
                  <Button
                    key={suggestion}
                    type="button"
                    variant="outline"
                    size="sm"
                    className="rounded-full border-border/70 bg-background/70 text-xs text-muted-foreground hover:bg-background hover:text-foreground coarse:h-11"
                    onClick={() => handleInputChange(suggestion)}
                    disabled={isSubmitting}
                  >
                    {suggestion}
                  </Button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-center gap-3">
              {showServerPicker && (
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="rounded-full border border-transparent text-muted-foreground hover:border-border/70 hover:bg-background/70 coarse:h-11"
                    >
                      <Server className="mr-2 h-4 w-4" />
                      {activeServer?.name || 'Server'}
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent>
                    {connectedServers.map((server) => (
                      <DropdownMenuItem
                        key={server.id}
                        onClick={() => handleServerSwitch(server.id)}
                      >
                        <span
                          className={server.id === registry.activeServerId ? 'font-medium' : ''}
                        >
                          {server.name}
                        </span>
                      </DropdownMenuItem>
                    ))}
                  </DropdownMenuContent>
                </DropdownMenu>
              )}
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={() => navigate(appRoute('/history'))}
                className="rounded-full border border-transparent text-muted-foreground hover:border-border/70 hover:bg-background/70 coarse:h-11"
              >
                <History className="mr-2 h-4 w-4" />
                Show history
              </Button>
              <ExamplesSection onExampleSelect={handleInputChange} disabled={isSubmitting} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
