import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { LocalModelSetup } from '@/components/LocalModelSetup';
import { useSettings } from '@/contexts/SettingsContext';
import { useApi } from '@/contexts/ApiContext';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import {
  API_KEY_PROVIDER_METADATA,
  API_KEY_PROVIDER_OPTIONS,
  SUBSCRIPTION_PROVIDER_OPTIONS,
  type ApiKeyProvider,
  type SubscriptionProvider,
} from '@/utils/apiKeyProviders';
import { isRetryableConnectionFailure } from '@/utils/api';
import { formatUnknownError, messageFromApiErrorBody } from '@/utils/errors';
import { isLocalApiBaseUrl } from '@/utils/openConversationPath';
import { fetchProviderConfigured } from '@/utils/providerStatus';
import { isTauriEnvironment, invokeTauri } from '@/utils/tauri';
import { clearCloudSignInStarted, markCloudSignInStarted } from '@/utils/cloudSignIn';
import { isCloudApiBaseUrl, isDemoMode, processConnectionFromHash } from '@/utils/connectionConfig';
import { getActiveServer, sameOriginServer$ } from '@/stores/servers';
import {
  bumpProviderStatusVersion,
  setupWizard$,
  type SetupWizardStep,
} from '@/stores/setupWizard';
import { use$ } from '@legendapp/state/react';
import {
  Monitor,
  Cloud,
  ArrowRight,
  Check,
  Terminal,
  ExternalLink,
  Copy,
  Loader2,
} from 'lucide-react';
import { toast } from 'sonner';

type SetupStep = SetupWizardStep;
type SetupModelInfo = {
  id: string;
  provider: string;
  model: string;
};
type SubscriptionAttempt = {
  controller: AbortController;
  baseUrl: string;
  authHeader: string | null;
  taskId?: string;
};
type SetupModelsResponse = {
  models: SetupModelInfo[];
  recommended: string[];
};

// The gptme cloud service is hosted on gptme.ai (the cloud.gptme.ai domain
// is a planned alias). Use Function() so Jest doesn't choke on import.meta
// syntax, with process.env fallback (shimmed by jest.setup.ts). Known
// limitation: VITE_GPTME_CLOUD_BASE_URL is silently ignored in browsers
// (same as connectionConfig.ts — tracked as a known issue).
function getCloudAuthUrl(): string {
  let cloudBaseUrl: string | undefined;

  try {
    cloudBaseUrl = Function('return import.meta.env.VITE_GPTME_CLOUD_BASE_URL')() as
      string | undefined;
  } catch {
    // Jest / Node runtime (import.meta not available)
    if (typeof process !== 'undefined' && process.env) {
      cloudBaseUrl = process.env['VITE_GPTME_CLOUD_BASE_URL'];
    }
  }

  return `${cloudBaseUrl || 'https://gptme.ai'}/authorize`;
}

function safeHttpUrl(url: string | null | undefined): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

function isHostedPageOrigin(): boolean {
  if (typeof window === 'undefined' || !window.location) {
    return false;
  }
  return window.location.hostname === 'chat.gptme.org';
}

const CLOUD_AUTH_URL = getCloudAuthUrl();
const CLOUD_AUTH_ORIGIN = new URL(CLOUD_AUTH_URL).origin;
const CLOUD_AUTH_MESSAGE_TYPE = 'gptme-cloud-auth-code';
const SERVER_START_RETRY_COUNT = 6;
const SERVER_START_RETRY_DELAY_MS = 250;
// A restarted PyInstaller sidecar can take several seconds, just like first launch.
const SERVER_READY_RETRY_COUNT = 60;
const SERVER_READY_RETRY_DELAY_MS = 250;
// On first launch the managed sidecar may need several seconds to start.
// Retry the initial connect button for up to 15 seconds before giving up.
const MANAGED_CONNECT_RETRY_COUNT = 15;
const MANAGED_CONNECT_RETRY_DELAY_MS = 1000;
const SUBSCRIPTION_POLL_INTERVAL_MS = 2000;
// Cancel requests sent while the credentials are still being stored (10 s each).
const CANCEL_STORING_RETRIES = 6;
const SUBSCRIPTION_POLL_TIMEOUT_MS = 5 * 60 * 1000;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function withAuthHeaders(
  authHeader: string | null,
  headers: Record<string, string> = {}
): Record<string, string> {
  return authHeader ? { ...headers, Authorization: authHeader } : headers;
}

// The provider step is longer than a small window, and this message is at its end.
// Kept outside the component, so that it runs once per message and not per render.
const scrollIntoViewOnMount = (element: HTMLElement | null) =>
  element?.scrollIntoView?.({ block: 'nearest' });

export function SetupWizard() {
  const { settings, updateSettings } = useSettings();
  const { api, isConnected$, isExchangingAuthCode, connect, connectionConfig } = useApi();
  const isConnected = use$(isConnected$);
  const sameOrigin = use$(sameOriginServer$);
  const isSameOriginServer = sameOrigin !== null && connectionConfig.baseUrl === sameOrigin;
  const connectionResult = use$(api.lastConnectionResult$);
  const [tokenPromptDismissed, setTokenPromptDismissed] = useState(false);
  const [tokenPromptStarted, setTokenPromptStarted] = useState(false);
  // This field belongs only to the discovered origin. Never prefill it from
  // the active server: the user may switch here from a different server.
  const [sameOriginToken, setSameOriginToken] = useState('');
  useEffect(() => {
    if (isConnected) {
      setTokenPromptStarted(false);
      setTokenPromptDismissed(false);
    } else if (
      isSameOriginServer &&
      connectionResult?.ok === false &&
      connectionResult.status === 401
    ) {
      setTokenPromptStarted(true);
    }
  }, [isConnected, isSameOriginServer, connectionResult]);
  const demoMode = isDemoMode();
  const needsServerToken =
    !demoMode &&
    isSameOriginServer &&
    !isConnected &&
    (tokenPromptStarted || (connectionResult?.ok === false && connectionResult.status === 401)) &&
    !tokenPromptDismissed;
  // Native auth callbacks reload the webview, losing the in-memory Cloud step.
  // ApiProvider detects the callback before rendering us; resume that step and
  // let the existing cloud connection checks decide when setup is complete.
  const [step, setStep] = useState<SetupStep>(isExchangingAuthCode ? 'cloud' : 'welcome');
  // isOpen is a one-time snapshot of hasCompletedSetup taken at mount. It is intentionally
  // NOT derived from settings on subsequent renders — the wizard manages its own visibility
  // via setIsOpen after mount. This prevents external changes to hasCompletedSetup (e.g. from
  // resetSettings) from re-opening the wizard mid-session.
  // Also avoids React batching issues: completeSetup() + setStep('complete') update two separate
  // state atoms in the same event handler; a derived signal would close the dialog before the
  // 'complete' step could render.
  const [isOpen, setIsOpen] = useState(
    !demoMode && !settings.hasCompletedSetup && !isHostedPageOrigin() && !isSameOriginServer
  );
  useEffect(() => {
    // Switching to the serving API supersedes an already-open welcome flow.
    // Otherwise dismissing or completing its token form reveals that old flow.
    if (isSameOriginServer) setIsOpen(false);
  }, [isSameOriginServer]);
  const [isConnecting, setIsConnecting] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [cloudLoginStarted, setCloudLoginStarted] = useState(false);
  const lastAutoAdvanceBaseUrlRef = useRef<string | null>(null);
  // Base URL at the moment the user started cloud sign-in. Used to tell a
  // connection made *by* the sign-in apart from one that already existed (or a
  // sidecar that came up late): only a base URL that changed after sign-in
  // started can mean the cloud connection completed.
  const cloudLoginStartBaseUrlRef = useRef<string | null>(null);
  const isTauri = isTauriEnvironment();
  const {
    isLoading: isLoadingTauriStatus,
    managesLocalServer,
    serverStatus,
  } = useTauriServerStatus();
  const externalOpen = use$(setupWizard$.open);
  const externalStep = use$(setupWizard$.step);
  const isRemoteOnlyTauri = isTauri && managesLocalServer === false;
  const isDeterminingTauriMode = isTauri && isLoadingTauriStatus;
  const canManageApiKeyInApp = isTauri && managesLocalServer === true;
  const isLocalServer = isLocalApiBaseUrl(connectionConfig.baseUrl);
  // The server applies a saved key without a restart, so a browser can offer the form too.
  const canEnterApiKey = canManageApiKeyInApp || isLocalServer;
  const [remoteBaseUrl, setRemoteBaseUrl] = useState(
    connectionConfig.baseUrl === 'http://127.0.0.1:5700' ? '' : connectionConfig.baseUrl
  );
  const [remoteAuthToken, setRemoteAuthToken] = useState(connectionConfig.authToken || '');
  const [apiKeyProvider, setApiKeyProvider] = useState<ApiKeyProvider>('anthropic');
  const [apiKey, setApiKey] = useState('');
  const [apiKeyModel, setApiKeyModel] = useState('');
  const [apiKeySaving, setApiKeySaving] = useState(false);
  const [providerChecking, setProviderChecking] = useState(false);
  const [providerCheckError, setProviderCheckError] = useState<string | null>(null);
  const [apiKeyError, setApiKeyError] = useState<string | null>(null);
  const [availableModels, setAvailableModels] = useState<SetupModelInfo[]>([]);
  const [recommendedModels, setRecommendedModels] = useState<string[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [subscriptionProvider, setSubscriptionProvider] =
    useState<SubscriptionProvider>('openai-subscription');
  const [subscriptionConnecting, setSubscriptionConnecting] = useState(false);
  const [subscriptionTaskId, setSubscriptionTaskId] = useState<string | null>(null);
  const [subscriptionError, setSubscriptionError] = useState<string | null>(null);
  const [subscriptionOauthUrl, setSubscriptionOauthUrl] = useState<string | null>(null);
  const subscriptionPollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const [subscriptionCancelling, setSubscriptionCancelling] = useState(false);
  // The sign-in this wizard is waiting for. It keeps its own server address,
  // so a cancel reaches the server that runs it. No taskId: still starting.
  const subscriptionAttemptRef = useRef<SubscriptionAttempt | null>(null);

  const completeSetup = useCallback(() => {
    updateSettings({ hasCompletedSetup: true });
    bumpProviderStatusVersion();
  }, [updateSettings]);

  const checkProviderConfigured = useCallback(
    (signal?: AbortSignal) =>
      fetchProviderConfigured(connectionConfig.baseUrl, api.authHeader, signal),
    [api.authHeader, connectionConfig.baseUrl]
  );

  const saveApiKeyToServer = useCallback(
    async (
      provider: ApiKeyProvider,
      apiKeyValue: string,
      model?: string
    ): Promise<{ warning?: string; restart_required?: boolean }> => {
      const resp = await fetch(`${connectionConfig.baseUrl}/api/v2/user/api-key`, {
        method: 'POST',
        headers: withAuthHeaders(api.authHeader, {
          'Content-Type': 'application/json',
        }),
        body: JSON.stringify({
          provider,
          api_key: apiKeyValue,
          ...(model ? { model } : {}),
        }),
      });

      if (resp.ok) {
        // A successful save may still carry a non-blocking warning (e.g. the
        // provider could not be reached for key validation). Surface it so the
        // user knows the key was saved but not confirmed.
        try {
          return (await resp.json()) as { warning?: string; restart_required?: boolean };
        } catch {
          return {};
        }
      }

      let message = `Failed to save API key (${resp.status})`;
      try {
        const data: unknown = await resp.json();
        message = messageFromApiErrorBody(data, message);
      } catch {
        // Fall back to the generic status-based message.
      }
      throw new Error(message);
    },
    [api.authHeader, connectionConfig.baseUrl]
  );

  const fetchAvailableModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsError(null);
    try {
      const resp = await fetch(`${connectionConfig.baseUrl}/api/v2/models`, {
        headers: withAuthHeaders(api.authHeader),
      });
      if (!resp.ok) {
        throw new Error(`Failed to load models (${resp.status})`);
      }

      const data = (await resp.json()) as SetupModelsResponse;
      setAvailableModels(data.models || []);
      setRecommendedModels(data.recommended || []);
    } catch (error) {
      setAvailableModels([]);
      setRecommendedModels([]);
      setModelsError(formatUnknownError(error, 'Failed to load available models.'));
    } finally {
      setModelsLoading(false);
    }
  }, [api.authHeader, connectionConfig.baseUrl]);

  const providerModels = useMemo(
    () => availableModels.filter((model) => model.provider === apiKeyProvider),
    [apiKeyProvider, availableModels]
  );

  useEffect(() => {
    if (step !== 'provider' || !canEnterApiKey) {
      return;
    }
    void fetchAvailableModels();
  }, [canEnterApiKey, fetchAvailableModels, step]);

  useEffect(() => {
    if (step !== 'provider' || !canEnterApiKey) {
      return;
    }
    if (providerModels.length === 0) {
      setApiKeyModel('');
      return;
    }
    const preferredModel =
      providerModels.find((model) => recommendedModels.includes(model.id)) || providerModels[0];
    setApiKeyModel((current) =>
      providerModels.some((model) => model.id === current) ? current : preferredModel.id
    );
  }, [canEnterApiKey, providerModels, recommendedModels, step]);

  // Fetch /api/v2, check provider_configured, then advance to 'provider' or 'complete'.
  const checkProviderAndAdvance = useCallback(async () => {
    try {
      if (!(await checkProviderConfigured())) {
        setStep('provider');
        return;
      }
    } catch {
      // On error, don't block the user — assume provider is configured.
    }
    completeSetup();
    setStep('complete');
  }, [checkProviderConfigured, completeSetup]);

  const startServerWithRetry = useCallback(async () => {
    let lastError: unknown;

    for (let attempt = 0; attempt < SERVER_START_RETRY_COUNT; attempt += 1) {
      try {
        await invokeTauri('start_server');
        return;
      } catch (error) {
        lastError = error;
        const message = formatUnknownError(error, 'Failed to start gptme-server');
        const shouldRetry =
          /port\s+\d+\s+is already in use/i.test(message) || /already in use/i.test(message);

        if (!shouldRetry || attempt === SERVER_START_RETRY_COUNT - 1) {
          throw error;
        }

        await sleep(SERVER_START_RETRY_DELAY_MS);
      }
    }

    throw new Error(formatUnknownError(lastError, 'Failed to start gptme-server'));
  }, []);

  const waitForRestartedServer = useCallback(
    async (timeoutMessage: string): Promise<boolean> => {
      for (let attempt = 0; attempt < SERVER_READY_RETRY_COUNT; attempt += 1) {
        try {
          if (await checkProviderConfigured()) {
            completeSetup();
            setStep('complete');
            return true;
          }

          setStep('provider');
          return false;
        } catch {
          if (attempt < SERVER_READY_RETRY_COUNT - 1) {
            await sleep(SERVER_READY_RETRY_DELAY_MS);
          }
        }
      }
      throw new Error(timeoutMessage);
    },
    [checkProviderConfigured, completeSetup]
  );

  useEffect(() => {
    if (!isConnected) {
      lastAutoAdvanceBaseUrlRef.current = null;
      return;
    }
    if (
      !isOpen ||
      isExchangingAuthCode ||
      step === 'welcome' ||
      step === 'mode' ||
      step === 'complete' ||
      step === 'provider'
    )
      return;

    // On the cloud step a connection that already *is* the managed cloud server
    // may advance directly. Any other connection must have come from a sign-in
    // this session started: a pre-existing connection (the Tauri sidecar, or a
    // LAN/remote server) and a late-connecting local server must not be treated
    // as sign-in finishing. A non-loopback URL pins the sidecar case on any
    // port; differing from the URL at sign-in start covers a pre-existing
    // non-loopback connection; a null start URL (no sign-in) fails closed.
    if (step === 'cloud' && !isCloudApiBaseUrl(connectionConfig.baseUrl)) {
      const baseUrl = connectionConfig.baseUrl;
      const signInStartBaseUrl = cloudLoginStartBaseUrlRef.current;
      if (
        !cloudLoginStarted ||
        signInStartBaseUrl === null ||
        isLocalApiBaseUrl(baseUrl) ||
        baseUrl === signInStartBaseUrl
      )
        return;
    }

    if (lastAutoAdvanceBaseUrlRef.current === connectionConfig.baseUrl) return;
    lastAutoAdvanceBaseUrlRef.current = connectionConfig.baseUrl;

    setCloudLoginStarted(false);
    cloudLoginStartBaseUrlRef.current = null;
    void checkProviderAndAdvance();
  }, [
    checkProviderAndAdvance,
    cloudLoginStarted,
    connectionConfig.baseUrl,
    isConnected,
    isExchangingAuthCode,
    isOpen,
    step,
  ]);

  useEffect(() => {
    if (!externalOpen || demoMode) {
      if (demoMode && externalOpen) {
        setupWizard$.open.set(false);
      }
      return;
    }

    setConnectError(null);
    setCloudLoginStarted(false);
    setApiKeyError(null);
    setProviderCheckError(null);
    lastAutoAdvanceBaseUrlRef.current = null;
    setStep(externalStep);
    setIsOpen(true);
    setupWizard$.open.set(false);
  }, [demoMode, externalOpen, externalStep]);

  useEffect(() => {
    // isConnected is intentionally not a gate: the user may still be connected
    // to the local server when the cloud auth code arrives (the desktop sidecar
    // case) and the code must still be exchanged.
    if (!cloudLoginStarted || step !== 'cloud') {
      return;
    }

    let cancelled = false;
    let handled = false;

    const handleCloudAuthMessage = (event: MessageEvent) => {
      if (event.origin !== CLOUD_AUTH_ORIGIN) {
        return;
      }

      const data = event.data as { type?: string; code?: string } | null;
      if (data?.type !== CLOUD_AUTH_MESSAGE_TYPE || typeof data.code !== 'string') {
        return;
      }

      // Once-guard: ignore duplicate messages (popup may emit the same code twice)
      if (handled) {
        return;
      }
      handled = true;

      const authCode = data.code;

      void (async () => {
        setConnectError(null);

        try {
          const config = await processConnectionFromHash(`code=${encodeURIComponent(authCode)}`);
          if (cancelled) {
            return;
          }
          // The exchange registered and selected the cloud server, but
          // connect() would otherwise target the previous render's server (the
          // local one) and apply the cloud URL to it. Pass the freshly selected
          // server id so the probe and the registry update hit the cloud server.
          await connect(config, getActiveServer()?.id);
        } catch (error) {
          if (cancelled) {
            return;
          }
          handled = false;
          setConnectError(
            error instanceof Error ? error.message : 'Could not complete cloud sign-in.'
          );
        }
      })();
    };

    window.addEventListener('message', handleCloudAuthMessage);
    return () => {
      cancelled = true;
      window.removeEventListener('message', handleCloudAuthMessage);
    };
  }, [cloudLoginStarted, connect, step]);

  // Close the dialog. Also calls completeSetup() so that skipping or finishing always persists.
  const closeWizard = () => {
    completeSetup();
    setIsOpen(false);
  };

  const serverCommand = `gptme-server --cors-origin='${window.location.origin}'`;
  const pipxRunCommand = `pipx run --spec 'gptme[server]' ${serverCommand}`;
  const copyServerCommand = (command: string) => {
    void navigator.clipboard.writeText(command).then(
      () => {
        toast.success('Command copied to clipboard');
      },
      () => {
        toast.error('Failed to copy command. Please copy it manually.');
      }
    );
  };

  const handleLocalSetup = async () => {
    if (isConnected) {
      // Already connected — check provider config and advance.
      void checkProviderAndAdvance();
      return;
    }
    setIsConnecting(true);
    setConnectError(null);
    try {
      const managedServerConfig =
        managesLocalServer && serverStatus
          ? {
              baseUrl: `http://127.0.0.1:${serverStatus.port}`,
              authToken: serverStatus.auth_token,
              useAuthToken: Boolean(serverStatus.auth_token),
            }
          : null;
      const trimmedAuthToken = remoteAuthToken.trim();
      const config = managedServerConfig ?? {
        authToken: trimmedAuthToken || null,
        useAuthToken: Boolean(trimmedAuthToken),
      };

      if (managedServerConfig) {
        // The managed sidecar may still be starting up (slow on first launch,
        // especially on Windows). Retry transient probe failures (network /
        // timeout) for up to ~15 s. CORS and HTTP errors cannot recover by
        // retrying the same origin, so they surface immediately.
        for (let attempt = 0; attempt < MANAGED_CONNECT_RETRY_COUNT; attempt++) {
          const isLastAttempt = attempt === MANAGED_CONNECT_RETRY_COUNT - 1;
          try {
            // Intermediate failures must not toast — a sidecar that comes up
            // on attempt 3 would otherwise flash several connection errors.
            await connect(config, undefined, { suppressErrorToast: !isLastAttempt });
            return; // success — the isConnected effect calls checkProviderAndAdvance
          } catch (err) {
            if (!isRetryableConnectionFailure(api.lastConnectionResult$.get()) || isLastAttempt) {
              throw err;
            }
            await sleep(MANAGED_CONNECT_RETRY_DELAY_MS);
          }
        }
      } else {
        await connect(config);
      }
      // The isConnected useEffect will fire and call checkProviderAndAdvance.
    } catch (err) {
      setConnectError(
        err instanceof Error ? err.message : 'Could not connect to server. Is it running?'
      );
    } finally {
      setIsConnecting(false);
    }
  };

  // Returns false when the app had no server of its own to stop: start_server
  // may then have reused one that was already running, with its old config.
  const restartServer = async (): Promise<boolean> => {
    let stopped = true;
    try {
      await invokeTauri('stop_server');
    } catch {
      // No running server is fine; start_server will still launch one.
      stopped = false;
    }
    await startServerWithRetry();
    lastAutoAdvanceBaseUrlRef.current = null;
    return stopped;
  };

  // Save the user's API key through the server surface. The desktop app then
  // restarts its managed sidecar; any other server applies the key by itself.
  const handleSaveApiKey = async () => {
    const trimmed = apiKey.trim();
    if (!trimmed) {
      setApiKeyError('Enter an API key before saving.');
      return;
    }
    if (!modelsLoading && providerModels.length > 0 && !apiKeyModel) {
      setApiKeyError('Choose a default model before saving.');
      return;
    }
    setApiKeySaving(true);
    setApiKeyError(null);
    setProviderCheckError(null);
    try {
      const { warning, restart_required } = await saveApiKeyToServer(
        apiKeyProvider,
        trimmed,
        apiKeyModel || undefined
      );
      if (warning) {
        // The save succeeds, so we proceed to the completion step — surface the
        // unverified-key notice as a toast so it is not hidden by that transition.
        toast.warning(warning);
      }
      if (!canManageApiKeyInApp) {
        setApiKey('');
        let configured = false;
        if (!restart_required) {
          try {
            configured = await checkProviderConfigured();
          } catch {
            // No answer is not a "no": a restart would lock this page out for nothing.
            setApiKeyError(
              'The key is saved, but the server did not answer the check. Press "I configured a provider" to check again.'
            );
            return;
          }
        }
        if (configured) {
          completeSetup();
          setStep('complete');
        } else {
          setApiKeyError(
            'The key is saved, but the server is not using it yet. Restart gptme-server, then check again.'
          );
        }
        return;
      }
      await restartServer();
      setApiKey('');
      await waitForRestartedServer(
        'Saved the API key, but the server did not come back in time. Retry in a few seconds.'
      );
    } catch (err) {
      setApiKeyError(formatUnknownError(err, 'Failed to save API key'));
    } finally {
      setApiKeySaving(false);
    }
  };

  const handleManualProviderCheck = async () => {
    setApiKeyError(null);
    setProviderCheckError(null);
    setProviderChecking(true);
    // A restart would end a sign-in that is still waiting.
    const canRestart = canManageApiKeyInApp && !subscriptionConnecting;
    try {
      let serverDown = false;
      try {
        if (await checkProviderConfigured()) {
          completeSetup();
          setStep('complete');
          return;
        }
      } catch (err) {
        // fetch throws a TypeError when nothing answers, e.g. after the app's
        // server crashed. The app can start that one again, but no other server.
        const usesOwnServer =
          connectionConfig.baseUrl.replace(/\/+$/, '') === `http://127.0.0.1:${serverStatus?.port}`;
        if (!canRestart || !usesOwnServer || !(err instanceof TypeError)) throw err;
        serverDown = true;
      }
      // The server reads its config when it starts, so an edited file only counts
      // after a restart.
      let restarted = false;
      if (canRestart) {
        // With no server up before, the one now running has read the current config.
        restarted = (await restartServer()) || serverDown;
        const configured = await waitForRestartedServer(
          'The server did not come back in time. Try again in a few seconds.'
        );
        if (configured) return;
      }
      setProviderCheckError(
        restarted
          ? 'Restarted the server, but it still finds no provider. Check your gptme config file.'
          : subscriptionConnecting
            ? 'The server still finds no provider. If you changed its config, finish the sign-in first or wait for it to end, then check again.'
            : canManageApiKeyInApp
              ? 'The server still finds no provider. If you changed its config, quit gptme, start it again and try once more.'
              : 'The server still finds no provider. If you changed its config, restart it and try again.'
      );
    } catch (err) {
      setProviderCheckError(
        formatUnknownError(
          err,
          'Could not verify provider configuration. Try again in a few seconds.'
        )
      );
    } finally {
      setProviderChecking(false);
    }
  };

  const stopSubscriptionPoll = () => {
    if (subscriptionPollRef.current) {
      clearInterval(subscriptionPollRef.current);
      subscriptionPollRef.current = null;
    }
    subscriptionAttemptRef.current?.controller.abort();
    subscriptionAttemptRef.current = null;
  };

  // Ends the sign-in on the server, so that finishing it in the browser later
  // doesn't store an account the user decided against. The Connect button stays
  // disabled until the server has answered: it would hand out the same task
  // again, and this late cancel would end the new attempt.
  const cancelSubscriptionTask = async ({ baseUrl, authHeader, taskId }: SubscriptionAttempt) => {
    let connected = false;
    let cancelled = false;
    let failure: string | null = null;
    try {
      // 503: the credentials are still being stored; the server waits ten seconds
      // per request for that to end, so ask again before judging the outcome.
      for (let tries = 0; tries < CANCEL_STORING_RETRIES; tries++) {
        const resp = await fetch(`${baseUrl}/api/v2/user/subscription-connect/${taskId}`, {
          method: 'DELETE',
          headers: withAuthHeaders(authHeader),
        });
        if (resp.status === 503) continue;
        connected = resp.status === 409;
        // 404: the server no longer knows the sign-in, so there is none to cancel.
        cancelled = resp.ok || resp.status === 404;
        // 200 with status 'error': storing the credentials failed, so the sign-in
        // is over, but the user has to hear why.
        const body: unknown = resp.ok ? await resp.json().catch(() => null) : null;
        if (body && typeof body === 'object' && (body as { status?: unknown }).status === 'error') {
          const error = (body as { error?: unknown }).error;
          failure = typeof error === 'string' && error ? error : 'The sign-in failed.';
        }
        break;
      }
    } catch {
      // Reported below.
    }
    setSubscriptionCancelling(false);
    setSubscriptionConnecting(false);
    if (connected) {
      toast.info('The sign-in had already gone through, so the subscription is connected.');
      completeSetup();
      setStep((current) => (current === 'provider' ? 'complete' : current));
    } else if (failure) {
      setSubscriptionError(failure);
    } else if (!cancelled) {
      toast.warning(
        'Could not cancel the sign-in on the server. Do not finish it in your browser if you no longer want it.'
      );
    }
    return { connected, failure };
  };

  const cancelSubscriptionConnect = async () => {
    const attempt = subscriptionAttemptRef.current;
    if (!attempt) return;
    stopSubscriptionPoll();
    setSubscriptionTaskId(null);
    setSubscriptionOauthUrl(null);
    setSubscriptionCancelling(true);
    // Still starting: handleSubscriptionConnect cancels once it knows the task.
    if (!attempt.taskId) return;
    return cancelSubscriptionTask(attempt);
  };

  const finishSubscriptionConnect = async (attempt: SubscriptionAttempt, model?: string) => {
    if (model) {
      try {
        await fetch(`${connectionConfig.baseUrl}/api/v2/user/default-model`, {
          method: 'POST',
          headers: withAuthHeaders(api.authHeader, { 'Content-Type': 'application/json' }),
          body: JSON.stringify({ model }),
        });
      } catch {
        // Backend already persisted models.default; in-process apply is best-effort.
      }
    }
    if (attempt.controller.signal.aborted) return;
    stopSubscriptionPoll();
    setSubscriptionConnecting(false);
    setSubscriptionTaskId(null);
    completeSetup();
    setStep('complete');
  };

  const failSubscriptionConnect = (message: string) => {
    stopSubscriptionPoll();
    setSubscriptionConnecting(false);
    setSubscriptionTaskId(null);
    setSubscriptionError(message);
  };

  const handleSubscriptionConnect = async () => {
    setSubscriptionConnecting(true);
    setSubscriptionError(null);
    setProviderCheckError(null);
    setSubscriptionTaskId(null);
    setSubscriptionOauthUrl(null);
    stopSubscriptionPoll();
    const controller = new AbortController();
    const attempt: SubscriptionAttempt = {
      controller,
      baseUrl: connectionConfig.baseUrl,
      authHeader: api.authHeader,
    };
    subscriptionAttemptRef.current = attempt;
    try {
      const resp = await fetch(`${connectionConfig.baseUrl}/api/v2/user/subscription-connect`, {
        method: 'POST',
        headers: withAuthHeaders(api.authHeader, { 'Content-Type': 'application/json' }),
        body: JSON.stringify({ provider: subscriptionProvider }),
      });
      if (!resp.ok) {
        const data: unknown = await resp.json().catch(() => null);
        throw new Error(messageFromApiErrorBody(data, `Failed to start OAuth (${resp.status})`));
      }
      const data = (await resp.json()) as { task_id: string; status: string };
      attempt.taskId = data.task_id;
      if (controller.signal.aborted) {
        await cancelSubscriptionTask(attempt);
        return;
      }
      setSubscriptionTaskId(data.task_id);

      let stopped = false;
      const startedAt = Date.now();
      const pollOnce = async () => {
        if (stopped || controller.signal.aborted) return;
        if (Date.now() - startedAt > SUBSCRIPTION_POLL_TIMEOUT_MS) {
          stopped = true;
          const ended = await cancelSubscriptionConnect();
          // A storing failure the cancel found is the real reason; keep it.
          if (!ended?.connected && !ended?.failure) {
            setSubscriptionError('Sign-in timed out. Please try again.');
          }
          return;
        }
        try {
          const statusResp = await fetch(
            `${connectionConfig.baseUrl}/api/v2/user/subscription-connect/${data.task_id}`,
            { headers: withAuthHeaders(api.authHeader), signal: controller.signal }
          );
          if (stopped || controller.signal.aborted) return;
          if (statusResp.status === 404 || (statusResp.status >= 400 && statusResp.status < 500)) {
            stopped = true;
            failSubscriptionConnect('Sign-in session was lost. Please try again.');
            return;
          }
          if (!statusResp.ok) return;
          const statusData = (await statusResp.json()) as {
            status: string;
            error?: string;
            model?: string;
            oauth_url?: string | null;
          };
          if (stopped || controller.signal.aborted) return;
          const oauthUrl = safeHttpUrl(statusData.oauth_url);
          if (oauthUrl) {
            setSubscriptionOauthUrl(oauthUrl);
          }
          if (statusData.status === 'connected') {
            stopped = true;
            await finishSubscriptionConnect(attempt, statusData.model);
          } else if (statusData.status === 'error') {
            stopped = true;
            failSubscriptionConnect(statusData.error ?? 'OAuth flow failed. Please try again.');
          } else if (statusData.status === 'cancelled') {
            stopped = true;
            failSubscriptionConnect('Sign-in was cancelled.');
          }
        } catch {
          // Ignore abort and transient network errors; the next interval retry
          // will pick up unless this flow was cancelled.
        }
      };

      await pollOnce();
      if (!stopped && !controller.signal.aborted) {
        subscriptionPollRef.current = setInterval(() => {
          void pollOnce();
        }, SUBSCRIPTION_POLL_INTERVAL_MS);
      }
    } catch (err) {
      const cancelled = controller.signal.aborted;
      if (!cancelled) stopSubscriptionPoll();
      setSubscriptionCancelling(false);
      setSubscriptionConnecting(false);
      if (cancelled) return;
      setSubscriptionError(formatUnknownError(err, 'Failed to start subscription sign-in.'));
    }
  };

  // Leaving the provider step in any way (close, skip, gptme.ai, a saved key)
  // gives up the sign-in. A finished one has cleared the attempt by then.
  useEffect(() => {
    if (!isOpen || step !== 'provider') void cancelSubscriptionConnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, step]);

  // Unmounting gives up the sign-in too. It works from refs, so the first
  // render's closure is enough.
  useEffect(() => {
    return () => {
      void cancelSubscriptionConnect();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // OAuth opens a browser on the server host, so this UI is only safe when the
  // API is loopback — not a remote URL that happens to contain "localhost".
  const handleCloudLogin = async () => {
    // Open the cloud auth URL — the deep-link flow (gptme://) or URL fragment
    // will handle the callback and connect automatically.
    setConnectError(null);
    setCloudLoginStarted(true);
    markCloudSignInStarted();
    cloudLoginStartBaseUrlRef.current = connectionConfig.baseUrl;

    // In Tauri, hand the URL to the OS browser via the opener plugin instead of
    // window.open(). On Android, wry's WebView has no multiple-window support,
    // so `window.open(url, '_blank')` navigates the *app's own* WebView to the
    // auth page: the SPA that has to receive the callback is unloaded, and the
    // final gptme:// redirect lands in a WebView that cannot dispatch it (the
    // deep-link plugin only listens for Intents). Opening externally keeps the
    // app alive and brings the callback back as a gptme:// Intent.
    if (isTauri) {
      try {
        await invokeTauri('plugin:opener|open_url', { url: CLOUD_AUTH_URL });
      } catch (error) {
        // Do NOT fall back to window.open() here: that is the exact in-WebView
        // navigation this branch exists to avoid, and on Android it unloads the
        // SPA that has to receive the callback. Surface a recoverable error
        // with the URL so the user can open it manually and retry instead.
        console.warn('Failed to open cloud auth URL externally', error);
        setCloudLoginStarted(false);
        setConnectError(
          `Could not open the browser automatically. Open ${CLOUD_AUTH_URL} manually to sign in, then return to the app.`
        );
      }
      return;
    }

    window.open(CLOUD_AUTH_URL, '_blank');
  };

  const handleRemoteSetup = async () => {
    const trimmedBaseUrl = remoteBaseUrl.trim();
    const trimmedAuthToken = remoteAuthToken.trim();

    if (!trimmedBaseUrl) {
      setConnectError('Enter the URL of the gptme server you want to use.');
      return;
    }

    let normalizedBaseUrl: string;
    try {
      const parsedUrl = new URL(trimmedBaseUrl);
      if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
        throw new Error('Remote server URLs must use http:// or https://');
      }
      normalizedBaseUrl = parsedUrl.toString().replace(/\/+$/, '');
    } catch (error) {
      // new URL() throws a TypeError whose browser text ("Failed to construct 'URL'") means nothing to a user.
      setConnectError(
        error instanceof Error && !(error instanceof TypeError)
          ? error.message
          : 'That is not a server address. It looks like https://gptme.example.com'
      );
      return;
    }

    setIsConnecting(true);
    setConnectError(null);
    try {
      await connect({
        baseUrl: normalizedBaseUrl,
        authToken: trimmedAuthToken || null,
        useAuthToken: Boolean(trimmedAuthToken),
      });
      completeSetup();
      setStep('complete');
    } catch (err) {
      setConnectError(
        err instanceof Error ? err.message : 'Could not connect to the remote gptme server.'
      );
    } finally {
      setIsConnecting(false);
    }
  };

  const handleSameOriginToken = async () => {
    const token = sameOriginToken.trim();
    if (!token || isConnecting) return;
    setIsConnecting(true);
    setConnectError(null);
    try {
      await connect({ baseUrl: sameOrigin!, authToken: token, useAuthToken: true }, undefined, {
        suppressErrorToast: true,
      });
      setSameOriginToken('');
    } catch (error) {
      setConnectError(formatUnknownError(error, 'Could not connect to this server.'));
    } finally {
      setIsConnecting(false);
    }
  };

  return (
    <Dialog
      open={isOpen || needsServerToken}
      onOpenChange={(open) => {
        if (!open) {
          if (needsServerToken) setTokenPromptDismissed(true);
          else closeWizard();
        }
      }}
    >
      <DialogContent
        className="max-h-[calc(100vh-2rem)] overflow-y-auto sm:max-w-md"
        onPointerDownOutside={(e) => e.preventDefault()}
        onEscapeKeyDown={() => {
          if (needsServerToken) setTokenPromptDismissed(true);
          else closeWizard();
        }}
      >
        {needsServerToken ? (
          <>
            <DialogHeader>
              <DialogTitle>Connect to {new URL(sameOrigin!).host}</DialogTitle>
              <DialogDescription>
                This server requires a token. Run <code>gptme-server token</code> on the server and
                paste the token below.
              </DialogDescription>
            </DialogHeader>
            <form
              onSubmit={(event) => {
                event.preventDefault();
                void handleSameOriginToken();
              }}
              className="flex flex-col gap-4"
            >
              <div className="flex flex-col gap-2">
                <Label htmlFor="same-origin-token">Server token</Label>
                <Input
                  id="same-origin-token"
                  type="password"
                  autoComplete="off"
                  autoFocus
                  value={sameOriginToken}
                  onChange={(event) => setSameOriginToken(event.target.value)}
                />
              </div>
              {connectError && (
                <p role="alert" className="text-sm text-destructive">
                  {connectError}
                </p>
              )}
              <DialogFooter>
                <Button type="submit" disabled={isConnecting || !sameOriginToken.trim()}>
                  {isConnecting ? 'Connecting...' : 'Connect'}
                </Button>
              </DialogFooter>
            </form>
          </>
        ) : null}
        {!needsServerToken && step === 'welcome' && (
          <>
            <DialogHeader>
              <DialogTitle className="text-center text-2xl">Welcome to gptme</DialogTitle>
              <DialogDescription className="text-center">
                Your AI assistant for the terminal and beyond. Let&apos;s get you set up.
              </DialogDescription>
            </DialogHeader>
            <div className="flex flex-col items-center gap-4 py-4">
              <div className="flex items-center gap-3 text-sm text-muted-foreground">
                <Terminal className="h-5 w-5" />
                <span>Write code, run commands, manage files</span>
              </div>
              <div className="flex items-center gap-3 text-sm text-muted-foreground">
                <Monitor className="h-5 w-5" />
                <span>Works locally or in the cloud</span>
              </div>
            </div>
            <DialogFooter className="flex-col-reverse gap-2 sm:flex-row sm:justify-center">
              <Button variant="ghost" onClick={closeWizard}>
                Skip for now
              </Button>
              <Button
                onClick={() => setStep('mode')}
                className="gap-2"
                data-testid="setup-wizard-get-started"
              >
                Get started
                <ArrowRight className="h-4 w-4" />
              </Button>
            </DialogFooter>
          </>
        )}

        {!needsServerToken && step === 'mode' && (
          <>
            <DialogHeader>
              <DialogTitle>Choose your setup</DialogTitle>
              <DialogDescription>How would you like to use gptme?</DialogDescription>
            </DialogHeader>
            <div className="flex flex-col gap-3 py-4">
              <button
                onClick={() => setStep('local')}
                disabled={isDeterminingTauriMode}
                className="flex items-start gap-4 rounded-lg border p-4 text-left transition-colors hover:bg-accent"
                data-testid="setup-wizard-local"
              >
                <Monitor className="mt-0.5 h-6 w-6 shrink-0" />
                <div>
                  <div className="font-medium">
                    {isDeterminingTauriMode
                      ? 'Checking environment'
                      : isRemoteOnlyTauri
                        ? 'Remote server'
                        : 'Local'}
                  </div>
                  <div className="text-sm text-muted-foreground">
                    {isDeterminingTauriMode
                      ? 'Checking whether this build manages a local gptme server.'
                      : isRemoteOnlyTauri
                        ? 'Connect to your own gptme-server by URL. No on-device server.'
                        : managesLocalServer
                          ? 'Run gptme on your machine. The server starts automatically.'
                          : 'Run gptme-server on your machine. Bring your own API keys.'}
                  </div>
                </div>
              </button>
              <button
                onClick={() => setStep('cloud')}
                className="flex items-start gap-4 rounded-lg border p-4 text-left transition-colors hover:bg-accent"
              >
                <Cloud className="mt-0.5 h-6 w-6 shrink-0" />
                <div>
                  <div className="font-medium">Cloud</div>
                  <div className="text-sm text-muted-foreground">
                    Connect to gptme.ai for a managed experience. No setup required.
                  </div>
                </div>
              </button>
            </div>
            <DialogFooter>
              <Button variant="ghost" onClick={closeWizard}>
                Skip for now
              </Button>
            </DialogFooter>
          </>
        )}

        {!needsServerToken && step === 'local' && (
          <>
            <DialogHeader>
              <DialogTitle>{isRemoteOnlyTauri ? 'Remote server setup' : 'Local setup'}</DialogTitle>
              <DialogDescription>
                {isDeterminingTauriMode
                  ? 'Checking whether this build manages a local gptme server.'
                  : isRemoteOnlyTauri
                    ? 'Connect this app to your own gptme-server.'
                    : managesLocalServer
                      ? 'The gptme server is managed automatically by the desktop app.'
                      : 'Start the gptme server to get going.'}
              </DialogDescription>
            </DialogHeader>
            <div className="flex flex-col gap-4 py-4">
              {isDeterminingTauriMode ? (
                <p className="text-sm text-muted-foreground">
                  Checking whether this build manages a local gptme server...
                </p>
              ) : isRemoteOnlyTauri ? (
                <div className="flex flex-col gap-3">
                  <p className="text-sm text-muted-foreground">
                    Enter the URL for a remote gptme server. Use Cloud instead if you want the
                    managed <code>gptme.ai</code> sign-in flow.
                  </p>
                  <Input
                    autoComplete="url"
                    placeholder="https://gptme.example.com"
                    value={remoteBaseUrl}
                    onChange={(event) => setRemoteBaseUrl(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !isConnecting) {
                        event.preventDefault();
                        void handleRemoteSetup();
                      }
                    }}
                  />
                  <Input
                    autoComplete="off"
                    placeholder="API token"
                    type="password"
                    value={remoteAuthToken}
                    onChange={(event) => setRemoteAuthToken(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !isConnecting) {
                        event.preventDefault();
                        void handleRemoteSetup();
                      }
                    }}
                  />
                  <p className="text-xs text-muted-foreground">
                    Paste the server's base URL and the token it printed at startup. Leave the token
                    empty only if the server runs with auth disabled.
                  </p>
                </div>
              ) : managesLocalServer ? (
                <div className="flex items-start gap-3 rounded-lg bg-muted p-4">
                  <Check className="mt-0.5 h-5 w-5 shrink-0 text-green-700 dark:text-green-400" />
                  <div className="text-sm">
                    <p className="font-medium">Server starts automatically</p>
                    <p className="mt-1 text-muted-foreground">
                      The desktop app manages the gptme server for you. Just click connect below.
                    </p>
                  </div>
                </div>
              ) : (
                <div className="flex flex-col gap-3">
                  <p className="text-sm text-muted-foreground">
                    Start the server in your terminal:
                  </p>
                  <p className="text-xs text-muted-foreground">Already have gptme installed:</p>
                  <div className="flex items-center gap-2 rounded bg-muted px-3 py-2">
                    <code className="flex-1 break-all font-mono text-sm">{serverCommand}</code>
                    <button
                      onClick={() => copyServerCommand(serverCommand)}
                      className="shrink-0 rounded p-1 hover:bg-muted-foreground/10"
                      aria-label="Copy installed server command"
                      title="Copy command"
                    >
                      <Copy className="h-3.5 w-3.5 text-muted-foreground" />
                    </button>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    First time? Install and start it with one command:
                  </p>
                  <div className="flex items-center gap-2 rounded bg-muted px-3 py-2">
                    <code className="flex-1 break-all font-mono text-sm">{pipxRunCommand}</code>
                    <button
                      onClick={() => copyServerCommand(pipxRunCommand)}
                      className="shrink-0 rounded p-1 hover:bg-muted-foreground/10"
                      aria-label="Copy pipx run server command"
                      title="Copy command"
                    >
                      <Copy className="h-3.5 w-3.5 text-muted-foreground" />
                    </button>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    The <code className="rounded bg-muted px-1">--cors-origin</code> flag lets this
                    page connect to your local server.
                  </p>
                  <Input
                    autoComplete="off"
                    placeholder="Server token from gptme-server logs"
                    type="password"
                    value={remoteAuthToken}
                    onChange={(event) => setRemoteAuthToken(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' && !isConnecting) {
                        event.preventDefault();
                        void handleLocalSetup();
                      }
                    }}
                  />
                  <p className="text-xs text-muted-foreground">
                    The local server requires the bearer token it prints on startup. Paste it here
                    if the UI cannot connect.
                  </p>
                </div>
              )}
              {isConnected && (
                <div className="flex items-center gap-2 text-sm text-green-700 dark:text-green-400">
                  <Check className="h-4 w-4" />
                  Connected to server
                </div>
              )}
              {connectError && (
                <div className="rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive dark:text-red-400">
                  {connectError}
                </div>
              )}
            </div>
            <DialogFooter className="gap-2 sm:gap-0">
              <Button
                variant="outline"
                onClick={() => {
                  setStep('mode');
                  setConnectError(null);
                  setCloudLoginStarted(false);
                }}
              >
                Back
              </Button>
              <Button
                onClick={isRemoteOnlyTauri ? handleRemoteSetup : handleLocalSetup}
                disabled={isConnecting || isDeterminingTauriMode}
              >
                {isDeterminingTauriMode
                  ? 'Checking...'
                  : isConnecting
                    ? 'Connecting...'
                    : isConnected
                      ? 'Continue'
                      : 'Connect'}
              </Button>
            </DialogFooter>
          </>
        )}

        {!needsServerToken && step === 'cloud' && (
          <>
            <DialogHeader>
              <DialogTitle>Cloud setup</DialogTitle>
              <DialogDescription>
                Sign in to gptme.ai for a fully managed experience.
              </DialogDescription>
            </DialogHeader>
            <div className="flex flex-col gap-4 py-4">
              <div className="flex flex-col gap-3">
                <p className="text-sm text-muted-foreground">
                  You&apos;ll be redirected to gptme.ai to sign in. After authentication,
                  you&apos;ll be connected automatically.
                </p>
                {(isExchangingAuthCode || (cloudLoginStarted && !isConnected)) && (
                  <div className="rounded-lg border border-border/70 bg-muted px-3 py-2 text-sm text-muted-foreground">
                    Waiting for sign-in to complete… This window will update automatically once the
                    app connects.
                  </div>
                )}
                {connectError && (
                  <div className="rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive dark:text-red-400">
                    {connectError}
                  </div>
                )}
                {isTauri && (
                  <p className="text-xs text-muted-foreground">
                    The app will handle the login callback via the <code>gptme://</code> deep link.
                  </p>
                )}
              </div>
            </div>
            <DialogFooter className="gap-2 sm:gap-0">
              <Button
                variant="outline"
                onClick={() => {
                  setStep('mode');
                  setCloudLoginStarted(false);
                  clearCloudSignInStarted();
                  setConnectError(null);
                }}
              >
                Back
              </Button>
              <Button onClick={handleCloudLogin} disabled={isExchangingAuthCode} className="gap-2">
                Sign in to gptme.ai
                <ExternalLink className="h-4 w-4" />
              </Button>
            </DialogFooter>
          </>
        )}

        {!needsServerToken && step === 'provider' && (
          <>
            <DialogHeader data-testid="setup-wizard-provider">
              <DialogTitle>Configure a provider</DialogTitle>
              <DialogDescription>
                The server is running, but it does not have an LLM provider yet.
              </DialogDescription>
            </DialogHeader>
            <div className="flex flex-col gap-4 py-4">
              <p className="text-sm text-muted-foreground">
                Choose one of these paths to finish setup:
              </p>
              {canEnterApiKey && (
                <LocalModelSetup
                  baseUrl={connectionConfig.baseUrl}
                  authHeader={api.authHeader}
                  onReady={() => {
                    completeSetup();
                    setStep('complete');
                  }}
                />
              )}
              <div className="rounded-lg border bg-muted/40 p-4 text-sm">
                <p className="font-medium">Use gptme.ai</p>
                <p className="mt-1 text-muted-foreground">
                  Sign in with a cloud account for a managed setup with no local API keys.
                </p>
              </div>
              <div className="rounded-lg border bg-muted/40 p-4 text-sm">
                <p className="font-medium">Bring your own API key</p>
                {canEnterApiKey ? (
                  <div className="mt-3 flex flex-col gap-3">
                    <p className="text-muted-foreground">
                      {canManageApiKeyInApp
                        ? "Paste an API key and we'll save it and restart the server."
                        : 'Paste an API key. It is saved in the config of your gptme server.'}
                    </p>
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="setup-api-key-provider">Provider</Label>
                      <select
                        id="setup-api-key-provider"
                        className="h-9 w-full min-w-0 rounded-md border bg-background px-3 text-sm"
                        value={apiKeyProvider}
                        onChange={(e) => setApiKeyProvider(e.target.value as ApiKeyProvider)}
                        disabled={apiKeySaving}
                      >
                        {API_KEY_PROVIDER_OPTIONS.map((provider) => (
                          <option key={provider.value} value={provider.value}>
                            {provider.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="setup-api-key-model">Default model</Label>
                      <select
                        id="setup-api-key-model"
                        className="h-9 w-full min-w-0 rounded-md border bg-background px-3 text-sm"
                        value={apiKeyModel}
                        onChange={(e) => setApiKeyModel(e.target.value)}
                        disabled={apiKeySaving || modelsLoading || providerModels.length === 0}
                      >
                        {providerModels.length === 0 ? (
                          <option value="">
                            {modelsLoading ? 'Loading models…' : 'No models available'}
                          </option>
                        ) : (
                          providerModels.map((model) => (
                            <option key={model.id} value={model.id}>
                              {model.model}
                            </option>
                          ))
                        )}
                      </select>
                      <p className="text-xs text-muted-foreground">
                        The model gptme uses for new chats.
                      </p>
                      {modelsError && (
                        <p className="text-xs text-destructive">
                          {modelsError} If this keeps failing, save without a model and gptme will
                          fall back to the provider default.
                        </p>
                      )}
                    </div>
                    <div className="flex flex-col gap-2">
                      <Label htmlFor="setup-api-key-input">API key</Label>
                      <Input
                        id="setup-api-key-input"
                        type="password"
                        autoComplete="off"
                        spellCheck={false}
                        placeholder={API_KEY_PROVIDER_METADATA[apiKeyProvider].placeholder}
                        value={apiKey}
                        onChange={(e) => setApiKey(e.target.value)}
                        onKeyDown={(e) => {
                          if (
                            e.key === 'Enter' &&
                            !apiKeySaving &&
                            !providerChecking &&
                            apiKey.trim().length > 0
                          ) {
                            e.preventDefault();
                            void handleSaveApiKey();
                          }
                        }}
                        disabled={apiKeySaving}
                      />
                    </div>
                    <p className="text-xs text-muted-foreground">
                      Supports{' '}
                      {API_KEY_PROVIDER_OPTIONS.map((provider) => provider.label).join(', ')}. Azure
                      OpenAI still needs manual configuration because it also requires deployment
                      settings.
                    </p>
                    {apiKeyError && (
                      <div className="rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive dark:text-red-400">
                        {apiKeyError}
                      </div>
                    )}
                    <Button
                      onClick={() => void handleSaveApiKey()}
                      disabled={apiKeySaving || providerChecking || apiKey.trim().length === 0}
                    >
                      {apiKeySaving
                        ? 'Saving…'
                        : canManageApiKeyInApp
                          ? 'Save and restart server'
                          : 'Save API key'}
                    </Button>
                  </div>
                ) : (
                  <>
                    <p className="mt-1 text-muted-foreground">
                      Set one of these environment variables before launching gptme-server:
                    </p>
                    <div className="mt-3 flex flex-col gap-2">
                      <code className="rounded bg-muted px-3 py-2 font-mono text-sm">
                        ANTHROPIC_API_KEY=sk-ant-...
                      </code>
                      <code className="rounded bg-muted px-3 py-2 font-mono text-sm">
                        OPENAI_API_KEY=sk-...
                      </code>
                    </div>
                  </>
                )}
              </div>
              <p className="text-xs text-muted-foreground">
                Get a key from{' '}
                <a
                  href="https://console.anthropic.com"
                  target="_blank"
                  rel="noreferrer"
                  className="underline underline-offset-2"
                >
                  Anthropic Console
                </a>{' '}
                or{' '}
                <a
                  href="https://platform.openai.com"
                  target="_blank"
                  rel="noreferrer"
                  className="underline underline-offset-2"
                >
                  OpenAI Platform
                </a>
                .{' '}
                {canManageApiKeyInApp
                  ? 'Saving a key restarts the server automatically.'
                  : !canEnterApiKey && 'Then restart the server and check again.'}
              </p>
            </div>
            {canEnterApiKey && (
              <div className="rounded-lg border bg-muted/40 p-4 text-sm">
                <p className="font-medium">Use a subscription</p>
                <p className="mt-1 text-muted-foreground">
                  Sign in with ChatGPT, Grok, or OpenRouter — no API key needed.
                </p>
                <div className="mt-3 flex flex-col gap-3">
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="setup-subscription-provider">Subscription</Label>
                    <select
                      id="setup-subscription-provider"
                      className="h-9 w-full min-w-0 rounded-md border bg-background px-3 text-sm"
                      value={subscriptionProvider}
                      onChange={(e) =>
                        setSubscriptionProvider(e.target.value as SubscriptionProvider)
                      }
                      disabled={subscriptionConnecting}
                    >
                      {SUBSCRIPTION_PROVIDER_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <p className="text-xs text-muted-foreground">
                      {
                        SUBSCRIPTION_PROVIDER_OPTIONS.find((o) => o.value === subscriptionProvider)
                          ?.description
                      }
                    </p>
                  </div>
                  {subscriptionConnecting && subscriptionTaskId && (
                    <div className="flex flex-col gap-2 rounded-lg border border-border/70 bg-muted px-3 py-2 text-sm text-muted-foreground">
                      <div className="flex items-center gap-2">
                        <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
                        Sign in with your browser to complete authentication…
                      </div>
                      {subscriptionOauthUrl && (
                        <a
                          href={subscriptionOauthUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          data-testid="setup-wizard-oauth-url"
                          className="inline-flex items-center gap-1 font-medium text-foreground underline underline-offset-2"
                        >
                          Open sign-in page
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                  )}
                  {subscriptionError && (
                    <div className="rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive dark:text-red-400">
                      {subscriptionError}
                    </div>
                  )}
                  <Button
                    onClick={() => void handleSubscriptionConnect()}
                    disabled={subscriptionConnecting || providerChecking}
                    className="gap-2"
                    data-testid="setup-wizard-subscription-connect"
                  >
                    {subscriptionConnecting ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        {subscriptionCancelling ? 'Cancelling…' : 'Waiting for sign-in…'}
                      </>
                    ) : (
                      <>
                        Connect with subscription
                        <ExternalLink className="h-4 w-4" />
                      </>
                    )}
                  </Button>
                  {subscriptionConnecting && !subscriptionCancelling && (
                    <Button
                      variant="outline"
                      onClick={() => void cancelSubscriptionConnect()}
                      data-testid="setup-wizard-subscription-cancel"
                    >
                      Cancel sign-in
                    </Button>
                  )}
                </div>
              </div>
            )}
            {providerCheckError && (
              <div
                ref={scrollIntoViewOnMount}
                role="alert"
                className="rounded-lg border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive dark:text-red-400"
              >
                {providerCheckError}
              </div>
            )}
            <DialogFooter className="flex-wrap gap-2 sm:gap-x-0">
              <Button
                variant="outline"
                onClick={() => setStep('cloud')}
                disabled={providerChecking}
              >
                Use gptme.ai instead
              </Button>
              <Button
                variant="outline"
                onClick={() => void handleManualProviderCheck()}
                disabled={apiKeySaving || providerChecking}
              >
                {providerChecking ? 'Checking…' : 'I configured a provider'}
              </Button>
              <Button variant="ghost" onClick={closeWizard}>
                Skip for now
              </Button>
            </DialogFooter>
          </>
        )}

        {!needsServerToken && step === 'complete' && (
          <>
            <DialogHeader>
              <DialogTitle className="text-center">You&apos;re all set!</DialogTitle>
              <DialogDescription className="text-center">
                {isConnected
                  ? 'Connected and ready to go. Start a conversation to begin.'
                  : 'You can connect to a server anytime from the connection button.'}
              </DialogDescription>
            </DialogHeader>
            <div className="flex justify-center py-4">
              <div className="flex h-16 w-16 items-center justify-center rounded-full bg-primary/10">
                <Check className="h-8 w-8 text-primary" />
              </div>
            </div>
            <DialogFooter className="sm:justify-center">
              <Button onClick={closeWizard} className="gap-2">
                Start using gptme
                <ArrowRight className="h-4 w-4" />
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
