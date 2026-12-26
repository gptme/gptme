import { usePanelActive } from '@/contexts/PanelActiveContext';
import { useState, useEffect, useRef, useCallback } from 'react';
import { RefreshCw, Monitor, Wifi, WifiOff, ExternalLink } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useApi } from '@/contexts/ApiContext';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import { invokeTauri } from '@/utils/tauri';
import type { FC } from 'react';

// noVNC port used by the computer-use Docker stack (websockify on :6080).
const VNC_PORT = 6080;
const DEFAULT_POLL_INTERVAL_MS = 2000;

/**
 * Build the noVNC URL for a given server base URL.
 *
 * Mounted under ``/preview/`` — never under ``/api/``. Agent-controlled HTML
 * on the API cookie path would inherit gptme-server origin privileges.
 * Same-origin iframe auth uses the ``Path=/preview/`` auth cookie; cloud
 * deployments authenticate at Traefik. Iframes cannot attach a bearer header.
 *
 * noVNC 1.5.0 defaults its WebSocket path to root-relative ``/websockify``.
 * The ``path`` query param points it at the proxied websockify endpoint,
 * including any cloud instance prefix on ``baseUrl``.
 *
 * ``previewPath`` is the ticketed path from the server. The iframe is sandboxed, so
 * without a ticket its scripts and WebSocket get no auth cookie and are refused.
 */
export function buildVncUrl(baseUrl: string, previewPath = `/preview/${VNC_PORT}/`): string {
  const base = baseUrl.replace(/\/+$/, '');
  const previewPrefix = previewPath.replace(/\/+$/, '');
  const pageUrl = `${base}${previewPrefix}/vnc.html`;
  const wsPath = new URL(`${base}${previewPrefix}/websockify`).pathname.replace(/^\//, '');
  const params = new URLSearchParams({
    path: wsPath,
    autoconnect: '1',
    resize: 'scale',
  });
  return `${pageUrl}?${params.toString()}`;
}

/** The noVNC iframe. Asks for a ticket first; an older server has none to give. */
function VncFrame({ baseUrl, authHeader }: { baseUrl: string; authHeader?: string | null }) {
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const open = async () => {
      setSrc(null);
      setError(null);
      try {
        const resp = await fetch(`${baseUrl}/api/v2/preview/${VNC_PORT}/ticket`, {
          method: 'POST',
          headers: authHeader ? { Authorization: authHeader } : undefined,
          signal: controller.signal,
        });
        const noTickets = resp.status === 404 || resp.status === 405;
        if (!resp.ok && !noTickets) throw new Error(`HTTP ${resp.status}`);
        const path = resp.ok ? (await resp.json()).path : undefined;
        if (!controller.signal.aborted) setSrc(buildVncUrl(baseUrl, path));
      } catch (err) {
        if (controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : 'Request failed');
      }
    };
    void open();
    return () => controller.abort();
  }, [baseUrl, authHeader, attempt]);

  if (error) {
    return (
      <div className="p-4 text-center text-sm" role="alert">
        <p className="mb-3 text-muted-foreground">Could not open the VNC viewer: {error}</p>
        <Button variant="outline" size="sm" onClick={() => setAttempt((n) => n + 1)}>
          Try again
        </Button>
      </div>
    );
  }
  if (!src) return <p className="p-2 text-xs text-muted-foreground">Connecting to desktop…</p>;
  return (
    <iframe
      src={src}
      className="h-full w-full rounded-md border-0"
      allow="clipboard-read; clipboard-write"
      sandbox="allow-scripts allow-forms allow-pointer-lock allow-popups allow-popups-to-escape-sandbox"
      title="VNC Viewer"
    />
  );
}

interface BackendStatus {
  screenshot_available: boolean;
  system: string;
  display: string | null;
  backends: Record<string, boolean>;
  macos_permissions?: {
    screen_recording: PermissionState;
    accessibility: PermissionState;
    app: string | null;
  };
}

type Permission = 'screen_recording' | 'accessibility';
type PermissionState = 'allowed' | 'denied' | 'unknown' | 'not_applicable';

const PERMISSION_LABELS: Record<Permission, string> = {
  screen_recording: 'Screen Recording',
  accessibility: 'Accessibility',
};
const PERMISSION_STATES: Record<PermissionState, string> = {
  allowed: 'Allowed',
  denied: 'Permission needed',
  unknown: 'Unknown',
  not_applicable: 'Not applicable',
};

/**
 * Live computer desktop preview panel for issue #216.
 *
 * Polls /api/v2/computer/screenshot for a live screenshot of the desktop —
 * a lightweight alternative to VNC that works without Docker/noVNC.
 * Falls back to a VNC iframe link for Docker-based computer-use deployments.
 */
export const ComputerPreview: FC = () => {
  const { api, connectionConfig } = useApi();
  const { serverStatus } = useTauriServerStatus();
  const baseUrl = connectionConfig.baseUrl.replace(/\/+$/, '');
  const canRequestPermission =
    serverStatus?.manages_local_server === true &&
    Boolean(serverStatus.auth_token) &&
    connectionConfig.authToken === serverStatus.auth_token &&
    ['127.0.0.1', 'localhost', '[::1]'].some(
      (host) => baseUrl === `http://${host}:${serverStatus.port}`
    );
  return (
    <ComputerPreviewPanel
      key={baseUrl}
      baseUrl={baseUrl}
      authHeader={api.authHeader}
      canRequestPermission={canRequestPermission}
    />
  );
};

function ComputerPreviewPanel({
  baseUrl,
  authHeader,
  canRequestPermission,
}: {
  baseUrl: string;
  authHeader?: string | null;
  canRequestPermission: boolean;
}) {
  const [screenshotSrc, setScreenshotSrc] = useState<string | null>(null);
  const [status, setStatus] = useState<BackendStatus | null | undefined>();
  const [error, setError] = useState<string | null>(null);
  const [isPolling, setIsPolling] = useState(true);
  const [isLoading, setIsLoading] = useState(true);
  const [showVnc, setShowVnc] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [previewRequested, setPreviewRequested] = useState(false);
  const [statusRefresh, setStatusRefresh] = useState(0);
  const [screenshotRefresh, setScreenshotRefresh] = useState(0);
  const [requestPending, setRequestPending] = useState<Permission | null>(null);
  const [permissionError, setPermissionError] = useState<string | null>(null);
  const prevSrcRef = useRef<string | null>(null);
  const handledRefresh = useRef(0);
  const permissions = status?.macos_permissions;
  const isNativeMac =
    status?.system === 'Darwin' && permissions?.screen_recording !== 'not_applicable';
  const screenDenied = permissions?.screen_recording === 'denied';
  // Older macOS servers and failed status reads cannot establish permission.
  const panelActive = usePanelActive();
  const needsStart = isNativeMac || status === null;
  const awaitingStart = needsStart && !previewRequested;
  const canCapture = status !== undefined && !screenDenied && !awaitingStart;

  useEffect(() => {
    const controller = new AbortController();
    const refreshStatus = async () => {
      try {
        const headers = authHeader ? { Authorization: authHeader } : undefined;
        const resp = await fetch(`${baseUrl}/api/v2/computer/status`, {
          headers,
          cache: 'no-store',
          signal: controller.signal,
        });
        const data = resp.ok ? await resp.json() : null;
        if (!controller.signal.aborted) setStatus((previous) => data ?? previous ?? null);
      } catch {
        if (!controller.signal.aborted) setStatus((previous) => previous ?? null);
      }
    };
    void refreshStatus();
    return () => controller.abort();
  }, [baseUrl, authHeader, statusRefresh]);

  useEffect(() => {
    const refreshOnFocus = () => setStatusRefresh((version) => version + 1);
    window.addEventListener('focus', refreshOnFocus);
    return () => window.removeEventListener('focus', refreshOnFocus);
  }, []);

  const fetchScreenshot = useCallback(
    async (signal: AbortSignal) => {
      try {
        const headers = authHeader ? { Authorization: authHeader } : undefined;
        const resp = await fetch(`${baseUrl}/api/v2/computer/screenshot?quality=75`, {
          headers,
          cache: 'no-store',
          signal,
        });

        if (!resp.ok) {
          const data = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
          if (!signal.aborted) {
            setError(data.error || `HTTP ${resp.status}`);
            setIsLoading(false);
          }
          return;
        }

        const blob = await resp.blob();
        if (signal.aborted) return;
        const url = URL.createObjectURL(blob);

        // Revoke previous blob URL to prevent memory leak
        if (prevSrcRef.current) {
          URL.revokeObjectURL(prevSrcRef.current);
        }
        prevSrcRef.current = url;

        setScreenshotSrc(url);
        setError(null);
        setIsLoading(false);
        setLastUpdated(new Date());
      } catch (err) {
        if (signal.aborted) return;
        setError(err instanceof Error ? err.message : 'Failed to fetch screenshot');
        setIsLoading(false);
      }
    },
    [baseUrl, authHeader]
  );

  useEffect(() => {
    if (!canCapture || showVnc || !panelActive) return;
    const manuallyRefreshed = handledRefresh.current !== screenshotRefresh;
    handledRefresh.current = screenshotRefresh;
    if (!isPolling && !manuallyRefreshed) return;

    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let firstFetchDone = false;
    const poll = async () => {
      await fetchScreenshot(controller.signal);
      firstFetchDone = true;
      if (isPolling && !controller.signal.aborted) {
        timer = setTimeout(poll, DEFAULT_POLL_INTERVAL_MS);
      }
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
      // An aborted manual refresh never cleared `isLoading`; run it again on the next pass
      // (e.g. when this tab becomes visible again) instead of leaving Refresh disabled.
      if (manuallyRefreshed && !firstFetchDone) handledRefresh.current = screenshotRefresh - 1;
    };
  }, [canCapture, showVnc, panelActive, isPolling, screenshotRefresh, fetchScreenshot]);

  useEffect(
    () => () => {
      if (prevSrcRef.current) URL.revokeObjectURL(prevSrcRef.current);
    },
    []
  );

  useEffect(() => {
    if (!screenDenied || !prevSrcRef.current) return;
    URL.revokeObjectURL(prevSrcRef.current);
    prevSrcRef.current = null;
    setScreenshotSrc(null);
    setLastUpdated(null);
  }, [screenDenied]);

  const handleRefresh = () => {
    setIsLoading(true);
    setStatusRefresh((version) => version + 1);
    setScreenshotRefresh((version) => version + 1);
  };

  const requestPermission = async (permission: Permission) => {
    setRequestPending(permission);
    setPermissionError(null);
    try {
      await invokeTauri('request_computer_permission', { permission });
    } catch {
      setPermissionError(
        `Could not request ${PERMISSION_LABELS[permission]}. Open System Settings on the Mac.`
      );
    } finally {
      setRequestPending(null);
      setStatusRefresh((version) => version + 1);
    }
  };

  if (showVnc) {
    return (
      <div className="flex h-full flex-col">
        <div className="flex items-center gap-2 border-b p-2">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setShowVnc(false)}
            title="Back to screenshot view"
          >
            <Monitor className="h-4 w-4" />
            <span className="ml-1 text-xs">Screenshot</span>
          </Button>
          <span className="text-xs text-muted-foreground">VNC mode (requires Docker)</span>
        </div>
        <VncFrame baseUrl={baseUrl} authHeader={authHeader} />
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      {/* Toolbar */}
      <div className="flex items-center gap-1 border-b p-2">
        <Button
          variant="ghost"
          size="sm"
          onClick={handleRefresh}
          disabled={!canCapture || isLoading}
          title="Refresh screenshot"
        >
          <RefreshCw className={`h-4 w-4 ${isLoading ? 'animate-spin' : ''}`} />
        </Button>
        <Button
          variant="ghost"
          size="sm"
          onClick={() => {
            if (isPolling) setIsLoading(false);
            setIsPolling(!isPolling);
          }}
          disabled={!canCapture}
          title={isPolling ? 'Pause live view' : 'Resume live view'}
        >
          {isPolling && canCapture ? (
            <Wifi className="h-4 w-4 text-green-700 dark:text-green-400" />
          ) : (
            <WifiOff className="h-4 w-4 text-muted-foreground" />
          )}
        </Button>
        <div className="flex-1" />
        {lastUpdated && (
          <span className="text-xs text-muted-foreground">{lastUpdated.toLocaleTimeString()}</span>
        )}
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setShowVnc(true)}
          title="Switch to VNC viewer (requires Docker computer-use service)"
        >
          <ExternalLink className="h-4 w-4" />
          <span className="ml-1 text-xs">VNC</span>
        </Button>
      </div>

      {/* Status bar */}
      {status && (
        <div className="flex flex-wrap gap-2 bg-muted/30 px-2 py-1 text-xs text-muted-foreground">
          <span>{status.system}</span>
          {status.display && <span>DISPLAY={status.display}</span>}
          {status.system === 'Darwin' && <span>Installed tools</span>}
          {Object.entries(status.backends)
            .filter(([, available]) => available)
            .map(([name]) => (
              <span
                key={name}
                className={
                  status.system === 'Darwin'
                    ? 'rounded bg-muted px-1 text-foreground'
                    : 'rounded bg-green-100 px-1 text-green-700 dark:bg-green-900/20 dark:text-green-400'
                }
              >
                {name}
              </span>
            ))}
        </div>
      )}

      {status?.system === 'Darwin' && (
        <div className="space-y-2 border-b px-3 py-2 text-xs">
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1" aria-live="polite">
            {(Object.keys(PERMISSION_LABELS) as Permission[]).map((permission) => (
              <div key={permission} className="contents">
                <dt>{PERMISSION_LABELS[permission]}</dt>
                <dd className="font-medium">
                  {PERMISSION_STATES[permissions?.[permission] ?? 'unknown']}
                </dd>
              </div>
            ))}
          </dl>
          {isNativeMac && (
            <>
              {(permissions?.screen_recording !== 'allowed' ||
                permissions?.accessibility !== 'allowed') && (
                <p className="text-muted-foreground">
                  On the Mac running gptme-server, open System Settings → Privacy &amp; Security.
                  Enable the relevant permission for{' '}
                  {permissions?.app ?? 'the app that launched gptme-server (such as Terminal)'}.
                  Quit and reopen that app if macOS asks you to.
                </p>
              )}
              <p className="text-muted-foreground">
                Screen Recording lets you view the desktop. Accessibility applies to gptme-server
                control. Click and app automation tools may have their own permissions.
              </p>
              <div className="flex flex-wrap gap-1">
                {canRequestPermission &&
                  permissions &&
                  (Object.keys(PERMISSION_LABELS) as Permission[])
                    .filter((permission) => permissions[permission] !== 'allowed')
                    .map((permission) => (
                      <Button
                        key={permission}
                        variant="outline"
                        size="xs"
                        disabled={requestPending !== null}
                        onClick={() => void requestPermission(permission)}
                      >
                        {requestPending === permission
                          ? 'Requesting…'
                          : `Request ${PERMISSION_LABELS[permission]}`}
                      </Button>
                    ))}
                <Button
                  variant="ghost"
                  size="xs"
                  onClick={() => setStatusRefresh((version) => version + 1)}
                >
                  Check permissions
                </Button>
              </div>
              {permissionError && <p role="alert">{permissionError}</p>}
            </>
          )}
        </div>
      )}

      {/* Main content */}
      <div className="relative flex flex-1 items-center justify-center overflow-auto bg-black/5 p-2">
        {screenDenied ? (
          <p className="text-center text-sm text-muted-foreground">
            Enable Screen Recording to start the desktop preview.
          </p>
        ) : awaitingStart ? (
          <div className="text-center text-sm">
            <p className="mb-3 text-muted-foreground">
              Live preview captures the server’s desktop about every two seconds while this pane is
              open.
            </p>
            <Button size="sm" onClick={() => setPreviewRequested(true)}>
              Start live preview
            </Button>
          </div>
        ) : error ? (
          <div className="text-center text-sm">
            <WifiOff className="mx-auto mb-2 h-8 w-8 text-muted-foreground" />
            <p className="mb-2 text-muted-foreground">{error}</p>
            <p className="mb-3 text-xs text-muted-foreground">
              Start gptme-server on a machine with a desktop and{' '}
              <code className="rounded bg-muted px-1">--tools +computer</code>
            </p>
            <Button variant="outline" size="sm" onClick={() => setShowVnc(true)}>
              <ExternalLink className="mr-1 h-3 w-3" />
              Try VNC viewer
            </Button>
          </div>
        ) : isLoading ? (
          <div className="text-center text-sm">
            <Monitor className="mx-auto mb-2 h-8 w-8 animate-pulse text-muted-foreground" />
            <p className="text-xs text-muted-foreground">Connecting to desktop…</p>
          </div>
        ) : screenshotSrc ? (
          <img
            src={screenshotSrc}
            alt="Desktop screenshot"
            className="max-h-full max-w-full rounded object-contain shadow-sm"
            style={{ imageRendering: 'pixelated' }}
          />
        ) : null}
      </div>
    </div>
  );
}
