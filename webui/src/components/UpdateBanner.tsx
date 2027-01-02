import { useEffect, useRef, useState, type FC } from 'react';
import { use$ } from '@legendapp/state/react';
import { Button } from '@/components/ui/button';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import { conversations$ } from '@/stores/conversations';
import { serverRegistry$ } from '@/stores/servers';
import { isAppServerUrl } from '@/utils/localServer';
import { isTurnRunning } from '@/utils/turnState';
import { invokeTauri, isTauriAndroid, isTauriEnvironment, listenTauri } from '@/utils/tauri';

export interface UpdateInfo {
  version: string;
  current_version: string;
  notes: string;
}

export interface UpdateStatusResponse {
  current_version: string;
  available: UpdateInfo | null;
  ready_version: string | null;
  /** A download or install runs; a reloaded page shows it, not the Update button. */
  installing?: boolean;
  progress?: UpdateProgressPayload | null;
}

interface UpdateProgressPayload {
  downloaded: number;
  total: number | null;
}

/** How long nothing may run before "When I'm done" restarts the app. */
const IDLE_BEFORE_RESTART_MS = 2000;

const RELEASES_URL = 'https://github.com/gptme/gptme/releases/latest';

export const UpdateBanner: FC = () => {
  const isDesktopTauri = isTauriEnvironment() && !isTauriAndroid();
  const [available, setAvailable] = useState<UpdateInfo | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [progress, setProgress] = useState<UpdateProgressPayload | null>(null);
  const [readyVersion, setReadyVersion] = useState<string | null>(null);
  const [restartWhenDone, setRestartWhenDone] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState(false);
  // Includes local install commands, which may not have emitted progress yet.
  const installRevision = useRef(0);

  // A turn that waits for an approval or an answer isn't done either: a restart
  // would end it just when it asks.
  const anyWorkOpen = use$(() => {
    for (const conv of conversations$.get().values()) {
      const waits =
        !!conv.pendingTool || !!conv.pendingElicitation || !!conv.announcedTools?.length;
      if (waits || isTurnRunning(conv)) return true;
    }
    return false;
  });

  // Closing the app stops only what runs on its own server; a chat on another
  // server goes on there. Not known yet counts as its own.
  const { managesLocalServer, serverStatus } = useTauriServerStatus();
  const ownWorkRunning = use$(() => {
    if (managesLocalServer === false) return false;
    const { servers, activeServerId } = serverRegistry$.get();
    for (const conv of conversations$.get().values()) {
      if (!isTurnRunning(conv)) continue;
      const server = servers.find((s) => s.id === (conv.serverId ?? activeServerId));
      if (!server || !serverStatus || isAppServerUrl(server.baseUrl, serverStatus.port)) {
        return true;
      }
    }
    return false;
  });

  // Sync active-work state to Rust so closing the window can ask before stopping it.
  useEffect(() => {
    if (!isDesktopTauri) return;
    void invokeTauri('set_work_running', { running: ownWorkRunning }).catch(() => {});
  }, [isDesktopTauri, ownWorkRunning]);

  const restart = async () => {
    try {
      await invokeTauri('restart_app');
    } catch (err) {
      setRestartWhenDone(false);
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  // If the user chose "When I'm done", restart automatically once work finishes.
  useEffect(() => {
    if (!isDesktopTauri || !restartWhenDone || !readyVersion) return;
    if (anyWorkOpen) return;
    // A queued message starts its turn right after the last one ended.
    const timer = setTimeout(() => void restart(), IDLE_BEFORE_RESTART_MS);
    return () => clearTimeout(timer);
  }, [isDesktopTauri, restartWhenDone, readyVersion, anyWorkOpen]);

  // Fetch initial update status and subscribe to Rust updater events.
  useEffect(() => {
    if (!isDesktopTauri) return;
    let active = true;
    const unlisteners: Array<() => void> = [];
    // What the events said while the status was on its way. They are newer
    // than the status or arrive again after it, so they win over it.
    const heard = { offer: false };

    void Promise.all([
      listenTauri<UpdateInfo>('gptme-update-available', (info) => {
        if (!active) return;
        heard.offer = true;
        setAvailable(info);
        setDismissed(false);
        setError(null);
      }),
      listenTauri<null>('gptme-update-withdrawn', () => {
        if (!active) return;
        heard.offer = true;
        setAvailable(null);
      }),
      listenTauri<UpdateProgressPayload>('gptme-update-progress', (p) => {
        if (!active) return;
        // Also a download that another page (this one before a reload) started.
        installRevision.current++;
        setDownloading(true);
        setProgress(p);
        // A retry is running: the failure before it is over.
        setError(null);
      }),
      listenTauri<string>('gptme-update-failed', (message) => {
        if (!active) return;
        installRevision.current++;
        setDownloading(false);
        setError(message);
        setDismissed(false);
      }),
      listenTauri<string>('gptme-update-ready', (version) => {
        if (!active) return;
        heard.offer = true;
        installRevision.current++;
        setDownloading(false);
        setError(null);
        setReadyVersion(version);
        // "Check for updates" sends it again after the panel was closed.
        setDismissed(false);
      }),
    ]).then((fns) => {
      if (!active) {
        fns.forEach((fn) => fn());
        return;
      }
      unlisteners.push(...fns);
      // Read the status only now: an event sent before the listeners were
      // there is lost, and the check at the start runs only once. Events
      // heard during registration precede this snapshot, so only events from
      // now on may override it, including its false/null values.
      heard.offer = false;
      const snapshotInstallRevision = installRevision.current;
      return invokeTauri<UpdateStatusResponse>('get_update_status')
        .then((status) => {
          if (!active) return;
          if (!heard.offer) {
            setReadyVersion(status.ready_version);
            setAvailable(status.available);
          }
          if (installRevision.current === snapshotInstallRevision) {
            if (status.ready_version || status.installing) setError(null);
            setDownloading(!!status.installing);
            setProgress(
              status.installing ? (status.progress ?? { downloaded: 0, total: null }) : null
            );
          }
        })
        .catch(() => {});
    });

    return () => {
      active = false;
      unlisteners.forEach((fn) => fn());
    };
  }, [isDesktopTauri]);

  if (!isDesktopTauri || dismissed) return null;
  if (!available && !downloading && !readyVersion && !error) return null;

  const handleInstall = async () => {
    installRevision.current++;
    setError(null);
    setDownloading(true);
    setProgress({ downloaded: 0, total: null });
    try {
      await invokeTauri('install_update');
    } catch (err) {
      setDownloading(false);
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const pct =
    progress && progress.total && progress.total > 0
      ? Math.min(100, Math.round((progress.downloaded / progress.total) * 100))
      : null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed right-3 top-14 z-40 max-w-md rounded-md border bg-background p-3 text-sm shadow-md"
    >
      {error ? (
        <div className="space-y-2">
          <p className="font-medium text-destructive">Update failed</p>
          <p className="text-xs text-muted-foreground">{error}</p>
          <div className="flex items-center gap-2">
            <a
              href={RELEASES_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs underline"
            >
              Download page
            </a>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                // After a failed restart the update is still there to be installed.
                setError(null);
                if (!readyVersion) setDismissed(true);
              }}
            >
              Dismiss
            </Button>
          </div>
        </div>
      ) : readyVersion ? (
        <div className="space-y-2">
          <p className="font-medium">
            {restartWhenDone
              ? `gptme v${readyVersion} will restart when your current work finishes.`
              : `gptme v${readyVersion} is ready. It starts with the next restart.`}
          </p>
          {ownWorkRunning && !restartWhenDone && (
            <p className="text-xs text-muted-foreground">
              Something is still running. Restarting now stops it.
            </p>
          )}
          <div className="flex items-center gap-2">
            <Button size="sm" onClick={() => void restart()}>
              Restart now
            </Button>
            {!restartWhenDone && (
              <Button
                size="sm"
                variant="outline"
                onClick={() => {
                  if (anyWorkOpen) {
                    setRestartWhenDone(true);
                  } else {
                    setDismissed(true);
                  }
                }}
              >
                When I&apos;m done
              </Button>
            )}
          </div>
        </div>
      ) : downloading ? (
        <div className="space-y-2">
          <p className="font-medium">
            Downloading gptme v{available?.version}
            {pct === 100 ? ': installing…' : pct !== null ? ` (${pct}%)` : '…'}
          </p>
          <div
            role="progressbar"
            aria-label="Download progress"
            aria-valuenow={pct ?? undefined}
            aria-valuemin={0}
            aria-valuemax={100}
            className="h-2 w-full overflow-hidden rounded bg-muted"
          >
            <div
              className="h-full bg-primary transition-all"
              style={{ width: pct !== null ? `${pct}%` : '40%' }}
            />
          </div>
        </div>
      ) : available ? (
        <div className="space-y-2">
          <p className="font-medium">gptme v{available.version} is available</p>
          {available.notes && <p className="text-xs text-muted-foreground">{available.notes}</p>}
          <div className="flex items-center gap-2">
            <Button size="sm" onClick={() => void handleInstall()}>
              Update
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setDismissed(true)}>
              Later
            </Button>
          </div>
        </div>
      ) : null}
    </div>
  );
};
