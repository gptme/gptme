import { useEffect, useState, type FC } from 'react';
import { ExternalLink, RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Separator } from '@/components/ui/separator';
import { invokeTauri, isTauriAndroid, isTauriEnvironment } from '@/utils/tauri';

interface UpdateCheckResponse {
  available: boolean;
  ready: boolean;
  current_version: string;
  version: string | null;
  notes: string | null;
  unsupported_reason: string | null;
}

interface AboutSettingsProps {
  serverVersion: string | null;
  onRerunSetup: () => void;
  onResetSettings: () => void;
}

const RELEASES_URL = 'https://github.com/gptme/gptme/releases/latest';

export const AboutSettings: FC<AboutSettingsProps> = ({
  serverVersion,
  onRerunSetup,
  onResetSettings,
}) => {
  const isTauri = isTauriEnvironment();
  const isAndroid = isTauriAndroid();
  const [appVersion, setAppVersion] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [checkMessage, setCheckMessage] = useState<string | null>(null);
  const [checkError, setCheckError] = useState<string | null>(null);

  useEffect(() => {
    if (!isTauri) return;
    void invokeTauri<string>('get_app_version')
      .then((v) => setAppVersion(v))
      .catch(() => {});
  }, [isTauri]);

  const handleCheckForUpdates = async () => {
    setChecking(true);
    setCheckMessage(null);
    setCheckError(null);
    try {
      const res = await invokeTauri<UpdateCheckResponse>('check_for_update');
      if (res.ready && res.version) {
        setCheckMessage(`v${res.version} is ready. It starts with the next restart.`);
      } else if (res.available && res.version) {
        setCheckMessage(`Update available: v${res.version}`);
      } else {
        setCheckMessage(`You are up to date (v${res.current_version}).`);
      }
    } catch (err) {
      setCheckError(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h3 className="mb-1 text-lg font-medium">About</h3>
        <p className="mb-4 text-sm text-muted-foreground">
          Information about gptme and this web interface
        </p>
      </div>

      <div className="space-y-4">
        {(appVersion || serverVersion) && (
          <div className="space-y-1">
            <h4 className="text-sm font-medium">Version</h4>
            {appVersion && (
              <p className="font-mono text-sm text-muted-foreground">App v{appVersion}</p>
            )}
            {serverVersion && (
              <p className="font-mono text-sm text-muted-foreground">gptme {serverVersion}</p>
            )}
          </div>
        )}

        {isTauri && (
          <div className="space-y-2">
            <h4 className="text-sm font-medium">Updates</h4>
            {isAndroid ? (
              <p className="text-xs text-muted-foreground">
                Android builds do not update automatically.{' '}
                <a
                  href={RELEASES_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center underline"
                >
                  Download newer releases
                  <ExternalLink className="ml-1 h-3 w-3" />
                </a>
              </p>
            ) : (
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <p className="text-xs text-muted-foreground">
                    Check GitHub Releases for a newer version of the desktop app
                  </p>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={checking}
                    onClick={() => void handleCheckForUpdates()}
                  >
                    <RefreshCw className={`mr-2 h-3 w-3 ${checking ? 'animate-spin' : ''}`} />
                    {checking ? 'Checking…' : 'Check for updates'}
                  </Button>
                </div>
                {checkMessage && <p className="text-xs text-muted-foreground">{checkMessage}</p>}
                {checkError && <p className="text-xs text-destructive">{checkError}</p>}
              </div>
            )}
          </div>
        )}

        <div className="space-y-3">
          <h4 className="text-sm font-medium">Related Projects</h4>
          <div className="flex flex-col space-y-2">
            <a
              href="https://github.com/gptme/gptme"
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-center text-sm text-muted-foreground transition-colors hover:text-foreground"
            >
              <ExternalLink className="mr-2 h-3 w-3" />
              gptme - AI agent framework
            </a>
            <a
              href="https://github.com/gptme/gptme/tree/master/webui"
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-center text-sm text-muted-foreground transition-colors hover:text-foreground"
            >
              <ExternalLink className="mr-2 h-3 w-3" />
              gptme-webui - Web interface
            </a>
          </div>
        </div>

        <Separator />

        <div className="space-y-2">
          <h4 className="text-sm font-medium">Setup Wizard</h4>
          <div className="flex items-center justify-between">
            <p className="text-xs text-muted-foreground">
              Re-run the setup wizard to change server or sign in to gptme.ai
            </p>
            <Button variant="outline" size="sm" onClick={onRerunSetup}>
              Re-run Setup
            </Button>
          </div>
        </div>

        <Separator />

        <div className="space-y-2">
          <h4 className="text-sm font-medium">Reset Settings</h4>
          <div className="flex items-center justify-between">
            <p className="text-xs text-muted-foreground">
              Restore all settings to their default values
            </p>
            <Button variant="outline" size="sm" onClick={onResetSettings}>
              Reset Settings
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
};
