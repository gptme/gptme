import { useApi } from '@/contexts/ApiContext';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
import { isAppServerUrl } from '@/utils/localServer';
import { invokeTauri } from '@/utils/tauri';

/**
 * Opens the system's folder dialog; resolves to null when the user cancels.
 * Undefined unless the chat runs on the desktop app's own server: only there is
 * a folder on this computer also a folder the server can work in.
 */
export function useFolderDialog(): (() => Promise<string | null>) | undefined {
  const { connectionConfig } = useApi();
  const { managesLocalServer, serverStatus } = useTauriServerStatus();
  if (!managesLocalServer || !serverStatus) return undefined;
  if (!isAppServerUrl(connectionConfig.baseUrl, serverStatus.port)) return undefined;
  return () =>
    invokeTauri<string | null>('plugin:dialog|open', {
      options: { directory: true, title: 'Choose a folder for this chat' },
    });
}
