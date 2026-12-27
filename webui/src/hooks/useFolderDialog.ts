import { useApi } from '@/contexts/ApiContext';
import { useTauriServerStatus } from '@/hooks/useTauriServerStatus';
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
  const ownServer = [
    `http://127.0.0.1:${serverStatus.port}`,
    `http://localhost:${serverStatus.port}`,
  ];
  if (!ownServer.includes(connectionConfig.baseUrl.replace(/\/+$/, ''))) return undefined;
  return () =>
    invokeTauri<string | null>('plugin:dialog|open', {
      options: { directory: true, title: 'Choose a folder for this chat' },
    });
}
