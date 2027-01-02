import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { formatUnknownError, messageFromApiErrorBody } from '@/utils/errors';

type LocalServer = { name: string; display_name: string; models: string[] };
type Choice = { provider: string; model: string };

interface Props {
  baseUrl: string;
  authHeader: string | null;
  /** The model is saved and the server uses it. */
  onReady: () => void;
}

/** Offers the models of Ollama or LM Studio when one runs next to the server. */
export function LocalModelSetup({ baseUrl, authHeader, onReady }: Props) {
  const [servers, setServers] = useState<LocalServer[]>([]);
  const [selected, setSelected] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Its window is too small for gptme: the user may still insist.
  const [tooSmall, setTooSmall] = useState(false);

  // Aborted once the connection changes: an answer for the old server must not count.
  const connection = useRef(new AbortController());

  const url = `${baseUrl}/api/v2/user/local-models`;

  useEffect(() => {
    const controller = new AbortController();
    connection.current = controller;
    setServers([]);
    // What the old server said about its model doesn't apply to the new one.
    setError(null);
    setTooSmall(false);
    void (async () => {
      try {
        const resp = await fetch(url, {
          headers: authHeader ? { Authorization: authHeader } : {},
          signal: controller.signal,
        });
        if (!resp.ok) return;
        const data = (await resp.json()) as { servers?: LocalServer[] };
        if (!controller.signal.aborted) setServers(data.servers ?? []);
      } catch {
        // An older server, or none: the other ways to connect are still there.
      }
    })();
    return () => controller.abort();
  }, [authHeader, url]);

  const choices: (Choice & { label: string })[] = servers.flatMap((server) =>
    server.models.map((model) => ({
      provider: server.name,
      model,
      label: servers.length > 1 ? `${model} (${server.display_name})` : model,
    }))
  );
  if (choices.length === 0) return null;

  const keyOf = (choice: Choice) => `${choice.provider}/${choice.model}`;
  const current = choices.find((choice) => keyOf(choice) === selected) ?? choices[0];

  const save = async (allowSmallContext = false) => {
    const { signal } = connection.current;
    setSaving(true);
    setError(null);
    setTooSmall(false);
    try {
      const resp = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authHeader ? { Authorization: authHeader } : {}),
        },
        body: JSON.stringify({
          provider: current.provider,
          model: current.model,
          ...(allowSmallContext ? { allow_small_context: true } : {}),
        }),
      });
      const data: unknown = await resp.json().catch(() => null);
      if (signal.aborted) return;
      if (!resp.ok) {
        if ((data as { code?: string } | null)?.code === 'context_too_small') setTooSmall(true);
        throw new Error(messageFromApiErrorBody(data, `Failed to save (${resp.status})`));
      }
      if ((data as { restart_required?: boolean } | null)?.restart_required) {
        setError('The model is saved. Restart the gptme server to use it.');
        return;
      }
      onReady();
    } catch (err) {
      if (!signal.aborted) setError(formatUnknownError(err, 'Failed to save the model'));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="rounded-lg border bg-muted/40 p-4 text-sm" data-testid="local-model-setup">
      <p className="font-medium">Use a model on this computer</p>
      <p className="mt-1 text-muted-foreground">
        {servers.map((server) => server.display_name).join(' and ')}{' '}
        {servers.length > 1 ? 'are' : 'is'} running here. You need no API key or account.
      </p>
      <div className="mt-3 flex flex-col gap-2">
        <Label htmlFor="setup-local-model">Model</Label>
        <select
          id="setup-local-model"
          className="h-9 w-full min-w-0 rounded-md border bg-background px-3 text-sm"
          value={keyOf(current)}
          onChange={(e) => {
            setSelected(e.target.value);
            setTooSmall(false);
          }}
          disabled={saving}
        >
          {choices.map((choice) => (
            <option key={keyOf(choice)} value={keyOf(choice)}>
              {choice.label}
            </option>
          ))}
        </select>
        {error && (
          <p role="alert" className="text-sm text-destructive dark:text-red-400">
            {error}
          </p>
        )}
        <Button onClick={() => void save()} disabled={saving}>
          {saving ? 'Loading the model...' : tooSmall ? 'Try again' : 'Use this model'}
        </Button>
        {tooSmall && (
          <Button variant="outline" onClick={() => void save(true)} disabled={saving}>
            Use it anyway
          </Button>
        )}
      </div>
    </div>
  );
}
