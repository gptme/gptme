import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Checkbox } from '@/components/ui/checkbox';
import { toast } from 'sonner';

type Source = 'registry' | 'url';

interface PlanInput {
  key: string;
  label: string;
  description: string;
  secret: boolean;
  required: boolean;
}

interface Preview {
  name: string;
  preview_id: string | null;
  plan: {
    kind: 'url' | 'command';
    target: string;
    headers: Record<string, string>;
    env: Record<string, string>;
  } | null;
  inputs: PlanInput[];
  missing: string[];
  enable_needs_confirmation: boolean;
  warnings: string[];
}

interface AddMcpServerProps {
  baseUrl: string;
  authHeader: string | null;
  /** Unsaved edits in the editor would overwrite the added server on save. */
  disabled?: boolean;
  onAdded: () => void;
  onBusyChange?: (busy: boolean) => void;
}

/**
 * Add a server from the MCP registry or by URL, like `gptme-util mcp add`.
 *
 * The server shows what will run before anything is written; typed values are
 * stored in credentials.toml on the server, never in config.toml.
 */
export function AddMcpServer({
  baseUrl,
  authHeader,
  disabled,
  onAdded,
  onBusyChange,
}: AddMcpServerProps) {
  const [source, setSource] = useState<Source>('registry');
  const [target, setTarget] = useState('');
  const [headers, setHeaders] = useState('');
  const [name, setName] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [enable, setEnable] = useState(false);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const reset = () => {
    setPreview(null);
    setValues({});
    setEnable(false);
    setError(null);
  };

  const post = async (path: string, body?: unknown) => {
    const response = await fetch(`${baseUrl}/api/v2/user/config/mcp/servers${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(authHeader ? { Authorization: authHeader } : {}),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    return { status: response.status, ok: response.ok, data: await response.json() };
  };

  const request = (confirm: boolean) => ({
    ...(source === 'registry' ? { registry_id: target.trim() } : { url: target.trim() }),
    ...(source === 'url'
      ? {
          headers: headers
            .split(',')
            .map((h) => h.trim())
            .filter(Boolean),
        }
      : {}),
    ...(name.trim() ? { name: name.trim() } : {}),
    values,
    ...(confirm ? { confirm: true, enable, preview_id: preview?.preview_id } : {}),
  });

  const showPreview = async () => {
    setBusy(true);
    setError(null);
    try {
      const { ok, data } = await post('', request(false));
      if (!ok) throw new Error(data.error || 'Failed to prepare the server');
      setPreview(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to prepare the server');
    } finally {
      setBusy(false);
    }
  };

  const add = async () => {
    setBusy(true);
    onBusyChange?.(true);
    setError(null);
    let added = false;
    try {
      const { ok, data } = await post('', request(true));
      if (!ok) {
        if (data.status === 'preview') setPreview(data);
        throw new Error(data.error || 'Failed to add the server');
      }
      added = true;
      onAdded();
      setTarget('');
      setHeaders('');
      setName('');
      reset();
      if (!data.mcp_enabled) {
        toast.success(`Added ${data.name}. MCP is disabled, so it was not started.`);
        return;
      }
      const test = await post(`/${encodeURIComponent(data.name)}/test`);
      if (test.data.ok) {
        toast.success(
          `Added ${data.name}: connected, ${test.data.tools.length} tool(s). ` +
            'Restart running sessions to use it.'
        );
      } else {
        // The reason can be long, and a toast is gone after a few seconds.
        toast.error(`Added ${data.name}, but connecting failed.`);
        setError(
          `Added ${data.name}, but connecting failed: ${String(test.data.error).replace(/\.$/, '')}. ` +
            'It stays configured. To change its URL or key, remove it below and add it again.'
        );
      }
    } catch (err) {
      // A lost response can follow a committed add. Reload before allowing
      // the editor to save a server list that may now be stale.
      if (!added) onAdded();
      setError(err instanceof Error ? err.message : 'Failed to add the server');
    } finally {
      setBusy(false);
      onBusyChange?.(false);
    }
  };

  const changeSource = (next: Source) => {
    setSource(next);
    reset();
  };

  return (
    <section className="space-y-3 rounded-md border p-4" aria-label="Add MCP server">
      <h4 className="text-sm font-medium">Add a server</h4>
      {disabled && (
        <p className="text-sm text-muted-foreground">
          Save or discard your changes below before adding a server.
        </p>
      )}
      <fieldset disabled={busy || disabled} className="space-y-3">
        <div className="flex gap-2">
          <Button
            type="button"
            size="sm"
            variant={source === 'registry' ? 'default' : 'outline'}
            onClick={() => changeSource('registry')}
          >
            From registry
          </Button>
          <Button
            type="button"
            size="sm"
            variant={source === 'url' ? 'default' : 'outline'}
            onClick={() => changeSource('url')}
          >
            By URL
          </Button>
        </div>
        <div className="space-y-1">
          <Label htmlFor="mcp-add-target">
            {source === 'registry' ? 'Registry ID' : 'Server URL'}
          </Label>
          <Input
            id="mcp-add-target"
            value={target}
            placeholder={
              source === 'registry' ? 'e.g. dev.served/sqlite' : 'https://example.com/mcp'
            }
            onChange={(e) => {
              setTarget(e.target.value);
              reset();
            }}
          />
          {source === 'registry' && (
            <p className="text-xs text-muted-foreground">
              The exact ID, as shown by <code>gptme-util mcp search</code>.
            </p>
          )}
        </div>
        {source === 'url' && (
          <div className="space-y-1">
            <Label htmlFor="mcp-add-headers">Headers to ask for (optional)</Label>
            <Input
              id="mcp-add-headers"
              value={headers}
              placeholder="Authorization, X-Api-Key"
              onChange={(e) => {
                setHeaders(e.target.value);
                reset();
              }}
            />
          </div>
        )}
        <div className="space-y-1">
          <Label htmlFor="mcp-add-name">Name (optional)</Label>
          <Input
            id="mcp-add-name"
            value={name}
            placeholder="derived from the ID or URL"
            onChange={(e) => {
              setName(e.target.value);
              reset();
            }}
          />
        </div>

        {preview && (
          <div className="space-y-3 rounded-md bg-muted/50 p-3 text-sm">
            {preview.plan ? (
              <>
                <p>
                  {preview.plan.kind === 'url' ? 'Connects to' : 'Runs'}{' '}
                  <code className="break-all">{preview.plan.target}</code> as{' '}
                  <strong>{preview.name}</strong>
                </p>
                {[
                  ...Object.entries(preview.plan.headers).map(([k, v]) => `Header: ${k}=${v}`),
                  ...Object.entries(preview.plan.env).map(([k, v]) => `Env: ${k}=${v}`),
                ].map((line) => (
                  <p key={line} className="text-xs text-muted-foreground">
                    <code>{line}</code>
                  </p>
                ))}
              </>
            ) : (
              <p>Fill in the URL variables, then continue.</p>
            )}
            {preview.warnings.map((warning) => (
              <p key={warning} className="text-xs text-amber-600">
                ⚠️ {warning}
              </p>
            ))}
            {preview.inputs.map((input) => (
              <div key={input.key} className="space-y-1">
                <Label htmlFor={`mcp-add-input-${input.key}`}>
                  {input.label}
                  {!input.required && ' (optional)'}
                </Label>
                <Input
                  id={`mcp-add-input-${input.key}`}
                  type={input.secret ? 'password' : 'text'}
                  autoComplete="off"
                  value={values[input.key] ?? ''}
                  onChange={(e) => setValues({ ...values, [input.key]: e.target.value })}
                />
                {input.description && (
                  <p className="text-xs text-muted-foreground">{input.description}</p>
                )}
              </div>
            ))}
            {preview.inputs.some((input) => input.secret) && (
              <p className="text-xs text-muted-foreground">
                Secret values are stored in credentials.toml, not in config.toml.
              </p>
            )}
            {preview.enable_needs_confirmation && (
              <div className="flex items-center gap-2">
                <Checkbox
                  id="mcp-add-enable"
                  checked={enable}
                  onCheckedChange={(checked) => setEnable(checked === true)}
                />
                <Label htmlFor="mcp-add-enable" className="font-normal">
                  MCP is disabled. Enable it globally? Your other servers start too.
                </Label>
              </div>
            )}
          </div>
        )}

        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
        <div className="flex gap-2">
          {preview?.plan ? (
            <Button type="button" onClick={add} disabled={busy || disabled}>
              {busy ? 'Adding…' : 'Add and test'}
            </Button>
          ) : (
            <Button
              type="button"
              onClick={showPreview}
              disabled={busy || disabled || !target.trim()}
            >
              {busy ? 'Checking…' : preview ? 'Continue' : 'Preview'}
            </Button>
          )}
          {preview && (
            <Button type="button" variant="outline" onClick={reset} disabled={busy}>
              Cancel
            </Button>
          )}
        </div>
      </fieldset>
    </section>
  );
}
