import { usePanelActive } from '@/contexts/PanelActiveContext';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Box, Cpu, Loader2, RefreshCw, Search } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import type { ConversationToolsResponse, Tool } from '@/types/tool';
import { useToolsApi } from '@/utils/toolsApi';

export function FunctionBrowserPanel({
  conversationId,
  serverId,
}: {
  conversationId: string;
  serverId?: string;
}) {
  const [selectedToolName, setSelectedToolName] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const { listTools } = useToolsApi(conversationId, serverId);
  const [result, setResult] = useState<{
    source: typeof listTools;
    snapshot: ConversationToolsResponse | null;
    loading: boolean;
    error: string | null;
  } | null>(null);
  // Hide old details during render, not just after the identity-change effect.
  const current = result?.source === listTools ? result : null;
  const snapshot = current?.snapshot;
  const tools = useMemo(
    () => (snapshot && ['last_generation', 'stale'].includes(snapshot.state) ? snapshot.tools : []),
    [snapshot]
  );
  const loading = current?.loading ?? true;
  const error = current?.error;
  const fetchControllerRef = useRef<AbortController | null>(null);

  // Hidden workspace tabs stay mounted; pause the refresh timer and catch up on return.
  const panelActive = usePanelActive();
  const panelActiveRef = useRef(panelActive);
  const startLoadRef = useRef<() => void>(() => {});

  const startLoad = useCallback(() => {
    fetchControllerRef.current?.abort();
    const controller = new AbortController();
    fetchControllerRef.current = controller;
    setResult((previous) => ({
      source: listTools,
      snapshot: previous?.source === listTools ? previous.snapshot : null,
      loading: true,
      error: null,
    }));
    void listTools(controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        setResult({ source: listTools, snapshot: data, loading: false, error: null });
      })
      .catch((err: unknown) => {
        // Even non-AbortError rejections from superseded requests must be ignored.
        if (controller.signal.aborted) return;
        setResult({
          source: listTools,
          snapshot: null,
          loading: false,
          error: err instanceof Error ? err.message : 'Failed to load tools',
        });
      })
      .finally(() => {
        if (fetchControllerRef.current === controller) fetchControllerRef.current = null;
      });
  }, [listTools]);

  useEffect(() => {
    startLoadRef.current = startLoad;
  }, [startLoad]);

  useEffect(() => {
    const wasActive = panelActiveRef.current;
    panelActiveRef.current = panelActive;
    // Like the timer, never replace a request that is still in flight.
    if (panelActive && !wasActive && !fetchControllerRef.current) startLoadRef.current();
  }, [panelActive]);

  useEffect(() => {
    setSelectedToolName(null);
    setQuery('');
    startLoad();
    // Hidden panels stay mounted; they refetch on reactivation instead of on window events.
    const startLoadIfActive = () => {
      if (panelActiveRef.current) startLoad();
    };
    window.addEventListener('focus', startLoadIfActive);
    window.addEventListener('online', startLoadIfActive);
    const timer = window.setInterval(() => {
      if (panelActiveRef.current && !fetchControllerRef.current) startLoad();
    }, 10_000);
    return () => {
      fetchControllerRef.current?.abort();
      window.clearInterval(timer);
      window.removeEventListener('focus', startLoadIfActive);
      window.removeEventListener('online', startLoadIfActive);
    };
  }, [startLoad]);

  const lowerQuery = query.toLowerCase();
  const filtered = useMemo(
    () =>
      tools.filter(
        (t) =>
          !lowerQuery ||
          t.name.toLowerCase().includes(lowerQuery) ||
          t.native_name?.toLowerCase().includes(lowerQuery) ||
          t.desc.toLowerCase().includes(lowerQuery) ||
          t.block_types.some((bt) => bt.toLowerCase().includes(lowerQuery))
      ),
    [tools, lowerQuery]
  );

  useEffect(() => {
    if (!filtered.length) {
      setSelectedToolName(null);
      return;
    }
    if (!selectedToolName || !filtered.some((t) => t.name === selectedToolName)) {
      setSelectedToolName(filtered[0].name);
    }
  }, [filtered, selectedToolName]);

  const selectedTool = filtered.find((t) => t.name === selectedToolName) ?? null;

  return (
    <div className="flex h-full flex-col">
      {/* Header */}
      <div className="flex items-center justify-between border-b p-4">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-muted-foreground" />
          <div>
            <h2 className="text-sm font-medium">Functions</h2>
            <p className="text-xs text-muted-foreground">
              {snapshot && ['last_generation', 'stale'].includes(snapshot.state)
                ? `${tools.length} registered in last generation`
                : 'No verified palette yet'}
            </p>
          </div>
        </div>
        <Button variant="outline" size="sm" onClick={startLoad} title="Refresh">
          <RefreshCw className="mr-2 h-4 w-4" />
          Refresh
        </Button>
      </div>

      {snapshot && (
        <div className="space-y-1 border-b px-4 py-2 text-xs text-muted-foreground">
          {snapshot.state === 'unavailable' ? (
            <p>{snapshot.reason || 'Tool observations are unavailable for this conversation.'}</p>
          ) : snapshot.state === 'not_initialized' ? (
            <p>No verified palette yet. Run a generation to observe this conversation’s tools.</p>
          ) : (
            <>
              <p>
                {snapshot.state === 'stale'
                  ? 'Stale snapshot: last generation predates saved configuration changes.'
                  : 'Snapshot from the last generation; not a live availability check.'}
              </p>
              {snapshot.observed_at && <p>Observed: {snapshot.observed_at}</p>}
              {snapshot.model && <p>Model: {snapshot.model}</p>}
              {snapshot.tool_format && <p>Tool format: {snapshot.tool_format}</p>}
            </>
          )}
        </div>
      )}

      {/* Search */}
      <div className="border-b px-4 py-2">
        <div className="relative">
          <Search className="absolute left-2.5 top-2.5 h-3.5 w-3.5 text-muted-foreground" />
          <Input
            placeholder="Search tools…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="h-8 pl-8 text-sm"
          />
        </div>
      </div>

      {/* Split pane */}
      <div className="flex min-h-0 flex-1 flex-col">
        {/* Tool list */}
        <div className="max-h-[45%] w-full shrink-0 overflow-auto border-b">
          {loading && !snapshot ? (
            <div className="flex h-full items-center justify-center">
              <Loader2 className="h-6 w-6 animate-spin" />
            </div>
          ) : error ? (
            <div className="flex h-full items-center justify-center p-4 text-center text-sm text-destructive">
              {error}
            </div>
          ) : filtered.length === 0 ? (
            <div className="flex h-full items-center justify-center p-4 text-center text-sm text-muted-foreground">
              {snapshot?.state === 'unavailable'
                ? snapshot.reason || 'Tool observations are unavailable for this conversation.'
                : snapshot?.state === 'not_initialized'
                  ? 'Availability is unknown until the first generation.'
                  : query
                    ? 'No matching tools.'
                    : 'No tools registered in the last generation.'}
            </div>
          ) : (
            <div className="divide-y">
              {filtered.map((tool) => {
                const isSelected = tool.name === selectedToolName;
                return (
                  <button
                    key={tool.name}
                    type="button"
                    onClick={() => setSelectedToolName(tool.name)}
                    className={`w-full px-3 py-2.5 text-left transition-colors hover:bg-muted/50 ${
                      isSelected ? 'bg-muted' : ''
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <span className="block truncate font-mono text-sm font-medium">
                          {tool.name}
                        </span>
                        {tool.desc && (
                          <span className="block truncate text-xs text-muted-foreground">
                            {tool.desc}
                          </span>
                        )}
                      </div>
                      <div className="flex shrink-0 flex-col items-end gap-1">
                        <AvailabilityBadges tool={tool} toolFormat={snapshot?.tool_format} />
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Tool detail */}
        <div className="min-h-0 w-full flex-1 overflow-auto p-4">
          {selectedTool ? (
            <ToolDetail tool={selectedTool} toolFormat={snapshot?.tool_format} />
          ) : (
            <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
              Select a tool to see details
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function ToolDetail({ tool, toolFormat }: { tool: Tool; toolFormat?: string | null }) {
  return (
    <div className="space-y-4 text-sm">
      {/* Name + badges */}
      <div>
        <h3 className="font-mono text-base font-semibold">{tool.name}</h3>
        <div className="mt-1 flex flex-wrap gap-1.5">
          {tool.is_mcp && (
            <Badge variant="secondary" className="text-xs">
              MCP
            </Badge>
          )}
          <AvailabilityBadges tool={tool} toolFormat={toolFormat} />
          {tool.disabled_by_default && (
            <Badge variant="outline" className="text-xs">
              opt-in
            </Badge>
          )}
          {tool.block_types.map((bt) => (
            <Badge key={bt} variant="outline" className="font-mono text-xs">
              {bt}
            </Badge>
          ))}
        </div>
      </div>

      {tool.native_name && (
        <p>
          Native name: <span className="font-mono">{tool.native_name}</span>
        </p>
      )}
      {tool.unavailable_reason && (
        <p className="text-muted-foreground">{tool.unavailable_reason}</p>
      )}

      {/* Description */}
      {tool.desc && (
        <div>
          <p className="text-muted-foreground">{tool.desc}</p>
        </div>
      )}

      {/* Parameters */}
      {tool.parameters.length > 0 && (
        <div>
          <h4 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
            Parameters
          </h4>
          <div className="space-y-2">
            {tool.parameters.map((p) => (
              <div key={p.name} className="rounded-md border bg-muted/30 px-3 py-2">
                <div className="flex items-baseline gap-2">
                  <span className="font-mono font-medium">{p.name}</span>
                  <span className="font-mono text-xs text-muted-foreground">{p.type}</span>
                  {p.required && <span className="text-xs text-destructive">required</span>}
                </div>
                {p.description && (
                  <p className="mt-0.5 text-xs text-muted-foreground">{p.description}</p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Instructions */}
      {tool.instructions && (
        <div>
          <h4 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
            Instructions
          </h4>
          <div className="rounded-md border bg-muted/30 px-3 py-2">
            <pre className="whitespace-pre-wrap text-xs leading-relaxed">{tool.instructions}</pre>
          </div>
        </div>
      )}

      {/* No instructions fallback */}
      {!tool.desc && !tool.instructions && tool.parameters.length === 0 && (
        <div className="flex items-center gap-2 text-muted-foreground">
          <Box className="h-4 w-4" />
          <span>No additional metadata available for this tool.</span>
        </div>
      )}
    </div>
  );
}

function AvailabilityBadges({ tool, toolFormat }: { tool: Tool; toolFormat?: string | null }) {
  // Text formats send no native schemas, yet the model can still call enabled
  // tools through code blocks, so "not model exposed" would be wrong there.
  const notExposed = toolFormat && toolFormat !== 'tool' ? 'no native schema' : 'not model exposed';
  return (
    <>
      <Badge variant={tool.enabled === true ? 'secondary' : 'outline'} className="text-xs">
        {tool.enabled === true
          ? 'enabled'
          : tool.enabled === false
            ? 'disabled'
            : 'enabled unknown'}
      </Badge>
      <Badge variant={tool.model_exposed === true ? 'secondary' : 'outline'} className="text-xs">
        {tool.model_exposed === true
          ? 'model exposed'
          : tool.model_exposed === false
            ? notExposed
            : 'model exposure unknown'}
      </Badge>
    </>
  );
}
