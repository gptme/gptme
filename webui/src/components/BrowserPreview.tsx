import { RefreshCw, Smartphone, Monitor, Terminal, Globe } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useState, useEffect, useRef } from 'react';
import { use$ } from '@legendapp/state/react';
import { rightSidebarBrowserUrl$ } from '@/stores/sidebar';
import { injectConsoleProxy } from '@/utils/consoleProxy';
import { ScrollArea } from '@/components/ui/scroll-area';
import type { FC } from 'react';

interface ConsoleMessage {
  id: number;
  level: 'log' | 'info' | 'warn' | 'error' | 'debug';
  args: string[];
  timestamp: number;
}

const MAX_CONSOLE_MESSAGES = 500;
const CONSOLE_LEVELS = ['log', 'info', 'warn', 'error', 'debug'] as const;

function formatConsoleArgument(arg: unknown): string {
  try {
    return typeof arg === 'object' ? (JSON.stringify(arg, null, 2) ?? String(arg)) : String(arg);
  } catch {
    // Structured clone supports cycles and BigInts, but JSON does not.
    return '[Unserializable value]';
  }
}

interface Props {
  defaultUrl?: string;
}

export const BrowserPreview: FC<Props> = ({ defaultUrl = 'http://localhost:8080' }) => {
  const requestedUrl = use$(rightSidebarBrowserUrl$);
  const [inputValue, setInputValue] = useState(requestedUrl || defaultUrl);
  const [currentUrl, setCurrentUrl] = useState(requestedUrl || defaultUrl);
  // Bumped to reload the frame when the launcher re-opens the URL it is already on.
  const [frameKey, setFrameKey] = useState(0);
  const [isMobile, setIsMobile] = useState(false);
  const [showConsole, setShowConsole] = useState(true);
  const [logs, setLogs] = useState<ConsoleMessage[]>([]);
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const nextMessageId = useRef(0);

  const currentUrlRef = useRef(currentUrl);
  // A URL that was already requested when this component mounted is the first load, not a re-open.
  const mountRequestRef = useRef(requestedUrl);
  useEffect(() => {
    currentUrlRef.current = currentUrl;
  }, [currentUrl]);

  // Sync URL when opened from the workspace `+` launcher (consume and clear so re-opening the same URL works)
  useEffect(() => {
    if (!requestedUrl) {
      mountRequestRef.current = null;
      return;
    }
    setInputValue(requestedUrl);
    // The frame may have navigated away from `currentUrl`; an unchanged `src` would not reload it.
    // Skip it on the mount-time request: that frame has only just started its first load.
    if (requestedUrl === currentUrlRef.current && requestedUrl !== mountRequestRef.current) {
      setLogs([]);
      setFrameKey((key) => key + 1);
    }
    setCurrentUrl(requestedUrl);
    rightSidebarBrowserUrl$.set(null);
  }, [requestedUrl]);

  // Clear logs when URL changes
  useEffect(() => {
    setLogs([]);
  }, [currentUrl]);

  const handleRefresh = () => {
    // Force refresh by appending a dummy parameter if URL is unchanged
    setCurrentUrl(
      inputValue === currentUrl
        ? `${inputValue}${inputValue.includes('?') ? '&' : '?'}_refresh=${Date.now()}`
        : inputValue
    );
    setLogs([]); // Clear logs on refresh
  };

  const toggleMode = () => {
    setIsMobile((prev) => !prev);
  };

  const toggleConsole = () => {
    setShowConsole((prev) => !prev);
  };

  useEffect(() => {
    const handleMessage = (event: MessageEvent) => {
      const previewWindow = iframeRef.current?.contentWindow;
      // Match the frame, not its origin: users can preview cross-origin pages
      // and navigate inside the frame without changing the address input.
      if (!previewWindow || event.source !== previewWindow) return;
      const data = event.data;
      if (
        data?.type !== 'console' ||
        !Array.isArray(data.args) ||
        !CONSOLE_LEVELS.includes(data.level)
      ) {
        return;
      }
      const message: ConsoleMessage = {
        id: nextMessageId.current++,
        level: data.level,
        args: data.args.map(formatConsoleArgument),
        timestamp: Date.now(),
      };
      setLogs((prev) => [...prev.slice(-(MAX_CONSOLE_MESSAGES - 1)), message]);
    };

    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, []);

  // Inject console proxy script when iframe loads.
  // Only works for same-origin iframes; cross-origin access throws SecurityError.
  const handleIframeLoad = () => {
    const win = iframeRef.current?.contentWindow;
    if (!win) return;
    injectConsoleProxy(win);
  };

  const clearLogs = () => {
    setLogs([]);
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 border-b p-2">
        <div className="relative flex-1">
          <Globe className="absolute left-2 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            type="text"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                handleRefresh();
              }
            }}
            className="flex-1 pl-8"
          />
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={handleRefresh}
          title="Refresh"
          aria-label="Refresh"
        >
          <RefreshCw className="h-4 w-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={toggleMode}
          title={isMobile ? 'Switch to desktop' : 'Switch to mobile'}
          aria-label={isMobile ? 'Switch to desktop' : 'Switch to mobile'}
        >
          {isMobile ? <Smartphone className="h-4 w-4" /> : <Monitor className="h-4 w-4" />}
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={toggleConsole}
          title={showConsole ? 'Hide Console' : 'Show Console'}
          aria-label={showConsole ? 'Hide console' : 'Show console'}
        >
          <Terminal className="h-4 w-4" />
        </Button>
      </div>
      <div className={`relative flex-1 ${showConsole ? 'h-[60%]' : 'h-full'}`}>
        <div className="h-full border border-foreground/10 bg-muted/30 p-1">
          <iframe
            key={frameKey}
            ref={iframeRef}
            src={currentUrl}
            onLoad={handleIframeLoad}
            className={`h-full w-full rounded-sm bg-background shadow-md ${
              isMobile ? 'mx-auto w-[375px]' : 'w-full'
            }`}
            title="Browser Preview"
            // sandbox="allow-scripts allow-same-origin"
          />
        </div>
      </div>
      {showConsole && (
        <div className="h-[40%] border-t">
          <div className="flex items-center justify-between border-b px-2 py-1">
            <span className="text-sm font-medium">Console</span>
            <div className="flex gap-2">
              <Button variant="ghost" size="sm" onClick={clearLogs}>
                Clear
              </Button>
            </div>
          </div>
          <ScrollArea className="h-[calc(100%-2rem)]">
            <div className="space-y-1 p-2">
              {logs.map((log) => (
                <div
                  key={log.id}
                  className={`font-mono text-sm ${
                    log.level === 'error'
                      ? 'text-red-500'
                      : log.level === 'warn'
                        ? 'text-yellow-500'
                        : 'text-foreground'
                  }`}
                >
                  {log.args.map((arg, j) => (
                    <span key={j}>{arg} </span>
                  ))}
                </div>
              ))}
            </div>
          </ScrollArea>
        </div>
      )}
    </div>
  );
};
