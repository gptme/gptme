import { useId, useState } from 'react';
import type { ToolUse } from '@/types/conversation';
import { CodeDisplay } from './CodeDisplay';
import { Button } from './ui/button';
import { detectToolLanguage } from '@/utils/highlightUtils';

/** Presentation only: never split, trim, or rewrite an executable command. */
export function ToolPreview({ toolUse }: { toolUse: ToolUse }) {
  const [expanded, setExpanded] = useState(false);
  const [wrap, setWrap] = useState(true);
  const [showRaw, setShowRaw] = useState(false);
  const id = useId();
  const rawId = useId();
  const kwargs = toolUse.kwargs;
  const kwargsJson = kwargs ? JSON.stringify(kwargs, null, 2) : '';
  const shell = toolUse.tool === 'shell';
  const command = shell && typeof kwargs?.command === 'string' ? kwargs.command : null;
  // Legacy content remains authoritative when present (it is also the edit payload).
  const content = toolUse.content || command;
  const code = content ?? kwargsJson;
  const isCommand = shell && content != null;
  // Raw arguments only when they hold something the preview does not already show:
  // the code is the kwargs JSON itself, or the shell command is the code and the
  // only other argument is the boolean `background` (shown as a badge when true).
  const rawIsRedundant =
    kwargs != null &&
    (code === kwargsJson ||
      (command != null &&
        content === command &&
        Object.entries(kwargs).every(
          ([key, value]) =>
            key === 'command' || (key === 'background' && typeof value === 'boolean')
        )));
  const long = code.length > 800 || code.split('\n').length > 8;

  return (
    <div className="min-w-0 space-y-2" data-tool-preview={toolUse.tool}>
      {shell && kwargs?.background === true && (
        <span className="text-xs font-medium text-muted-foreground">Background</span>
      )}
      {code && (
        <>
          <div className="flex flex-wrap items-center gap-2">
            {long && (
              <Button
                variant="ghost"
                size="sm"
                aria-expanded={expanded}
                aria-controls={id}
                onClick={() => setExpanded(!expanded)}
              >
                {expanded ? 'Collapse' : 'Expand'}
              </Button>
            )}
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
              <input type="checkbox" checked={wrap} onChange={(e) => setWrap(e.target.checked)} />
              Wrap lines
            </label>
          </div>
          <div id={id}>
            <CodeDisplay
              code={code}
              language={
                content
                  ? detectToolLanguage(toolUse.tool, toolUse.args ?? undefined, content)
                  : 'json'
              }
              maxHeight={expanded ? 'none' : '200px'}
              showLineNumbers={!wrap}
              wrap={wrap}
              copyLabel={isCommand ? 'Copy command' : 'Copy content'}
            />
          </div>
        </>
      )}
      {/* A button, not <details>: the enclosing tool block is the message's only
          disclosure, and a nested <details> breaks that collapse contract. */}
      {kwargs && !rawIsRedundant && (
        <div>
          <Button
            variant="ghost"
            size="sm"
            className="h-auto px-0 py-0 text-xs text-muted-foreground"
            aria-expanded={showRaw}
            aria-controls={rawId}
            onClick={() => setShowRaw(!showRaw)}
          >
            Raw arguments
          </Button>
          <div id={rawId} data-raw-arguments="" hidden={!showRaw}>
            <CodeDisplay
              code={JSON.stringify(kwargs, null, 2)}
              language="json"
              showLineNumbers={false}
              copyLabel="Copy raw arguments"
            />
          </div>
        </div>
      )}
    </div>
  );
}
