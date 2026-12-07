import { useId, useState } from 'react';
import type { ToolUse } from '@/types/conversation';
import { CodeDisplay } from './CodeDisplay';
import { Button } from './ui/button';
import { detectToolLanguage } from '@/utils/highlightUtils';

/** Presentation only: never split, trim, or rewrite an executable command. */
export function ToolPreview({ toolUse }: { toolUse: ToolUse }) {
  const [expanded, setExpanded] = useState(false);
  const [wrap, setWrap] = useState(true);
  const id = useId();
  const kwargs = toolUse.kwargs;
  const shell = toolUse.tool === 'shell';
  const command = shell && typeof kwargs?.command === 'string' ? kwargs.command : null;
  // Legacy content remains authoritative when present (it is also the edit payload).
  const content = toolUse.content || command;
  const code = content ?? (kwargs ? JSON.stringify(kwargs, null, 2) : '');
  const isCommand = shell && content != null;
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
      {kwargs && (
        <details>
          <summary className="cursor-pointer text-xs text-muted-foreground">Raw arguments</summary>
          <CodeDisplay
            code={JSON.stringify(kwargs, null, 2)}
            language="json"
            showLineNumbers={false}
            copyLabel="Copy raw arguments"
          />
        </details>
      )}
    </div>
  );
}
