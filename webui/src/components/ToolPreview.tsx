import { useId, useState } from 'react';
import type { ToolUse } from '@/types/conversation';
import { CodeDisplay } from './CodeDisplay';
import { Button } from './ui/button';
import { detectToolLanguage } from '@/utils/highlightUtils';

/** Arguments that can be what a call runs or changes, instead of its `content`. */
const RIVAL_TEXT_ARGS = ['command', 'code', 'patch', 'patches', 'edit'];

/** Presentation only: never split, trim, or rewrite an executable command. */
export function ToolPreview({ toolUse }: { toolUse: ToolUse }) {
  const [expanded, setExpanded] = useState(false);
  const [wrap, setWrap] = useState(true);
  const [showRaw, setShowRaw] = useState(false);
  const [showFull, setShowFull] = useState(false);
  const id = useId();
  const rawId = useId();
  const kwargs = toolUse.kwargs;
  const kwargsJson = kwargs ? JSON.stringify(kwargs, null, 2) : '';
  const shell = toolUse.tool === 'shell';
  const command = shell && typeof kwargs?.command === 'string' ? kwargs.command : null;
  // Legacy content remains authoritative when present (it is also the edit payload).
  const content = toolUse.content || command;
  // A save over an existing file shows what changes; the whole file is one press away.
  const diff = toolUse.diff || null;
  // A native call can carry its text in kwargs.content: a watch, a new file, any plugin.
  // Its other arguments are shown next to it; an unclear call stays JSON.
  const textArg =
    !shell && !content && !diff && typeof kwargs?.content === 'string' && kwargs.content.trim()
      ? RIVAL_TEXT_ARGS.some((key) => key in kwargs)
        ? null
        : kwargs.content
      : null;
  const otherArgs =
    textArg != null
      ? Object.fromEntries(Object.entries(kwargs ?? {}).filter(([key]) => key !== 'content'))
      : {};
  const written =
    textArg ?? content ?? (diff && typeof kwargs?.content === 'string' ? kwargs.content : null);
  const full = written ?? kwargsJson;
  // A native call has its path in the kwargs.
  const args = toolUse.args ?? (typeof kwargs?.path === 'string' ? [kwargs.path] : undefined);
  const showDiff = diff != null && !showFull;
  const code = showDiff ? diff : full;
  const isCommand = shell && content != null;
  // Raw arguments only when they hold something the preview does not already show:
  // the text argument has the other arguments next to it,
  // the code is the kwargs JSON itself, or the shell command is the code and the
  // only other argument is the boolean `background` (shown as a badge when true).
  const rawIsRedundant =
    kwargs != null &&
    (code === kwargsJson ||
      textArg != null ||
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
      {Object.keys(otherArgs).length > 0 && (
        <div data-other-arguments="">
          <CodeDisplay
            code={JSON.stringify(otherArgs, null, 2)}
            language="json"
            showLineNumbers={false}
            copyLabel="Copy other arguments"
          />
        </div>
      )}
      {(code || diff) && (
        <>
          {diff && (
            <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-muted-foreground">
              {showDiff
                ? 'Changes to the existing file:'
                : full
                  ? 'The whole file after the change:'
                  : 'The file is empty after the change.'}
              <Button
                variant="ghost"
                size="sm"
                className="text-xs coarse:h-11"
                onClick={() => setShowFull(!showFull)}
              >
                {showDiff ? 'Show whole file' : 'Show changes'}
              </Button>
            </div>
          )}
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
                showDiff
                  ? 'diff'
                  : written
                    ? detectToolLanguage(toolUse.tool, args, written)
                    : 'json'
              }
              maxHeight={expanded ? 'none' : '200px'}
              showLineNumbers={!wrap}
              wrap={wrap}
              copyLabel={showDiff ? 'Copy changes' : isCommand ? 'Copy command' : 'Copy content'}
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
