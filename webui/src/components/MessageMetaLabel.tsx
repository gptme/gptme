import { useEffect, useState } from 'react';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import type { MessageMetadata } from '@/types/conversation';
import { getRelativeTimeString } from '@/utils/time';

/** Model and time of a message, with cost and token usage in the tooltip. */
export function MessageMetaLabel({
  timestamp,
  metadata,
}: {
  timestamp?: string;
  metadata?: MessageMetadata;
}) {
  const [, setTick] = useState(0);

  useEffect(() => {
    if (!timestamp) return;
    const date = new Date(timestamp);
    if (isNaN(date.getTime())) return;

    // Only auto-refresh for recent messages (<1h old). Older messages change
    // so slowly (hours → days) that per-minute updates are wasteful.
    const ageMs = Date.now() - date.getTime();
    if (ageMs > 60 * 60 * 1000) return;

    const id = setInterval(() => setTick((t) => t + 1), 60_000);
    return () => clearInterval(id);
  }, [timestamp]);

  if (!timestamp && !metadata) return null;

  const date = timestamp ? new Date(timestamp) : null;
  const isValidDate = date && !isNaN(date.getTime());

  const relTime = isValidDate ? getRelativeTimeString(date) : null;
  const fullTime = isValidDate
    ? date.toLocaleString([], {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      })
    : null;

  const model = metadata?.model;
  const resolvedModel = metadata?.resolved_model;
  const cost = metadata?.cost;
  const usage = metadata?.usage;

  // Display the resolved model (actual subprovider) when it differs from the requested model
  const displayModel = resolvedModel ?? model;

  const parts: string[] = [];
  if (displayModel) parts.push(displayModel);
  if (relTime) parts.push(relTime);
  const shortLabel = parts.join(' · ');
  if (!shortLabel) return null;

  const tooltipLines: string[] = [];
  if (fullTime) tooltipLines.push(fullTime);
  if (model) tooltipLines.push(`Model: ${model}`);
  if (resolvedModel) tooltipLines.push(`Resolved via: ${resolvedModel}`);
  if (cost != null) tooltipLines.push(`Cost: $${cost.toFixed(4)}`);
  if (usage) {
    if (usage.input_tokens)
      tooltipLines.push(`Input: ${usage.input_tokens.toLocaleString()} tokens`);
    if (usage.output_tokens)
      tooltipLines.push(`Output: ${usage.output_tokens.toLocaleString()} tokens`);
    if (usage.cache_read_tokens)
      tooltipLines.push(`Cache read: ${usage.cache_read_tokens.toLocaleString()} tokens`);
    if (usage.cache_creation_tokens)
      tooltipLines.push(`Cache write: ${usage.cache_creation_tokens.toLocaleString()} tokens`);
  }

  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>
          <div className="flex select-none items-center whitespace-nowrap px-1.5 text-[10px] leading-4 text-muted-foreground/60">
            {shortLabel}
          </div>
        </TooltipTrigger>
        <TooltipContent side="bottom" className="max-w-xs">
          <div className="space-y-0.5 text-xs">
            {tooltipLines.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
          </div>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}
