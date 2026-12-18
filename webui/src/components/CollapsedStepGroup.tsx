import type { FC, ReactNode } from 'react';
import {
  ChevronRight,
  ChevronDown,
  Terminal,
  FileText,
  Code,
  Globe,
  Eye,
  Wrench,
  PanelRightOpen,
} from 'lucide-react';
import type { ToolStepDetail } from '@/utils/stepGrouping';

/** Map tool name to icon */
function getStepIcon(tool: string): typeof Terminal {
  switch (tool.toLowerCase()) {
    case 'shell':
    case 'tmux':
      return Terminal;
    case 'ipython':
    case 'python':
      return Code;
    case 'save':
    case 'append':
      return FileText;
    case 'patch':
    case 'morph':
      return FileText;
    case 'read':
      return FileText;
    case 'browser':
      return Globe;
    case 'vision':
      return Eye;
    default:
      return Wrench;
  }
}

interface Props {
  count: number;
  tools: string[];
  isExpanded: boolean;
  /** Inline expand/collapse (used for modifier-click, and for already-expanded groups) */
  onToggle: () => void;
  /** Open the group in the side panel; when set, a plain click uses this instead of expanding inline */
  onOpenInPanel?: () => void;
  /** This group is the one currently shown in the side panel */
  isSelected?: boolean;
  /** Rich per-step detail (from assistant codeblock parsing) */
  steps?: ToolStepDetail[];
  /** Shown under the row while collapsed, e.g. thumbnails of viewed images */
  children?: ReactNode;
}

export const CollapsedStepGroup: FC<Props> = ({
  count,
  tools,
  isExpanded,
  onToggle,
  onOpenInPanel,
  isSelected,
  steps,
  children,
}) => {
  // When we have rich step data, render per-tool summaries
  const hasStepDetail = steps && steps.length > 0;
  const toolSummary = !hasStepDetail ? (tools.length > 0 ? ` — ${tools.join(', ')}` : '') : '';

  return (
    <div className="mx-auto max-w-3xl px-4">
      <div className="md:px-12">
        <button
          onClick={(e) => {
            // Plain click opens the side panel (keeps the transcript's height stable);
            // modifier-click expands inline; an inline-expanded group collapses.
            const modifier = e.shiftKey || e.altKey || e.ctrlKey || e.metaKey;
            if (onOpenInPanel && !isExpanded && !modifier) onOpenInPanel();
            else onToggle();
          }}
          aria-pressed={isSelected}
          title={onOpenInPanel ? 'Open in side panel (Shift-click to expand inline)' : undefined}
          className={`my-1 flex w-full items-center gap-2 rounded px-1 py-1 text-left text-xs text-muted-foreground transition-colors hover:bg-muted/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
            isSelected ? 'bg-muted/70 text-foreground' : ''
          }`}
        >
          {isExpanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" />
          ) : onOpenInPanel ? (
            <PanelRightOpen className="h-3.5 w-3.5 shrink-0" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" />
          )}
          <span className="shrink-0">
            {count} step{count !== 1 ? 's' : ''}
            {toolSummary}
          </span>

          {/* Per-tool summaries */}
          {hasStepDetail && (
            <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5">
              {steps!.map((step, i) => {
                const Icon = getStepIcon(step.tool);
                return (
                  <span key={i} className="inline-flex items-center gap-1" title={step.arg}>
                    <Icon className="h-3 w-3 shrink-0 opacity-70" />
                    <code className="text-[11px]">{step.tool}</code>
                    {step.arg && (
                      <span className="max-w-[160px] truncate text-[11px] opacity-60">
                        {step.arg}
                      </span>
                    )}
                  </span>
                );
              })}
            </div>
          )}
        </button>
        {!isExpanded && children}
      </div>
    </div>
  );
};
