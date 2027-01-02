import type { ToolApproval } from '@/types/conversation';

/** An explanation of the server's decision, never an approval control. */
export function ToolApprovalBadge({ approval }: { approval?: ToolApproval }) {
  if (approval?.approval_source !== 'risk_class' || !approval.risk_class) return null;
  return (
    <span
      className="basis-full text-[10px] text-muted-foreground"
      title={approval.approval_reason || undefined}
      data-tool-auto-approved
    >
      <span className="rounded border border-border/50 px-1">
        Auto-approved · {approval.risk_class}
      </span>
    </span>
  );
}
