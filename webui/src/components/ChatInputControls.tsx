import { Clock, File, Folder, Loader2, Send, Settings, X } from 'lucide-react';
import type { FC, ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { folderName } from '@/utils/workspaceUtils';

export const SubmitButton: FC<{
  isBusy: boolean;
  isDisabled: boolean;
  hasText: boolean;
  /** Plain Enter steers the running turn rather than queueing. */
  steers?: boolean;
}> = ({ isBusy, isDisabled, hasText, steers }) => {
  // When busy (generating or awaiting a tool): show "Queue" (or "Steer" when
  // Enter steers) if there's text, "Stop" if not. When idle: show "Send".
  const showQueue = isBusy && hasText;
  const label = steers ? 'Steer' : 'Queue';
  const showStop = isBusy && !hasText;
  const canSubmit = !isDisabled && (isBusy || hasText);

  return (
    <Button
      type="submit"
      className={`h-7 shrink-0 rounded-full text-xs transition-colors coarse:h-11 ${
        showStop
          ? 'animate-[pulse_1s_ease-in-out_infinite] bg-red-600 px-3 text-white hover:bg-red-700'
          : showQueue
            ? 'bg-blue-600 px-3 text-white hover:bg-blue-700'
            : 'w-7 bg-primary p-0 text-primary-foreground hover:bg-primary/90 coarse:w-11'
      }`}
      disabled={!canSubmit}
      aria-label={
        showStop
          ? 'Stop generation'
          : showQueue
            ? steers
              ? 'Steer running turn'
              : 'Queue message'
            : 'Send message'
      }
    >
      {showStop ? (
        <div className="flex items-center gap-2">
          <span>Stop</span>
          <Loader2 className="h-3 w-3 animate-spin" />
        </div>
      ) : showQueue ? (
        <div className="flex items-center gap-2">
          <Clock className="h-3 w-3" />
          <span>{label}</span>
        </div>
      ) : (
        <Send className="h-3 w-3" />
      )}
    </Button>
  );
};

export const WorkspaceBadge: FC<{ workspace: string; onRemove: () => void }> = ({
  workspace,
  onRemove,
}) => {
  // Show a shortened version of the workspace path for better UX
  const displayName = workspace === '.' ? 'Current' : folderName(workspace);

  return (
    <Badge variant="secondary" className="flex items-center gap-1.5 pr-1">
      <div className="flex items-center gap-1.5">
        <Folder className="h-3 w-3" />
        <span className="text-xs" title={workspace}>
          {displayName}
        </span>
      </div>
      <Button
        variant="ghost"
        size="sm"
        onClick={onRemove}
        className="h-4 w-4 p-0 hover:bg-destructive/20"
        aria-label={`Remove workspace ${displayName}`}
      >
        <X className="h-2.5 w-2.5" />
      </Button>
    </Badge>
  );
};

export const OptionsButton: FC<{ isDisabled: boolean; children: ReactNode }> = ({
  isDisabled,
  children,
}) => (
  <Popover>
    <PopoverTrigger asChild>
      <Button
        variant="ghost"
        size="sm"
        className="h-5 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100 coarse:h-11 coarse:min-w-10 coarse:shrink-0"
        disabled={isDisabled}
        aria-label="More chat options"
      >
        <Settings className="mr-0.5 h-2.5 w-2.5 coarse:mr-0 coarse:h-4 coarse:w-4" />
        <span className="hidden sm:inline">Options</span>
      </Button>
    </PopoverTrigger>
    <PopoverContent
      className="max-h-[var(--radix-popover-content-available-height)] w-80 overflow-y-auto"
      align="start"
    >
      {children}
    </PopoverContent>
  </Popover>
);

export const AttachedFileBadge: FC<{
  name: string;
  previewUrl?: string;
  onRemove: () => void;
  disabled?: boolean;
}> = ({ name, previewUrl, onRemove, disabled }) => (
  <Badge variant="secondary" className="flex items-center gap-1.5 pr-1">
    <div className="flex items-center gap-1.5">
      {previewUrl ? (
        <img src={previewUrl} alt={name} className="h-6 w-6 rounded object-cover" />
      ) : (
        <File className="h-3 w-3" />
      )}
      <span className="max-w-[120px] truncate text-xs" title={name}>
        {name}
      </span>
    </div>
    <Button
      variant="ghost"
      size="sm"
      onClick={onRemove}
      className="h-4 w-4 p-0 hover:bg-destructive/20"
      aria-label={`Remove file ${name}`}
      disabled={disabled}
    >
      <X className="h-2.5 w-2.5" />
    </Button>
  </Badge>
);
