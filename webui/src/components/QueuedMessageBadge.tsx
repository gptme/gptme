import { useState, type FC } from 'react';
import { Clock, Pencil, X } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { PromptTextarea } from './PromptTextarea';

export const QueuedMessageBadge: FC<{
  message: string;
  onClear: () => void;
  /** Returns false when the edit could not be saved; the editor then stays open. */
  onEdit: (text: string) => boolean;
  onEditingChange: (editing: boolean) => void;
  onRetry?: () => void;
  retryLabel?: string;
  missingFiles?: string[];
  saveUnknown?: boolean;
  onRestore?: () => void;
  sending?: boolean;
  editDraft?: string;
  onDraftChange: (text: string | undefined) => void;
  onSteerNow?: () => void;
}> = ({
  message,
  onClear,
  onEdit,
  onEditingChange,
  onRetry,
  retryLabel,
  missingFiles,
  saveUnknown,
  onRestore,
  sending,
  editDraft,
  onDraftChange,
  onSteerNow,
}) => {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(message);
  const finishEditing = () => {
    setEditing(false);
    onDraftChange(undefined);
    onEditingChange(false);
  };
  if (editing) {
    return (
      <div className="w-full space-y-2 rounded border p-2">
        <PromptTextarea
          aria-label="Edit queued message"
          value={text}
          onValueChange={(value) => {
            setText(value);
            onDraftChange(value);
          }}
          onSubmit={() => {
            if (onEdit(text)) finishEditing();
          }}
          onEscape={finishEditing}
          autoFocus
        />
        <Button
          type="button"
          size="sm"
          onClick={() => {
            if (onEdit(text)) finishEditing();
          }}
        >
          Save queued message
        </Button>
        <Button type="button" variant="ghost" size="sm" onClick={finishEditing}>
          Cancel editing
        </Button>
      </div>
    );
  }
  return (
    <Badge
      variant="outline"
      className="flex items-center gap-1.5 border-blue-500 bg-blue-50 pr-1 dark:bg-blue-950"
    >
      <Clock className="h-3 w-3 text-blue-600" />
      <span className="text-xs text-blue-700 dark:text-blue-300" title={message}>
        Queued: {message.length > 30 ? message.slice(0, 30) + '...' : message}
      </span>
      {missingFiles?.length ? (
        <span>Reattach files before sending: {missingFiles.join(', ')}</span>
      ) : null}
      <Button
        type="button"
        variant="ghost"
        size="sm"
        aria-label="Edit queued message"
        disabled={sending}
        onClick={() => {
          setText(editDraft ?? message);
          setEditing(true);
          onDraftChange(editDraft ?? message);
          onEditingChange(true);
        }}
      >
        <Pencil className="h-3 w-3" />
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        aria-label="Clear queued message"
        disabled={sending}
        onClick={() => {
          if (window.confirm('Remove this queued message? This cannot be undone.')) onClear();
        }}
      >
        <X className="h-3 w-3" />
      </Button>
      {onRestore && (
        <Button type="button" variant="ghost" size="sm" onClick={onRestore}>
          Return to composer
        </Button>
      )}
      {saveUnknown && <span>Save unconfirmed — check history before resending</span>}
      {editDraft !== undefined && <span>Unsaved edit recovered</span>}
      {sending && <span>Sending…</span>}
      {onSteerNow && !sending && (
        <Button type="button" variant="ghost" size="sm" onClick={onSteerNow}>
          Steer now
        </Button>
      )}
      {onRetry && !sending && (
        <Button type="button" variant="ghost" size="sm" onClick={onRetry}>
          {retryLabel ?? 'Retry send'}
        </Button>
      )}
    </Badge>
  );
};
