import type { FC } from 'react';
import { ChevronDown, Folder } from 'lucide-react';
import { toast } from 'sonner';
import { WorkspaceBadge } from '@/components/ChatInputControls';
import { NEW_CHAT_FOLDER_LABEL } from '@/components/WorkspaceSelector';
import { Button } from '@/components/ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import type { ServerDefaultWorkspace } from '@/hooks/useServerDefaultWorkspace';
import { formatPath } from '@/utils/workspaceUtils';
import type { WorkspaceProject } from '@/utils/workspaceUtils';

interface Props {
  /** The chosen workspace path, or '.' when none is chosen. */
  workspace: string;
  /** False when the workspace only follows from the selected agent, which has a badge of its own. */
  isExplicit: boolean;
  serverDirectory?: WorkspaceProject;
  /** Where a chat without a choice runs, when the server has a --default-workspace. */
  serverDefault?: ServerDefaultWorkspace;
  /** Opens the system's folder dialog, in the desktop app. */
  chooseFolder?: () => Promise<string | null>;
  isDisabled: boolean;
  onChange: (workspace: string) => void;
}

/** Says which folder a new chat will work in, and offers others: the server's, or any in the desktop app. */
export const NewChatFolder: FC<Props> = ({
  workspace,
  isExplicit,
  serverDirectory,
  serverDefault,
  chooseFolder,
  isDisabled,
  onChange,
}) => {
  if (workspace && workspace !== '.') {
    return isExplicit ? (
      <WorkspaceBadge workspace={workspace} onRemove={() => onChange('.')} />
    ) : null;
  }
  if (!serverDirectory && !serverDefault && !chooseFolder) return null;

  const handleChooseFolder = async () => {
    try {
      const path = await chooseFolder?.();
      if (path) onChange(path);
    } catch (error) {
      console.error('Failed to open the folder dialog:', error);
      toast.error('Could not open the folder dialog. Options → Workspace takes a path.');
    }
  };

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-5 shrink-0 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100"
          disabled={isDisabled}
          title="Folder this chat will work in"
          aria-label={`Folder for this chat: ${serverDefault?.name ?? 'new folder'}`}
        >
          <Folder className="mr-0.5 h-2.5 w-2.5" />
          <span className="max-w-32 truncate">{serverDefault?.name ?? 'New folder'}</span>
          <ChevronDown className="ml-0.5 h-2.5 w-2.5" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="max-w-[calc(100vw-1rem)]">
        <DropdownMenuItem onSelect={() => onChange('.')}>
          <div className="flex flex-col">
            <span>{serverDefault?.name ?? NEW_CHAT_FOLDER_LABEL}</span>
            <span className="text-xs text-muted-foreground [overflow-wrap:anywhere]">
              {serverDefault
                ? `${formatPath(serverDefault.path)}, where this server starts new chats`
                : "Starts empty, without your project's files"}
            </span>
          </div>
        </DropdownMenuItem>
        {serverDirectory && serverDirectory.path !== serverDefault?.path && (
          <DropdownMenuItem onSelect={() => onChange(serverDirectory.path)}>
            <div className="flex flex-col">
              <span>{serverDirectory.name}</span>
              <span className="text-xs text-muted-foreground [overflow-wrap:anywhere]">
                {formatPath(serverDirectory.path)}, where gptme-server was started
              </span>
            </div>
          </DropdownMenuItem>
        )}
        {chooseFolder && (
          <DropdownMenuItem onSelect={() => void handleChooseFolder()}>
            Choose a folder…
          </DropdownMenuItem>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
};
