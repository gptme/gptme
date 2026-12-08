import {
  Send,
  Loader2,
  Settings,
  X,
  Bot,
  Folder,
  Clock,
  Paperclip,
  File,
  ChevronDown,
  SlidersHorizontal,
  Bookmark,
  BookmarkCheck,
  Brain,
  Pencil,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { PromptTextarea } from '@/components/PromptTextarea';
import {
  useState,
  useEffect,
  useRef,
  useId,
  useCallback,
  useImperativeHandle,
  type Ref,
  type FC,
  type Dispatch,
  type FormEvent,
  type DragEvent,
  type SetStateAction,
} from 'react';
import { useApi } from '@/contexts/ApiContext';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { serverRegistry$ } from '@/stores/servers';
import { getClientForServer } from '@/stores/serverClients';
import { AgentAvatar, AgentBadge, type AgentAvatarClientResolver } from '@/components/AgentAvatar';
import { composerDraftKey } from '@/utils/composerDraft';
import { isDefaultLocalServerUrl } from '@/utils/localServer';
import { useComposerDraft } from '@/hooks/useComposerDraft';
import { useMessageQueue, type QueuedMessage } from '@/hooks/useMessageQueue';
import { AttachmentUploadError } from '@/utils/api';
import { useConnectionStatus } from '@/hooks/useConnectionStatus';
import { Badge } from '@/components/ui/badge';
import { ModelPicker } from '@/components/ModelPicker';
import { ModelGallery } from '@/components/ModelGallery';
import { Dialog } from '@/components/ui/dialog';
import { ProviderIcon } from '@/components/ProviderIcon';

import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Switch } from '@/components/ui/switch';
import { Label } from '@/components/ui/label';
import { type Observable } from '@legendapp/state';
import { Computed, use$ } from '@legendapp/state/react';
import {
  conversations$,
  setMaxTokens as setMaxTokensStore,
  setTemperature as setTemperatureStore,
  setTopP as setTopPStore,
} from '@/stores/conversations';
import { selectedAgent$, rightSidebarVisible$, rightSidebarActiveTab$ } from '@/stores/sidebar';
import { useWorkspaces } from '@/hooks/useWorkspaces';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import { WorkspaceSelector } from '@/components/WorkspaceSelector';
import type { WorkspaceProject, Agent } from '@/utils/workspaceUtils';
import { useModels } from '@/hooks/useModels';
import { useToast } from '@/components/ui/use-toast';
import { useAgents } from '@/hooks/useAgents';
import { useFileAutocomplete } from '@/hooks/useFileAutocomplete';
import { FileAutocomplete } from '@/components/FileAutocomplete';
import { VoiceButton } from '@/components/VoiceButton';
import { isCallFor, useOptionalVoiceCall } from '@/contexts/VoiceCallContext';
import { SpeechInputButton } from '@/components/SpeechInputButton';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import type { UserMessageSource } from '@/lib/hostAnalytics';

export type PersistenceOutcome = 'saved' | 'rejected' | 'unknown';

export interface ChatOptions {
  /** Queue acknowledgement: a resolved generation call is not proof of persistence. */
  onPersistenceOutcome?: (outcome: PersistenceOutcome) => void;
  model?: string;
  /** Empty string restores server inheritance; omitted keeps the conversation setting. */
  reasoningEffort?: string;
  stream?: boolean;
  workspace?: string;
  files?: string[];
  /** Raw File objects to upload after conversation creation (for new chat view) */
  pendingFiles?: File[];
  /** Release the buffered composer only after upload, before message persistence. */
  onFilesUploaded?: () => void;
  /** Max tokens for the model's response. Undefined = provider default. */
  maxTokens?: number;
  /** Sampling temperature (0–2). Undefined = provider default. */
  temperature?: number;
  /** Nucleus sampling top_p (0–1). Undefined = provider default. */
  topP?: number;
  sendSource?: UserMessageSource; // What submitted it, for host analytics; set by ChatInput.
}

export interface ChatInputHandle {
  /** Submit only if the composer still displays this host-provided seed. */
  submitSeed: (expectedMessage: string) => void;
}

interface Props {
  ref?: Ref<ChatInputHandle>;
  conversationId?: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
  onSend?: (message: string, options?: ChatOptions) => void | Promise<void>;
  /** New-chat view: create a conversation for a voice call; returns its id. */
  onStartVoice?: (options: ChatOptions) => Promise<string>;
  onInterrupt?: () => Promise<void>;
  /**
   * Add a message to the turn in progress (delivered at its next tool boundary).
   * Resolves false when the server cannot steer it; the caller then queues it.
   */
  onSteer?: (message: string) => Promise<boolean>;
  isReadOnly?: boolean;
  defaultModel?: string;
  autoFocus$: Observable<boolean>;
  value?: string;
  onChange?: Dispatch<SetStateAction<string>>;
  // Edit mode: reuse ChatInput for inline message editing with attachment support
  editMode?: boolean;
  editFiles?: string[]; // Pre-existing file paths from the message being edited
  onEditSave?: (content: string, files: string[], pendingFiles: File[], truncate: boolean) => void;
  onEditCancel?: () => void;
}

interface AttachedFile {
  name: string;
  path: string; // absolute path returned by the upload endpoint
  file?: File; // raw File object (for local buffering / preview)
  previewUrl?: string; // object URL for image preview
}

function createAttachedFiles(paths?: string[]): AttachedFile[] {
  if (!paths?.length) return [];
  return paths.map((path) => ({
    name: path.split('/').pop() || path,
    path,
  }));
}

interface ChatOptionsProps {
  selectedWorkspace: string;
  setSelectedWorkspace: (workspace: string) => void;
  selectedAgent: Agent | null;
  setSelectedAgent: (agent: Agent | null) => void;
  availableAgents: Agent[];
  agentAvatarClient: AgentAvatarClientResolver;
  streamingEnabled: boolean;
  setStreamingEnabled: (enabled: boolean) => void;
  maxTokens: number | undefined;
  setMaxTokens: (tokens: number | undefined) => void;
  temperature: number | undefined;
  setTemperature: (temperature: number | undefined) => void;
  topP: number | undefined;
  setTopP: (topP: number | undefined) => void;
  availableWorkspaces: WorkspaceProject[];
  isDisabled: boolean;
  showWorkspaceSelector: boolean;
  onAddWorkspace?: (path: string) => void;
  onOpenChatSettings?: () => void;
}

const ChatOptionsPanel: FC<ChatOptionsProps> = ({
  selectedWorkspace,
  setSelectedWorkspace,
  selectedAgent,
  setSelectedAgent,
  availableAgents,
  agentAvatarClient,
  streamingEnabled,
  setStreamingEnabled,
  maxTokens,
  setMaxTokens,
  temperature,
  setTemperature,
  topP,
  setTopP,
  availableWorkspaces,
  isDisabled,
  showWorkspaceSelector,
  onAddWorkspace,
  onOpenChatSettings,
}) => (
  <div className="space-y-8">
    {showWorkspaceSelector && availableAgents.length > 0 && (
      <div className="space-y-1">
        <Label>Agent</Label>
        <Select
          value={selectedAgent?.path || '_none'}
          onValueChange={(val) => {
            if (val === '_none') {
              setSelectedAgent(null);
            } else {
              const agent = availableAgents.find((a) => a.path === val);
              if (agent) setSelectedAgent(agent);
            }
          }}
          disabled={isDisabled}
        >
          <SelectTrigger>
            <SelectValue placeholder="No agent">
              {selectedAgent ? (
                <div className="flex items-center gap-2">
                  <AgentAvatar
                    agent={selectedAgent}
                    client={agentAvatarClient(selectedAgent)}
                    alt={selectedAgent.name}
                    className="h-4 w-4 rounded-full object-cover"
                    fallback={<Bot className="h-3.5 w-3.5" />}
                  />
                  <span>{selectedAgent.name}</span>
                </div>
              ) : (
                'No agent'
              )}
            </SelectValue>
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="_none">No agent</SelectItem>
            {availableAgents.map((agent) => (
              <SelectItem key={agent.path} value={agent.path}>
                <div className="flex items-center gap-2">
                  <AgentAvatar
                    agent={agent}
                    client={agentAvatarClient(agent)}
                    alt={agent.name}
                    className="h-4 w-4 rounded-full object-cover"
                    fallback={<Bot className="h-3.5 w-3.5" />}
                  />
                  <span>{agent.name}</span>
                </div>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
    )}

    {showWorkspaceSelector && (
      <WorkspaceSelector
        selectedWorkspace={selectedWorkspace}
        onWorkspaceChange={setSelectedWorkspace}
        workspaces={availableWorkspaces}
        disabled={isDisabled}
        showConversationCount={true}
        allowCustomPath={true}
        onAddWorkspace={onAddWorkspace}
      />
    )}

    <StreamingToggle
      streamingEnabled={streamingEnabled}
      setStreamingEnabled={setStreamingEnabled}
      isDisabled={isDisabled}
    />

    <div className="space-y-1">
      <Label htmlFor="max-tokens-input">Max tokens</Label>
      <input
        id="max-tokens-input"
        type="number"
        min={1}
        placeholder="Model default"
        value={maxTokens ?? ''}
        onChange={(e) => {
          const val = e.target.value;
          const n = Math.round(Number(val));
          setMaxTokens(val === '' || isNaN(n) ? undefined : Math.max(1, n));
        }}
        disabled={isDisabled}
        className="w-full rounded-md border border-input bg-background px-3 py-1.5 text-sm shadow-sm placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
      />
    </div>

    <div className="space-y-1">
      <Label htmlFor="temperature-input">Temperature</Label>
      <input
        id="temperature-input"
        type="number"
        min={0}
        max={2}
        step={0.1}
        placeholder="Model default"
        value={temperature ?? ''}
        onChange={(e) => {
          const val = e.target.value;
          const n = Number(val);
          setTemperature(val === '' || isNaN(n) ? undefined : Math.min(2, Math.max(0, n)));
        }}
        disabled={isDisabled}
        className="w-full rounded-md border border-input bg-background px-3 py-1.5 text-sm shadow-sm placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
      />
      <p className="text-xs text-muted-foreground">0–2 (OpenAI) · 0–1 (Anthropic/Gemini)</p>
    </div>

    <div className="space-y-1">
      <Label htmlFor="top-p-input">Top P</Label>
      <input
        id="top-p-input"
        type="number"
        min={0}
        max={1}
        step={0.05}
        placeholder="Model default"
        value={topP ?? ''}
        onChange={(e) => {
          const val = e.target.value;
          const n = Number(val);
          setTopP(val === '' || isNaN(n) ? undefined : Math.min(1, Math.max(0, n)));
        }}
        disabled={isDisabled}
        className="w-full rounded-md border border-input bg-background px-3 py-1.5 text-sm shadow-sm placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
      />
    </div>

    {onOpenChatSettings && (
      <button
        type="button"
        onClick={onOpenChatSettings}
        className="flex w-full items-center gap-2 border-t pt-4 text-sm text-muted-foreground transition-colors hover:text-foreground"
      >
        <SlidersHorizontal className="h-3.5 w-3.5" />
        Chat settings
      </button>
    )}
  </div>
);

const StreamingToggle: FC<{
  streamingEnabled: boolean;
  setStreamingEnabled: (enabled: boolean) => void;
  isDisabled: boolean;
}> = ({ streamingEnabled, setStreamingEnabled, isDisabled }) => (
  <div className="flex items-center justify-between">
    <Label htmlFor="streaming-toggle">Enable streaming</Label>
    <Switch
      id="streaming-toggle"
      checked={streamingEnabled}
      onCheckedChange={setStreamingEnabled}
      disabled={isDisabled}
    />
  </div>
);

const ModelBadge: FC<{
  model?: string;
  catalog: ReturnType<typeof useModels>;
  onModelChange: (model: string) => void;
  isDisabled: boolean;
  isLoading?: boolean;
}> = ({ model, catalog, onModelChange, isDisabled, isLoading }) => {
  const [open, setOpen] = useState(false);
  const [galleryOpen, setGalleryOpen] = useState(false);
  const openingGallery = useRef(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const { defaultModel, saveDefaultModel } = catalog;
  const { toast } = useToast();
  const [saving, setSaving] = useState(false);
  const handleSetDefault = async (id: string) => {
    setSaving(true);
    const { ok, restartRequired } = await saveDefaultModel(id);
    setSaving(false);
    if (ok) {
      toast({
        title: 'Default model updated',
        description: restartRequired
          ? 'Restart the gptme server for it to take full effect.'
          : 'New chats will use this model.',
      });
    } else {
      toast({ variant: 'destructive', title: 'Failed to set default model' });
    }
  };
  const modelInfo = catalog.models.find((m) => m.id === model);
  const displayName = modelInfo?.model || model?.split('/').pop() || model || 'Server default';

  // Show a skeleton pill while the conversation's chatConfig is still loading,
  // so we never display the wrong fallback model to the user.
  if (isLoading) {
    return (
      <div
        data-testid="model-selector"
        className="h-5 w-24 animate-pulse rounded-sm bg-muted"
        aria-label="Loading model..."
      />
    );
  }

  return (
    <>
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <Button
            ref={triggerRef}
            type="button"
            variant="ghost"
            size="sm"
            className="h-5 max-w-[200px] rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100"
            disabled={isDisabled}
            data-testid="model-selector"
            aria-label={`Model: ${displayName}`}
          >
            {modelInfo?.provider && <ProviderIcon provider={modelInfo.provider} size={10} />}
            <span className="ml-1 truncate">{displayName}</span>
            <ChevronDown className="ml-0.5 h-2 w-2 flex-shrink-0" />
          </Button>
        </PopoverTrigger>
        <PopoverContent
          className="w-80 p-0"
          align="start"
          onCloseAutoFocus={(event) => {
            // Do not steal focus back from the dialog when moving between layers.
            if (openingGallery.current) {
              event.preventDefault();
              openingGallery.current = false;
            }
          }}
        >
          <ModelPicker
            catalog={catalog}
            value={model}
            onSelect={(id) => {
              onModelChange(id);
              setOpen(false);
            }}
          />
          <div className="border-t p-1">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-8 w-full justify-start text-xs"
              onClick={() => {
                openingGallery.current = true;
                setOpen(false);
                setGalleryOpen(true);
              }}
            >
              Browse all models
            </Button>
            {model && (
              <SetDefaultModelFooter
                isDefault={defaultModel === model}
                saving={saving}
                onSave={() => void handleSetDefault(model)}
              />
            )}
          </div>
        </PopoverContent>
      </Popover>
      <Dialog open={galleryOpen} onOpenChange={setGalleryOpen}>
        {galleryOpen && (
          <ModelGallery
            catalog={catalog}
            value={model}
            onSelect={(id) => {
              onModelChange(id);
              setGalleryOpen(false);
            }}
            onSetDefault={(id) => void handleSetDefault(id)}
            defaultSaving={saving}
            onCloseAutoFocus={(event) => {
              event.preventDefault();
              triggerRef.current?.focus();
            }}
          />
        )}
      </Dialog>
    </>
  );
};

/** Footer in the model dropdown to make the current model the default for new chats.
 *
 * Uses a Bookmark icon (not the Star used for favorites) so the two controls
 * are visually distinct: ⭐ = add to favorites, 🔖 = set as default model.
 */
const SetDefaultModelFooter: FC<{ isDefault: boolean; saving: boolean; onSave: () => void }> = ({
  isDefault,
  saving,
  onSave,
}) => {
  // Use Bookmark/BookmarkCheck (distinct from the Star used for favorites)
  // so users can tell the two controls apart at a glance.
  const DefaultIcon = isDefault ? BookmarkCheck : Bookmark;
  const title = isDefault ? 'This is already your default model' : 'Set as default for new chats';

  return (
    <div>
      {/* Title lives on a non-disabled wrapper. Button uses
          `disabled:pointer-events-none`, so a title on the button itself
          cannot appear when this model is already the default. */}
      <span className="block w-full" title={title}>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 w-full justify-start text-xs font-normal"
          disabled={isDefault || saving}
          data-testid="set-default-model"
          onClick={onSave}
        >
          <DefaultIcon
            className={`mr-2 h-3.5 w-3.5 ${isDefault ? 'fill-current text-primary' : ''}`}
          />
          {isDefault ? 'Default for new chats' : 'Set as default for new chats'}
        </Button>
      </span>
    </div>
  );
};

const OptionsButton: FC<{ isDisabled: boolean; children: React.ReactNode }> = ({
  isDisabled,
  children,
}) => (
  <Popover>
    <PopoverTrigger asChild>
      <Button
        variant="ghost"
        size="sm"
        className="h-5 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100"
        disabled={isDisabled}
        aria-label="More chat options"
      >
        <Settings className="mr-0.5 h-2.5 w-2.5" />
        <span className="hidden sm:inline">Options</span>
      </Button>
    </PopoverTrigger>
    <PopoverContent className="w-80" align="start">
      {children}
    </PopoverContent>
  </Popover>
);

const SubmitButton: FC<{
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
      className={`h-7 shrink-0 rounded-full text-xs transition-colors ${
        showStop
          ? 'animate-[pulse_1s_ease-in-out_infinite] bg-red-600 px-3 text-white hover:bg-red-700'
          : showQueue
            ? 'bg-blue-600 px-3 text-white hover:bg-blue-700'
            : 'w-7 bg-primary p-0 text-primary-foreground hover:bg-primary/90'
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

const WorkspaceBadge: FC<{ workspace: string; onRemove: () => void }> = ({
  workspace,
  onRemove,
}) => {
  // Show a shortened version of the workspace path for better UX
  const displayName = workspace === '.' ? 'Current' : workspace.split('/').pop() || workspace;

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

const QueuedMessageBadge: FC<{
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
      {onRetry && !sending && (
        <Button type="button" variant="ghost" size="sm" onClick={onRetry}>
          {retryLabel ?? 'Retry send'}
        </Button>
      )}
    </Badge>
  );
};

const AttachedFileBadge: FC<{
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

export const ChatInput: FC<Props> = ({
  conversationId,
  serverId,
  onSend,
  onStartVoice,
  onInterrupt,
  onSteer,
  isReadOnly,
  defaultModel = '',
  ref,
  autoFocus$,
  value,
  onChange,
  editMode,
  editFiles,
  onEditSave,
  onEditCancel,
}) => {
  const { api, isConnected$, connectionConfig } = useApi();
  const { hideLocalConnectionHelp } = useEmbeddedContext();
  // Avatars are fetched with the owning server's auth: an <img src> can't send
  // the bearer token, so it 401s on authenticated servers (gptme#5738).
  const agentAvatarClient = useCallback<AgentAvatarClientResolver>(
    (agent) => (agent.serverId ? getClientForServer(agent.serverId) : api),
    [api]
  );
  const { toast } = useToast();
  const { workspace: sidebarSelectedWorkspace, setWorkspace: setSharedWorkspace } =
    useWorkspaceSelection();
  const sidebarSelectedAgent = use$(selectedAgent$);

  // Use dynamic models instead of static list
  const catalog = useModels();
  const { models: modelInfos, defaultModel: apiDefaultModel, isLoading: isModelsLoading } = catalog;

  // Get conversation config to read the actual model.
  // chatConfig uses a three-value sentinel:
  //   undefined = fetch not yet attempted (show loading skeleton)
  //   null      = fetch attempted but failed (clear skeleton, show fallback model)
  //   ChatConfig = successfully fetched
  const conversation$ = conversationId ? conversations$.get(conversationId) : null;
  const chatConfig = conversation$?.chatConfig?.get();
  const pendingModel = conversation$?.pendingModel?.get();
  // Use the pending model only while chatConfig is unresolved (undefined =
  // in-flight, null = fetch failed). Once a config resolves it wins even when it
  // carries no model, so a stale pendingModel can never resurface after the pill
  // has switched to the conversation's real configuration.
  const conversationModel = chatConfig ? chatConfig.chat?.model : pendingModel;
  // Show the loading skeleton when:
  //   (a) chatConfig is actively being fetched for an editable conversation — the
  //       three-value sentinel tracks this: undefined = in-flight, null = failed.
  //       Skipped when the model the user just sent with is known (pendingModel),
  //       so a freshly created conversation shows its real model immediately.
  //   (b) There IS an active conversation, no model source has resolved yet, and
  //       the /api/v2/models fetch is still in-flight — prevents briefly rendering
  //       the wrong hardcoded fallback string ('anthropic/claude-sonnet-4-6').
  //       The home picker stays visible with a "Server default" label until a
  //       model is known.
  const isChatConfigLoading =
    (!!conversationId && !isReadOnly && chatConfig === undefined && !pendingModel) ||
    (!!conversationId &&
      isModelsLoading &&
      !conversationModel &&
      !defaultModel &&
      !apiDefaultModel);

  // Unsent drafts persist in localStorage across reloads, scoped to the server
  // and credentials that own the conversation. A conversation on a server that
  // is no longer registered has no known owner, so its draft is not persisted.
  const servers = use$(serverRegistry$.servers);
  const draftOwner = serverId ? servers.find((s) => s.id === serverId) : connectionConfig;
  const storageKey = draftOwner ? composerDraftKey(draftOwner, conversationId) : null;
  // Edit mode skips localStorage — its content comes from the message being edited.
  const [internalMessage, setInternalMessage] = useComposerDraft(
    editMode ? null : storageKey,
    JSON.stringify([serverId ?? null, conversationId ?? null])
  );
  const [streamingEnabled, setStreamingEnabled] = useState(true);
  const [maxTokens, setMaxTokens] = useState<number | undefined>(undefined);
  const [temperature, setTemperature] = useState<number | undefined>(undefined);
  const [topP, setTopP] = useState<number | undefined>(undefined);

  // Track if user has explicitly selected a model (temporary override)
  const [hasExplicitModelSelection, setHasExplicitModelSelection] = useState(false);
  const [selectedModel, setSelectedModel] = useState('');

  const fallbackModel = 'anthropic/claude-sonnet-4-6';

  const configuredModel = conversationModel || defaultModel || apiDefaultModel;
  // Leave a new chat's server default unknown until it resolves.
  const effectiveModel = hasExplicitModelSelection
    ? selectedModel
    : configuredModel || (conversationId ? fallbackModel : undefined);

  const [effortDraft, setEffortDraft] = useComposerDraft(
    storageKey ? `${storageKey}-effort` : null,
    JSON.stringify([serverId ?? null, conversationId ?? null])
  );
  const modelEffortLevels = modelInfos.find(
    (m) => m.id === effectiveModel
  )?.reasoning_effort_levels;
  const effortLevels = modelEffortLevels || [];
  // Keep the draft, but omit overrides while a new chat's model is unknown.
  const requestedEffort =
    !conversationId && !effectiveModel
      ? undefined
      : effortDraft
        ? effortDraft === 'default'
          ? ''
          : effortDraft
        : chatConfig
          ? chatConfig.chat?.reasoning_effort || ''
          : undefined;
  // An unresolved config must not reset the saved effort.
  const effortIncompatible =
    modelEffortLevels !== undefined && !!requestedEffort && !effortLevels.includes(requestedEffort);
  const reasoningEffort = effortIncompatible ? '' : requestedEffort;

  // Update selectedModel when conversation config changes, but only if no explicit selection
  useEffect(() => {
    if (!hasExplicitModelSelection) {
      const newModel = conversationModel || defaultModel || apiDefaultModel || fallbackModel;
      setSelectedModel(newModel);
    }
  }, [conversationModel, defaultModel, apiDefaultModel, hasExplicitModelSelection]);

  // A refreshed server default is not a conversation switch and must not
  // discard a model the user explicitly chose for this draft.
  const modelOwnerRef = useRef<{
    conversationId: typeof conversationId;
    conversationModel: typeof conversationModel;
  } | null>(null);
  // Sync local state with store when conversation changes
  useEffect(() => {
    const previous = modelOwnerRef.current;
    if (
      previous &&
      previous.conversationId === conversationId &&
      previous.conversationModel === conversationModel
    ) {
      return;
    }
    modelOwnerRef.current = { conversationId, conversationModel };
    setHasExplicitModelSelection(false);
    setSelectedModel(conversationModel || defaultModel || apiDefaultModel || '');
    setMaxTokens(
      conversationId ? conversations$.get(conversationId)?.maxTokens?.peek() : undefined
    );
    setTemperature(
      conversationId ? conversations$.get(conversationId)?.temperature?.peek() : undefined
    );
    setTopP(conversationId ? conversations$.get(conversationId)?.topP?.peek() : undefined);
  }, [conversationId, conversationModel, defaultModel, apiDefaultModel]);

  // Keep store in sync with local generation params so regenerate/rerun see the current UI value
  useEffect(() => {
    if (conversationId) {
      setMaxTokensStore(conversationId, maxTokens);
    }
  }, [maxTokens, conversationId]);

  useEffect(() => {
    if (conversationId) {
      setTemperatureStore(conversationId, temperature);
    }
  }, [temperature, conversationId]);

  useEffect(() => {
    if (conversationId) {
      setTopPStore(conversationId, topP);
    }
  }, [topP, conversationId]);

  const [selectedWorkspace, setSelectedWorkspace] = useState<string>(
    // For new conversations, use the selected workspace from sidebar, otherwise default to '.'
    !conversationId && sidebarSelectedWorkspace
      ? sidebarSelectedWorkspace
      : !conversationId && sidebarSelectedAgent && sidebarSelectedAgent.path
        ? sidebarSelectedAgent.path
        : '.'
  );

  // Track whether workspace was explicitly selected (not derived from agent)
  const [workspaceExplicitlySelected, setWorkspaceExplicitlySelected] = useState(
    !conversationId && !!sidebarSelectedWorkspace
  );
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const inputHelpId = useId();
  // Stable string key derived from editFiles — prevents the useEffect below from
  // firing on every render due to new array references from the parent.
  const editFileKey = editFiles?.join('\0') ?? '';
  const [attachedFiles, setAttachedFiles] = useState<AttachedFile[]>(() =>
    editMode ? createAttachedFiles(editFiles) : []
  );
  const [isDragOver, setIsDragOver] = useState(false);

  const replaceAttachedFiles = useCallback((nextFiles: AttachedFile[]) => {
    setAttachedFiles((prev) => {
      prev.forEach((f) => {
        if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
      });
      return nextFiles;
    });
  }, []);

  // Revoke preview URLs and clear files
  const cleanupAndClearFiles = useCallback(() => {
    replaceAttachedFiles([]);
  }, [replaceAttachedFiles]);

  useEffect(() => {
    setIsDragOver(false);
    if (!editMode) {
      cleanupAndClearFiles();
    }
  }, [conversationId, cleanupAndClearFiles, editMode]);

  useEffect(() => {
    if (!editMode) return;
    replaceAttachedFiles(createAttachedFiles(editFiles));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editMode, editFileKey, replaceAttachedFiles]);

  // Always buffer files locally — upload happens on send, not on attach
  const attachFiles = useCallback((files: FileList | File[]) => {
    if (uploadInFlight.current) return;
    const fileArray = Array.from(files);
    if (fileArray.length === 0) return;
    setAttachedFiles((prev) => [
      ...prev,
      ...fileArray.map((f) => ({
        name: f.name,
        path: '', // set after upload on send
        file: f,
        previewUrl: f.type.startsWith('image/') ? URL.createObjectURL(f) : undefined,
      })),
    ]);
  }, []);

  // Clean up object URLs on unmount
  useEffect(() => {
    return () => {
      attachedFiles.forEach((f) => {
        if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
      });
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []); // Only on unmount

  const handleDragOver = useCallback((e: DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e: DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const relatedTarget = e.relatedTarget;
    if (relatedTarget instanceof Node && e.currentTarget.contains(relatedTarget)) {
      return;
    }
    setIsDragOver(false);
  }, []);

  const handleDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      setIsDragOver(false);
      if (e.dataTransfer.files.length > 0) {
        attachFiles(e.dataTransfer.files);
      }
    },
    [attachFiles]
  );

  const isConnected = use$(isConnected$);
  const connectionStatus = useConnectionStatus();

  // Get available workspaces and agents using reusable hooks
  const { workspaces: availableWorkspaces, addCustomWorkspace } = useWorkspaces(false);
  const { agents: availableAgents } = useAgents(false);

  // File autocomplete for @ mentions
  const fileAutocomplete = useFileAutocomplete({
    conversationId,
    enabled: isConnected && !isReadOnly,
  });

  const message = value !== undefined ? value : internalMessage;
  const setMessage = value !== undefined ? onChange || (() => {}) : setInternalMessage;

  // Persist text/options under the same server/account owner as composer drafts.
  const [messageQueue, setMessageQueue] = useMessageQueue(storageKey);
  const [editingQueuedMessage, setEditingQueuedMessage] = useState(false);
  // Keyed by queue owner: a pending send must not block another conversation's queue.
  const queueSendInFlight = useRef(new Set<string>());
  const [isUploading, setIsUploading] = useState(false);
  const uploadInFlight = useRef(false);
  // Async upload completion must not clear a different conversation's draft.
  const currentDraftKey = useRef(storageKey);
  currentDraftKey.current = storageKey;
  const submissionEpoch = useRef(0);
  const conversationEpoch = useRef(0);
  useEffect(() => {
    // A mounted composer can change conversations while an old request is pending.
    // Invalidate its callbacks as well as releasing this conversation's lock.
    submissionEpoch.current++;
    conversationEpoch.current++;
    uploadInFlight.current = false;
    setIsUploading(false);
    setEditingQueuedMessage(false);
    wasBusy.current = false;
    return () => {
      submissionEpoch.current++;
      conversationEpoch.current++;
    };
  }, [storageKey]);

  const autoFocus = use$(autoFocus$);
  const conversation = conversationId ? use$(conversations$.get(conversationId)) : undefined;
  const isGenerating = conversation?.isGenerating || !!conversation?.executingTool;
  // "Busy" also covers a pending tool confirmation or elicitation: generation
  // is paused waiting for the user, but the step isn't done. Queueing/flushing
  // must treat this as busy, otherwise a queued message flushes mid-step and the
  // server rejects it with "Generation already in progress".
  // Announced tools cover an auto-confirmed tool the server has yet to start.
  const awaitsTool = !!conversation?.pendingTool || !!conversation?.announcedTools?.length;
  const isBusy = isGenerating || awaitsTool || !!conversation?.pendingElicitation;
  // Steering joins the running turn at its next tool boundary. While the turn
  // waits on the user (tool approval, elicitation) there is no boundary coming.
  const canSteer =
    !!onSteer &&
    !editMode &&
    !!conversation?.isGenerating &&
    !awaitsTool &&
    !conversation?.pendingElicitation;
  const pendingSteers = conversation?.pendingSteers ?? [];
  // A live voice call in this conversation: typed messages go to the call.
  const voiceCall = useOptionalVoiceCall();
  const activeServerId = use$(serverRegistry$.activeServerId);
  const voiceCallHere =
    !editMode &&
    voiceCall?.state === 'recording' &&
    isCallFor(voiceCall, conversationId, serverId ?? activeServerId);
  // A live call takes typed text over its own connection, so it wins over the
  // API connection status.
  const placeholder = isReadOnly
    ? 'This is a demo conversation (read-only)'
    : voiceCallHere
      ? 'Type to the voice call (answered aloud)…'
      : connectionStatus === 'connecting'
        ? 'Connecting…'
        : !isConnected
          ? 'Connect to gptme to send messages'
          : "What's on your mind...";

  // Don't disable input while waiting for session - let users type
  // Session will be established by the time they finish typing
  const isDisabled = isReadOnly || !isConnected || isUploading;

  // Focus the textarea when autoFocus is true and component is interactive
  useEffect(() => {
    if (autoFocus && textareaRef.current && !isReadOnly && isConnected) {
      textareaRef.current.focus();
      // Reset autoFocus$ to false after focusing
      autoFocus$.set(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoFocus, isReadOnly, isConnected]);

  // Track previous busy state to detect when the whole step (generation +
  // tool execution/confirmation) completes.
  const wasBusy = useRef(false);
  const previousStorageKey = useRef(storageKey);

  // Conversation change disarms wasBusy so A's queue cannot flush through B.
  // Returning to idle A with a surviving sendable queue must re-arm, or the
  // messages sit forever with no Retry control.
  useEffect(() => {
    const switched = previousStorageKey.current !== storageKey;
    previousStorageKey.current = storageKey;
    if (!switched || isBusy) return;
    if (!messageQueue.some((queued: QueuedMessage) => !queued.uploadFailed)) return;
    wasBusy.current = true;
  }, [storageKey, isBusy, messageQueue]);

  // After a 409 requeue the busy→idle transition may already have happened (the
  // 100ms fallback timer can beat the server's release), so a transition-driven
  // retry would never fire. Re-arm the flush effect on a timer instead.
  const scheduleQueueRetry = () => {
    const owner = conversationEpoch.current;
    setTimeout(() => {
      if (conversationEpoch.current !== owner) return;
      wasBusy.current = true;
      setMessageQueue((prev) => [...prev]);
    }, 1000);
  };

  // Send next queued message once the step is fully done (not just paused for a
  // tool confirmation, which would flush mid-step).
  useEffect(() => {
    if (wasBusy.current && !isBusy && !editingQueuedMessage && messageQueue.length > 0) {
      const sendKey = storageKey ?? '';
      if (!onSend || queueSendInFlight.current.has(sendKey)) return;
      const nextMessage = messageQueue[0];
      if (nextMessage.uploadFailed || nextMessage.editDraft !== undefined || nextMessage.sending)
        return;
      // Claim against the live shared queue, not this render's snapshot: another
      // split-pane effect may already have claimed the same head in this commit.
      let claimed = false;
      // Retain the item durably until the send resolves. On reload, an
      // interrupted send requires an explicit retry (never an automatic duplicate).
      if (
        !setMessageQueue((prev) => {
          const head = prev[0];
          if (
            !head ||
            head.id !== nextMessage.id ||
            head.uploadFailed ||
            head.editDraft !== undefined ||
            head.sending
          )
            return prev;
          claimed = true;
          return [{ ...head, uploadFailed: true, sending: true }, ...prev.slice(1)];
        })
      ) {
        toast({
          variant: 'destructive',
          title: 'Could not save queued message',
          description:
            'Browser storage is full. Your queued prompt is retained; free storage before retrying.',
        });
        return;
      }
      if (!claimed) return;
      console.log('[ChatInput] Step completed, sending queued message', {
        remaining: messageQueue.length - 1,
      });
      queueSendInFlight.current.add(sendKey);
      const owner = conversationEpoch.current;
      const settle = (update: (prev: QueuedMessage[]) => QueuedMessage[]) => {
        if (setMessageQueue(update, { memoryFallback: true })) return;
        toast({
          variant: 'destructive',
          title: 'Could not save queue state',
          description:
            'Browser storage is full. The queue was updated for this tab; free storage to keep it across reloads.',
        });
      };
      const send = async () => {
        try {
          let persisted: PersistenceOutcome | undefined;
          await onSend(nextMessage.text, {
            ...nextMessage.options,
            sendSource: 'queue',
            onPersistenceOutcome: (outcome) => {
              persisted = outcome;
            },
          });
          if (persisted === 'rejected' || persisted === 'unknown') {
            const saveUnknown = persisted === 'unknown';
            settle((prev) =>
              prev.map((item) =>
                item.id === nextMessage.id
                  ? { ...item, sending: false, uploadFailed: true, saveUnknown }
                  : item
              )
            );
          } else {
            settle((prev) => prev.filter((item) => item.id !== nextMessage.id));
          }
        } catch (error: unknown) {
          // The scoped setter restores failed work to its original draft even
          // when the user switched away while the request was pending.
          const status =
            error && typeof error === 'object' && 'status' in error
              ? (error as { status: number }).status
              : undefined;
          if (error instanceof AttachmentUploadError) {
            settle((prev) => [{ ...nextMessage, uploadFailed: true }, ...prev.slice(1)]);
            if (conversationEpoch.current === owner) {
              toast({
                variant: 'destructive',
                title: 'Upload failed',
                description: 'Your queued message was not sent. Use Retry upload to try again.',
              });
            }
          } else if (status === 409) {
            console.warn('[ChatInput] Queued message got 409, requeuing', nextMessage.text);
            settle((prev) => [nextMessage, ...prev.slice(1)]);
            // Returning to idle A while this POST is pending leaves the queue
            // empty, so the switch effect cannot re-arm wasBusy. Retry whenever
            // the original draft is visible, even after conversationEpoch moved.
            if (currentDraftKey.current === storageKey) scheduleQueueRetry();
          } else {
            settle((prev) => [{ ...nextMessage, uploadFailed: true }, ...prev.slice(1)]);
            console.error('[ChatInput] Failed to send queued message:', error);
          }
        } finally {
          queueSendInFlight.current.delete(sendKey);
        }
      };
      void send();
    }
    if (!editingQueuedMessage) wasBusy.current = isBusy;
  }, [isBusy, messageQueue, onSend, toast, setMessageQueue, editingQueuedMessage, storageKey]);

  // Sync workspace from sidebar/agent selection (only for new conversations).
  // Sidebar workspace selections sync both ways. Agent default applies only when
  // the user hasn't made an explicit pick. Clearing sidebar filters always resets
  // the ChatInput badge regardless of workspaceExplicitlySelected.
  useEffect(() => {
    if (conversationId) return; // only for new conversations

    if (sidebarSelectedWorkspace === 'unknown') {
      // Catalog filter sentinel is not a filesystem path or a workspace request.
      setSelectedWorkspace('.');
      setWorkspaceExplicitlySelected(false);
    } else if (sidebarSelectedWorkspace) {
      setSelectedWorkspace(sidebarSelectedWorkspace);
      setWorkspaceExplicitlySelected(true);
    } else if (sidebarSelectedAgent?.path && !workspaceExplicitlySelected) {
      setSelectedWorkspace(sidebarSelectedAgent.path);
    } else if (!sidebarSelectedWorkspace && !sidebarSelectedAgent) {
      // Sidebar cleared — reset ChatInput workspace badge
      setSelectedWorkspace('.');
      setWorkspaceExplicitlySelected(false);
    }
  }, [conversationId, sidebarSelectedWorkspace, sidebarSelectedAgent, workspaceExplicitlySelected]);

  // Wrapper function for explicit workspace selection
  const handleWorkspaceChange = (workspace: string) => {
    setSelectedWorkspace(workspace);
    setWorkspaceExplicitlySelected(workspace !== '.');
    // Share selection with the sidebar, Tasks and Sessions on this server/account.
    setSharedWorkspace(workspace === '.' ? '' : workspace);
  };

  // Edit mode: save with truncate option. Lock the composer for the whole
  // pending save so later edits cannot disappear when the editor unmounts.
  const handleEditSave = useCallback(
    async (truncate: boolean) => {
      if (!onEditSave || uploadInFlight.current) return;
      const existingPaths = attachedFiles.filter((f) => f.path && !f.file).map((f) => f.path);
      const newFiles = attachedFiles.filter((f) => f.file).map((f) => f.file!);
      const epoch = ++submissionEpoch.current;
      uploadInFlight.current = true;
      setIsUploading(true);
      try {
        await onEditSave(message, existingPaths, newFiles, truncate);
      } finally {
        if (submissionEpoch.current === epoch) {
          uploadInFlight.current = false;
          setIsUploading(false);
        }
      }
    },
    [onEditSave, attachedFiles, message]
  );

  const submitMessage = async (
    sendSource: UserMessageSource = 'composer',
    delivery: 'steer' | 'queue' = 'steer'
  ) => {
    // In edit mode, save instead of send
    if (editMode) {
      if (message.trim() || attachedFiles.length > 0) {
        await handleEditSave(false);
      }
      return;
    }

    if (!onSend || uploadInFlight.current) return;

    // During a voice call in this conversation, typed text goes to the call
    // (the voice model answers aloud; the turn is added to the chat by the
    // voice server) instead of starting a text-agent step. Attachments cannot
    // go over the call, so a message with files still uses the normal send.
    if (voiceCallHere && message.trim() && attachedFiles.length === 0) {
      if (voiceCall?.sendText(message.trim())) {
        setMessage('');
        if (typeof window !== 'undefined' && storageKey) {
          localStorage.removeItem(storageKey);
        }
        if (textareaRef.current) textareaRef.current.style.height = '';
      }
      return;
    }

    // Files are always buffered locally — pass raw File objects for upload on send
    const pendingFiles =
      attachedFiles.length > 0
        ? attachedFiles.filter((f) => f.file).map((f) => f.file!)
        : undefined;
    // Also include any already-uploaded file paths (shouldn't happen with new flow, but defensive)
    const uploadedPaths =
      attachedFiles.length > 0 ? attachedFiles.filter((f) => f.path).map((f) => f.path) : undefined;

    if (isBusy) {
      // Plain text mid-turn steers the running turn. Attachments, commands and
      // an explicit Alt+Enter wait in the queue until the turn is done.
      if (
        delivery === 'steer' &&
        canSteer &&
        message.trim() &&
        !message.trimStart().startsWith('/') &&
        attachedFiles.length === 0
      ) {
        const steered = message;
        const owner = conversationEpoch.current;
        try {
          if (await onSteer!(steered)) {
            // Keep a newer draft the user typed while the request was pending.
            if (conversationEpoch.current === owner) {
              setMessage((current) => (current === steered ? '' : current));
              if (typeof window !== 'undefined' && storageKey) {
                localStorage.removeItem(storageKey);
              }
              if (textareaRef.current) textareaRef.current.style.height = '';
            }
            return;
          }
          // Rejected before it was queued: fall through to the normal queue.
        } catch (error) {
          console.error('[ChatInput] Steering failed:', error);
          toast({
            variant: 'destructive',
            title: 'Could not steer the running turn',
            description: 'Your message is still in the composer. Use Alt+Enter to queue it.',
          });
          return;
        }
      }
      // If there's a message, queue it instead of interrupting
      if (message.trim() || attachedFiles.length > 0) {
        console.log('[ChatInput] Queueing message for after generation completes', {
          queueLength: messageQueue.length + 1,
        });
        // Capture options at queue time to preserve user's intent
        try {
          const saved = setMessageQueue((prev) => [
            ...prev,
            {
              text: message,
              options: {
                model: hasExplicitModelSelection ? effectiveModel : undefined,
                reasoningEffort,
                stream: streamingEnabled,
                workspace: selectedWorkspace || undefined,
                files: uploadedPaths,
                pendingFiles,
                maxTokens,
                temperature,
                topP,
              },
            },
          ]);
          if (!saved) throw new Error('Queue storage unavailable');
        } catch {
          toast({
            variant: 'destructive',
            title: 'Could not save queued message',
            description:
              'Your message is still in the composer. Free browser storage before trying again.',
          });
          return;
        }
        setMessage('');
        cleanupAndClearFiles();
        // Clear localStorage draft since we're queueing it
        if (typeof window !== 'undefined' && storageKey) {
          localStorage.removeItem(storageKey);
        }
        // Reset textarea height
        if (textareaRef.current) {
          textareaRef.current.style.height = '';
        }
      } else if (onInterrupt) {
        // No message text, so interrupt (covers both isGenerating and pendingTool states)
        console.log('[ChatInput] Interrupting generation...', { isBusy });
        try {
          await onInterrupt();
          console.log('[ChatInput] Generation interrupted successfully', { isBusy });
        } catch (error) {
          console.error('[ChatInput] Error interrupting generation:', error);
        }
      }
    } else if (message.trim() || attachedFiles.length > 0) {
      const sentMessage = message;
      const sentOptions = {
        model: hasExplicitModelSelection ? effectiveModel : undefined,
        reasoningEffort,
        stream: streamingEnabled,
        workspace: selectedWorkspace || undefined,
        files: uploadedPaths,
        pendingFiles,
        maxTokens,
        temperature,
        topP,
      };
      const draftKey = storageKey;
      const epoch = ++submissionEpoch.current;
      const owner = conversationEpoch.current;
      let draftCleared = false;
      const clearSubmittedDraft = () => {
        if (
          draftCleared ||
          submissionEpoch.current !== epoch ||
          currentDraftKey.current !== draftKey
        )
          return;
        draftCleared = true;
        uploadInFlight.current = false;
        setIsUploading(false);
        setMessage('');
        cleanupAndClearFiles();
        if (textareaRef.current) textareaRef.current.style.height = '';
      };
      const hasPendingFiles = !!pendingFiles?.length;
      if (hasPendingFiles) {
        uploadInFlight.current = true;
        setIsUploading(true);
      } else {
        clearSubmittedDraft();
      }
      try {
        await onSend(sentMessage, {
          ...sentOptions,
          sendSource,
          ...(hasPendingFiles ? { onFilesUploaded: clearSubmittedDraft } : {}),
        });
        // Also support onSend implementations that do not use the upload callback.
        if (hasPendingFiles) clearSubmittedDraft();
      } catch (error) {
        const status =
          error && typeof error === 'object' && 'status' in error
            ? (error as { status: number }).status
            : undefined;
        if (status === 409 && !(error instanceof AttachmentUploadError)) {
          // The captured setter belongs to the original draft, even if another
          // conversation is visible now. Only its active composer may retry.
          setMessageQueue((prev) => [{ text: sentMessage, options: sentOptions }, ...prev]);
          clearSubmittedDraft();
          if (currentDraftKey.current === draftKey) {
            scheduleQueueRetry();
          }
        } else {
          if (conversationEpoch.current !== owner || currentDraftKey.current !== draftKey) return;
          console.error('[ChatInput] Failed to send message:', error);
          if (hasPendingFiles) {
            toast({
              variant: 'destructive',
              title: 'Message not sent',
              description: 'Check the attached files and try Send again.',
            });
          }
        }
      } finally {
        // The upload callback may already have released the composer and a
        // newer send may be uploading. Do not unlock that newer submission.
        if (!draftCleared && submissionEpoch.current === epoch) {
          uploadInFlight.current = false;
          setIsUploading(false);
        }
      }
    }
  };

  // Host auto-send uses exactly the same settings, attachments and draft cleanup
  // as Enter. Never submit a seed that has since been edited or replaced.
  useImperativeHandle(ref, () => ({
    submitSeed: (expectedMessage) => {
      if (message === expectedMessage && isConnected && !isReadOnly && !editMode) {
        void submitMessage('seed');
      }
    },
  }));

  const handleFormSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitMessage();
  };

  // Runs before the shell's own Enter/Escape handling. Returns true when the
  // file autocomplete has fully consumed the keystroke (navigation, or a
  // Tab/Enter selection), so the shell should not also treat it as submit.
  const handleKeyDownCapture = (e: React.KeyboardEvent<HTMLTextAreaElement>): boolean => {
    if (!fileAutocomplete.state.isOpen) {
      // Alt+Enter: wait for the turn to finish instead of steering it.
      if (e.key === 'Enter' && e.altKey && !e.shiftKey && !e.nativeEvent.isComposing) {
        e.preventDefault();
        void submitMessage('composer', 'queue');
        return true;
      }
      return false;
    }
    const handled = fileAutocomplete.handleKeyDown(e);
    if (!handled) return false;
    // If Tab or Enter was pressed with a selection, apply it
    if (
      (e.key === 'Tab' || e.key === 'Enter') &&
      fileAutocomplete.state.files[fileAutocomplete.state.selectedIndex]
    ) {
      const newValue = fileAutocomplete.selectFile(
        fileAutocomplete.state.files[fileAutocomplete.state.selectedIndex]
      );
      setMessage(newValue);
    }
    return true;
  };

  const handleEscape = () => {
    // If autocomplete is open, close it first
    if (fileAutocomplete.state.isOpen) {
      fileAutocomplete.close();
      return;
    }

    // In edit mode, cancel editing
    if (editMode && onEditCancel) {
      onEditCancel();
      return;
    }

    // If busy (generating or pending tool confirmation), interrupt
    if (isBusy && onInterrupt) {
      console.log('[ChatInput] Escape pressed, interrupting generation...');
      onInterrupt();
    }

    // Always blur the input on Escape
    textareaRef.current?.blur();
  };

  const handleTranscript = useCallback(
    (text: string) => {
      setMessage((prev) => (prev ? prev + ' ' + text.trim() : text.trim()));
    },
    [setMessage]
  );

  const handlePaste = useCallback(
    (e: React.ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;

      const imageFiles: File[] = [];
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) imageFiles.push(file);
        }
      }

      if (imageFiles.length > 0) {
        e.preventDefault(); // Don't paste the image as text
        attachFiles(imageFiles);
      }
    },
    [attachFiles]
  );

  // Auto-resize is handled by PromptTextarea itself; this only updates
  // message state and the file autocomplete popup.
  const handleTextareaValueChange = (newValue: string, cursorPos: number) => {
    if (isDisabled) return;
    setMessage(newValue);
    fileAutocomplete.handleInputChange(newValue, cursorPos);
  };

  return (
    <form onSubmit={handleFormSubmit}>
      <p id={inputHelpId} className="sr-only">
        Press Enter to send, Shift Enter for a new line, and Escape to cancel, stop generation, or
        leave the message field. While the agent works, Enter steers the running turn and Alt Enter
        queues the message until it is done.
      </p>
      {/* Hidden file input */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        className="hidden"
        aria-label="Attach files"
        disabled={isDisabled}
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            attachFiles(e.target.files);
          }
          // Reset so the same file can be selected again
          e.target.value = '';
        }}
      />
      <div className="flex flex-col gap-2">
        {/* Show attached files */}
        {attachedFiles.length > 0 && (
          <div className="flex flex-wrap items-center gap-1">
            {attachedFiles.map((file, index) => (
              <AttachedFileBadge
                key={`${file.name}-${index}`}
                name={file.name}
                previewUrl={file.previewUrl}
                disabled={isUploading}
                onRemove={() =>
                  setAttachedFiles((prev) => {
                    const removed = prev[index];
                    if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
                    return prev.filter((_, i) => i !== index);
                  })
                }
              />
            ))}
          </div>
        )}
        {/* Steering messages the server accepted but has not added to the turn yet */}
        {pendingSteers.length > 0 && (
          <div className="flex flex-wrap items-center gap-1" data-testid="pending-steers">
            {pendingSteers.map((text, index) => (
              <Badge
                key={`${index}:${text}`}
                variant="outline"
                className="flex items-center gap-1.5 border-amber-500 bg-amber-50 dark:bg-amber-950"
                title={text}
              >
                <Clock className="h-3 w-3 text-amber-600" />
                <span className="text-xs text-amber-700 dark:text-amber-300">
                  Steering at next tool call: {text.length > 30 ? text.slice(0, 30) + '...' : text}
                </span>
              </Badge>
            ))}
          </div>
        )}
        {/* Show queued messages indicator */}
        {messageQueue.length > 0 && (
          <div className="flex flex-wrap items-center gap-1">
            {messageQueue.map((msg: QueuedMessage, index: number) => (
              <QueuedMessageBadge
                key={msg.id}
                message={msg.text}
                sending={msg.sending}
                editDraft={msg.editDraft}
                onDraftChange={(editDraft) =>
                  setMessageQueue((prev) =>
                    prev.map((item) => (item.id === msg.id ? { ...item, editDraft } : item))
                  )
                }
                onRestore={
                  msg.missingFiles?.length
                    ? () => {
                        if (message.trim() || attachedFiles.length) {
                          toast({
                            title: 'Composer is not empty',
                            description:
                              'Save or send the current draft before restoring this queued prompt.',
                          });
                          return;
                        }
                        setMessage(msg.editDraft ?? msg.text);
                        setHasExplicitModelSelection(!!msg.options.model);
                        if (msg.options.model) setSelectedModel(msg.options.model);
                        setStreamingEnabled(msg.options.stream ?? true);
                        setMaxTokens(msg.options.maxTokens);
                        setTemperature(msg.options.temperature);
                        setTopP(msg.options.topP);
                        if (msg.options.workspace) setSelectedWorkspace(msg.options.workspace);
                        setAttachedFiles(createAttachedFiles(msg.options.files));
                        setMessageQueue((prev) => prev.filter((_, i) => i !== index));
                        textareaRef.current?.focus();
                      }
                    : undefined
                }
                missingFiles={msg.missingFiles}
                saveUnknown={msg.saveUnknown}
                retryLabel={msg.options.pendingFiles?.length ? 'Retry upload' : 'Retry send'}
                onEditingChange={(editing) => {
                  setEditingQueuedMessage(editing);
                  if (!editing) wasBusy.current = true;
                }}
                onEdit={(text) => {
                  const saved = setMessageQueue((prev) =>
                    prev.map((item) => (item.id === msg.id ? { ...item, text } : item))
                  );
                  if (!saved)
                    toast({
                      variant: 'destructive',
                      title: 'Could not save queued message',
                      description:
                        'Browser storage is full. Your edit is still open; free storage and save again.',
                    });
                  return saved;
                }}
                onClear={() => {
                  // A failed upload never starts generation, so discarding it
                  // must re-arm the flush for messages waiting behind it.
                  if (index === 0 && msg.uploadFailed) wasBusy.current = true;
                  setMessageQueue((prev) => prev.filter((_, i) => i !== index));
                }}
                onRetry={
                  msg.uploadFailed && !msg.missingFiles?.length
                    ? () => {
                        // The server may already hold this prompt; reposting would duplicate it.
                        if (
                          msg.saveUnknown &&
                          !window.confirm(
                            'This prompt may already be saved. Check the conversation history first. Send it again anyway?'
                          )
                        )
                          return;
                        wasBusy.current = true;
                        setMessageQueue((prev) =>
                          prev.map((item, i) =>
                            i === index
                              ? { ...item, uploadFailed: false, saveUnknown: undefined }
                              : item
                          )
                        );
                      }
                    : undefined
                }
              />
            ))}
          </div>
        )}
        <div className="flex">
          <Computed>
            {() => (
              <div
                className={`relative flex flex-1 ${isDragOver ? 'rounded-[1.2rem] ring-2 ring-primary ring-offset-2' : ''}`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
              >
                {/* Drag overlay */}
                {isDragOver && (
                  <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center rounded-[1.2rem] bg-primary/10">
                    <span className="text-sm font-medium text-primary">Drop files to attach</span>
                  </div>
                )}
                {/* File autocomplete dropdown */}
                <FileAutocomplete
                  files={fileAutocomplete.state.files}
                  selectedIndex={fileAutocomplete.state.selectedIndex}
                  onSelect={(file) => {
                    const newValue = fileAutocomplete.selectFile(file);
                    setMessage(newValue);
                  }}
                  onHover={fileAutocomplete.setSelectedIndex}
                  isOpen={fileAutocomplete.state.isOpen}
                  query={fileAutocomplete.state.query}
                />
                <PromptTextarea
                  ref={textareaRef}
                  value={message}
                  data-testid={editMode ? 'edit-input' : 'chat-input'}
                  onValueChange={handleTextareaValueChange}
                  onSubmit={() => void submitMessage()}
                  onEscape={handleEscape}
                  onKeyDownCapture={handleKeyDownCapture}
                  onPaste={handlePaste}
                  placeholder={editMode ? 'Edit message...' : placeholder}
                  aria-label={editMode ? 'Edit message' : 'Chat message'}
                  aria-describedby={inputHelpId}
                  className={
                    editMode
                      ? 'max-h-[min(42vh,300px)] min-h-[60px] resize-none overflow-y-auto pb-12 sm:pb-8'
                      : 'max-h-[min(42vh,400px)] min-h-[60px] resize-none overflow-y-auto rounded-[1.2rem] pb-9'
                  }
                  disabled={isDisabled}
                  autoFocus={editMode}
                />

                {editMode ? (
                  /* Edit mode: minimal toolbar with attach + save/cancel */
                  <div className="absolute bottom-1.5 left-1.5 right-1.5 flex items-center justify-between">
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-5 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100"
                      onClick={() => fileInputRef.current?.click()}
                      title="Attach files"
                      disabled={isDisabled}
                    >
                      <Paperclip className="mr-0.5 h-2.5 w-2.5" />
                      Attach
                    </Button>
                    <div className="flex items-center gap-1">
                      <Button
                        type="button"
                        size="sm"
                        className="h-6 px-2 text-xs"
                        onClick={() => void handleEditSave(false)}
                        disabled={isDisabled || (!message.trim() && attachedFiles.length === 0)}
                      >
                        Save
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="secondary"
                        className="h-6 px-2 text-xs"
                        onClick={() => void handleEditSave(true)}
                        disabled={isDisabled || (!message.trim() && attachedFiles.length === 0)}
                      >
                        Save & Re-run
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        className="h-6 px-2 text-xs"
                        onClick={onEditCancel}
                      >
                        <X className="mr-0.5 h-3 w-3" />
                        Cancel
                      </Button>
                    </div>
                  </div>
                ) : (
                  /* Normal mode: full toolbar */
                  <div className="absolute bottom-1 left-1.5 right-1 flex items-center gap-2">
                    <div className="flex min-w-0 flex-1 flex-nowrap items-center gap-1.5 overflow-x-auto overflow-y-hidden pr-1 sm:gap-2">
                      {(!hideLocalConnectionHelp ||
                        !isDefaultLocalServerUrl(draftOwner?.baseUrl || connectionConfig.baseUrl) ||
                        isConnected ||
                        !!conversationModel ||
                        !!defaultModel ||
                        !!apiDefaultModel ||
                        hasExplicitModelSelection) && (
                        <ModelBadge
                          model={effectiveModel}
                          catalog={catalog}
                          onModelChange={(model: string) => {
                            setSelectedModel(model);
                            setHasExplicitModelSelection(true);
                          }}
                          isDisabled={isDisabled}
                          isLoading={isChatConfigLoading}
                        />
                      )}
                      {/* Models that report no effort levels get no control; an
                          unknown catalog keeps it so a saved choice stays visible. */}
                      {!(modelEffortLevels !== undefined && effortLevels.length === 0) && (
                        <Select
                          value={reasoningEffort || 'default'}
                          onValueChange={setEffortDraft}
                          disabled={isDisabled || isChatConfigLoading || effortLevels.length === 0}
                        >
                          <SelectTrigger
                            aria-label={`Reasoning effort: ${reasoningEffort || 'default'}`}
                            title={
                              effortIncompatible
                                ? `${requestedEffort} is unsupported by this model. Using Default (inherit).`
                                : `Reasoning effort: ${reasoningEffort || 'Default (inherits server configuration)'}`
                            }
                            className="h-5 w-auto shrink-0 gap-1 border-0 px-1.5 text-[10px] text-muted-foreground shadow-none [&>svg:last-child]:h-3 [&>svg:last-child]:w-3"
                          >
                            <Brain className="h-3 w-3" aria-hidden="true" />
                            {/* Default shows the icon only; an explicit level shows its name. */}
                            <SelectValue>{reasoningEffort || null}</SelectValue>
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="default">Default</SelectItem>
                            {modelEffortLevels === undefined && requestedEffort && (
                              <SelectItem value={requestedEffort}>{requestedEffort}</SelectItem>
                            )}
                            {effortLevels.map((level) => (
                              <SelectItem key={level} value={level}>
                                {level}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      )}
                      {effortIncompatible && (
                        <span role="status" className="shrink-0 text-[10px] text-muted-foreground">
                          {requestedEffort} unsupported; using Default
                        </span>
                      )}
                      {/* File attach button */}
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        className="h-5 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100"
                        disabled={isDisabled}
                        onClick={() => fileInputRef.current?.click()}
                        title="Attach files"
                        aria-label="Attach files"
                      >
                        <Paperclip className="mr-0.5 h-2.5 w-2.5" />
                        <span className="hidden sm:inline">Attach</span>
                      </Button>

                      <OptionsButton isDisabled={isDisabled}>
                        <ChatOptionsPanel
                          selectedWorkspace={selectedWorkspace}
                          setSelectedWorkspace={handleWorkspaceChange}
                          selectedAgent={sidebarSelectedAgent}
                          setSelectedAgent={(agent) => selectedAgent$.set(agent)}
                          availableAgents={availableAgents}
                          agentAvatarClient={agentAvatarClient}
                          streamingEnabled={streamingEnabled}
                          setStreamingEnabled={setStreamingEnabled}
                          maxTokens={maxTokens}
                          setMaxTokens={setMaxTokens}
                          temperature={temperature}
                          setTemperature={setTemperature}
                          topP={topP}
                          setTopP={setTopP}
                          availableWorkspaces={availableWorkspaces}
                          isDisabled={isDisabled}
                          showWorkspaceSelector={!conversationId}
                          onAddWorkspace={(path: string) => {
                            console.log('[ChatInput] Adding new workspace:', path);
                            addCustomWorkspace(path);
                          }}
                          onOpenChatSettings={
                            conversationId
                              ? () => {
                                  rightSidebarActiveTab$.set('settings');
                                  rightSidebarVisible$.set(true);
                                }
                              : undefined
                          }
                        />
                      </OptionsButton>

                      {/* Agent badge for new conversations */}
                      {!conversationId && sidebarSelectedAgent && (
                        <AgentBadge
                          agent={sidebarSelectedAgent}
                          agentAvatarClient={agentAvatarClient}
                          onRemove={() => selectedAgent$.set(null)}
                        />
                      )}

                      {/* Workspace badge for new conversations */}
                      {!conversationId &&
                        selectedWorkspace &&
                        selectedWorkspace !== '.' &&
                        workspaceExplicitlySelected && (
                          <WorkspaceBadge
                            workspace={selectedWorkspace}
                            onRemove={() => handleWorkspaceChange('.')}
                          />
                        )}
                    </div>

                    <div className="flex shrink-0 items-center gap-1">
                      <SpeechInputButton
                        onTranscript={handleTranscript}
                        disabled={isDisabled || isGenerating}
                      />
                      {conversationId ? (
                        <VoiceButton conversationId={conversationId} serverId={serverId} />
                      ) : (
                        onStartVoice && (
                          <VoiceButton
                            startConversation={() =>
                              onStartVoice({
                                model: hasExplicitModelSelection ? effectiveModel : undefined,
                                reasoningEffort,
                                workspace: selectedWorkspace || undefined,
                              })
                            }
                          />
                        )
                      )}
                      {canSteer && !!message.trim() && (
                        <Button
                          type="button"
                          variant="ghost"
                          className="h-7 shrink-0 rounded-full px-2 text-xs"
                          disabled={isDisabled}
                          title="Queue until the turn is done (Alt+Enter)"
                          aria-label="Queue message"
                          onClick={() => void submitMessage('composer', 'queue')}
                        >
                          <Clock className="mr-1 h-3 w-3" />
                          Queue
                        </Button>
                      )}
                      <SubmitButton
                        isBusy={isBusy}
                        isDisabled={isDisabled}
                        hasText={!!message.trim() || attachedFiles.length > 0}
                        steers={canSteer && !attachedFiles.length}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </Computed>
        </div>
      </div>
    </form>
  );
};
