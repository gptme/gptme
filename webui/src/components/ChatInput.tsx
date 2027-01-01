import { X, Bot, Clock, Paperclip, SlidersHorizontal, Brain, Pencil } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { PromptTextarea } from '@/components/PromptTextarea';
import { AttachedFileBadge, OptionsButton, SubmitButton } from '@/components/ChatInputControls';
import { NewChatFolder } from '@/components/NewChatFolder';
import {
  useState,
  useEffect,
  useRef,
  useId,
  useCallback,
  useImperativeHandle,
  useLayoutEffect,
  type Ref,
  type RefObject,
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
import { unconfirmedSteerId } from '@/utils/conversationTurnActions';
import { isDefaultLocalServerUrl } from '@/utils/localServer';
import { useComposerDraft } from '@/hooks/useComposerDraft';
import { useMessageQueue, type QueuedMessage } from '@/hooks/useMessageQueue';
import { useControlledDraftRevision, useSteerSubmission } from '@/hooks/useSteerSubmission';
import { AttachmentUploadError } from '@/utils/api';
import { useConnectionStatus } from '@/hooks/useConnectionStatus';
import { Badge } from '@/components/ui/badge';
import { ModelBadge } from '@/components/ModelBadge';
import { useProviderConfigured } from '@/hooks/useProviderConfigured';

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
import { isTurnRunning } from '@/utils/turnState';
import { selectedAgent$, rightSidebarVisible$, rightSidebarActiveTab$ } from '@/stores/sidebar';
import { useNewChatWorkspaces } from '@/hooks/useNewChatWorkspaces';
import { useWorkspaceSelection } from '@/hooks/useWorkspaceSelection';
import { ServerDefaultWorkspaceSelector } from '@/components/WorkspaceSelector';
import type { WorkspaceProject, Agent } from '@/utils/workspaceUtils';
import { useModels } from '@/hooks/useModels';
import { useToast } from '@/components/ui/use-toast';
import { acceptFiles, droppedFolders } from '@/utils/attachments';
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

/** A model picked in the composer that nothing was sent with yet. */
export type PickedModel = Pick<ChatOptions, 'model' | 'reasoningEffort'>;

interface Props {
  ref?: Ref<ChatInputHandle>;
  /** Holds this composer's picked model, so Retry in the same pane can use it. */
  pickedModelRef?: RefObject<PickedModel | undefined>;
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
  onSteer?: (message: string, queuedId?: string) => Promise<boolean>;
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
      <ServerDefaultWorkspaceSelector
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
  pickedModelRef,
  autoFocus$,
  value,
  onChange,
  editMode,
  editFiles,
  onEditSave,
  onEditCancel,
}) => {
  const { api, isConnected$, connectionConfig } = useApi();
  const { hideLocalConnectionHelp, getSendBlockedReason } = useEmbeddedContext();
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
  const providerConfigured = useProviderConfigured(serverId);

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
  const [internalMessage, setInternalMessage, clearSubmittedDraft] = useComposerDraft(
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
  // Without a provider the hardcoded fallback is a model that cannot answer.
  const unpickedModel =
    configuredModel || (conversationId && providerConfigured !== false ? fallbackModel : undefined);
  const effectiveModel = hasExplicitModelSelection ? selectedModel : unpickedModel;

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

  useEffect(() => {
    if (!pickedModelRef || !hasExplicitModelSelection) return;
    pickedModelRef.current = { model: selectedModel, reasoningEffort };
    return () => {
      pickedModelRef.current = undefined;
    };
  }, [pickedModelRef, hasExplicitModelSelection, selectedModel, reasoningEffort, conversationId]);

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
  const blockedId = useId();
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
  const attachFiles = useCallback((files: FileList | File[], folders?: Set<File>) => {
    if (uploadInFlight.current) return;
    const fileArray = acceptFiles(Array.from(files), attachedFilesRef.current, folders);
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

  // Revoke preview URLs on unmount via a ref; a []-deps cleanup would see only the first list.
  const attachedFilesRef = useRef(attachedFiles);
  attachedFilesRef.current = attachedFiles;
  useEffect(() => {
    return () => {
      attachedFilesRef.current.forEach((f) => {
        if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
      });
    };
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
      attachFiles(e.dataTransfer.files, droppedFolders(e.dataTransfer));
    },
    [attachFiles]
  );

  const isConnected = use$(isConnected$);
  const connectionStatus = useConnectionStatus();

  // Get available workspaces and agents using reusable hooks
  const newChatWorkspaces = useNewChatWorkspaces(!conversationId);
  const { agents: availableAgents } = useAgents(false);

  // File autocomplete for @ mentions
  const fileAutocomplete = useFileAutocomplete({
    conversationId,
    enabled: isConnected && !isReadOnly,
  });

  const message = value !== undefined ? value : internalMessage;
  const { revision: controlledRevision, setMessage: setControlledMessage } =
    useControlledDraftRevision(value, onChange);
  const setMessage = value !== undefined ? setControlledMessage : setInternalMessage;

  // Persist text/options under the same server/account owner as composer drafts.
  const [messageQueue, setMessageQueue] = useMessageQueue(storageKey);
  const { submitSteer, isSteering, steerInFlight, wasBusy } = useSteerSubmission(
    storageKey,
    setMessage,
    setMessageQueue,
    value !== undefined ? () => true : clearSubmittedDraft,
    controlledRevision
  );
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
  const isGenerating = !!conversation && isTurnRunning(conversation);
  // "Busy" also covers a pending tool confirmation or elicitation: generation
  // is paused waiting for the user, but the step isn't done. Queueing/flushing
  // must treat this as busy, otherwise a queued message flushes mid-step and the
  // server rejects it with "Generation already in progress".
  // Announced tools cover an auto-confirmed tool the server has yet to start.
  const awaitsTool = !!conversation?.pendingTool || !!conversation?.announcedTools?.length;
  const isBusy = isGenerating || awaitsTool || !!conversation?.pendingElicitation;
  // The host knows the server would refuse the next message. Typing, files and
  // the model menu stay usable; only what starts or steers a turn waits.
  const hostBlockFor = (model: string | undefined) =>
    getSendBlockedReason?.(draftOwner?.baseUrl ?? '', model);
  // Steering joins the running turn at its next tool boundary. While the turn
  // waits on the user (tool approval, elicitation) there is no boundary coming.
  // It runs on that turn's model, whatever the menu shows now.
  const canSteer =
    !!onSteer &&
    !editMode &&
    isGenerating &&
    !awaitsTool &&
    !conversation?.pendingElicitation &&
    !hostBlockFor(unpickedModel);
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

  // A reconnect (every token refresh is one) must not swallow typing: only sending waits for it.
  const isTypingDisabled = isReadOnly || isUploading;
  const isDisabled = isTypingDisabled || !isConnected;

  const hostBlock = hostBlockFor(effectiveModel);
  // A queued message goes to the model it was written for; one queued without a
  // pick runs on the conversation's own model, whatever the menu shows now.
  const queueBlocked = !!hostBlockFor(messageQueue[0]?.options.model ?? unpickedModel);
  // Text for a live voice call does not go through the refused server request.
  const shownBlock = voiceCallHere && attachedFiles.length === 0 ? undefined : hostBlock;
  // Saving an edit sends nothing; only its re-run waits.
  const sendBlocked = !!shownBlock && !editMode;

  // Focus the textarea when autoFocus is true and component is interactive
  useEffect(() => {
    if (autoFocus && textareaRef.current && !isReadOnly && isConnected) {
      textareaRef.current.focus();
      // Reset autoFocus$ to false after focusing
      autoFocus$.set(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoFocus, isReadOnly, isConnected]);

  // A disabled field loses the focus, and so does one that is replaced (WelcomeView
  // does that when the account becomes known). Without this, whoever types in the first
  // second of a new chat types the rest into nothing.
  const focusLost = useRef(false);
  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    if (isDisabled) {
      focusLost.current = document.activeElement === textarea;
    } else if (focusLost.current) {
      focusLost.current = false;
      if (!document.activeElement || document.activeElement === document.body) textarea.focus();
    }
  }, [isDisabled]);
  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    return () => {
      if (textarea && document.activeElement === textarea) autoFocus$.set(true);
    };
  }, [autoFocus$]);

  // Track previous busy state to detect when the whole step (generation +
  // tool execution/confirmation) completes.
  const resume = useRef({ key: null as string | null, pending: false });

  // Conversation change disarms wasBusy so A's queue cannot flush through B.
  // Returning to idle A with a surviving sendable queue must re-arm, or the
  // messages sit forever with no Retry control. Until A's event stream is back,
  // idle may only mean that the running turn isn't known yet. If the stream was
  // given up, try anyway: a send that fails gets its Retry.
  const streamReady =
    conversation?.isConnected !== false || conversation.connectionStatus === 'disconnected';
  useEffect(() => {
    if (resume.current.key !== storageKey) resume.current = { key: storageKey, pending: true };
    if (!resume.current.pending || (!isBusy && !streamReady)) return;
    resume.current.pending = false;
    if (isBusy || !messageQueue.some((queued: QueuedMessage) => !queued.uploadFailed)) return;
    wasBusy.current = true;
  }, [storageKey, isBusy, messageQueue, streamReady]);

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
    // Held, not dropped: wasBusy stays armed, so the queue goes on after the block.
    if (queueBlocked && !isBusy) return;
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
          if (nextMessage.retrySteerId) {
            if (!onSteer) throw new Error('Cannot confirm the queued steer');
            if (await onSteer(nextMessage.text, nextMessage.retrySteerId)) {
              // Confirmation starts no turn, so nothing else will wake the next item.
              if (currentDraftKey.current === storageKey) wasBusy.current = true;
              settle((prev) => prev.filter((item) => item.id !== nextMessage.id));
              return;
            }
          }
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
  }, [
    isBusy,
    messageQueue,
    onSend,
    onSteer,
    toast,
    setMessageQueue,
    editingQueuedMessage,
    storageKey,
    queueBlocked,
    streamReady,
  ]);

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
    if (!isConnected) return; // the text stays in the box
    // In edit mode, save instead of send
    if (editMode) {
      if (message.trim() || attachedFiles.length > 0) {
        await handleEditSave(false);
      }
      return;
    }

    if (!onSend || uploadInFlight.current || steerInFlight.current) return;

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

    // An empty composer may still stop the running turn below.
    if (sendBlocked && (message.trim() || attachedFiles.length > 0)) return;

    // Files are always buffered locally — pass raw File objects for upload on send
    const pendingFiles =
      attachedFiles.length > 0
        ? attachedFiles.filter((f) => f.file).map((f) => f.file!)
        : undefined;
    // Also include any already-uploaded file paths (shouldn't happen with new flow, but defensive)
    const uploadedPaths =
      attachedFiles.length > 0 ? attachedFiles.filter((f) => f.path).map((f) => f.path) : undefined;

    const plainText =
      attachedFiles.length === 0 && message.trim() && !message.trimStart().startsWith('/');
    const retrySteerId =
      onSteer && storageKey && plainText ? unconfirmedSteerId(storageKey, message) : undefined;
    if (onSteer && plainText && ((delivery === 'steer' && canSteer) || (!isBusy && retrySteerId))) {
      await submitSteer(
        message,
        {
          model: hasExplicitModelSelection ? effectiveModel : undefined,
          reasoningEffort,
          stream: streamingEnabled,
          workspace: selectedWorkspace || undefined,
          maxTokens,
          temperature,
          topP,
        },
        onSteer
      );
      return;
    }

    if (isBusy) {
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
              // Only the first queued copy retries the original send.
              retrySteerId:
                retrySteerId && !prev.some((item) => item.retrySteerId === retrySteerId)
                  ? retrySteerId
                  : undefined,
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
      // Enter in an empty composer never stops the turn: the Stop button and
      // Escape do. With an approval card open, the keypress goes on to the
      // card, which says "Press Enter to execute".
      if (
        e.key === 'Enter' &&
        !e.shiftKey &&
        !e.nativeEvent.isComposing &&
        !editMode &&
        isBusy &&
        !message.trim() &&
        attachedFiles.length === 0
      ) {
        // A held key must not send a message and then approve its first tool.
        if (e.repeat || !conversation?.pendingTool) e.preventDefault();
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
      completeFile(fileAutocomplete.state.files[fileAutocomplete.state.selectedIndex]);
    }
    return true;
  };

  // The browser puts the cursor at the end when the value is set from outside.
  const cursorAfterCompletion = useRef<number | null>(null);
  const completeFile = (file: Parameters<typeof fileAutocomplete.selectFile>[0]) => {
    const { value, cursorPosition } = fileAutocomplete.selectFile(file);
    if (value === message) return;
    cursorAfterCompletion.current = cursorPosition;
    setMessage(value);
  };
  useLayoutEffect(() => {
    const position = cursorAfterCompletion.current;
    if (position === null) return;
    cursorAfterCompletion.current = null;
    textareaRef.current?.setSelectionRange(position, position);
  }, [message]);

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

      // Office programs add a picture of the copied text or cells. A copied image
      // has no plain text, and an image file has no HTML.
      const types = Array.from(items, (item) => item.type);
      if (types.includes('text/plain') && types.includes('text/html')) return;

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
    if (isTypingDisabled) return;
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
            {pendingSteers.map(({ clientId, content: text }) => (
              <Badge
                key={clientId}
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
                    prev.map((item) =>
                      item.id === msg.id && item.text !== text
                        ? { ...item, text, retrySteerId: undefined }
                        : item
                    )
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
        {shownBlock && (
          <p id={blockedId} className="px-3 text-xs text-muted-foreground">
            {shownBlock}
          </p>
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
                  onSelect={completeFile}
                  onHover={fileAutocomplete.setSelectedIndex}
                  isOpen={fileAutocomplete.state.isOpen}
                  query={fileAutocomplete.state.query}
                />
                <PromptTextarea
                  ref={textareaRef}
                  value={message}
                  data-testid={editMode ? 'edit-input' : 'chat-input'}
                  data-chat-composer={editMode ? undefined : ''}
                  onValueChange={handleTextareaValueChange}
                  onSubmit={() => void submitMessage()}
                  onEscape={handleEscape}
                  onKeyDownCapture={handleKeyDownCapture}
                  onPaste={handlePaste}
                  placeholder={editMode ? 'Edit message...' : placeholder}
                  aria-label={editMode ? 'Edit message' : 'Chat message'}
                  aria-describedby={shownBlock ? `${inputHelpId} ${blockedId}` : inputHelpId}
                  className={
                    editMode
                      ? 'max-h-[min(42vh,300px)] min-h-[60px] resize-none overflow-y-auto pb-12 coarse:pb-14 sm:pb-8 coarse:sm:pb-14'
                      : 'max-h-[min(42vh,400px)] min-h-[60px] resize-none overflow-y-auto rounded-[1.2rem] pb-9 coarse:min-h-[84px] coarse:pb-12'
                  }
                  disabled={isTypingDisabled}
                  autoFocus={editMode}
                />

                {editMode ? (
                  /* Edit mode: minimal toolbar with attach + save/cancel */
                  <div className="absolute bottom-1.5 left-1.5 right-1.5 flex items-center justify-between">
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-5 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100 coarse:h-11 coarse:min-w-9"
                      onClick={() => fileInputRef.current?.click()}
                      title="Attach files (PDF, Word, Excel and PowerPoint are read as text)"
                      aria-label="Attach files"
                      disabled={isDisabled}
                    >
                      <Paperclip className="mr-0.5 h-2.5 w-2.5 coarse:mr-0 coarse:h-4 coarse:w-4" />
                      <span className="hidden sm:inline">Attach</span>
                    </Button>
                    <div className="flex items-center gap-0.5 sm:gap-1">
                      <Button
                        type="button"
                        size="sm"
                        className="h-6 px-2 text-xs coarse:h-11"
                        onClick={() => void handleEditSave(false)}
                        disabled={isDisabled || (!message.trim() && attachedFiles.length === 0)}
                      >
                        Save
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="secondary"
                        className="h-6 px-2 text-xs coarse:h-11"
                        onClick={() => void handleEditSave(true)}
                        disabled={
                          isDisabled ||
                          !!hostBlock ||
                          (!message.trim() && attachedFiles.length === 0)
                        }
                      >
                        Save & Re-run
                      </Button>
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        className="h-6 px-2 text-xs coarse:h-11"
                        onClick={onEditCancel}
                        aria-label="Cancel"
                      >
                        <X className="h-3 w-3 coarse:h-4 coarse:w-4 sm:mr-0.5" />
                        <span className="hidden sm:inline">Cancel</span>
                      </Button>
                    </div>
                  </div>
                ) : (
                  /* Normal mode: full toolbar. It lies over the textarea: opaque, so long
                     text does not show behind the controls, and a tap between them
                     focuses the textarea. A disabled button must catch its own tap, or
                     it would count as a gap. Popovers bubble their clicks here too. */
                  <div
                    className="absolute bottom-px left-px right-px flex items-center gap-2 rounded-b-[1.2rem] bg-background pb-[3px] pl-[5px] pr-[3px] [&_button:disabled]:pointer-events-auto"
                    data-testid="composer-toolbar"
                    onClick={({ target, currentTarget }) => {
                      if (!(target instanceof Element) || !currentTarget.contains(target)) return;
                      if (!target.closest('button')) textareaRef.current?.focus();
                    }}
                  >
                    <div className="flex min-w-0 flex-1 flex-nowrap items-center gap-1.5 overflow-x-auto overflow-y-hidden pr-1 coarse:gap-0.5 sm:gap-2">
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
                          noProvider={providerConfigured === false && !effectiveModel}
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
                            className="h-5 w-auto shrink-0 gap-1 border-0 px-1.5 text-[10px] text-muted-foreground shadow-none coarse:h-11 coarse:min-w-10 coarse:shrink-0 [&>svg:last-child]:h-3 [&>svg:last-child]:w-3"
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
                        className="h-5 rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100 coarse:h-11 coarse:min-w-10 coarse:shrink-0"
                        disabled={isDisabled}
                        onClick={() => fileInputRef.current?.click()}
                        title="Attach files (PDF, Word, Excel and PowerPoint are read as text)"
                        aria-label="Attach files"
                      >
                        <Paperclip className="mr-0.5 h-2.5 w-2.5 coarse:mr-0 coarse:h-4 coarse:w-4" />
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
                          availableWorkspaces={newChatWorkspaces.workspaces}
                          isDisabled={isDisabled}
                          showWorkspaceSelector={!conversationId}
                          onAddWorkspace={(path: string) => {
                            console.log('[ChatInput] Adding new workspace:', path);
                            newChatWorkspaces.addCustomWorkspace(path);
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

                      {!conversationId && (
                        <NewChatFolder
                          workspace={selectedWorkspace}
                          isExplicit={workspaceExplicitlySelected}
                          serverDirectory={newChatWorkspaces.serverDirectory}
                          serverDefault={newChatWorkspaces.serverDefault}
                          chooseFolder={newChatWorkspaces.chooseFolder}
                          isDisabled={isDisabled}
                          onChange={handleWorkspaceChange}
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
                          className="h-7 shrink-0 rounded-full px-2 text-xs coarse:h-11"
                          disabled={isDisabled || isSteering || sendBlocked}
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
                        isDisabled={
                          isDisabled ||
                          isSteering ||
                          (sendBlocked && (!!message.trim() || attachedFiles.length > 0))
                        }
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
