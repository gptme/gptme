export type MessageRole = 'user' | 'assistant' | 'system' | 'tool';

export interface MessageUsage {
  input_tokens?: number;
  output_tokens?: number;
  cache_read_tokens?: number;
  cache_creation_tokens?: number;
}

/** External context a tool result holds. Never carries arguments or result content. */
export interface SourceDescriptor {
  /** Recognizable origin, e.g. the MCP server name. */
  provider: string;
  /** What kind of lookup ran, e.g. the tool's title. */
  label: string;
  /** True only when the tool declares itself read-only. */
  read_only?: boolean;
}

export interface MessageMetadata {
  /** What a slash command answered; the model does not reply to it. */
  command_output?: boolean;
  model?: string;
  /** The subprovider that actually served the request (set when OpenRouter auto-routed
   *  to a different provider than what the model string alone implies). Format:
   *  "openrouter/vendor/model@provider-slug", e.g. "openrouter/deepseek/deepseek-v4-flash-0731@together" */
  resolved_model?: string;
  cost?: number;
  usage?: MessageUsage;
  tool?: string;
  /** Output's call index within the assistant message, including markdown/XML calls. */
  tool_call?: number;
  approval_source?: 'risk_class' | 'turn' | 'session_policy' | null;
  risk_class?: string | null;
  approval_reason?: string | null;
  tool_status?: 'failed' | 'denied';
  /** Set on the system notice announcing a subagent's result. */
  subagent_completion?: { agent_id: string; status: string };
  /** External context this tool result holds, declared by the tool. */
  sources?: SourceDescriptor[];
  /** Set on user-role messages the harness sent itself (completion nudges). */
  harness_nudge?: boolean;
  /** Hidden marker: the turn ended on an empty reply after a tool result. */
  empty_reply?: boolean;
  /** Set on generated user messages that are context for the model, not a request. */
  context_only?: boolean;
  /** Set on the user message that starts a compaction checkpoint turn. */
  compaction_checkpoint_view?: string;
  /** The `_sendId` the message was sent with, by any window. */
  client_id?: string;
}

export type ToolApproval = Pick<
  MessageMetadata,
  'approval_source' | 'risk_class' | 'approval_reason'
>;

export interface Message {
  role: MessageRole;
  content: string;
  timestamp?: string;
  files?: string[];
  /** Content hash of each attached file, keyed by its `files` entry. */
  file_hashes?: Record<string, string>;
  hide?: boolean;
  call_id?: string;
  metadata?: MessageMetadata;
  /** Client-only: tracks send status for optimistic messages */
  _status?: 'pending' | 'sent' | 'failed';
  /** Client-only: error message when _status is 'failed' */
  _error?: string;
  /** Client-only: synthesized by the page (e.g. watch_event notices), never stored server-side. */
  _synthetic?: true;
  /** Client-only: sent along with the message; the server echoes it in `message_added`. */
  _sendId?: string;
  /** Client-only: the server's own time of a message sent from here. */
  _savedAt?: string;
  /** Client-only: persistence outcome and generation settings for explicit Retry. */
  _retry?: {
    /** Persisted system diagnostics belonging to attempts of this prompt. */
    diagnostics?: string[];
    /** Exact same-turn history at refusal; Retry must not include newer activity. */
    continuation?: Pick<Message, 'role' | 'content' | 'timestamp'>[];
    /** `uncreated`: the first message of a chat whose creation failed. */
    persistence: 'saved' | 'rejected' | 'unknown' | 'uncreated';
    /** `/step` failed ambiguously after the prompt was saved; clear once a reply follows. */
    stepUnconfirmed?: true;
    options: {
      model?: string;
      reasoningEffort?: string;
      stream?: boolean;
      maxTokens?: number;
      temperature?: number;
      topP?: number;
    };
  };
}

export interface StreamingMessage extends Message {
  isComplete: boolean;
}

export interface ToolUse {
  tool: string;
  args: string[] | null;
  content: string | null;
  // Native tool-call arguments; sent alongside args/content when present
  kwargs?: Record<string, unknown> | null;
  // Non-editable confirmation metadata, not part of the execution content
  confirmation_header?: string | null;
  // False when the server would refuse an edit of this call; absent on older servers
  editable?: boolean;
  // Why the guardrail warns about this call, in words for the user
  guardrail_warning?: string | null;
  // What a save changes in the file that is there now; absent for a new file
  diff?: string;
}

export interface ConversationSummary {
  id: string;
  name: string;
  created?: number; // Unix timestamp of first message
  modified: number; // Unix timestamp of last file modification
  messages?: number; // Message count. Always populated from list endpoint (fast path) since PR #2833.
  message_count?: number; // Stable alias for `messages`, same value. Added in PR #2833.
  last_updated?: number; // Stable alias for `modified`. Added in PR #2833.
  branch?: string;
  workspace?: string;
  readonly?: boolean; // For demo conversations
  agent_name?: string;
  agent_path?: string;
  agent_avatar?: string;
  agent_urls?: Record<string, string>;
  last_message_role?: 'user' | 'assistant';
  last_message_preview?: string;
  serverId?: string; // which server this conversation is from (multi-backend)
  serverName?: string; // display name for the server label
  // Cost/token summary (populated by server when detail=True)
  total_cost?: number;
  total_input_tokens?: number;
  total_output_tokens?: number;
  total_cache_read_tokens?: number;
  total_cache_creation_tokens?: number;
  // Metadata sidecar fields (populated by server from metadata.toml)
  starred?: boolean;
  description?: string | null;
  tags?: string[];
  pinned_order?: number | null;
  // Client-only: set when this entry is an external session merged into the list
  _externalSession?: {
    id: string; // original external session id (for API calls and selection)
    harness: string;
    label: string;
  };
}

export interface GenerateCallbacks {
  onToken?: (token: string) => void;
  onComplete?: (message: Message) => void;
  onToolOutput?: (message: Message) => void;
  onError?: (error: string, message?: Message) => void;
}

/** A failed model request that the server is about to attempt again. */
export interface GenerationRetry {
  attempt: number;
  maxAttempts: number;
  /** Seconds until the next attempt. */
  delay: number;
  reason: string;
}

/** A conversation found by what was said in it (GET /api/v2/search/messages). */
export interface TextHit {
  id: string;
  /** Client-only identity of the server that returned this hit. */
  serverId?: string;
  name: string;
  modified: number;
  /** Absolute position in the log of the first matching message. */
  message_index: number;
  role: string;
  /** The line around the match, in three parts. */
  before: string;
  match: string;
  after: string;
}
