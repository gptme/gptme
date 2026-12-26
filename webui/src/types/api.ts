import type { Message, StreamingMessage } from './conversation';

// Server connection health summary (from /api/v2/server/health)
export interface ServerHealthSlot {
  id: string;
  generating: boolean;
  elapsed_seconds: number | null;
}

// GET /api/v2 — server identity and feature capabilities
export interface ServerInfo {
  version?: string;
  api_version?: number;
  contract_revision?: number;
  capabilities?: Record<string, boolean>;
  /** Workspace for new conversations that name none (server --default-workspace). */
  default_workspace?: { path: string; agent_name?: string | null } | null;
}

// GET /api/v2/voice — realtime voice availability, as configured on the server
export interface VoiceProviderStatus {
  id: string;
  label: string;
  available: boolean;
  reason: string | null;
}

export interface VoiceStatus {
  available: boolean;
  reason: string | null;
  providers: VoiceProviderStatus[];
  default_provider: string | null;
}

// POST /api/v2/conversations/<id>/voice/session — single-use WebSocket ticket,
// or (gateway mode) where to get one from a shared voice gateway
export type VoiceSessionTicket =
  | {
      mode?: undefined;
      provider: string;
      ticket: string;
      path: string;
      expires_in: number;
    }
  | {
      mode: 'gateway';
      provider: string;
      ticket_url: string;
    };

export interface ServerHealth {
  session_count: number;
  generating_count: number;
  idle_count: number;
  health: 'green' | 'yellow' | 'red';
  slots: ServerHealthSlot[];
}

// Active server-side session (from /api/v2/sessions)
export interface ActiveSession {
  id: string;
  conversation_id: string | null;
  model: string | null;
  message_count: number;
  generating: boolean;
  elapsed_seconds: number | null;
  created_at: string;
  last_activity: string;
}

// External session catalog item (from /api/v2/external-sessions)
export interface ExternalSessionCatalogItem {
  id: string;
  session_id: string;
  harness: string;
  session_name: string | null;
  project: string | null;
  model: string | null;
  started_at: string | null;
  last_activity: string | null;
  capabilities: string[];
  trajectory_path: string;
}

export type SessionAttributionSource = 'metadata' | 'override' | 'default' | 'unknown';

// One row of the unified native + external catalog (from /api/v2/session-catalog).
// Identity contract: gptme/server/session_catalog.py (gptme/gptme#5693).
export interface SessionCatalogItem {
  source: { key: string; harness: string; session_id: string };
  // Viewer route, not source identity. External routes carry the discovery window.
  route: { kind: 'native' | 'external'; id: string; days?: number };
  harness: string;
  name: string | null;
  model: string | null;
  started_at: string | null;
  last_activity: string | null;
  workspace: { path: string | null; source: SessionAttributionSource };
  agent: { name: string | null; path: string | null; source: SessionAttributionSource };
  runtime_state: 'running' | 'idle' | 'unknown';
}

export interface SessionCatalogProvider {
  name: string;
  status: 'available' | 'unavailable' | 'error';
  mode?: string;
  reason: string | null;
  truncated: boolean;
  scan: Record<string, unknown> | null;
}

export interface SessionCatalogFacets {
  workspace: Record<string, number>;
  agent: Record<string, number>;
  harness: Record<string, number>;
  kind: Record<string, number>;
}

export interface SessionCatalogResponse {
  sessions: SessionCatalogItem[];
  total: number;
  offset: number;
  limit: number;
  facets: SessionCatalogFacets;
  providers: SessionCatalogProvider[];
}

export interface SessionCatalogQuery {
  background?: boolean;
  workspace?: string;
  agent?: string;
  harness?: string;
  kind?: 'native' | 'external';
  limit?: number;
  offset?: number;
  days?: number;
  // Ask the server to re-probe external provider availability (recovery after
  // an install) instead of serving a cached failed detection.
  refresh?: boolean;
}

// Normalized transcript message (see gptme_sessions.transcript.NormalizedMessage)
export interface NormalizedMessage {
  role: 'user' | 'assistant' | 'system' | 'tool_result';
  // Server's to_dict() omits falsy fields, so a tool-call-only turn has no content.
  content?: string;
  timestamp?: string;
  tool_name?: string;
  tool_input?: Record<string, unknown>;
  tool_result?: string;
  is_error?: boolean;
}

// External session detail (from /api/v2/external-sessions/:id)
export interface ExternalSessionDetail {
  id: string;
  transcript: Record<string, unknown> & { messages?: NormalizedMessage[] };
}

export type SkillReputationBand = 'excellent' | 'good' | 'neutral' | 'low' | 'blocked';

export interface SkillReputation {
  score: number | null;
  band: SkillReputationBand;
  band_label: string;
  blocked: boolean;
  computed_at: string | null;
}

export interface SkillRegistryItem {
  name: string;
  description: string;
  path: string;
  category: string;
  install_count: number;
  reputation: SkillReputation;
}

export interface SkillListResponse {
  skills: SkillRegistryItem[];
}

export interface ApiErrorDetails {
  message?: string;
  type?: string;
  code?: string;
  status?: number;
  [key: string]: unknown;
}

// Error response from any endpoint
export interface ApiError {
  error: string | ApiErrorDetails;
  status?: number;
}

// Request to create a conversation
export interface CreateConversationRequest {
  messages: Message[];
  config?: {
    chat?: {
      model?: string;
      stream?: boolean;
      workspace?: string;
    };
  };
}

// Request to send a message
export interface SendMessageRequest extends Message {
  branch?: string;
  client_id?: string;
}

// Agent info returned with conversation
export interface AgentInfo {
  // Absent when GPTME_AGENT_COLOR is set but the conversation has no agent project.
  name?: string;
  avatar?: string;
  color?: string | null;
}

// User identity info from global config
export interface UserInfo {
  name: string;
  avatar?: string;
  color?: string | null;
}

// Response from /api/conversations/<logfile>
export interface ConversationResponse {
  id: string;
  name: string;
  log: (Message | StreamingMessage)[];
  logfile: string;
  logdir?: string;
  branches: Record<string, Message[]>;
  workspace: string;
  agent?: AgentInfo;
  // Pagination metadata (only present when limit param was used)
  total_messages?: number;
  has_more?: boolean;
  // Cursor for the next older page = absolute index of log[0] (present when has_more=true)
  before?: number;
}

export enum ToolFormat {
  MARKDOWN = 'markdown',
  XML = 'xml',
  TOOL = 'tool',
}

export interface McpServerConfig {
  name: string;
  enabled: boolean;
  command: string;
  args: string[];
  env: Record<string, string>;
}

export interface McpConfig {
  enabled: boolean;
  auto_start: boolean;
  servers: McpServerConfig[];
}

/** User/project MCP state a conversation follows; names and switches only. */
export interface InheritedMcpConfig {
  enabled: boolean;
  auto_start: boolean;
  servers: Pick<McpServerConfig, 'name' | 'enabled'>[];
}

export type ApprovalPolicy = 'ask' | 'session';

export interface ChatConfig {
  chat: {
    name: string | null;
    model: string | null;
    reasoning_effort?: string | null;
    tools: string[] | null;
    tool_format: ToolFormat | null;
    stream: boolean;
    interactive: boolean;
    workspace: string;
    system_prompt?: string | null;
    // Sampling overrides. null/undefined = provider/model default.
    temperature?: number | null;
    top_p?: number | null;
    max_tokens?: number | null;
    context_budget?: number | null;
    // Read-only here: saved tool approval policy, set via setApprovalPolicy.
    approval_policy?: ApprovalPolicy | null;
  };
  env: Record<string, string>;
  mcp: McpConfig;
  // Read-only. Set by the server when the conversation has no `mcp` of its own.
  inherited_mcp?: InheritedMcpConfig;
  // Read-only. Absolute workspace path; `chat.workspace` abbreviates home as `~`.
  workspace_path?: string;
}
