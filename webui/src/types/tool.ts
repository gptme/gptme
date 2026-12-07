export interface ToolParameter {
  name: string;
  type: string;
  description: string;
  required: boolean;
}

export interface Tool {
  name: string;
  desc: string;
  instructions: string;
  block_types: string[];
  is_mcp: boolean;
  is_available: boolean | null;
  disabled_by_default: boolean;
  parameters: ToolParameter[];
  enabled?: boolean | null;
  model_exposed?: boolean | null;
  native_name?: string | null;
  unavailable_reason?: string | null;
}

export interface ToolListResponse {
  tools: Tool[];
}

export interface ConversationToolsResponse extends ToolListResponse {
  conversation_id: string;
  state: 'not_initialized' | 'last_generation' | 'stale' | 'unavailable';
  reason?: string | null;
  observed_at: string | null;
  model: string | null;
  tool_format: string | null;
}
