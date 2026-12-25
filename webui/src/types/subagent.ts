/** One run from `GET /api/v2/conversations/<id>/subagents`. */
export interface ServerSubagentRun {
  agent_id: string;
  /** `running`, a terminal status, or `unknown` when no outcome was recorded. */
  status: string;
  /** Same clock and format as message timestamps. */
  started_at: string;
  /** Run time so far, or the recorded duration of a finished run. */
  elapsed_s: number | null;
  execution_mode: string;
  prompt_preview: string;
  progress: string | null;
  result: string | null;
  result_truncated: boolean;
  tool_uses: number | null;
  /** The run's own conversation, when it can be opened. */
  conversation_id: string | null;
}

export interface SubagentListResponse {
  subagents: ServerSubagentRun[];
}
