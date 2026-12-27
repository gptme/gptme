import type { ConversationSummary } from '@/types/conversation';

export interface WorkspaceProject {
  path: string;
  name: string;
  conversationCount: number;
  lastUsed: string;
}

export interface Agent {
  name: string;
  path: string;
  description?: string;
  hasAvatar: boolean;
  /** Set when the configured avatar is an external http(s) URL rather than a workspace file. */
  avatarUrl?: string;
  conversationCount: number;
  lastUsed: string;
  urls?: Record<string, string>;
  serverId?: string;
  serverName?: string;
}

export function matchesAgent(
  conversation: ConversationSummary,
  agent: Pick<Agent, 'path' | 'serverId'>
): boolean {
  return conversation.agent_path === agent.path && conversation.serverId === agent.serverId;
}

// For now, we'll use a simple heuristic to detect agents
// Agents might be workspaces with certain naming patterns or special files
export function isAgentWorkspace(path: string | undefined): boolean {
  if (!path) return false;
  // Simple heuristic: consider workspaces with "agent" in the name as agents
  const pathLower = path.toLowerCase();
  return (
    pathLower.includes('agent') || pathLower.includes('bot') || pathLower.includes('assistant')
  );
}

// Extract unique workspaces from conversation summaries
export function extractWorkspacesFromConversations(
  conversations: ConversationSummary[]
): WorkspaceProject[] {
  const workspaceMap = new Map<string, WorkspaceProject>();

  // Extract workspace information from conversation summaries
  for (const conversation of conversations) {
    // Skip demo conversations (readonly)
    if (conversation.readonly || !conversation.workspace) continue;

    const workspace = conversation.workspace;
    const name = folderName(workspace);
    const lastUsed = new Date(conversation.modified * 1000).toISOString(); // Convert Unix timestamp to ISO string

    if (workspaceMap.has(workspace)) {
      const existing = workspaceMap.get(workspace)!;
      existing.conversationCount += 1;
      // Use the most recent timestamp
      if (new Date(lastUsed) > new Date(existing.lastUsed)) {
        existing.lastUsed = lastUsed;
      }
    } else {
      workspaceMap.set(workspace, {
        path: workspace,
        name,
        conversationCount: 1,
        lastUsed,
      });
    }
  }

  const result = Array.from(workspaceMap.values()).sort(
    (a, b) => new Date(b.lastUsed).getTime() - new Date(a.lastUsed).getTime()
  );

  return result;
}

/** The last part of a folder's path, on Windows too. */
export function folderName(path: string): string {
  return path.split(/[\\/]/).pop() || path;
}

// Format path by shortening home directory to ~
export function formatPath(path: string): string {
  if (!path) return path;

  // Get home directory - in browser environment, we'll use common patterns
  const homePatterns = ['/Users/', '/home/'];

  for (const homePattern of homePatterns) {
    const homeIndex = path.indexOf(homePattern);
    if (homeIndex === 0) {
      // Find the next slash after the username
      const nextSlashIndex = path.indexOf('/', homePattern.length);
      if (nextSlashIndex > 0) {
        // Replace the home directory part with ~
        return '~' + path.substring(nextSlashIndex);
      } else {
        // The path is just the home directory
        return '~';
      }
    }
  }

  return path;
}

/** An external http(s) avatar URL, which the browser can load directly without our auth. */
function externalAvatarUrl(avatar: string | undefined): string | undefined {
  return avatar && /^https?:\/\//i.test(avatar) ? avatar : undefined;
}

// Extract unique agents from conversation summaries
export function extractAgentsFromConversations(conversations: ConversationSummary[]): Agent[] {
  const agentMap = new Map<string, Agent>();
  // modified time of the conversation each agent's avatar came from: the most recent wins.
  const avatarModified = new Map<string, number>();

  // Extract agent information from conversation summaries
  for (const conversation of conversations) {
    if (!conversation.agent_path) continue;

    const agentPath = conversation.agent_path;
    const agentName = conversation.agent_name || agentPath.split('/').pop() || 'Unknown Agent';
    const lastUsed = new Date(conversation.modified * 1000).toISOString(); // Convert Unix timestamp to ISO string

    const key = JSON.stringify([conversation.serverId ?? null, agentPath]);
    if (agentMap.has(key)) {
      const existing = agentMap.get(key)!;
      existing.conversationCount += 1;
      // Use the most recent timestamp; prefer URLs from the most recent conversation
      if (new Date(lastUsed) > new Date(existing.lastUsed)) {
        existing.lastUsed = lastUsed;
        if (conversation.agent_urls) {
          existing.urls = conversation.agent_urls;
        }
      } else if (!existing.urls && conversation.agent_urls) {
        existing.urls = conversation.agent_urls;
      }
      if (conversation.agent_avatar) {
        existing.hasAvatar = true;
        if (conversation.modified > (avatarModified.get(key) ?? -Infinity)) {
          avatarModified.set(key, conversation.modified);
          existing.avatarUrl = externalAvatarUrl(conversation.agent_avatar);
        }
      }
    } else {
      if (conversation.agent_avatar) avatarModified.set(key, conversation.modified);
      agentMap.set(key, {
        serverId: conversation.serverId,
        serverName: conversation.serverName,
        name: agentName,
        path: agentPath,
        description: formatPath(agentPath),
        hasAvatar: !!conversation.agent_avatar,
        avatarUrl: externalAvatarUrl(conversation.agent_avatar),
        conversationCount: 1,
        lastUsed,
        urls: conversation.agent_urls,
      });
    }
  }

  const result = Array.from(agentMap.values()).sort(
    (a, b) => new Date(b.lastUsed).getTime() - new Date(a.lastUsed).getTime()
  );

  return result;
}
