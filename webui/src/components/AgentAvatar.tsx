import { useState, type FC, type ReactNode } from 'react';
import { Bot, X } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { useAgentAvatar, type AgentAvatarClient } from '@/hooks/useAgentAvatar';
import type { Agent } from '@/utils/workspaceUtils';

/** Resolves the API client that owns an agent, for fetching its avatar with auth. */
export type AgentAvatarClientResolver = (agent: Agent) => AgentAvatarClient | null;

interface AgentAvatarProps {
  /** Client for the server that owns the agent; null skips loading. */
  client: AgentAvatarClient | null | undefined;
  /** Agent workspace path; null/undefined (or no avatar) renders the fallback. */
  path: string | null | undefined;
  alt: string;
  className?: string;
  /** Rendered while loading, when there is no avatar, and when loading fails. */
  fallback: ReactNode;
}

/** An agent avatar fetched with the server's auth, with a fallback placeholder. */
export const AgentAvatar: FC<AgentAvatarProps> = ({ client, path, alt, className, fallback }) => {
  const { src } = useAgentAvatar(client, path);
  const [brokenSrc, setBrokenSrc] = useState<string | null>(null);

  if (!src || src === brokenSrc) return <>{fallback}</>;
  return <img src={src} alt={alt} className={className} onError={() => setBrokenSrc(src)} />;
};

/** Removable badge for the agent selected for a new conversation. */
export const AgentBadge: FC<{
  agent: Agent;
  agentAvatarClient: AgentAvatarClientResolver;
  onRemove: () => void;
}> = ({ agent, agentAvatarClient, onRemove }) => (
  <Badge variant="secondary" className="flex items-center gap-1.5 pr-1">
    <div className="flex items-center gap-1.5">
      <AgentAvatar
        client={agent.hasAvatar ? agentAvatarClient(agent) : null}
        path={agent.path}
        alt={agent.name}
        className="h-4 w-4 rounded-full object-cover"
        fallback={<Bot className="h-3 w-3" />}
      />
      <span className="text-xs">{agent.name}</span>
    </div>
    <Button
      variant="ghost"
      size="sm"
      onClick={onRemove}
      className="h-4 w-4 p-0 hover:bg-destructive/20"
      aria-label={`Remove agent ${agent.name}`}
    >
      <X className="h-2.5 w-2.5" />
    </Button>
  </Badge>
);
