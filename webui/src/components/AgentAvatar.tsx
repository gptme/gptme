import type { FC } from 'react';
import { Bot } from 'lucide-react';
import { useAgentAvatar, type AgentAvatarServer } from '@/hooks/useAgentAvatar';
import { cn } from '@/lib/utils';
import type { Agent } from '@/utils/workspaceUtils';

export type AgentAvatarSize = 'xs' | 'sm' | 'md' | 'lg';

interface AgentAvatarProps {
  agent: Pick<Agent, 'name' | 'path' | 'hasAvatar'>;
  server: AgentAvatarServer | null | undefined;
  size?: AgentAvatarSize;
  alt?: string;
  className?: string;
  fallbackClassName?: string;
}

const SIZE_CONFIG: Record<
  AgentAvatarSize,
  { container: string; bot: string; initials: string; inlineIconOnly?: boolean }
> = {
  xs: { container: 'h-4 w-4', bot: 'h-3 w-3', initials: 'text-[9px]', inlineIconOnly: true },
  sm: { container: 'h-4 w-4', bot: 'h-3.5 w-3.5', initials: 'text-[9px]', inlineIconOnly: true },
  md: { container: 'h-10 w-10', bot: 'h-5 w-5', initials: 'text-sm' },
  lg: { container: 'h-12 w-12', bot: 'h-6 w-6', initials: 'text-base' },
};

function getAgentInitials(name?: string): string {
  const parts = name?.trim().split(/\s+/).filter(Boolean).slice(0, 2);
  if (!parts?.length) return '';
  return parts.map((part) => part[0]?.toUpperCase() ?? '').join('');
}

export const AgentAvatar: FC<AgentAvatarProps> = ({
  agent,
  server,
  size = 'md',
  alt,
  className,
  fallbackClassName,
}) => {
  const canLoad = Boolean(agent.hasAvatar && agent.path && server?.baseUrl);
  const { src, error, onError } = useAgentAvatar(server, agent.path, canLoad);
  const cfg = SIZE_CONFIG[size];

  if (canLoad && src && !error) {
    return (
      <img
        src={src}
        alt={alt ?? agent.name}
        className={cn(cfg.container, 'shrink-0 rounded-full object-cover', className)}
        onError={onError}
      />
    );
  }

  if (canLoad && error) {
    const initials = getAgentInitials(agent.name);
    if (initials) {
      return (
        <div
          aria-label={alt === '' ? undefined : `${agent.name} avatar`}
          aria-hidden={alt === '' ? true : undefined}
          className={cn(
            cfg.container,
            'flex shrink-0 select-none items-center justify-center rounded-full bg-muted font-medium text-muted-foreground',
            cfg.initials,
            fallbackClassName,
            className
          )}
        >
          <span aria-hidden="true">{initials}</span>
        </div>
      );
    }
  }

  if (cfg.inlineIconOnly && !fallbackClassName) {
    return <Bot className={cn(cfg.bot, 'shrink-0', className)} />;
  }

  return (
    <div
      className={cn(
        cfg.container,
        'flex shrink-0 items-center justify-center rounded-full bg-muted',
        fallbackClassName,
        className
      )}
    >
      <Bot className={cfg.bot} />
    </div>
  );
};
