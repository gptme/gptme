import { useState, type FC } from 'react';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import type { EmbeddedAccount } from '@/lib/embeddedContext';

interface Props {
  account: EmbeddedAccount;
  isExpanded: boolean;
}

/** The host's signed-in user, pinned to the bottom of the navigation rail. */
export const AccountRow: FC<Props> = ({ account, isExpanded }) => {
  const { name, avatarUrl, usageLabel, href } = account;
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const summary = usageLabel ? `${name}, ${usageLabel}` : name;
  const className =
    'flex w-full min-w-0 items-center gap-2 rounded-md px-1.5 py-1 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring';

  const content = (
    <>
      {avatarUrl && avatarUrl !== failedUrl ? (
        <img
          src={avatarUrl}
          alt=""
          referrerPolicy="no-referrer"
          className="h-6 w-6 shrink-0 rounded-full object-cover"
          onError={() => setFailedUrl(avatarUrl)}
        />
      ) : (
        <span
          aria-hidden
          className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-muted text-xs font-medium"
        >
          {Array.from(name)[0].toUpperCase()}
        </span>
      )}
      {isExpanded && (
        <span className="min-w-0 flex-1 leading-tight">
          <span className="block truncate text-sm">{name}</span>
          {usageLabel && (
            <span className="block truncate text-xs text-muted-foreground">{usageLabel}</span>
          )}
        </span>
      )}
    </>
  );

  const row = href ? (
    <a
      href={href}
      target="_top"
      rel="noreferrer"
      className={`${className} hover:bg-accent`}
      aria-label={summary}
    >
      {content}
    </a>
  ) : (
    // Focusable so keyboard users can open the collapsed row's tooltip.
    <div className={className} role="group" aria-label={summary} tabIndex={0}>
      {content}
    </div>
  );

  return (
    <div className="flex-shrink-0 border-t p-1" data-testid="account-row">
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>{row}</TooltipTrigger>
          {!isExpanded && <TooltipContent side="right">{summary}</TooltipContent>}
        </Tooltip>
      </TooltipProvider>
    </div>
  );
};
