import { Button } from '@/components/ui/button';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { cn } from '@/lib/utils';
import { useState, type FC, type KeyboardEvent } from 'react';

interface NavItem {
  id: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

interface Props {
  navItems: NavItem[];
  activeTab: string;
  onTabSelect: (tabId: string) => void;
  className?: string;
}

export const NavigationIcons: FC<Props> = ({ navItems, activeTab, onTabSelect, className }) => {
  // One Tab stop for the whole bar; the arrow keys move inside it.
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const has = (id: string | null) => navItems.some((item) => item.id === id);
  const tabStop = has(focusedId) ? focusedId : has(activeTab) ? activeTab : navItems[0]?.id;

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const buttons = [...e.currentTarget.querySelectorAll('button')];
    const index = buttons.indexOf(e.target as HTMLButtonElement);
    if (index < 0) return;
    const next = {
      ArrowDown: (index + 1) % buttons.length,
      ArrowUp: (index - 1 + buttons.length) % buttons.length,
      Home: 0,
      End: buttons.length - 1,
    }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    buttons[next].focus();
  };

  return (
    <div
      role="toolbar"
      aria-label="Side panels"
      aria-orientation="vertical"
      onKeyDown={handleKeyDown}
      className={cn('flex flex-col gap-1', className)}
    >
      {navItems.map((item) => {
        const Icon = item.icon;
        const isActive = activeTab === item.id;

        return (
          <Tooltip key={item.id}>
            <TooltipTrigger asChild>
              <Button
                variant={isActive ? 'secondary' : 'ghost'}
                size="icon"
                onClick={() => onTabSelect(item.id)}
                onFocus={() => setFocusedId(item.id)}
                tabIndex={item.id === tabStop ? 0 : -1}
                className={cn('h-8 w-8', isActive && 'bg-secondary')}
                aria-label={item.label}
                aria-pressed={isActive}
              >
                <Icon className="h-4 w-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="left">{item.label}</TooltipContent>
          </Tooltip>
        );
      })}
    </div>
  );
};
