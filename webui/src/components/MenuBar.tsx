import { ServerSelector } from './ServerSelector';
import { Button } from './ui/button';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from './ui/dropdown-menu';
import {
  AlertTriangle,
  ChevronDown,
  HelpCircle,
  Menu,
  PanelLeft,
  Search,
  User,
} from 'lucide-react';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { useApi } from '@/contexts/ApiContext';
import type { EmbeddedMenuItem } from '@/lib/embeddedContext';
import { Link } from 'react-router-dom';
import { useChatReturnPath } from '@/contexts/ChatNavigationContext';
import { commandPaletteOpen$ } from '@/stores/commandPalette';
import { shortcutsDialogOpen$ } from '@/stores/shortcutsDialog';
import {
  leftSidebarCollapsed$,
  leftSidebarVisible$,
  toggleLeftSidebar,
  toggleLeftSidebarCollapsed,
} from '@/stores/sidebar';
import { isTauriMacOS } from '@/utils/tauri';
import { use$ } from '@legendapp/state/react';
import { settingsModal$ } from '@/stores/settingsModal';
import { setMenuBarTitleSlot } from '@/stores/menuBarTitleSlot';

import { Fragment, type FC } from 'react';
import { mountUrl } from '@/utils/basePath';

function groupEmbeddedMenuItems(menuItems: EmbeddedMenuItem[]) {
  return menuItems.reduce<{ section?: string; items: EmbeddedMenuItem[] }[]>((groups, item) => {
    const section = item.section?.trim() || undefined;
    const existingGroup = groups.find((group) => group.section === section);

    if (existingGroup) {
      existingGroup.items.push(item);
      return groups;
    }

    groups.push({ section, items: [item] });
    return groups;
  }, []);
}

export interface MenuBarProps {
  showSidebarToggle?: boolean;
}

export const MenuBar: FC<MenuBarProps> = ({ showSidebarToggle = false }) => {
  const chatReturnPath = useChatReturnPath();
  const leftSidebarOpen = use$(leftSidebarVisible$);
  const leftSidebarCollapsed = use$(leftSidebarCollapsed$);
  const isMacOverlay = isTauriMacOS();
  const dragRegionProps = isMacOverlay ? { 'data-tauri-drag-region': '' } : {};
  const { api } = useApi();
  const compatibilityWarning = use$(api.compatibilityWarning$);
  const { menuItems, sendAction, isEmbedded } = useEmbeddedContext();
  const embeddedMenuGroups = groupEmbeddedMenuItems(menuItems);
  const hasEmbeddedMenu = isEmbedded && embeddedMenuGroups.length > 0;
  // Local shortcuts belong with General host items, without dispatching a host action.
  if (hasEmbeddedMenu && !embeddedMenuGroups.some((group) => group.section === 'General')) {
    embeddedMenuGroups.push({ section: 'General', items: [] });
  }

  return (
    <div
      {...dragRegionProps}
      data-testid="menubar"
      className={`flex items-center justify-between border-b px-2 sm:px-4 ${
        isMacOverlay ? 'pl-[76px] sm:pl-[76px]' : ''
      }`}
      style={{
        minHeight: isMacOverlay ? '2.375rem' : '2.25rem',
        paddingTop: 'env(safe-area-inset-top, 0px)',
      }}
    >
      <div {...dragRegionProps} className="flex min-w-0 flex-1 items-center gap-1 sm:gap-4">
        <Button
          variant="ghost"
          size="icon"
          className="h-7 w-7 coarse:h-11 coarse:w-11 md:hidden"
          onClick={() => toggleLeftSidebar()}
          aria-label={leftSidebarOpen ? 'Close navigation' : 'Open navigation'}
        >
          <Menu className="h-4 w-4" />
        </Button>
        {showSidebarToggle && (
          <Button
            variant="ghost"
            size="icon"
            className="hidden h-7 w-7 md:inline-flex"
            onClick={() => toggleLeftSidebarCollapsed()}
            aria-label={leftSidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-expanded={!leftSidebarCollapsed}
            data-testid="desktop-sidebar-toggle"
          >
            <PanelLeft className="h-4 w-4" />
          </Button>
        )}
        <Link
          to={chatReturnPath}
          className="flex items-center space-x-1 transition-opacity hover:opacity-80 sm:space-x-2"
        >
          <img src={mountUrl('/logo.png')} alt="gptme logo" className="w-4" />
          <span className="font-mono text-sm font-semibold sm:text-base">gptme</span>
        </Link>
        <div
          ref={setMenuBarTitleSlot}
          {...dragRegionProps}
          className="flex min-w-0 flex-1 items-center"
          data-testid="menubar-title-slot"
        />
      </div>

      <div {...dragRegionProps} className="flex items-center gap-1 sm:gap-4">
        {compatibilityWarning && (
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7 text-amber-700 dark:text-amber-300"
                  onClick={() => {
                    settingsModal$.open.set(true);
                    settingsModal$.category.set('servers');
                  }}
                  aria-label="Server compatibility warning"
                >
                  <AlertTriangle className="h-4 w-4" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="bottom">
                {compatibilityWarning.kind === 'server_older'
                  ? 'Server update recommended'
                  : 'Server API version differs from this web UI'}
              </TooltipContent>
            </Tooltip>
          </TooltipProvider>
        )}
        <TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="sm"
                className="hidden h-7 gap-1.5 px-2 text-xs text-muted-foreground sm:flex"
                onClick={() => commandPaletteOpen$.set(true)}
              >
                <Search className="h-3.5 w-3.5" />
                <span>Search</span>
                <kbd className="pointer-events-none rounded border bg-muted px-1 font-mono text-[10px]">
                  {navigator.platform?.includes('Mac') ? '⌘' : 'Ctrl+'}K
                </kbd>
              </Button>
            </TooltipTrigger>
            <TooltipContent side="bottom">Search conversations and commands</TooltipContent>
          </Tooltip>
        </TooltipProvider>
        <TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="h-7 w-7 coarse:h-11 coarse:w-11 sm:hidden"
                onClick={() => commandPaletteOpen$.set(true)}
                aria-label="Search"
              >
                <Search className="h-4 w-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent side="bottom">Search</TooltipContent>
          </Tooltip>
        </TooltipProvider>
        {!hasEmbeddedMenu && (
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="ghost"
                  size="icon"
                  className="hidden h-7 w-7 sm:inline-flex"
                  onClick={() => shortcutsDialogOpen$.set(true)}
                  aria-label="Keyboard shortcuts"
                >
                  <HelpCircle className="h-4 w-4" />
                </Button>
              </TooltipTrigger>
              <TooltipContent side="bottom">Keyboard shortcuts (?)</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        )}
        <ServerSelector />
        {hasEmbeddedMenu ? (
          <DropdownMenu>
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger asChild>
                  <DropdownMenuTrigger asChild>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-8 gap-1 px-2"
                      aria-label="Account menu"
                    >
                      <User className="h-4 w-4" />
                      <ChevronDown className="h-3 w-3" />
                    </Button>
                  </DropdownMenuTrigger>
                </TooltipTrigger>
                <TooltipContent side="bottom">Account</TooltipContent>
              </Tooltip>
            </TooltipProvider>
            <DropdownMenuContent align="end" className="w-56">
              {embeddedMenuGroups.map((group, groupIndex) => (
                <Fragment key={`${group.section ?? 'group'}-${groupIndex}`}>
                  {groupIndex > 0 && <DropdownMenuSeparator />}
                  {group.section && <DropdownMenuLabel>{group.section}</DropdownMenuLabel>}
                  {group.items.map((item) =>
                    item.kind === 'link' ? (
                      <DropdownMenuItem key={item.id} asChild>
                        <a href={item.href} target="_top" rel="noreferrer">
                          {item.label}
                        </a>
                      </DropdownMenuItem>
                    ) : (
                      <DropdownMenuItem
                        key={item.id}
                        className={
                          item.destructive ? 'text-destructive focus:text-destructive' : undefined
                        }
                        onSelect={() => sendAction(item.action, item.id)}
                      >
                        {item.label}
                      </DropdownMenuItem>
                    )
                  )}
                  {group.section === 'General' && (
                    <DropdownMenuItem onSelect={() => shortcutsDialogOpen$.set(true)}>
                      Keyboard shortcuts
                    </DropdownMenuItem>
                  )}
                </Fragment>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        ) : (
          isEmbedded && (
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger asChild>
                  <a href="/account" target="_top" rel="noreferrer">
                    <Button variant="ghost" size="icon" className="h-8 w-8" aria-label="Dashboard">
                      <User className="h-4 w-4" />
                    </Button>
                  </a>
                </TooltipTrigger>
                <TooltipContent side="bottom">Dashboard</TooltipContent>
              </Tooltip>
            </TooltipProvider>
          )
        )}
      </div>
    </div>
  );
};
