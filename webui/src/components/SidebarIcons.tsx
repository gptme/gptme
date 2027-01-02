import { House, Settings, Search, ChevronRight, ChevronLeft } from 'lucide-react';
import { getNavItems, type NavSection } from './navItems';
import { homeLabel, homeUrl } from '@/utils/viteEnv';
import { useEmbeddedContext } from '@/contexts/EmbeddedContext';
import { Button } from '@/components/ui/button';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip';
import { useNavigate, useLocation } from 'react-router-dom';
import { appRoute } from '@/utils/routes';
import { useChatReturnPath } from '@/contexts/ChatNavigationContext';
import { toggleLeftSidebarCollapsed } from '@/stores/sidebar';
import { commandPaletteOpen$ } from '@/stores/commandPalette';
import { SettingsModal } from './SettingsModal';
import { AccountRow } from './AccountRow';
import { useProviderHealth } from '@/hooks/useProviderHealth';
import { allProvidersDown } from '@/stores/providerHealth';
import type { Task } from '@/types/task';
import type { FC } from 'react';
import { useState, useEffect } from 'react';

const NAV_SIDEBAR_KEY = 'nav-sidebar-expanded';

interface Props {
  tasks: Task[];
}

export const SidebarIcons: FC<Props> = ({ tasks }) => {
  const navigate = useNavigate();
  const location = useLocation();
  const chatReturnPath = useChatReturnPath();

  // User's manual preference for nav sidebar expansion
  const [prefExpanded, setPrefExpanded] = useState<boolean>(() => {
    try {
      const stored = localStorage.getItem(NAV_SIDEBAR_KEY);
      return stored !== null ? stored === 'true' : true;
    } catch {
      return true;
    }
  });

  // Auto-collapse below lg breakpoint (1024px)
  const [isLargeScreen, setIsLargeScreen] = useState<boolean>(() => window.innerWidth >= 1024);

  useEffect(() => {
    const handleResize = () => setIsLargeScreen(window.innerWidth >= 1024);
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  // Effective state: only expand if user wants it AND screen is large enough
  const isExpanded = prefExpanded && isLargeScreen;

  const toggleNavExpanded = () => {
    const next = !prefExpanded;
    setPrefExpanded(next);
    try {
      localStorage.setItem(NAV_SIDEBAR_KEY, String(next));
    } catch (_e) {
      // localStorage unavailable in some environments
    }
  };

  // Navigation state
  const currentSection = location.pathname.startsWith('/tasks')
    ? 'tasks'
    : location.pathname.startsWith('/history')
      ? 'history'
      : location.pathname.startsWith('/agents')
        ? 'agents'
        : location.pathname.startsWith('/skills')
          ? 'skills'
          : location.pathname.startsWith('/workspaces')
            ? 'workspaces'
            : location.pathname.startsWith('/external-sessions')
              ? 'external-sessions'
              : location.pathname.startsWith('/admin')
                ? 'admin'
                : location.pathname.startsWith('/settings')
                  ? 'settings'
                  : 'chat';

  const handleNavigateToSection = (section: NavSection) => {
    // Clicking the already-active Chat button toggles the conversation sidebar
    // (VS Code activity-bar pattern) instead of being a no-op re-navigation.
    if (section === 'chat' && currentSection === 'chat') {
      toggleLeftSidebarCollapsed();
      return;
    }
    navigate(section === 'chat' ? chatReturnPath : appRoute(`/${section}`));
  };

  const activeTasks = tasks.filter((t) => t.status === 'active' && !t.archived);

  const { data: providerHealthData } = useProviderHealth();
  const hasProviderError = allProvidersDown(providerHealthData);

  const { hideAdminNav, account } = useEmbeddedContext();
  const navItems = getNavItems({ hideAdmin: hideAdminNav });

  return (
    <div
      className={`hidden h-full flex-col overflow-hidden border-r bg-background transition-[width] duration-200 ease-in-out md:flex ${
        isExpanded ? 'w-44' : 'w-11'
      }`}
      data-testid="nav-sidebar"
      data-expanded={isExpanded}
    >
      {/* Navigation Items */}
      <div className="flex-shrink-0 space-y-1 p-1">
        {navItems.map(({ id, icon: Icon, label, section }) => {
          const isActive = currentSection === section;
          const badge = id === 'tasks' && activeTasks.length > 0 ? activeTasks.length : null;
          const actionLabel = id === 'chat' && isActive ? `${label}: show or hide the list` : label;

          return (
            <TooltipProvider key={id}>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={isActive ? 'secondary' : 'ghost'}
                    className="relative h-8 w-full min-w-0 justify-start gap-2 px-2"
                    onClick={() => handleNavigateToSection(section)}
                    aria-label={actionLabel}
                    aria-current={isActive ? 'page' : undefined}
                    data-testid={id === 'chat' ? 'toggle-conversations-sidebar' : undefined}
                  >
                    <Icon className="h-4 w-4 flex-shrink-0" />
                    <span
                      className={`min-w-0 flex-1 truncate text-left text-sm transition-opacity duration-150 ${
                        isExpanded ? 'opacity-100' : 'opacity-0'
                      }`}
                    >
                      {label}
                    </span>
                    {badge !== null && (
                      <div
                        className={`flex h-4 min-w-4 items-center justify-center rounded-full bg-primary px-1 text-xs text-primary-foreground transition-all duration-150 ${
                          isExpanded
                            ? 'ml-auto opacity-100'
                            : 'absolute -right-1 -top-1 h-3 min-w-3 opacity-100'
                        }`}
                      >
                        {badge}
                      </div>
                    )}
                  </Button>
                </TooltipTrigger>
                {!isExpanded && <TooltipContent side="right">{actionLabel}</TooltipContent>}
              </Tooltip>
            </TooltipProvider>
          );
        })}

        {/* Search */}
        <TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                className="h-8 w-full min-w-0 justify-start gap-2 px-2"
                onClick={() => commandPaletteOpen$.set(true)}
                aria-keyshortcuts="Meta+K Control+K"
              >
                <Search className="h-4 w-4 flex-shrink-0" />
                <span
                  className={`flex min-w-0 flex-1 items-center gap-1 text-sm transition-opacity duration-150 ${
                    isExpanded ? 'opacity-100' : 'opacity-0'
                  }`}
                >
                  <span className="truncate">Search</span>
                  <span
                    aria-hidden="true"
                    className="ml-auto flex-shrink-0 text-xs text-muted-foreground"
                  >
                    ⌘K
                  </span>
                </span>
              </Button>
            </TooltipTrigger>
            {!isExpanded && <TooltipContent side="right">Search (⌘K)</TooltipContent>}
          </Tooltip>
        </TooltipProvider>
      </div>

      {/* Spacer */}
      <div className="flex-1" />

      {/* Settings, and the way back to the site this UI is mounted in */}
      <div className="flex-shrink-0 p-1">
        {homeUrl && (
          <TooltipProvider>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  asChild
                  variant="ghost"
                  className="h-8 w-full min-w-0 justify-start gap-2 px-2"
                >
                  <a href={homeUrl} aria-label={homeLabel}>
                    <House className="h-4 w-4 flex-shrink-0" />
                    <span
                      className={`min-w-0 flex-1 truncate text-left text-sm transition-opacity duration-150 ${
                        isExpanded ? 'opacity-100' : 'opacity-0'
                      }`}
                    >
                      {homeLabel}
                    </span>
                  </a>
                </Button>
              </TooltipTrigger>
              {!isExpanded && <TooltipContent side="right">{homeLabel}</TooltipContent>}
            </Tooltip>
          </TooltipProvider>
        )}
        <TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              {currentSection === 'settings' ? (
                <Button
                  variant="secondary"
                  className="relative h-8 w-full min-w-0 justify-start gap-2 px-2"
                  aria-label="Settings"
                  aria-current="page"
                  onClick={() => navigate(appRoute('/settings'))}
                >
                  <span className="relative flex-shrink-0">
                    <Settings className="h-4 w-4" />
                    {hasProviderError && (
                      <span className="absolute -right-1 -top-1 h-2 w-2 rounded-full bg-red-500" />
                    )}
                  </span>
                  <span
                    className={`min-w-0 flex-1 truncate text-left text-sm transition-opacity duration-150 ${
                      isExpanded ? 'opacity-100' : 'opacity-0'
                    }`}
                  >
                    Settings
                  </span>
                </Button>
              ) : (
                <SettingsModal>
                  <Button
                    variant="ghost"
                    className="relative h-8 w-full min-w-0 justify-start gap-2 px-2"
                    aria-label="Open settings"
                  >
                    <span className="relative flex-shrink-0">
                      <Settings className="h-4 w-4" />
                      {hasProviderError && (
                        <span className="absolute -right-1 -top-1 h-2 w-2 rounded-full bg-red-500" />
                      )}
                    </span>
                    <span
                      className={`min-w-0 flex-1 truncate text-left text-sm transition-opacity duration-150 ${
                        isExpanded ? 'opacity-100' : 'opacity-0'
                      }`}
                    >
                      Settings
                    </span>
                  </Button>
                </SettingsModal>
              )}
            </TooltipTrigger>
            {!isExpanded && <TooltipContent side="right">Settings</TooltipContent>}
          </Tooltip>
        </TooltipProvider>
      </div>

      {/* Nav sidebar expand/collapse toggle */}
      <div className="flex-shrink-0 p-1">
        <TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                className="h-8 w-full min-w-0 justify-start gap-2 px-2"
                onClick={toggleNavExpanded}
                aria-label={isExpanded ? 'Collapse navigation' : 'Expand navigation'}
                data-testid="toggle-nav-sidebar"
              >
                {isExpanded ? (
                  <ChevronLeft className="h-4 w-4 flex-shrink-0" />
                ) : (
                  <ChevronRight className="h-4 w-4 flex-shrink-0" />
                )}
                <span
                  className={`min-w-0 flex-1 truncate text-left text-sm transition-opacity duration-150 ${
                    isExpanded ? 'opacity-100' : 'opacity-0'
                  }`}
                >
                  Collapse
                </span>
              </Button>
            </TooltipTrigger>
            {!isExpanded && <TooltipContent side="right">Expand navigation</TooltipContent>}
          </Tooltip>
        </TooltipProvider>
      </div>

      {account && <AccountRow account={account} isExpanded={isExpanded} />}
    </div>
  );
};
