import { useEffect, useMemo, useRef, useState } from 'react';
import type { DragEvent, FC, KeyboardEvent } from 'react';
import { Globe, Plus, X } from 'lucide-react';
import { use$ } from '@legendapp/state/react';
import { Input } from '@/components/ui/input';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import {
  closeRightSidebarTab,
  openRightSidebarTab,
  reorderRightSidebarTabs,
  rightSidebarBrowserUrl$,
  rightSidebarOpenTabs$,
} from '@/stores/sidebar';
import type { RightSidebarPanelId } from '@/types/sidebar';
import { cn } from '@/lib/utils';
import { PanelActiveContext } from '@/contexts/PanelActiveContext';
import { getRightSidebarPanel, rightSidebarPanels } from './rightSidebarPanels';

interface Props {
  conversationId: string;
  activeTab: RightSidebarPanelId;
  /** Server that owns this conversation; defaults to the primary client. */
  serverId?: string;
}

const URL_PATTERN = /^https?:\/\/\S+$/i;

export const RightSidebarContent: FC<Props> = ({ conversationId, activeTab, serverId }) => {
  const openTabs = use$(rightSidebarOpenTabs$);
  const [menuOpen, setMenuOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [dragOverIndex, setDragOverIndex] = useState<number | null>(null);

  const tabsToRender = useMemo(() => {
    if (openTabs.includes(activeTab)) {
      return openTabs;
    }
    return [...openTabs, activeTab];
  }, [openTabs, activeTab]);

  // Panels render in a stable order: the user's tab order must not move mounted DOM nodes,
  // because browsers reload an <iframe> that is detached and re-inserted.
  const panelsToRender = useMemo(() => [...tabsToRender].sort(), [tabsToRender]);

  // Closing a focused tab removes it from the DOM; hand keyboard focus to the new active tab.
  const tabBarRef = useRef<HTMLDivElement>(null);
  const restoreFocusRef = useRef<RightSidebarPanelId | null>(null);
  useEffect(() => {
    const closed = restoreFocusRef.current;
    // Wait until both the store and the `activeTab` prop have moved past the closed tab.
    if (!closed || tabsToRender.includes(closed) || activeTab === closed) return;
    restoreFocusRef.current = null;
    const bar = tabBarRef.current;
    const target = bar?.querySelector<HTMLElement>(`[data-testid="workspace-tab-${activeTab}"]`);
    (
      target ?? bar?.querySelector<HTMLElement>('[data-testid="workspace-new-tab-button"]')
    )?.focus();
  }, [tabsToRender, activeTab]);

  const closeTab = (tabId: RightSidebarPanelId, fromKeyboard: boolean) => {
    const bar = tabBarRef.current;
    const hadFocus = fromKeyboard || !!bar?.contains(document.activeElement);
    restoreFocusRef.current = hadFocus ? tabId : null;
    closeRightSidebarTab(tabId);
  };

  const launchablePanels = useMemo(() => rightSidebarPanels.filter((panel) => !panel.hidden), []);

  const trimmedQuery = query.trim();
  const isUrlQuery = URL_PATTERN.test(trimmedQuery);

  const filteredPanels = useMemo(() => {
    if (!trimmedQuery) return launchablePanels;
    const lower = trimmedQuery.toLowerCase();
    return launchablePanels.filter(
      (panel) => panel.label.toLowerCase().includes(lower) || panel.id.toLowerCase().includes(lower)
    );
  }, [launchablePanels, trimmedQuery]);

  const handleOpenPanel = (panelId: RightSidebarPanelId) => {
    openRightSidebarTab(panelId);
    setMenuOpen(false);
    setQuery('');
  };

  const handleOpenUrl = (url: string) => {
    rightSidebarBrowserUrl$.set(url);
    openRightSidebarTab('browser');
    setMenuOpen(false);
    setQuery('');
  };

  const handleQueryKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    if (isUrlQuery) {
      handleOpenUrl(trimmedQuery);
    } else if (filteredPanels.length > 0) {
      handleOpenPanel(filteredPanels[0].id);
    }
  };

  const handleTabKeyDown = (
    e: KeyboardEvent<HTMLDivElement>,
    tabId: RightSidebarPanelId,
    index: number
  ) => {
    // Consume Alt+Arrow at the edges too: it is browser Back/Forward on Windows and Linux.
    if (e.altKey && e.key === 'ArrowLeft') {
      e.preventDefault();
      reorderRightSidebarTabs(index, index - 1);
      return;
    }
    if (e.altKey && e.key === 'ArrowRight') {
      e.preventDefault();
      reorderRightSidebarTabs(index, index + 1);
      return;
    }
    if (!e.altKey && !e.metaKey && !e.ctrlKey && e.key === 'ArrowLeft' && tabsToRender.length > 1) {
      e.preventDefault();
      const prevTab = tabsToRender[(index - 1 + tabsToRender.length) % tabsToRender.length];
      openRightSidebarTab(prevTab);
      (
        e.currentTarget.parentElement?.querySelector(
          `[data-testid="workspace-tab-${prevTab}"]`
        ) as HTMLElement | null
      )?.focus();
      return;
    }
    if (
      !e.altKey &&
      !e.metaKey &&
      !e.ctrlKey &&
      e.key === 'ArrowRight' &&
      tabsToRender.length > 1
    ) {
      e.preventDefault();
      const nextTab = tabsToRender[(index + 1) % tabsToRender.length];
      openRightSidebarTab(nextTab);
      (
        e.currentTarget.parentElement?.querySelector(
          `[data-testid="workspace-tab-${nextTab}"]`
        ) as HTMLElement | null
      )?.focus();
      return;
    }
    if (e.key === 'Delete') {
      e.preventDefault();
      closeTab(tabId, true);
    }
  };

  const handleDragStart = (e: DragEvent<HTMLDivElement>, index: number) => {
    setDragIndex(index);
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', String(index));
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>, index: number) => {
    // Only react to tab drags; files, links and text from elsewhere are not ours to accept.
    if (dragIndex === null) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    if (dragOverIndex !== index) {
      setDragOverIndex(index);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>, targetIndex: number) => {
    if (dragIndex === null) return;
    e.preventDefault();
    if (dragIndex !== targetIndex) {
      reorderRightSidebarTabs(dragIndex, targetIndex);
    }
    setDragIndex(null);
    setDragOverIndex(null);
  };

  const handleDragEnd = () => {
    setDragIndex(null);
    setDragOverIndex(null);
  };

  return (
    <div className="flex h-full flex-col overflow-hidden border-l bg-background">
      <div
        role="tablist"
        aria-label="Workspace tabs"
        data-testid="right-workspace-tabbar"
        ref={tabBarRef}
        className="flex items-center gap-0.5 border-b bg-muted/30 px-1 py-1"
      >
        <div className="flex min-w-0 flex-1 items-center gap-0.5 overflow-x-auto">
          {tabsToRender.map((tabId, index) => {
            const panel = getRightSidebarPanel(tabId);
            if (!panel) return null;
            const Icon = panel.icon;
            const isActive = tabId === activeTab;
            return (
              <div
                key={tabId}
                role="tab"
                tabIndex={isActive ? 0 : -1}
                aria-selected={isActive}
                data-testid={`workspace-tab-${tabId}`}
                draggable={tabsToRender.length > 1}
                onClick={() => openRightSidebarTab(tabId)}
                onAuxClick={(e) => {
                  if (e.button === 1) {
                    e.preventDefault();
                    closeTab(tabId, false);
                  }
                }}
                onKeyDown={(e) => handleTabKeyDown(e, tabId, index)}
                onDragStart={(e) => handleDragStart(e, index)}
                onDragOver={(e) => handleDragOver(e, index)}
                onDrop={(e) => handleDrop(e, index)}
                onDragEnd={handleDragEnd}
                className={cn(
                  'group flex max-w-[160px] shrink-0 cursor-pointer select-none items-center gap-1.5 rounded-sm px-2 py-1 text-xs transition-colors',
                  isActive
                    ? 'bg-background font-medium text-foreground shadow-sm'
                    : 'text-muted-foreground hover:bg-muted/60 hover:text-foreground',
                  dragOverIndex === index && dragIndex !== index && 'ring-1 ring-primary'
                )}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">{panel.label}</span>
                <button
                  type="button"
                  aria-label={`Close ${panel.label}`}
                  data-testid={`workspace-tab-close-${tabId}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    closeTab(tabId, false);
                  }}
                  className="ml-0.5 rounded-sm p-0.5 opacity-60 hover:bg-muted hover:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>

        <Popover
          open={menuOpen}
          onOpenChange={(open) => {
            setMenuOpen(open);
            if (!open) setQuery('');
          }}
        >
          <PopoverTrigger asChild>
            <button
              type="button"
              aria-label="Open tab"
              title="Open tab"
              data-testid="workspace-new-tab-button"
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-sm text-muted-foreground hover:bg-muted hover:text-foreground"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </PopoverTrigger>
          <PopoverContent align="end" className="w-64 p-2" data-testid="workspace-new-tab-menu">
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleQueryKeyDown}
              placeholder="Filter panels or enter URL..."
              data-testid="workspace-new-tab-input"
              className="mb-2 h-8 text-xs"
              autoFocus
            />
            <div className="flex max-h-64 flex-col gap-0.5 overflow-y-auto">
              {isUrlQuery && (
                <button
                  type="button"
                  data-testid="workspace-new-tab-open-url"
                  onClick={() => handleOpenUrl(trimmedQuery)}
                  className="flex w-full items-center gap-2 rounded-sm px-2 py-1.5 text-left text-xs hover:bg-muted"
                >
                  <Globe className="h-3.5 w-3.5 shrink-0 text-primary" />
                  <span className="truncate">Open {trimmedQuery}</span>
                </button>
              )}
              {filteredPanels.map((panel) => {
                const Icon = panel.icon;
                const isOpen = tabsToRender.includes(panel.id);
                return (
                  <button
                    key={panel.id}
                    type="button"
                    data-testid={`workspace-new-tab-item-${panel.id}`}
                    onClick={() => handleOpenPanel(panel.id)}
                    className="flex w-full items-center justify-between gap-2 rounded-sm px-2 py-1.5 text-left text-xs hover:bg-muted"
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <Icon className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                      <span className="truncate">{panel.label}</span>
                    </span>
                    {isOpen && (
                      <span className="shrink-0 text-[10px] text-muted-foreground">Open</span>
                    )}
                  </button>
                );
              })}
              {!isUrlQuery && filteredPanels.length === 0 && (
                <div className="px-2 py-2 text-center text-xs text-muted-foreground">
                  No matching panels
                </div>
              )}
            </div>
          </PopoverContent>
        </Popover>
      </div>

      <div className="min-h-0 flex-1 overflow-hidden">
        {panelsToRender.map((tabId) => {
          const panel = getRightSidebarPanel(tabId);
          if (!panel) return null;
          const isActive = tabId === activeTab;
          return (
            <div
              key={tabId}
              role="tabpanel"
              aria-hidden={!isActive}
              data-testid={`workspace-tabpanel-${tabId}`}
              className={isActive ? 'h-full w-full' : 'hidden'}
            >
              <PanelActiveContext.Provider value={isActive}>
                {panel.render({ conversationId, serverId })}
              </PanelActiveContext.Provider>
            </div>
          );
        })}
      </div>
    </div>
  );
};
