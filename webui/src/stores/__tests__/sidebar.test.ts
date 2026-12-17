import type * as Sidebar from '../sidebar';

describe('conversations sidebar preference', () => {
  beforeEach(() => {
    jest.resetModules();
    localStorage.clear();
  });

  function sidebar() {
    // Reload the module to simulate reopening the app.
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    return require('../sidebar') as typeof Sidebar;
  }

  it('defaults to expanded and persists both collapse and expand', () => {
    const state = sidebar();
    expect(state.leftSidebarCollapsed$.get()).toBe(false);
    state.leftSidebarCollapsed$.set(true);
    expect(localStorage.getItem('gptme-conversations-collapsed')).toBe('true');
    state.leftSidebarCollapsed$.set(false);
    expect(localStorage.getItem('gptme-conversations-collapsed')).toBe('false');
  });

  it('restores a collapsed preference without opening the mobile sheet', () => {
    localStorage.setItem('gptme-conversations-collapsed', 'true');
    const state = sidebar();
    expect(state.leftSidebarCollapsed$.get()).toBe(true);
    expect(state.leftSidebarVisible$.get()).toBe(false);
    state.leftSidebarVisible$.set(true);
    state.leftSidebarVisible$.set(false);
    expect(localStorage.getItem('gptme-conversations-collapsed')).toBe('true');
  });
});

describe('mobile right sheet dismissal', () => {
  beforeEach(() => {
    jest.resetModules();
    localStorage.clear();
  });

  it('drops the Step tab when its sheet is dismissed, so the next panel opens alone', () => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const state = require('../sidebar') as typeof Sidebar;
    state.openRightSidebarTab('step');
    state.selectedStep$.set({ conversationId: 'c', groupId: 1 });

    // The mobile Sheet reports onOpenChange(false) on swipe-down or its X button.
    state.setRightSidebarSheetOpen(false);
    expect(state.rightSidebarVisible$.get()).toBe(false);
    expect(state.selectedStep$.get()).toBeNull();

    // Tapping Settings on the rail afterwards must not resurrect a dead Step tab.
    state.openRightSidebarTab('settings');
    expect(state.rightSidebarOpenTabs$.get()).toEqual(['settings']);
    expect(state.rightSidebarActiveTab$.get()).toBe('settings');
  });

  it('drops a background Step tab holding a tool block when the sheet is dismissed', () => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const state = require('../sidebar') as typeof Sidebar;
    state.openToolBlockInPanel({ conversationId: 'c', blockIndex: 0, lang: 'shell', text: 'ls' });
    state.openRightSidebarTab('settings');
    expect(state.selectedToolBlock$.get()).not.toBeNull();

    state.setRightSidebarSheetOpen(false);
    state.openRightSidebarTab('settings');
    expect(state.rightSidebarOpenTabs$.get()).toEqual(['settings']);
    expect(state.selectedToolBlock$.get()).toBeNull();
  });

  it('drops a background Step tab holding a tool block when the sheet is dismissed', () => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const state = require('../sidebar') as typeof Sidebar;
    state.openToolBlockInPanel({ conversationId: 'c', blockIndex: 0, lang: 'shell', text: 'ls' });
    state.openRightSidebarTab('settings');
    expect(state.selectedToolBlock$.get()).not.toBeNull();

    state.setRightSidebarSheetOpen(false);
    state.openRightSidebarTab('settings');
    expect(state.rightSidebarOpenTabs$.get()).toEqual(['settings']);
    expect(state.selectedToolBlock$.get()).toBeNull();
  });

  it('closes a background Step tab holding a tool block when the rail hides the sidebar', () => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const state = require('../sidebar') as typeof Sidebar;
    state.openToolBlockInPanel({ conversationId: 'c', blockIndex: 0, lang: 'shell', text: 'ls' });
    state.openRightSidebarTab('settings');

    // RightSidebar: tapping the active rail icon hides the sidebar directly.
    state.rightSidebarVisible$.set(false);
    state.openRightSidebarTab('settings');
    expect(state.rightSidebarOpenTabs$.get()).toEqual(['settings']);
  });

  it('keeps non-Step tabs open when a non-Step sheet is dismissed', () => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const state = require('../sidebar') as typeof Sidebar;
    state.openRightSidebarTab('settings');
    state.openRightSidebarTab('artifacts');
    state.setRightSidebarSheetOpen(false);
    expect(state.rightSidebarVisible$.get()).toBe(false);
    expect(state.rightSidebarOpenTabs$.get()).toEqual(['settings', 'artifacts']);
  });
});
