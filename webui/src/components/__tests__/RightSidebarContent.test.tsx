import { useState } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
  closeAllRightSidebarTabs,
  openRightSidebarTab,
  openToolBlockInPanel,
  selectedToolBlock$,
  reorderRightSidebarTabs,
  rightSidebarActiveTab$,
  rightSidebarBrowserUrl$,
  rightSidebarOpenTabs$,
  rightSidebarVisible$,
} from '@/stores/sidebar';
import { RightSidebarContent } from '../RightSidebarContent';

jest.mock('../ConversationSettings', () => ({
  ConversationSettings: ({
    conversationId,
    serverId,
  }: {
    conversationId: string;
    serverId?: string;
  }) => {
    const [note, setNote] = useState('');
    return (
      <div data-testid="settings-panel">
        {conversationId}:{serverId ?? 'primary'}
        <input
          data-testid="settings-state-input"
          value={note}
          onChange={(e) => setNote(e.target.value)}
        />
      </div>
    );
  },
}));

jest.mock('../BrowserPreview', () => ({
  BrowserPreview: () => <div data-testid="browser-panel">browser</div>,
}));

jest.mock('../ComputerPreview', () => ({
  ComputerPreview: () => <div data-testid="computer-panel">computer</div>,
}));

jest.mock('../ArtifactsPanel', () => ({
  ArtifactsPanel: ({ conversationId }: { conversationId: string }) => (
    <div data-testid="artifacts-panel">{conversationId}</div>
  ),
}));

jest.mock('../workspace/WorkspaceExplorer', () => ({
  WorkspaceExplorer: ({ conversationId }: { conversationId: string }) => (
    <div data-testid="workspace-panel">{conversationId}</div>
  ),
}));

describe('RightSidebarContent', () => {
  beforeEach(() => {
    closeAllRightSidebarTabs();
    rightSidebarBrowserUrl$.set(null);
  });

  it('renders the artifacts panel through the sidebar registry', () => {
    render(<RightSidebarContent conversationId="conv-art" activeTab="artifacts" />);

    expect(screen.getByTestId('artifacts-panel')).toHaveTextContent('conv-art');
    expect(screen.getByTestId('workspace-tab-artifacts')).toHaveAttribute('aria-selected', 'true');
  });

  it('renders the computer panel', () => {
    render(<RightSidebarContent conversationId="conv-computer" activeTab="computer" />);

    expect(screen.getByTestId('computer-panel')).toBeInTheDocument();
  });

  it('forwards the owning server to the settings panel', () => {
    render(
      <RightSidebarContent
        conversationId="conv-settings"
        activeTab="settings"
        serverId="server-2"
      />
    );

    expect(screen.getByTestId('settings-panel')).toHaveTextContent('conv-settings:server-2');
  });

  it('retains panel state when switching between open tabs', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
      openRightSidebarTab('settings');
    });

    const { rerender } = render(
      <RightSidebarContent conversationId="conv-1" activeTab="settings" />
    );

    const input = screen.getByTestId('settings-state-input');
    fireEvent.change(input, { target: { value: 'preserved draft' } });
    expect(input).toHaveValue('preserved draft');

    // Switch to artifacts tab
    rerender(<RightSidebarContent conversationId="conv-1" activeTab="artifacts" />);
    expect(screen.getByTestId('workspace-tabpanel-settings')).toHaveClass('hidden');
    expect(screen.getByTestId('workspace-tabpanel-artifacts')).not.toHaveClass('hidden');

    // Switch back to settings tab — state is preserved
    rerender(<RightSidebarContent conversationId="conv-1" activeTab="settings" />);
    expect(screen.getByTestId('settings-state-input')).toHaveValue('preserved draft');
  });

  it('closes a tab and focuses the adjacent tab, or hides sidebar when last tab closes', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
    });

    render(<RightSidebarContent conversationId="conv-1" activeTab="artifacts" />);

    fireEvent.click(screen.getByTestId('workspace-tab-close-artifacts'));
    expect(rightSidebarOpenTabs$.get()).toEqual(['settings']);
    expect(rightSidebarActiveTab$.get()).toBe('settings');
    expect(rightSidebarVisible$.get()).toBe(true);

    fireEvent.click(screen.getByTestId('workspace-tab-close-settings'));
    expect(rightSidebarOpenTabs$.get()).toEqual([]);
    expect(rightSidebarActiveTab$.get()).toBeNull();
    expect(rightSidebarVisible$.get()).toBe(false);
  });

  it('reorders tabs via keyboard Alt+ArrowLeft / Alt+ArrowRight and store helper', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
      openRightSidebarTab('workspace');
    });

    render(<RightSidebarContent conversationId="conv-1" activeTab="workspace" />);

    fireEvent.keyDown(screen.getByTestId('workspace-tab-workspace'), {
      key: 'ArrowLeft',
      altKey: true,
    });
    expect(rightSidebarOpenTabs$.get()).toEqual(['settings', 'workspace', 'artifacts']);

    act(() => {
      reorderRightSidebarTabs(0, 2);
    });
    expect(rightSidebarOpenTabs$.get()).toEqual(['workspace', 'artifacts', 'settings']);
  });

  it('opens panels and URLs from the + menu without duplicating open tabs', () => {
    act(() => {
      openRightSidebarTab('settings');
    });

    render(<RightSidebarContent conversationId="conv-1" activeTab="settings" />);

    fireEvent.click(screen.getByTestId('workspace-new-tab-button'));
    expect(screen.getByTestId('workspace-new-tab-menu')).toBeInTheDocument();

    // Filter to artifacts and click it
    const searchInput = screen.getByTestId('workspace-new-tab-input');
    fireEvent.change(searchInput, { target: { value: 'art' } });
    fireEvent.click(screen.getByTestId('workspace-new-tab-item-artifacts'));
    expect(rightSidebarOpenTabs$.get()).toEqual(['settings', 'artifacts']);
    expect(rightSidebarActiveTab$.get()).toBe('artifacts');

    // Open menu again and enter a URL
    fireEvent.click(screen.getByTestId('workspace-new-tab-button'));
    const urlInput = screen.getByTestId('workspace-new-tab-input');
    fireEvent.change(urlInput, { target: { value: 'https://gptme.org' } });
    fireEvent.keyDown(urlInput, { key: 'Enter' });

    expect(rightSidebarBrowserUrl$.get()).toBe('https://gptme.org');
    expect(rightSidebarActiveTab$.get()).toBe('browser');
    expect(rightSidebarOpenTabs$.get()).toEqual(['settings', 'artifacts', 'browser']);
  });

  it('keeps a Step tool block while another tab is active, and drops it on close', () => {
    act(() => {
      openToolBlockInPanel({ conversationId: 'conv-1', blockIndex: 0, lang: 'shell', text: 'ls' });
      openRightSidebarTab('settings');
    });
    expect(selectedToolBlock$.get()?.text).toBe('ls');

    act(() => {
      openRightSidebarTab('step');
    });
    expect(selectedToolBlock$.get()?.text).toBe('ls');

    act(() => {
      rightSidebarVisible$.set(false);
    });
    expect(selectedToolBlock$.get()).toBeNull();
  });

  it('renders panels in a stable order so reordering tabs never moves their DOM nodes', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('browser');
    });
    render(<RightSidebarContent conversationId="conv-1" activeTab="browser" />);
    const panelOrder = () =>
      screen.getAllByRole('tabpanel', { hidden: true }).map((el) => el.dataset.testid);
    const before = panelOrder();

    act(() => {
      reorderRightSidebarTabs(0, 1);
    });
    expect(rightSidebarOpenTabs$.get()).toEqual(['browser', 'settings']);
    expect(screen.getAllByRole('tab').map((el) => el.dataset.testid)).toEqual([
      'workspace-tab-browser',
      'workspace-tab-settings',
    ]);
    expect(panelOrder()).toEqual(before);
  });

  it('consumes Alt+Arrow at the edges so the browser does not navigate history', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
    });
    render(<RightSidebarContent conversationId="conv-1" activeTab="settings" />);

    const first = screen.getByTestId('workspace-tab-settings');
    expect(fireEvent.keyDown(first, { key: 'ArrowLeft', altKey: true })).toBe(false);
    const last = screen.getByTestId('workspace-tab-artifacts');
    expect(fireEvent.keyDown(last, { key: 'ArrowRight', altKey: true })).toBe(false);
    expect(rightSidebarOpenTabs$.get()).toEqual(['settings', 'artifacts']);
  });

  it('ignores drags that did not start on a tab', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
    });
    render(<RightSidebarContent conversationId="conv-1" activeTab="settings" />);

    const target = screen.getByTestId('workspace-tab-artifacts');
    const dataTransfer = { getData: () => '0 items', dropEffect: '' };
    // fireEvent returns false when a handler called preventDefault (i.e. accepted the drag).
    expect(fireEvent.dragOver(target, { dataTransfer })).toBe(true);
    expect(target).not.toHaveClass('ring-1');
    fireEvent.drop(target, { dataTransfer });
    expect(rightSidebarOpenTabs$.get()).toEqual(['settings', 'artifacts']);
  });

  it('moves keyboard focus to the new active tab when the focused tab is deleted', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
    });
    const { rerender } = render(
      <RightSidebarContent conversationId="conv-1" activeTab="artifacts" />
    );
    const artifacts = screen.getByTestId('workspace-tab-artifacts');
    artifacts.focus();

    fireEvent.keyDown(artifacts, { key: 'Delete' });
    rerender(
      <RightSidebarContent conversationId="conv-1" activeTab={rightSidebarActiveTab$.get()!} />
    );
    expect(screen.getByTestId('workspace-tab-settings')).toHaveFocus();
  });

  it('keeps keyboard focus on a tab after Alt+ArrowRight moves it', () => {
    act(() => {
      openRightSidebarTab('settings');
      openRightSidebarTab('artifacts');
    });
    render(<RightSidebarContent conversationId="conv-1" activeTab="artifacts" />);
    const settings = screen.getByTestId('workspace-tab-settings');
    settings.focus();

    // The keyed node is re-inserted; React restores focus to it at commit.
    fireEvent.keyDown(settings, { key: 'ArrowRight', altKey: true });
    expect(rightSidebarOpenTabs$.get()).toEqual(['artifacts', 'settings']);
    expect(screen.getByTestId('workspace-tab-settings')).toHaveFocus();
  });
});
