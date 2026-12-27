import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import {
  ConversationItem,
  getConversationKey,
  type ConversationItemProps,
} from '../ConversationItem';
import { TooltipProvider } from '@/components/ui/tooltip';
import { conversations$, initConversation, setPendingTool } from '@/stores/conversations';

const conversationId = 'pending-tool-icon-test';

function renderItem(serverId?: string, overrides: Partial<ConversationItemProps> = {}) {
  const props: ConversationItemProps = {
    conv: {
      id: conversationId,
      name: 'Pending tool test',
      modified: Date.now() / 1000,
      readonly: false,
      serverId,
    },
    onSelect: jest.fn(),
    renamingId: null,
    renameValue: '',
    setRenameValue: jest.fn(),
    onRenameSubmit: jest.fn().mockResolvedValue(undefined),
    onRenameCancel: jest.fn(),
    setDeleteTarget: jest.fn(),
    getIsStarred: () => false,
    toggleStar: jest.fn().mockResolvedValue(true),
    onExportMarkdown: jest.fn(),
    onExportJSON: jest.fn(),
    onStartRename: jest.fn(),
    demoIds: new Set(),
    normalizedFilter: '',
    setOptimisticStars: jest.fn(),
    ...overrides,
  };
  return render(
    <TooltipProvider>
      <ConversationItem {...props} />
    </TooltipProvider>
  );
}

beforeEach(() => {
  conversations$.set(new Map());
  initConversation(conversationId);
});

afterEach(() => {
  conversations$.set(new Map());
});

it('reactively shows an accessible SVG icon while a tool awaits confirmation', async () => {
  const { container } = renderItem();
  expect(screen.queryByLabelText(/Pending tool:/)).not.toBeInTheDocument();

  act(() => {
    setPendingTool(conversationId, 'tool-1', { tool: 'shell', args: [], content: 'pwd' });
  });

  const indicator = screen.getByLabelText('Pending tool: shell');
  const icon = indicator.querySelector('svg');
  expect(icon).toHaveClass('lucide-wrench', 'h-3', 'w-3');
  expect(icon).toHaveAttribute('aria-hidden', 'true');
  expect(container).not.toHaveTextContent('⚙');

  // The existing hover tooltip still names the tool.
  await userEvent.hover(indicator);
  expect(
    within(await screen.findByRole('tooltip')).getByText('Pending tool: shell')
  ).toBeInTheDocument();

  act(() => {
    setPendingTool(conversationId, null, null);
  });
  expect(screen.queryByLabelText(/Pending tool:/)).not.toBeInTheDocument();
});

it('uses a 13px medium title instead of the invalid font-small class', () => {
  renderItem();
  const title = screen.getByText('Pending tool test');
  expect(title).toHaveClass('text-[13px]', 'font-medium', 'leading-snug');
  expect(title).not.toHaveClass('font-small');
});

it('does not show a pending tool from a same-ID conversation on another server', () => {
  setPendingTool(conversationId, 'tool-1', { tool: 'shell', args: [], content: 'pwd' });
  renderItem('another-server');
  expect(screen.queryByLabelText(/Pending tool:/)).not.toBeInTheDocument();
});

it('keeps renaming on the Enter that accepts an IME candidate', () => {
  const onRenameSubmit = jest.fn().mockResolvedValue(undefined);
  renderItem(undefined, {
    renamingId: getConversationKey({ id: conversationId }),
    renameValue: '日本語',
    onRenameSubmit,
  });
  const input = screen.getByTestId('conversation-rename-input');

  fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
  fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 }); // WebKit
  expect(onRenameSubmit).not.toHaveBeenCalled();

  fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 });
  expect(onRenameSubmit).toHaveBeenCalledTimes(1);
});
