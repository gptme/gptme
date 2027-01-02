import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { serverRegistry$ } from '@/stores/servers';
import { TooltipProvider } from '@/components/ui/tooltip';
import { ChatInput, type PickedModel } from '../ChatInput';
import { EmbeddedContextProvider } from '@/contexts/EmbeddedContext';
import { ApiClientError, AttachmentUploadError, type IApiClient } from '@/utils/api';
import { conversationTurnActions } from '@/utils/conversationTurnActions';
import { forgetQueueMemory } from '@/hooks/useMessageQueue';
import type { Message } from '@/types/conversation';
import type { ModelInfo } from '@/hooks/useModels';
import type { PendingElicitation } from '@/stores/conversations';
import { composerDraftKey } from '@/utils/composerDraft';

const mockUploadFiles = jest.fn();
const mockConnected$ = observable(true);
let mockBaseUrl = 'http://localhost:5700';

// Three-value sentinel for chatConfig:
//   undefined = fetch not yet attempted (show loading skeleton)
//   null      = fetch completed but failed (show fallback model, no skeleton)
//   ChatConfig = successfully fetched
type MockChatConfig = { chat: { model?: string; reasoning_effort?: string } } | null | undefined;
const mockConversation$ = observable<{
  data?: { log: Message[] };
  isGenerating: boolean;
  executingTool: { toolId: string; tooluse: { tool: string } } | null;
  toolTurnOpen?: boolean;
  chatConfig: MockChatConfig;
  pendingModel?: string;
  pendingElicitation?: PendingElicitation | null;
  pendingTool?: { id: string; tooluse: { tool: string } } | null;
}>({
  isGenerating: false,
  executingTool: null,
  chatConfig: { chat: {} },
});

// VoiceButton queries the server's voice status; covered by its own tests.
jest.mock('@/components/VoiceButton', () => ({ VoiceButton: () => null }));

// A live voice call can be bound to a conversation; null = no call provider.
let mockVoiceCall: {
  state: string;
  conversationId: string | null;
  serverId: string | null;
  sendText: jest.Mock;
} | null = null;
jest.mock('@/contexts/VoiceCallContext', () => ({
  ...jest.requireActual('@/contexts/VoiceCallContext'),
  useOptionalVoiceCall: () => mockVoiceCall,
}));

jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({
    settings: {
      chimeEnabled: true,
      blocksDefaultOpen: true,
      showHiddenMessages: false,
      showInitialSystem: false,
      hasCompletedSetup: true,
      welcomeBackground: '',
    },
    updateSettings: jest.fn(),
    resetSettings: jest.fn(),
  }),
}));

jest.mock('@/hooks/useServerDefaultWorkspace', () => ({
  useServerDefaultWorkspaceLabel: () => undefined,
}));

jest.mock('@/contexts/ApiContext', () => {
  return {
    useApi: () => ({
      api: {
        uploadFiles: mockUploadFiles,
      },
      isConnected$: mockConnected$,
      connectionConfig: { baseUrl: mockBaseUrl, authToken: null, useAuthToken: false },
    }),
  };
});

jest.mock('@/stores/sidebar', () => {
  const { observable } = jest.requireActual('@legendapp/state');
  return {
    selectedAgent$: observable(null),
    selectedWorkspace$: observable(null),
    rightSidebarVisible$: observable(false),
    rightSidebarActiveTab$: observable(null),
  };
});

jest.mock('@/stores/conversations', () => {
  return {
    conversations$: {
      get: jest.fn(() => mockConversation$),
    },
    addPendingSteer: jest.fn(),
    removePendingSteer: jest.fn(),
    setMaxTokens: jest.fn(),
    setTemperature: jest.fn(),
    setTopP: jest.fn(),
  };
});

// The server's provider status; the badge only reacts to a definite `false`.
const mockFetchProviderConfigured = jest.fn();
jest.mock('@/utils/providerStatus', () => ({
  fetchProviderConfigured: (...args: unknown[]) => mockFetchProviderConfigured(...args),
}));

const mockSaveDefaultModel = jest.fn();
let mockDefaultModel = '';
let mockModelsLoading = false;
let mockModels: ModelInfo[] = [];

beforeEach(() => {
  mockFetchProviderConfigured.mockReset();
  // Unresolved: other tests see an unknown provider status, as before it was read.
  mockFetchProviderConfigured.mockReturnValue(new Promise(() => {}));
  mockDefaultModel = '';
  mockModelsLoading = false;
  mockModels = [];
  mockBaseUrl = 'http://localhost:5700';
  mockConnected$.set(true);
});

jest.mock('@/hooks/useModels', () => ({
  useModels: () => ({
    models: mockModels,
    defaultModel: mockDefaultModel,
    availableModels: [],
    recommendedModels: [],
    isLoading: mockModelsLoading,
    error: null,
    saveDefaultModel: mockSaveDefaultModel,
  }),
}));

const mockProject = { path: '/home/me/proj', name: 'proj', conversationCount: 0, lastUsed: '' };
jest.mock('@/hooks/useNewChatWorkspaces', () => ({
  useNewChatWorkspaces: () => ({
    workspaces: [mockProject],
    serverDirectory: mockProject,
    addCustomWorkspace: jest.fn(),
  }),
}));

jest.mock('@/hooks/useFileAutocomplete', () => ({
  useFileAutocomplete: () => ({
    state: {
      files: [],
      selectedIndex: -1,
      isOpen: false,
      query: '',
    },
    handleInputChange: jest.fn(),
    handleKeyDown: jest.fn(() => false),
    selectFile: jest.fn(() => ''),
    setSelectedIndex: jest.fn(),
  }),
}));

jest.mock('@/components/ModelPicker', () => ({
  ModelPicker: ({ onSelect }: { onSelect: (id: string) => void }) => (
    <button data-testid="pick-model" onClick={() => onSelect('openai/picked')} />
  ),
  ModelPickerField: () => null,
}));

jest.mock('@/hooks/useAgents', () => ({
  useAgents: () => ({ agents: [], isLoading: false, error: null }),
}));

jest.mock('@/components/WorkspaceSelector', () => ({
  WorkspaceSelector: () => null,
}));

jest.mock('@/components/FileAutocomplete', () => ({
  FileAutocomplete: () => null,
}));

jest.mock('sonner', () => ({
  toast: {
    error: jest.fn(),
  },
}));

describe('typing while the connection is renewed', () => {
  it('keeps every letter and the focus, and sends only once connected', async () => {
    const onSend = jest.fn().mockResolvedValue(undefined);
    render(
      <TooltipProvider>
        <ChatInput conversationId="c1" onSend={onSend} autoFocus$={observable(false)} />
      </TooltipProvider>
    );
    const box = screen.getByRole('textbox');
    box.focus();
    fireEvent.change(box, { target: { value: 'hel' } });
    act(() => mockConnected$.set(false));
    expect(box).toHaveFocus();
    expect(box).not.toBeDisabled();
    fireEvent.change(box, { target: { value: 'hello there' } });
    expect(box).toHaveValue('hello there');
    fireEvent.keyDown(box, { key: 'Enter' });
    expect(onSend).not.toHaveBeenCalled();
    expect(box).toHaveValue('hello there');

    act(() => mockConnected$.set(true));
    fireEvent.keyDown(box, { key: 'Enter' });
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
  });
});

describe('ChatInput', () => {
  beforeEach(() => {
    mockUploadFiles.mockReset();
    mockUploadFiles.mockResolvedValue({
      files: [
        {
          name: 'test.txt',
          path: '/tmp/conv-a/attachments/test.txt',
        },
      ],
    });
    mockSaveDefaultModel.mockReset();
    mockSaveDefaultModel.mockResolvedValue({ ok: true, restartRequired: false });
    mockDefaultModel = '';
    mockVoiceCall = null;
    window.localStorage.clear();
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: {} },
    });
  });

  it('clears attached files when the conversation changes', async () => {
    const autoFocus$ = observable(false);
    const onSend = jest.fn();

    const { container, rerender } = render(
      <ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={autoFocus$} />
    );

    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    const file = new File(['hello world'], 'test.txt', { type: 'text/plain' });
    fireEvent.change(fileInput!, { target: { files: [file] } });

    // Files are buffered locally (not uploaded until send)
    await waitFor(() => expect(screen.getByText('test.txt')).toBeInTheDocument());

    rerender(<ChatInput conversationId="conv-b" onSend={onSend} autoFocus$={autoFocus$} />);

    await waitFor(() => expect(screen.queryByText('test.txt')).not.toBeInTheDocument());
  });

  it.each([false, true])(
    'retains a failed queued upload when switching before failure=%s',
    async (switchBeforeFailure) => {
      const autoFocus$ = observable(false);
      let rejectUpload!: (error: unknown) => void;
      const onSendA = jest
        .fn()
        .mockImplementationOnce(
          () =>
            new Promise((_resolve, reject) => {
              rejectUpload = reject;
            })
        )
        .mockResolvedValue(undefined);
      const onSendB = jest.fn();
      mockConversation$.isGenerating.set(true);
      const { container, rerender } = render(
        <ChatInput conversationId="conv-a" onSend={onSendA} autoFocus$={autoFocus$} />
      );
      const file = new File(['retained bytes'], 'retained.txt', { type: 'text/plain' });
      fireEvent.change(container.querySelector('input[type="file"]')!, {
        target: { files: [file] },
      });
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'retained prompt' } });
      fireEvent.submit(screen.getByRole('textbox').closest('form')!);
      act(() => mockConversation$.isGenerating.set(false));
      await waitFor(() => expect(onSendA).toHaveBeenCalledTimes(1));
      if (switchBeforeFailure) {
        rerender(<ChatInput conversationId="conv-b" onSend={onSendB} autoFocus$={autoFocus$} />);
      }
      await act(async () => rejectUpload(new AttachmentUploadError(new Error('413'))));
      if (!switchBeforeFailure) {
        expect(screen.getByRole('button', { name: 'Retry upload' })).toBeInTheDocument();
        rerender(<ChatInput conversationId="conv-b" onSend={onSendB} autoFocus$={autoFocus$} />);
      }
      expect(screen.queryByText('retained prompt')).not.toBeInTheDocument();
      expect(onSendB).not.toHaveBeenCalled();
      rerender(<ChatInput conversationId="conv-a" onSend={onSendA} autoFocus$={autoFocus$} />);
      expect(screen.getByRole('button', { name: 'Retry upload' })).toBeInTheDocument();
      expect(onSendA).toHaveBeenCalledTimes(1);
      fireEvent.click(screen.getByRole('button', { name: 'Retry upload' }));
      await waitFor(() => expect(onSendA).toHaveBeenCalledTimes(2));
      expect(onSendA.mock.calls[1][0]).toBe('retained prompt');
      expect(onSendA.mock.calls[1][1].pendingFiles[0]).toBe(file);
      expect(onSendB).not.toHaveBeenCalled();
    }
  );

  it('sends typed text to a live voice call in this conversation instead of the agent', () => {
    const onSend = jest.fn();
    const sendText = jest.fn(() => true);
    // The call records its concrete owner: the active (primary) server here.
    const activeServerId = serverRegistry$.activeServerId.get() ?? null;
    mockVoiceCall = {
      state: 'recording',
      conversationId: 'conv-a',
      serverId: activeServerId,
      sendText,
    };
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    const textbox = screen.getByRole('textbox');
    expect(textbox).toHaveAttribute('placeholder', 'Type to the voice call (answered aloud)…');
    fireEvent.change(textbox, { target: { value: '  no, I meant the other file  ' } });
    fireEvent.submit(textbox.closest('form')!);
    expect(sendText).toHaveBeenCalledWith('no, I meant the other file');
    expect(onSend).not.toHaveBeenCalled();
    expect(textbox).toHaveValue('');
  });

  it('keeps sending to the agent when the voice call belongs to another conversation', async () => {
    const onSend = jest.fn().mockResolvedValue(undefined);
    const sendText = jest.fn(() => true);
    mockVoiceCall = {
      state: 'recording',
      conversationId: 'conv-b',
      serverId: serverRegistry$.activeServerId.get() ?? null,
      sendText,
    };
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'hello agent' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    await waitFor(() => expect(onSend).toHaveBeenCalled());
    expect(onSend.mock.calls[0][0]).toBe('hello agent');
    expect(sendText).not.toHaveBeenCalled();
  });

  it('persists queued text through remount and supports non-destructive edit/cancel', () => {
    const onSend = jest.fn();
    mockConversation$.isGenerating.set(true);
    const props = { conversationId: 'conv-a', onSend, autoFocus$: observable(false) };
    const first = render(<ChatInput {...props} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'long original prompt' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    first.unmount();
    forgetQueueMemory(); // reload
    render(<ChatInput {...props} />);
    expect(screen.getByText('Queued: long original prompt')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit queued message' }), {
      target: { value: 'changed prompt' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Cancel editing' }));
    expect(screen.getByText('Queued: long original prompt')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit queued message' }), {
      target: { value: 'saved prompt' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save queued message' }));
    expect(screen.getByText('Queued: saved prompt')).toBeInTheDocument();
    expect(onSend).not.toHaveBeenCalled();
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    fireEvent.click(screen.getByRole('button', { name: 'Clear queued message' }));
    expect(screen.getByText('Queued: saved prompt')).toBeInTheDocument();
    confirm.mockRestore();
  });

  describe('mid-turn delivery (gptme#5743)', () => {
    const renderBusy = (onSteer: jest.Mock, onSend = jest.fn()) => {
      mockConversation$.isGenerating.set(true);
      render(
        <ChatInput
          conversationId="conv-a"
          onSend={onSend}
          onSteer={onSteer}
          autoFocus$={observable(false)}
        />
      );
      return onSend;
    };

    it('clears a controlled composer after a successful steer', async () => {
      mockConversation$.isGenerating.set(true);
      let text = 'controlled prompt';
      const onChange = jest.fn((next) => {
        text = typeof next === 'function' ? next(text) : next;
      });
      render(
        <ChatInput
          conversationId="conv-a"
          value={text}
          onChange={onChange}
          onSend={jest.fn()}
          onSteer={jest.fn().mockResolvedValue(true)}
          autoFocus$={observable(false)}
        />
      );
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(text).toBe(''));
    });

    it.each([true, false])(
      'preserves a controlled identical retype when steer resolves %s',
      async (accepted) => {
        mockConversation$.isGenerating.set(true);
        let settle!: (accepted: boolean) => void;
        const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
        let text = 'original';
        const onChange = jest.fn((next) => {
          text = typeof next === 'function' ? next(text) : next;
        });
        const composer = () => (
          <ChatInput
            conversationId="conv-a"
            value={text}
            onChange={onChange}
            onSend={jest.fn()}
            onSteer={onSteer}
            autoFocus$={observable(false)}
          />
        );
        const { rerender } = render(composer());
        fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'different' } });
        rerender(composer());
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        rerender(composer());
        await act(async () => settle(accepted));
        rerender(composer());
        expect(text).toBe('original');
        expect(screen.getByRole('textbox')).toHaveValue('original');
      }
    );

    it('steers the running turn on Enter instead of queueing', async () => {
      const onSteer = jest.fn().mockResolvedValue(true);
      const onSend = renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'use the other file' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(onSteer).toHaveBeenCalledWith('use the other file'));
      await waitFor(() => expect(screen.getByRole('textbox')).toHaveValue(''));
      expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument();
      expect(onSend).not.toHaveBeenCalled();
    });

    it('queues until the turn is done on Alt+Enter', async () => {
      const onSteer = jest.fn().mockResolvedValue(true);
      const onSend = renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'after you finish' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter', altKey: true });
      await waitFor(() => expect(screen.getByText('Queued: after you finish')).toBeInTheDocument());
      expect(onSteer).not.toHaveBeenCalled();
      expect(onSend).not.toHaveBeenCalled();
    });

    it('holds the queue between the steps of a turn, and steers there', async () => {
      const onSteer = jest.fn().mockResolvedValue(true);
      const onSend = renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'after you finish' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter', altKey: true });
      // The server refuses a send here, although nothing is generating.
      act(() => mockConversation$.assign({ isGenerating: false, toolTurnOpen: true }));
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'use tabs' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(onSteer).toHaveBeenCalledTimes(1));
      expect(onSend).not.toHaveBeenCalled();

      act(() => mockConversation$.toolTurnOpen.set(false));
      await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
      expect(onSend.mock.calls[0][0]).toBe('after you finish');
    });

    it('queues the message when the server cannot steer it', async () => {
      const onSteer = jest.fn().mockResolvedValue(false);
      renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'fallback' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(screen.getByText('Queued: fallback')).toBeInTheDocument());
    });

    it.each([true, false])('keeps a newer draft when steer resolves %s', async (accepted) => {
      let settle!: (accepted: boolean) => void;
      const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
      renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'new draft' } });
      await act(async () => settle(accepted));
      expect(screen.getByRole('textbox')).toHaveValue('new draft');
      const key = composerDraftKey(
        { baseUrl: mockBaseUrl, useAuthToken: false, authToken: null },
        'conv-a'
      );
      expect(localStorage.getItem(key)).toBe('new draft');
      if (!accepted) expect(screen.getByText('Queued: original')).toBeInTheDocument();
    });

    it.each([true, false])(
      'keeps a newly retyped identical draft when steer resolves %s',
      async (accepted) => {
        let settle!: (accepted: boolean) => void;
        const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
        renderBusy(onSteer);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'different' } });
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        await act(async () => settle(accepted));
        expect(screen.getByRole('textbox')).toHaveValue('original');
      }
    );

    it('flushes a rejected steer when the turn ended before its response', async () => {
      let settle!: (accepted: boolean) => void;
      const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
      const onSend = jest.fn().mockResolvedValue(undefined);
      renderBusy(onSteer, onSend);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'too late to steer' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      act(() => mockConversation$.isGenerating.set(false));
      await act(async () => settle(false));
      await waitFor(() =>
        expect(onSend).toHaveBeenCalledWith(
          'too late to steer',
          expect.objectContaining({ sendSource: 'queue' })
        )
      );
      expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument();
    });

    it('steers while a manually approved tool executes without the generating flag', async () => {
      const onSteer = jest.fn().mockResolvedValue(true);
      renderBusy(onSteer);
      act(() => {
        mockConversation$.isGenerating.set(false);
        mockConversation$.executingTool.set({ toolId: 'approved', tooluse: { tool: 'shell' } });
      });
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'change direction' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(onSteer).toHaveBeenCalledWith('change direction'));
    });

    it('flushes a late rejected steer after returning to its original conversation', async () => {
      let settle!: (accepted: boolean) => void;
      const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
      const onSend = jest.fn().mockResolvedValue(undefined);
      mockConversation$.isGenerating.set(true);
      const props = { onSteer, onSend, autoFocus$: observable(false) };
      const view = render(<ChatInput {...props} conversationId="conv-a" />);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'late original' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      view.rerender(<ChatInput {...props} conversationId="conv-b" />);
      act(() => mockConversation$.isGenerating.set(false));
      view.rerender(<ChatInput {...props} conversationId="conv-a" />);
      await act(async () => settle(false));
      await waitFor(() =>
        expect(onSend).toHaveBeenCalledWith(
          'late original',
          expect.objectContaining({ sendSource: 'queue' })
        )
      );
    });

    it.each([true, false])(
      'clears only the submitted draft after leaving and returning (%s)',
      async (accepted) => {
        let settle!: (accepted: boolean) => void;
        const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
        mockConversation$.isGenerating.set(true);
        const props = { onSteer, onSend: jest.fn(), autoFocus$: observable(false) };
        const view = render(<ChatInput {...props} conversationId="conv-a" />);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
        view.rerender(<ChatInput {...props} conversationId="conv-b" />);
        view.rerender(<ChatInput {...props} conversationId="conv-a" />);
        await act(async () => settle(accepted));
        expect(screen.getByRole('textbox')).toHaveValue('');
        const key = composerDraftKey(
          { baseUrl: mockBaseUrl, useAuthToken: false, authToken: null },
          'conv-a'
        );
        expect(localStorage.getItem(key)).toBeNull();
        if (!accepted) expect(screen.getByText('Queued: original')).toBeInTheDocument();
      }
    );

    it.each([true, false])(
      'keeps a newer original-conversation draft across a round trip (%s)',
      async (accepted) => {
        let settle!: (accepted: boolean) => void;
        const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
        mockConversation$.isGenerating.set(true);
        const props = { onSteer, onSend: jest.fn(), autoFocus$: observable(false) };
        const view = render(<ChatInput {...props} conversationId="conv-a" />);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
        view.rerender(<ChatInput {...props} conversationId="conv-b" />);
        view.rerender(<ChatInput {...props} conversationId="conv-a" />);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'new draft' } });
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        await act(async () => settle(accepted));
        expect(screen.getByRole('textbox')).toHaveValue('original');
        view.unmount();
        render(<ChatInput {...props} conversationId="conv-a" />);
        expect(screen.getByRole('textbox')).toHaveValue('original');
      }
    );

    it.each([true, false])(
      'does not restore a submitted draft after unmount (%s)',
      async (accepted) => {
        let settle!: (accepted: boolean) => void;
        const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
        mockConversation$.isGenerating.set(true);
        const props = { onSteer, onSend: jest.fn(), autoFocus$: observable(false) };
        const view = render(<ChatInput {...props} conversationId="conv-a" />);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
        view.unmount();
        render(<ChatInput {...props} conversationId="conv-a" />);
        await act(async () => settle(accepted));
        expect(screen.getByRole('textbox')).toHaveValue('');
        if (!accepted) expect(screen.getByText('Queued: original')).toBeInTheDocument();
      }
    );

    it('submits a pending steer only once while leaving the draft editable', async () => {
      let settle!: (accepted: boolean) => void;
      const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
      renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'only once' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      fireEvent.submit(screen.getByRole('textbox').closest('form')!);
      expect(onSteer).toHaveBeenCalledTimes(1);
      expect(screen.getByRole('textbox')).not.toBeDisabled();
      await act(async () => settle(true));
    });

    it.each([true, false])(
      'does not touch a different conversation when steer resolves %s',
      async (accepted) => {
        let settle!: (accepted: boolean) => void;
        const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
        mockConversation$.isGenerating.set(true);
        const props = { onSteer, onSend: jest.fn(), autoFocus$: observable(false) };
        const view = render(<ChatInput {...props} conversationId="conv-a" />);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
        fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
        view.rerender(<ChatInput {...props} conversationId="conv-b" />);
        fireEvent.change(screen.getByRole('textbox'), { target: { value: 'other conversation' } });
        await act(async () => settle(accepted));
        expect(screen.getByRole('textbox')).toHaveValue('other conversation');
        expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument();
        view.rerender(<ChatInput {...props} conversationId="conv-a" />);
        expect(screen.getByRole('textbox')).toHaveValue('');
        if (!accepted) expect(screen.getByText('Queued: original')).toBeInTheDocument();
      }
    );

    it('keeps the draft and queues nothing when steering fails ambiguously', async () => {
      const onSteer = jest.fn().mockRejectedValue(new Error('network'));
      renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'maybe sent' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(onSteer).toHaveBeenCalled());
      expect(screen.getByRole('textbox')).toHaveValue('maybe sent');
      expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument();
    });

    const restoreSteer = (steerConversation: jest.Mock, source: string) => {
      const [, content, id] = steerConversation.mock.calls[0];
      const row: Message = { role: 'user', content };
      if (source === 'metadata' || source === 'reset') row.metadata = { client_id: id };
      if (source === 'echo') row._sendId = id;
      if (source === 'another') row.metadata = { client_id: 'other' };
      mockConversation$.assign({ data: { log: [row] } });
    };

    it.each([
      { reply: 'accepted', altKey: false },
      { reply: 'missing', altKey: false },
      { reply: 'accepted', altKey: true },
      { reply: 'missing', altKey: true },
      { reply: 'metadata', altKey: false },
      { reply: 'echo', altKey: true },
      { reply: 'another', altKey: false },
      { reply: 'no ID', altKey: true },
      { reply: 'reset', altKey: false },
    ])(
      'retries an unconfirmed steer while idle ($reply, Alt+Enter: $altKey)',
      async ({ reply, altKey }) => {
        const delivered = ['accepted', 'metadata', 'echo', 'reset'].includes(reply);
        const steerConversation = jest.fn().mockRejectedValueOnce(new TypeError('lost response'));
        steerConversation.mockImplementationOnce(async () => {
          if (reply === 'accepted') return;
          if (reply !== 'missing') {
            // A refresh can fill in the ID and clear the row again before the 409.
            if (reply === 'reset') restoreSteer(steerConversation, 'no ID');
            restoreSteer(steerConversation, reply);
            if (reply === 'reset') mockConversation$.assign({ data: { log: [] } });
          }
          throw new ApiClientError('no turn', 409);
        });
        const { steerMessage } = conversationTurnActions(
          { baseUrl: mockBaseUrl, steerConversation } as unknown as IApiClient,
          'conv-a'
        );
        const onSend = renderBusy(jest.fn(steerMessage));
        const input = screen.getByRole('textbox');
        const enter = () => fireEvent.keyDown(input, { key: 'Enter' });
        fireEvent.change(input, { target: { value: 'try again' } });
        await act(async () => {
          enter();
        });
        expect(input).toHaveValue('try again');

        act(() => mockConversation$.isGenerating.set(false));
        fireEvent.keyDown(input, { key: 'Enter', altKey });
        await waitFor(() => expect(input).toHaveValue(''));
        expect(steerConversation).toHaveBeenCalledTimes(2);
        expect(steerConversation.mock.calls[1]).toEqual(steerConversation.mock.calls[0]);
        await waitFor(() => expect(onSend).toHaveBeenCalledTimes(delivered ? 0 : 1));
        if (!delivered) expect(onSend).toHaveBeenCalledWith('try again', expect.any(Object));

        // A later, deliberate repeat is a new message.
        fireEvent.change(input, { target: { value: 'try again' } });
        enter();
        await waitFor(() => expect(onSend).toHaveBeenCalledTimes(delivered ? 1 : 2));
        expect(steerConversation).toHaveBeenCalledTimes(2);
      }
    );

    const queueLostSteer = async (altKey: boolean) => {
      const steerConversation = jest.fn().mockRejectedValueOnce(new TypeError('lost response'));
      const { steerMessage } = conversationTurnActions(
        { baseUrl: mockBaseUrl, steerConversation } as unknown as IApiClient,
        'conv-a'
      );
      const onSend = renderBusy(jest.fn(steerMessage));
      const input = screen.getByRole('textbox');
      fireEvent.change(input, { target: { value: 'use tabs' } });
      await act(async () => {
        fireEvent.keyDown(input, { key: 'Enter' });
      });
      if (!altKey) {
        act(() => mockConversation$.pendingTool.set({ id: 'tool-1', tooluse: { tool: 'shell' } }));
      }
      fireEvent.keyDown(input, { key: 'Enter', altKey });
      expect(screen.getByText('Queued: use tabs')).toBeInTheDocument();
      expect(steerConversation).toHaveBeenCalledTimes(1);
      expect(onSend).not.toHaveBeenCalled();
      return { steerConversation, steerMessage, onSend, input };
    };

    it.each([
      [true, true],
      [true, false],
      [false, true],
      [false, false],
    ])(
      'retries a queued steer when idle (Alt+Enter: %s, already delivered: %s)',
      async (altKey, delivered) => {
        const { steerConversation, onSend } = await queueLostSteer(altKey);
        if (delivered) steerConversation.mockResolvedValueOnce(undefined);
        else steerConversation.mockRejectedValueOnce(new ApiClientError('no turn', 409));
        act(() => mockConversation$.assign({ isGenerating: false, pendingTool: null }));
        await waitFor(() => expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument());
        expect(steerConversation).toHaveBeenCalledTimes(2);
        expect(steerConversation.mock.calls[1]).toEqual(steerConversation.mock.calls[0]);
        expect(onSend).toHaveBeenCalledTimes(delivered ? 0 : 1);
        if (!delivered) {
          expect(onSend).toHaveBeenCalledWith(
            'use tabs',
            expect.objectContaining({ sendSource: 'queue' })
          );
        }
      }
    );

    it.each(['metadata', 'echo', 'another', 'no ID', 'reset'])(
      'checks the queued steer ID before falling back on 409 (%s)',
      async (source) => {
        const { steerConversation, onSend, input } = await queueLostSteer(true);
        act(() => restoreSteer(steerConversation, source));
        steerConversation.mockImplementationOnce(async () => {
          if (source === 'reset') mockConversation$.assign({ data: { log: [] } });
          throw new ApiClientError('no turn', 409);
        });
        fireEvent.change(input, { target: { value: 'next task' } });
        fireEvent.keyDown(input, { key: 'Enter', altKey: true });
        act(() => mockConversation$.isGenerating.set(false));

        const expected = ['metadata', 'echo', 'reset'].includes(source) ? 'next task' : 'use tabs';
        await waitFor(() => expect(onSend).toHaveBeenCalledWith(expected, expect.any(Object)));
        expect(onSend.mock.calls[0][0]).toBe(expected);
        expect(steerConversation.mock.calls[1]).toEqual(steerConversation.mock.calls[0]);
      }
    );

    it('keeps a queued steer ID after another pane confirms it and flushes the next item', async () => {
      const { steerConversation, steerMessage, onSend, input } = await queueLostSteer(true);
      steerConversation.mockResolvedValue(undefined);
      await act(async () => {
        await steerMessage('use tabs');
      });
      fireEvent.change(input, { target: { value: 'next task' } });
      fireEvent.keyDown(input, { key: 'Enter', altKey: true });
      act(() => mockConversation$.isGenerating.set(false));
      await waitFor(() => expect(onSend).toHaveBeenCalledWith('next task', expect.any(Object)));
      expect(onSend).toHaveBeenCalledTimes(1);
      expect(steerConversation.mock.calls[2]).toEqual(steerConversation.mock.calls[0]);
    });

    it('keeps a queued steer distinct from the same text queued a second time', async () => {
      const { steerConversation, onSend, input } = await queueLostSteer(true);
      steerConversation.mockResolvedValue(undefined);
      fireEvent.change(input, { target: { value: 'use tabs' } });
      fireEvent.keyDown(input, { key: 'Enter', altKey: true });
      act(() => mockConversation$.isGenerating.set(false));
      await waitFor(() => expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument());
      expect(steerConversation).toHaveBeenCalledTimes(2);
      expect(steerConversation.mock.calls[1]).toEqual(steerConversation.mock.calls[0]);
      expect(onSend).toHaveBeenCalledTimes(1);
      expect(onSend).toHaveBeenCalledWith('use tabs', expect.any(Object));
    });

    it('keeps a queued retry after an auth error instead of sending a duplicate', async () => {
      const { steerConversation, onSend } = await queueLostSteer(true);
      steerConversation.mockRejectedValueOnce(new ApiClientError('unauthorized', 401));
      act(() => mockConversation$.isGenerating.set(false));
      const retry = await screen.findByRole('button', { name: 'Retry send' });
      expect(onSend).not.toHaveBeenCalled();
      steerConversation.mockResolvedValueOnce(undefined);
      fireEvent.click(retry);
      await waitFor(() => expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument());
      expect(steerConversation.mock.calls[2]).toEqual(steerConversation.mock.calls[0]);
      expect(onSend).not.toHaveBeenCalled();
    });

    it('sends an edited queued steer as a new message', async () => {
      const { steerConversation, onSend } = await queueLostSteer(true);
      fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
      fireEvent.change(screen.getByRole('textbox', { name: 'Edit queued message' }), {
        target: { value: 'use spaces' },
      });
      fireEvent.click(screen.getByRole('button', { name: 'Save queued message' }));
      act(() => mockConversation$.isGenerating.set(false));
      await waitFor(() => expect(onSend).toHaveBeenCalledWith('use spaces', expect.any(Object)));
      expect(steerConversation).toHaveBeenCalledTimes(1);
    });

    it('queues commands rather than steering them', async () => {
      const onSteer = jest.fn().mockResolvedValue(true);
      renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: '/help' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(screen.getByText('Queued: /help')).toBeInTheDocument());
      expect(onSteer).not.toHaveBeenCalled();
    });

    it('queues instead of steering while a tool awaits approval', async () => {
      const onSteer = jest.fn().mockResolvedValue(true);
      mockConversation$.pendingElicitation.set({ id: 'q', type: 'text', prompt: 'Name?' });
      renderBusy(onSteer);
      fireEvent.change(screen.getByRole('textbox'), { target: { value: 'later' } });
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
      await waitFor(() => expect(screen.getByText('Queued: later')).toBeInTheDocument());
      expect(onSteer).not.toHaveBeenCalled();
    });
  });

  it('queues messages while awaiting an elicitation, including the answer submission gap', async () => {
    const onSend = jest.fn().mockResolvedValue(undefined);
    mockConversation$.pendingElicitation.set({ id: 'question', type: 'text', prompt: 'Name?' });
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'next turn' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    expect(onSend).not.toHaveBeenCalled();
    expect(screen.getByText('Queued: next turn')).toBeInTheDocument();
    act(() => {
      mockConversation$.isGenerating.set(true);
      mockConversation$.pendingElicitation.set(null);
    });
    expect(onSend).not.toHaveBeenCalled();
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() =>
      expect(onSend).toHaveBeenCalledWith(
        'next turn',
        expect.objectContaining({ sendSource: 'queue' })
      )
    );
  });

  it('does not flush a queued message while its edit is open', async () => {
    const onSend = jest.fn().mockResolvedValue(undefined);
    mockConversation$.isGenerating.set(true);
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
    act(() => mockConversation$.isGenerating.set(false));
    expect(onSend).not.toHaveBeenCalled();
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit queued message' }), {
      target: { value: 'replacement' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save queued message' }));
    await waitFor(() => expect(onSend).toHaveBeenCalledWith('replacement', expect.any(Object)));
  });

  it.each([
    [true, 'idea for later'],
    [false, 'idea for later'],
    [true, 'steer now'],
    [false, 'steer now'],
  ] as const)(
    'preserves the independently authored split pane draft when steer resolves %s (%s)',
    async (accepted, siblingText) => {
      const onSend = jest.fn();
      const onSteer = jest.fn().mockResolvedValue(accepted);
      mockConversation$.isGenerating.set(true);
      const props = { conversationId: 'conv-a', onSend, onSteer, autoFocus$: observable(false) };
      render(
        <>
          <ChatInput {...props} />
          <ChatInput {...props} />
        </>
      );
      const [paneA, paneB] = screen.getAllByRole('textbox', { name: 'Chat message' });
      fireEvent.change(paneB, { target: { value: siblingText } });
      fireEvent.change(paneA, { target: { value: 'steer now' } });
      fireEvent.keyDown(paneA, { key: 'Enter' });

      await waitFor(() => expect(paneA).toHaveValue(''));
      expect(onSteer).toHaveBeenCalledWith('steer now');
      expect(paneB).toHaveValue(siblingText);
      const key = composerDraftKey(
        { baseUrl: mockBaseUrl, useAuthToken: false, authToken: null },
        'conv-a'
      );
      expect(localStorage.getItem(key)).toBe(siblingText);
      expect(onSend).not.toHaveBeenCalled();
      if (!accepted) expect(screen.getAllByText('Queued: steer now')).toHaveLength(2);
    }
  );

  it.each(['idea for later', 'steer now'])(
    'clears a delivered steer without removing the sibling draft %j typed while pending',
    async (siblingText) => {
      let settle!: (accepted: boolean) => void;
      const onSteer = jest.fn(() => new Promise<boolean>((resolve) => (settle = resolve)));
      mockConversation$.isGenerating.set(true);
      const props = {
        conversationId: 'conv-a',
        onSend: jest.fn(),
        onSteer,
        autoFocus$: observable(false),
      };
      render(
        <>
          <ChatInput {...props} />
          <ChatInput {...props} />
        </>
      );
      const [paneA, paneB] = screen.getAllByRole('textbox', { name: 'Chat message' });
      fireEvent.change(paneA, { target: { value: 'steer now' } });
      fireEvent.keyDown(paneA, { key: 'Enter' });
      fireEvent.change(paneB, { target: { value: siblingText } });
      await act(async () => settle(true));
      expect(paneA).toHaveValue('');
      expect(paneB).toHaveValue(siblingText);
      const key = composerDraftKey(
        { baseUrl: mockBaseUrl, useAuthToken: false, authToken: null },
        'conv-a'
      );
      expect(localStorage.getItem(key)).toBe(siblingText);
    }
  );

  it('sends a shared queued head only once when split panes become idle together', async () => {
    let finishSend!: () => void;
    const onSend = jest.fn(
      () =>
        new Promise<void>((resolve) => {
          finishSend = resolve;
        })
    );
    mockConversation$.isGenerating.set(true);
    const props = { conversationId: 'conv-a', onSend, autoFocus$: observable(false) };
    render(
      <>
        <ChatInput {...props} />
        <ChatInput {...props} />
      </>
    );
    const input = screen.getAllByRole('textbox', { name: 'Chat message' })[0];
    fireEvent.change(input, { target: { value: 'send exactly once' } });
    fireEvent.submit(input.closest('form')!);
    expect(screen.getAllByText('Queued: send exactly once')).toHaveLength(2);

    act(() => mockConversation$.isGenerating.set(false));
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend).toHaveBeenCalledWith('send exactly once', expect.any(Object));
    await act(async () => finishSend());
    expect(screen.queryByText('Queued: send exactly once')).not.toBeInTheDocument();
    expect(onSend).toHaveBeenCalledTimes(1);
  });

  it('preserves queued reasoning effort through reload even when conversation settings change', async () => {
    const onSend = jest.fn(async (_text, options) => {
      options.onPersistenceOutcome('saved');
    });
    mockConversation$.set({
      isGenerating: true,
      executingTool: null,
      chatConfig: { chat: { reasoning_effort: 'high' } },
    });
    const props = { conversationId: 'conv-a', onSend, autoFocus$: observable(false) };
    const first = render(<ChatInput {...props} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'think carefully' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    first.unmount();
    forgetQueueMemory(); // reload
    mockConversation$.chatConfig.set({ chat: { reasoning_effort: 'low' } });
    render(<ChatInput {...props} />);
    act(() => mockConversation$.isGenerating.set(false));
    expect(onSend).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Retry send' }));
    await waitFor(() =>
      expect(onSend).toHaveBeenCalledWith(
        'think carefully',
        expect.objectContaining({ reasoningEffort: 'high' })
      )
    );
  });

  it('retains a queued prompt when production send resolves with a rejected persistence outcome', async () => {
    const onSend = jest.fn(async (_text, options) => {
      options.onPersistenceOutcome('rejected');
    });
    mockConversation$.isGenerating.set(true);
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'rejected prompt' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(screen.getByText('Queued: rejected prompt')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry send' })).toBeInTheDocument();
  });

  it('withholds Retry of an unconfirmed save until the user confirms a resend', async () => {
    const onSend = jest.fn(async (_text, options) => {
      options.onPersistenceOutcome('unknown');
    });
    mockConversation$.isGenerating.set(true);
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'maybe saved' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(screen.getByText(/Save unconfirmed/)).toBeInTheDocument();
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(false);
    fireEvent.click(screen.getByRole('button', { name: 'Retry send' }));
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(onSend).toHaveBeenCalledTimes(1);
    confirm.mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: 'Retry send' }));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(2));
    confirm.mockRestore();
  });

  it('never resends stale text when Retry is clicked on a prompt with a recovered edit draft', async () => {
    const onSend = jest.fn(async (_text, options) => {
      options.onPersistenceOutcome('unknown');
    });
    mockConversation$.isGenerating.set(true);
    const props = { conversationId: 'conv-a', onSend, autoFocus$: observable(false) };
    const first = render(<ChatInput {...props} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'original text' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Edit queued message' }), {
      target: { value: 'edited text' },
    });
    // Abandon the edit by reloading: the draft survives as an unsaved edit.
    first.unmount();
    forgetQueueMemory(); // reload
    render(<ChatInput {...props} />);
    expect(screen.getByText('Unsaved edit recovered')).toBeInTheDocument();
    const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: 'Retry send' }));
    await act(async () => {});
    expect(onSend).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
    expect(screen.getByRole('textbox', { name: 'Edit queued message' })).toHaveValue('edited text');
    fireEvent.click(screen.getByRole('button', { name: 'Save queued message' }));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(2));
    expect(onSend).toHaveBeenLastCalledWith('edited text', expect.any(Object));
    confirm.mockRestore();
  });

  it("does not let a pending send in one conversation block another conversation's queue", async () => {
    const autoFocus$ = observable(false);
    const onSendA = jest.fn(() => new Promise<void>(() => {}));
    const onSendB = jest.fn(async (_text, options) => {
      options.onPersistenceOutcome('saved');
    });
    mockConversation$.isGenerating.set(true);
    const { rerender } = render(
      <ChatInput conversationId="conv-a" onSend={onSendA} autoFocus$={autoFocus$} />
    );
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'pending in A' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() => expect(onSendA).toHaveBeenCalledTimes(1));
    rerender(<ChatInput conversationId="conv-b" onSend={onSendB} autoFocus$={autoFocus$} />);
    act(() => mockConversation$.isGenerating.set(true));
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'queued in B' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() => expect(onSendB).toHaveBeenCalledWith('queued in B', expect.any(Object)));
  });

  it('keeps the editor open with the edit when saving it fails', () => {
    const onSend = jest.fn();
    mockConversation$.isGenerating.set(true);
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'short' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    fireEvent.click(screen.getByRole('button', { name: 'Edit queued message' }));
    const setItem = jest.spyOn(Storage.prototype, 'setItem').mockImplementation((_key, value) => {
      if (String(value).includes('much longer edit')) throw new Error('QuotaExceededError');
    });
    const editor = screen.getByRole('textbox', { name: 'Edit queued message' });
    fireEvent.change(editor, { target: { value: 'a much longer edit' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save queued message' }));
    expect(screen.getByRole('textbox', { name: 'Edit queued message' })).toHaveValue(
      'a much longer edit'
    );
    act(() => mockConversation$.isGenerating.set(false));
    expect(onSend).not.toHaveBeenCalled();
    setItem.mockRestore();
  });

  it('unlocks a finished send even when storage fails while it is pending', async () => {
    let finishSend!: () => void;
    const onSend = jest.fn(
      (_text, options) =>
        new Promise<void>((resolve) => {
          finishSend = () => {
            options.onPersistenceOutcome('rejected');
            resolve();
          };
        })
    );
    mockConversation$.isGenerating.set(true);
    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={observable(false)} />);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'storage dies' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    act(() => mockConversation$.isGenerating.set(false));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(screen.getByText('Sending…')).toBeInTheDocument();
    const setItem = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    await act(async () => finishSend());
    expect(screen.queryByText('Sending…')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry send' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Clear queued message' })).toBeEnabled();
    setItem.mockRestore();
  });

  it('does not replace attached files when restoring a queued prompt', async () => {
    mockConversation$.isGenerating.set(true);
    const props = { conversationId: 'conv-a', onSend: jest.fn(), autoFocus$: observable(false) };
    const first = render(<ChatInput {...props} />);
    fireEvent.change(first.container.querySelector('input[type="file"]')!, {
      target: { files: [new File(['old'], 'queued.txt')] },
    });
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'needs reattach' } });
    fireEvent.submit(screen.getByRole('textbox').closest('form')!);
    first.unmount();
    forgetQueueMemory(); // reload
    const second = render(<ChatInput {...props} />);
    fireEvent.change(second.container.querySelector('input[type="file"]')!, {
      target: { files: [new File(['new'], 'draft.txt')] },
    });
    await waitFor(() => expect(screen.getByText('draft.txt')).toBeInTheDocument());
    fireEvent.click(screen.getByRole('button', { name: 'Return to composer' }));
    expect(screen.getByText('draft.txt')).toBeInTheDocument();
    expect(screen.getByText('Queued: needs reattach')).toBeInTheDocument();
  });

  it('sends a new chat to the project chosen under the message box', async () => {
    const onSend = jest.fn();
    render(<ChatInput onSend={onSend} autoFocus$={observable(false)} />);

    fireEvent.keyDown(screen.getByRole('button', { name: /^Folder for this chat/ }), {
      key: 'Enter',
    });
    fireEvent.click(await screen.findByRole('menuitem', { name: /^proj/ }));
    const badge = await screen.findByRole('button', { name: 'Remove workspace proj' });

    const input = screen.getByRole('textbox', { name: 'Chat message' });
    fireEvent.change(input, { target: { value: 'Explore my project' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    await waitFor(() =>
      expect(onSend).toHaveBeenCalledWith(
        'Explore my project',
        expect.objectContaining({ workspace: '/home/me/proj' })
      )
    );

    // The choice is shared between composers; leave none behind.
    fireEvent.click(badge);
    expect(screen.getByRole('button', { name: /^Folder for this chat/ })).toBeInTheDocument();
  });

  it('labels the composer and disables empty sends', async () => {
    const autoFocus$ = observable(false);
    const onSend = jest.fn();

    render(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={autoFocus$} />);

    const input = screen.getByRole('textbox', { name: 'Chat message' });
    expect(input).toHaveAccessibleDescription(/Press Enter to send/);

    const sendButton = screen.getByRole('button', { name: 'Send message' });
    expect(sendButton).toBeDisabled();
    // Theme token, not a hardcoded green: embedders (gptme.ai) restyle it via --primary.
    expect(sendButton).toHaveClass('bg-primary', 'text-primary-foreground');
    expect(sendButton.className).not.toMatch(/\b(?:bg|text)-green-\d/);

    fireEvent.change(input, { target: { value: 'ship the refresh' } });
    expect(sendButton).toBeEnabled();

    fireEvent.keyDown(input, { key: 'Enter' });

    await waitFor(() => {
      expect(onSend).toHaveBeenCalledWith(
        'ship the refresh',
        expect.objectContaining({ stream: true, workspace: '.', sendSource: 'composer' })
      );
    });
  });

  it('keeps the stop action enabled while generating without text', () => {
    const autoFocus$ = observable(false);
    mockConversation$.set({
      isGenerating: true,
      executingTool: null,
      chatConfig: { chat: {} },
    });

    render(
      <ChatInput
        conversationId="conv-a"
        onSend={jest.fn()}
        onInterrupt={jest.fn().mockResolvedValue(undefined)}
        autoFocus$={autoFocus$}
      />
    );

    const stopButton = screen.getByRole('button', { name: 'Stop generation' });
    expect(stopButton).toBeEnabled();
    expect(stopButton).toHaveTextContent('Stop');
  });

  it('does not stop the turn on Enter in an empty composer', () => {
    mockConversation$.set({ isGenerating: true, executingTool: null, chatConfig: { chat: {} } });
    const onInterrupt = jest.fn().mockResolvedValue(undefined);
    render(
      <ChatInput
        conversationId="conv-a"
        onSend={jest.fn()}
        onInterrupt={onInterrupt}
        autoFocus$={observable(false)}
      />
    );
    const textarea = screen.getByRole('textbox', { name: 'Chat message' });
    fireEvent.keyDown(textarea, { key: 'Enter' });
    expect(onInterrupt).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop generation' }));
    expect(onInterrupt).toHaveBeenCalledTimes(1);
  });

  it('passes Enter on to the approval card, but not a held key', () => {
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: {} },
      pendingTool: { id: 'tool-1', tooluse: { tool: 'shell' } },
    });
    const onInterrupt = jest.fn().mockResolvedValue(undefined);
    render(
      <ChatInput
        conversationId="conv-a"
        onSend={jest.fn()}
        onInterrupt={onInterrupt}
        autoFocus$={observable(false)}
      />
    );
    const textarea = screen.getByRole('textbox', { name: 'Chat message' });
    // fireEvent returns false when the default (the keypress) was prevented.
    expect(fireEvent.keyDown(textarea, { key: 'Enter' })).toBe(true);
    expect(fireEvent.keyDown(textarea, { key: 'Enter', repeat: true })).toBe(false);
    expect(onInterrupt).not.toHaveBeenCalled();
  });

  it('focuses the textarea on mount when autoFocus$ is true and resets the observable', async () => {
    // autoFocus$ must be reset to false after focusing so a stable observable
    // (useObservable in WelcomeView) doesn't re-trigger focus on subsequent renders.
    const autoFocus$ = observable(true);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    const textarea = screen.getByRole('textbox', { name: 'Chat message' });
    await waitFor(() => expect(document.activeElement).toBe(textarea));
    expect(autoFocus$.get()).toBe(false);
  });

  it('does not steal focus on re-render when autoFocus$ is false', () => {
    // Regression guard for the WelcomeView focus-steal bug:
    // before the fix, WelcomeView created a new observable(true) on every render,
    // so each state change stole focus from open popups and settings inputs.
    // With the fix (useObservable), the observable is stable and stays false after
    // the initial focus, so subsequent re-renders must not move focus.
    const autoFocus$ = observable(false);
    const onSend = jest.fn();
    const { rerender } = render(
      <ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={autoFocus$} />
    );

    const textarea = screen.getByRole('textbox', { name: 'Chat message' });
    act(() => textarea.blur());
    expect(document.activeElement).not.toBe(textarea);

    rerender(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={autoFocus$} />);
    expect(document.activeElement).not.toBe(textarea);
  });

  it('preserves existing attachments in edit mode', async () => {
    const autoFocus$ = observable(false);
    const onEditSave = jest.fn();

    const { rerender } = render(
      <ChatInput
        conversationId="conv-a"
        autoFocus$={autoFocus$}
        editMode
        editFiles={['/tmp/conv-a/attachments/existing.txt']}
        onEditSave={onEditSave}
      />
    );

    expect(screen.getByText('existing.txt')).toBeInTheDocument();

    rerender(
      <ChatInput
        conversationId="conv-b"
        autoFocus$={autoFocus$}
        editMode
        editFiles={['/tmp/conv-b/attachments/new.txt']}
        onEditSave={onEditSave}
      />
    );

    await waitFor(() => {
      expect(screen.queryByText('existing.txt')).not.toBeInTheDocument();
      expect(screen.getByText('new.txt')).toBeInTheDocument();
    });
  });

  it('locks the editor during a pending save so later drafts cannot disappear', async () => {
    let resolveSave!: (value: boolean) => void;
    const pending = new Promise<boolean>((resolve) => {
      resolveSave = resolve;
    });
    const onEditSave = jest.fn().mockReturnValue(pending);
    render(
      <ChatInput
        conversationId="conv-a"
        autoFocus$={observable(false)}
        editMode
        onEditSave={onEditSave}
      />
    );
    const input = screen.getByRole('textbox', { name: 'Edit message' });
    fireEvent.change(input, { target: { value: 'first' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    });
    expect(onEditSave).toHaveBeenCalledTimes(1);
    expect(onEditSave.mock.calls[0][0]).toBe('first');
    expect(input).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
    fireEvent.change(input, { target: { value: 'second' } });
    expect(input).toHaveValue('first');
    await act(async () => {
      resolveSave(true);
    });
    await waitFor(() => expect(input).not.toBeDisabled());
    expect(onEditSave).toHaveBeenCalledTimes(1);
  });
});

// Regression suite for gptme/gptme#3440 — model selector stability.
//
// Root cause: chatConfig (and thus the conversation model) loads asynchronously.
// Before the fix, the model badge showed the hardcoded client-side fallback
// ('anthropic/claude-sonnet-4-x') on every conversation open, then flickered to
// the real model once the API response arrived.  Users saw the wrong model in the
// badge for 1-3 seconds on every page load.
//
// Fix surface: ChatInput.tsx — effectiveModel derivation + ModelBadge data-testid.

describe('Model selector (gptme#3440)', () => {
  beforeEach(() => {
    // Reset to a clean state before each test
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: {} },
    });
  });

  it('keeps the home model picker enabled until the server default is known', () => {
    mockModelsLoading = true;
    const autoFocus$ = observable(false);
    const onSend = jest.fn();
    const { rerender } = render(<ChatInput onSend={onSend} autoFocus$={autoFocus$} />);

    const badge = screen.getByTestId('model-selector');
    expect(badge).not.toHaveAttribute('aria-label', 'Loading model...');
    expect(badge).toHaveTextContent('Server default');
    expect(badge).toBeEnabled();

    mockModelsLoading = false;
    rerender(<ChatInput onSend={onSend} autoFocus$={autoFocus$} />);
    expect(badge).toHaveTextContent('Server default');

    mockDefaultModel = 'openai/gpt-4o';
    rerender(<ChatInput onSend={onSend} autoFocus$={autoFocus$} />);

    expect(screen.getByTestId('model-selector')).toHaveTextContent('gpt-4o');
    expect(screen.getByTestId('model-selector')).not.toHaveAttribute(
      'aria-label',
      'Loading model...'
    );
  });

  it('is big enough for a finger on a touch screen', () => {
    render(<ChatInput onSend={jest.fn()} autoFocus$={observable(false)} />);
    expect(screen.getByTestId('model-selector')).toHaveClass('coarse:h-11', 'coarse:min-w-11');
  });

  it('does not offer effort levels from the fallback when a new chat inherits an unknown model', () => {
    const fallbackModel = 'anthropic/claude-sonnet-4-6';
    mockModels = [
      {
        id: fallbackModel,
        provider: 'anthropic',
        model: 'claude-sonnet-4-6',
        context: 200_000,
        supports_streaming: true,
        supports_vision: true,
        supports_reasoning: true,
        reasoning_effort_levels: ['low', 'high'],
      },
    ];
    const props = { onSend: jest.fn(), autoFocus$: observable(false) };
    const { rerender } = render(<ChatInput {...props} />, { wrapper: TooltipProvider });

    expect(screen.getByTestId('model-selector')).toHaveTextContent('Server default');
    expect(screen.getByRole('combobox', { name: /^Reasoning effort/ })).toBeDisabled();

    mockDefaultModel = fallbackModel;
    rerender(<ChatInput {...props} />);
    expect(screen.getByRole('combobox', { name: /^Reasoning effort/ })).toBeEnabled();
  });

  it.each([true, false])(
    'does not submit a saved effort with an unknown home model (loading=%s)',
    async (loading) => {
      mockModelsLoading = loading;
      const key =
        composerDraftKey({
          baseUrl: 'http://localhost:5700',
          authToken: null,
          useAuthToken: false,
        }) + '-effort';
      localStorage.setItem(key, 'high');
      const onSend = jest.fn();
      try {
        render(<ChatInput onSend={onSend} autoFocus$={observable(false)} />, {
          wrapper: TooltipProvider,
        });

        expect(screen.getByRole('combobox', { name: 'Reasoning effort: default' })).toBeDisabled();
        fireEvent.change(screen.getByRole('textbox', { name: 'Chat message' }), {
          target: { value: 'Use the server default' },
        });
        fireEvent.click(screen.getByRole('button', { name: 'Send message' }));
        await waitFor(() =>
          expect(onSend).toHaveBeenCalledWith(
            'Use the server default',
            expect.objectContaining({ model: undefined, reasoningEffort: undefined })
          )
        );
        expect(localStorage.getItem(key)).toBe('high');
      } finally {
        localStorage.removeItem(key);
      }
    }
  );

  it('shows a configured home model while the catalog is loading', () => {
    mockModelsLoading = true;
    render(
      <ChatInput defaultModel="openai/gpt-4o" onSend={jest.fn()} autoFocus$={observable(false)} />
    );

    const badge = screen.getByTestId('model-selector');
    expect(badge).toHaveTextContent('gpt-4o');
    expect(badge).toBeEnabled();
  });

  it('shows the model after an embedded host reconnects', () => {
    mockConnected$.set(false);
    const autoFocus$ = observable(false);
    const onSend = jest.fn();
    try {
      render(
        <EmbeddedContextProvider hideLocalConnectionHelp>
          <ChatInput onSend={onSend} autoFocus$={autoFocus$} />
        </EmbeddedContextProvider>
      );
      expect(screen.queryByTestId('model-selector')).not.toBeInTheDocument();

      act(() => mockConnected$.set(true));
      expect(screen.getByTestId('model-selector')).toBeInTheDocument();
    } finally {
      mockConnected$.set(true);
    }
  });

  it.each(['http://localhost:5700/', 'https://remote.example.test'])(
    'preserves a saved model while disconnected from %s',
    (baseUrl) => {
      mockBaseUrl = baseUrl;
      mockConnected$.set(false);
      mockConversation$.chatConfig.set({ chat: { model: 'openai/gpt-4o' } });
      render(
        <EmbeddedContextProvider hideLocalConnectionHelp>
          <ChatInput
            conversationId="saved-chat"
            onSend={jest.fn()}
            autoFocus$={observable(false)}
          />
        </EmbeddedContextProvider>
      );
      expect(screen.getByTestId('model-selector')).toHaveTextContent('gpt-4o');
    }
  );

  it('preserves the model selector for a disconnected custom server', () => {
    mockBaseUrl = 'https://remote.example.test';
    mockConnected$.set(false);
    render(
      <EmbeddedContextProvider hideLocalConnectionHelp>
        <ChatInput onSend={jest.fn()} autoFocus$={observable(false)} />
      </EmbeddedContextProvider>
    );
    expect(screen.getByTestId('model-selector')).toBeInTheDocument();
  });

  it('preserves a resolved server default on disconnect', () => {
    mockConnected$.set(false);
    mockDefaultModel = 'openai/gpt-4o';
    render(
      <EmbeddedContextProvider hideLocalConnectionHelp>
        <ChatInput onSend={jest.fn()} autoFocus$={observable(false)} />
      </EmbeddedContextProvider>
    );
    expect(screen.getByTestId('model-selector')).toHaveTextContent('gpt-4o');
  });

  it('keeps the skeleton for an active conversation until models resolve', () => {
    // Config has resolved without a model, so only the models-loading condition
    // can show the skeleton (not the separate chatConfig-loading condition).
    mockModelsLoading = true;
    const autoFocus$ = observable(false);
    const onSend = jest.fn();
    const { rerender } = render(
      <ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={autoFocus$} />
    );

    const badge = screen.getByTestId('model-selector');
    expect(badge).toHaveAttribute('aria-label', 'Loading model...');
    expect(badge).toHaveTextContent(/^$/);

    mockModelsLoading = false;
    mockDefaultModel = 'openai/gpt-4o';
    rerender(<ChatInput conversationId="conv-a" onSend={onSend} autoFocus$={autoFocus$} />);

    expect(screen.getByTestId('model-selector')).toHaveTextContent('gpt-4o');
    expect(screen.getByTestId('model-selector')).not.toHaveAttribute(
      'aria-label',
      'Loading model...'
    );
  });

  it('displays the conversation model when chatConfig is populated', () => {
    // Simulate a conversation that has been opened and its config loaded.
    // The model badge must show the conversation model, not the hardcoded fallback.
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: { model: 'openai/gpt-4o' } },
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    // displayName = modelInfo?.model || model.split('/').pop()
    // With an empty models list in the mock, split('/').pop() gives 'gpt-4o'.
    const badge = screen.getByTestId('model-selector');
    expect(badge).toHaveTextContent('gpt-4o');
    // Must NOT show any variant of the legacy hardcoded fallback
    expect(badge).not.toHaveTextContent('claude-sonnet');
  });

  it('says there is no provider instead of showing a fallback model that cannot answer', async () => {
    mockFetchProviderConfigured.mockResolvedValue(false);
    mockConversation$.set({ isGenerating: false, executingTool: null, chatConfig: null });

    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={observable(false)} />);

    await waitFor(() =>
      expect(screen.getByTestId('model-selector')).toHaveTextContent('No provider')
    );
    expect(screen.getByTestId('model-selector')).not.toHaveTextContent('claude-sonnet');
  });

  it("does not apply the active server's provider status to another server's conversation", async () => {
    mockFetchProviderConfigured.mockResolvedValue(false);
    mockConversation$.set({ isGenerating: false, executingTool: null, chatConfig: null });

    render(
      <ChatInput
        conversationId="conv-a"
        serverId="secondary"
        onSend={jest.fn()}
        autoFocus$={observable(false)}
      />
    );

    await act(async () => {});
    expect(mockFetchProviderConfigured).not.toHaveBeenCalled();
    expect(screen.getByTestId('model-selector')).not.toHaveTextContent('No provider');
  });

  it('keeps the fallback model when the server cannot say whether it has a provider', async () => {
    mockFetchProviderConfigured.mockRejectedValue(new Error('Failed to verify provider status'));
    mockConversation$.set({ isGenerating: false, executingTool: null, chatConfig: null });

    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={observable(false)} />);

    await waitFor(() => expect(mockFetchProviderConfigured).toHaveBeenCalled());
    await act(async () => {}); // let the rejection settle
    expect(screen.getByTestId('model-selector')).toHaveTextContent('claude-sonnet-4-6');
  });

  it('shows a loading skeleton before chatConfig loads (not the wrong fallback model)', () => {
    // Root cause of bug #3440-item-1: before chatConfig arrives the badge was
    // showing the client-side fallback model (claude-sonnet-4-6) as if it were
    // the conversation's model, confusing users who started a conversation with
    // a different model.  Fix: render a skeleton pill until chatConfig is known.
    // undefined = fetch not yet attempted (the true loading state).
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: undefined,
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    const badge = screen.getByTestId('model-selector');
    // Loading skeleton must be present and must NOT expose the wrong model name.
    expect(badge).toBeInTheDocument();
    expect(badge).toHaveAttribute('aria-label', 'Loading model...');
    expect(badge.textContent ?? '').toBe('');
  });

  it('shows the model the user sent with while chatConfig is still loading (gptme#4112)', () => {
    // A freshly created conversation has chatConfig === undefined until the server
    // round-trip finishes. The model the user just sent with is known, so the pill
    // must show it instead of flashing a skeleton.
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: undefined,
      pendingModel: 'openai/gpt-4o',
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    const badge = screen.getByTestId('model-selector');
    expect(badge).not.toHaveAttribute('aria-label', 'Loading model...');
    expect(badge).toHaveTextContent('gpt-4o');
  });

  it('prefers the loaded chatConfig model over pendingModel', () => {
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: { model: 'anthropic/claude-haiku-4-5' } },
      pendingModel: 'openai/gpt-4o',
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    expect(screen.getByTestId('model-selector')).toHaveTextContent('claude-haiku-4-5');
  });

  it('does not show the stale pendingModel once chatConfig loads without a model', () => {
    // Regression guard for the P1: once a config resolves, pendingModel must be
    // ignored even when the config carries no model — otherwise the pill keeps
    // showing the model the user sent with instead of the loaded configuration.
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: {} },
      pendingModel: 'openai/gpt-4o',
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    const badge = screen.getByTestId('model-selector');
    expect(badge).not.toHaveAttribute('aria-label', 'Loading model...');
    expect(badge).not.toHaveTextContent('gpt-4o');
  });

  it('transitions from loading skeleton to real model when chatConfig arrives', async () => {
    // Phase 1: chatConfig not yet loaded (undefined = fetch not yet attempted) —
    // badge shows the skeleton, never the wrong fallback model name.
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: undefined,
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    // Loading skeleton is visible.
    expect(screen.getByTestId('model-selector')).toHaveAttribute('aria-label', 'Loading model...');
    // No model name text should be visible while loading.
    expect((screen.getByTestId('model-selector').textContent ?? '').trim()).toBe('');

    // Phase 2: simulate the API response landing — chatConfig updates with real model.
    act(() => {
      mockConversation$.chatConfig.set({ chat: { model: 'anthropic/claude-haiku-4-5' } });
    });

    // Badge must switch from skeleton to the actual conversation model.
    await waitFor(() => {
      expect(screen.getByTestId('model-selector')).toHaveTextContent('claude-haiku-4-5');
    });
    // Aria-label should now show the model, not the loading label.
    expect(screen.getByTestId('model-selector')).not.toHaveAttribute(
      'aria-label',
      'Loading model...'
    );
  });

  it('clears the loading skeleton when chatConfig fetch fails (no permanent skeleton)', () => {
    // Regression guard for the P1 scenario: if the server is unreachable both
    // getChatConfig requests fail and chatConfig stays null in the store.
    // null = "fetch attempted, no config" — must NOT show the skeleton.
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: null,
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    const badge = screen.getByTestId('model-selector');
    // Skeleton must NOT be shown when fetch failed — badge falls back to default model.
    expect(badge).not.toHaveAttribute('aria-label', 'Loading model...');
    // Badge must display some model text, not be empty.
    expect((badge.textContent ?? '').trim()).not.toBe('');
  });

  it('resets the model badge to the new conversation model when switching conversations', async () => {
    // First conversation uses gpt-4o
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: { model: 'openai/gpt-4o' } },
    });

    const autoFocus$ = observable(false);
    const { rerender } = render(
      <ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />
    );

    expect(screen.getByTestId('model-selector')).toHaveTextContent('gpt-4o');

    // Second conversation uses a different model
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: { model: 'anthropic/claude-haiku-4-5' } },
    });

    rerender(<ChatInput conversationId="conv-b" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    await waitFor(() => {
      expect(screen.getByTestId('model-selector')).toHaveTextContent('claude-haiku-4-5');
    });
    // Must NOT linger on the previous conversation's model
    expect(screen.getByTestId('model-selector')).not.toHaveTextContent('gpt-4o');
  });

  it('keeps the model badge enabled while not generating so the user can change it', () => {
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: { model: 'openai/gpt-4o' } },
    });

    const autoFocus$ = observable(false);
    render(<ChatInput conversationId="conv-a" onSend={jest.fn()} autoFocus$={autoFocus$} />);

    expect(screen.getByTestId('model-selector')).not.toBeDisabled();
  });

  it('keeps the model badge enabled during generation so the user can pre-select the next model', () => {
    // Design intent: the model selector stays interactive even while the assistant
    // is generating. The selection takes effect on the next send, so disabling it
    // would prevent users from changing the model for a follow-up message. This
    // test documents that intentional behaviour and guards against regressions that
    // might incorrectly disable the badge during a streaming response.
    mockConversation$.set({
      isGenerating: true,
      executingTool: null,
      chatConfig: { chat: { model: 'openai/gpt-4o' } },
    });

    const autoFocus$ = observable(false);
    render(
      <ChatInput
        conversationId="conv-a"
        onSend={jest.fn()}
        onInterrupt={jest.fn().mockResolvedValue(undefined)}
        autoFocus$={autoFocus$}
      />
    );

    // Badge must remain enabled — user should be able to change model mid-stream
    // for the next turn (isDisabled is tied to isReadOnly/!isConnected, not isGenerating)
    expect(screen.getByTestId('model-selector')).not.toBeDisabled();
  });
});

// Regression suite for gptme/gptme#3768 — set-default footer must not reuse the
// Star icon (that's the per-model favorites toggle in ModelPicker).
describe('focus of the message field', () => {
  const field = () => screen.getByTestId('chat-input');

  it('comes back when the server is back, but not from another control', () => {
    render(
      <>
        <ChatInput onSend={jest.fn()} autoFocus$={observable(false)} />
        <button>other</button>
      </>
    );
    act(() => field().focus());
    act(() => mockConnected$.set(false));
    // Browsers drop the focus of a disabled field; jsdom keeps it.
    act(() => field().blur());
    act(() => mockConnected$.set(true));
    expect(field()).toHaveFocus();

    act(() => mockConnected$.set(false));
    act(() => screen.getByText('other').focus());
    act(() => mockConnected$.set(true));
    expect(screen.getByText('other')).toHaveFocus();
  });

  it('goes to the field that replaces it', () => {
    const autoFocus$ = observable(false);
    const ui = (key: string) => <ChatInput key={key} onSend={jest.fn()} autoFocus$={autoFocus$} />;
    const { rerender } = render(ui('a'));
    act(() => field().focus());
    const old = field();
    rerender(ui('b'));
    expect(field()).not.toBe(old);
    expect(field()).toHaveFocus();
  });
});

describe('Set-default footer (gptme#3768)', () => {
  let unmountInput: () => void;

  beforeEach(() => {
    mockSaveDefaultModel.mockReset();
    mockSaveDefaultModel.mockResolvedValue({ ok: true, restartRequired: false });
    mockDefaultModel = '';
    mockConversation$.set({
      isGenerating: false,
      executingTool: null,
      chatConfig: { chat: { model: 'openai/gpt-4o' } },
    });
  });

  async function openModelPicker(pickedModelRef?: { current: PickedModel | undefined }) {
    const autoFocus$ = observable(false);
    const { unmount } = render(
      <ChatInput
        pickedModelRef={pickedModelRef}
        conversationId="conv-a"
        onSend={jest.fn()}
        autoFocus$={autoFocus$}
      />
    );
    unmountInput = unmount;
    fireEvent.click(screen.getByTestId('model-selector'));
    return waitFor(() => screen.getByTestId('set-default-model'));
  }

  it('shares a picked model before it is sent with, so Retry can use it', async () => {
    const picked: { current: PickedModel | undefined } = { current: undefined };
    await openModelPicker(picked);
    expect(picked.current).toBeUndefined();
    fireEvent.click(screen.getByTestId('pick-model'));
    expect(picked.current).toMatchObject({ model: 'openai/picked' });
    unmountInput();
    expect(picked.current).toBeUndefined();
  });

  it('uses a Bookmark icon, not Star, for set-default', async () => {
    const footer = await openModelPicker();
    expect(footer.querySelector('svg.lucide-bookmark')).toBeInTheDocument();
    expect(footer.querySelector('svg.lucide-star')).not.toBeInTheDocument();
    expect(footer).toHaveTextContent('Set as default for new chats');
    expect(footer).not.toBeDisabled();
  });

  it('keeps the already-default tooltip on a hoverable wrapper', async () => {
    mockDefaultModel = 'openai/gpt-4o';
    const footer = await openModelPicker();
    expect(footer).toBeDisabled();
    expect(footer.querySelector('svg.lucide-bookmark-check')).toBeInTheDocument();
    expect(footer.querySelector('svg.lucide-star')).not.toBeInTheDocument();
    expect(footer).toHaveTextContent('Default for new chats');
    // Button is disabled (pointer-events-none). Title must live on a wrapper
    // that can still receive hover — otherwise the new tooltip is unreachable.
    expect(footer).not.toHaveAttribute('title');
    expect(footer.parentElement).toHaveAttribute('title', 'This is already your default model');
  });
});
