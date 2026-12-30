import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ComponentProps } from 'react';
import { observable } from '@legendapp/state';
import { ChatInput } from '../ChatInput';
import { EmbeddedContextProvider } from '@/contexts/EmbeddedContext';

let mockBaseUrl = 'http://localhost:5700';
const mockConnected$ = observable(true);
const mockConversation$ = observable<{
  isGenerating: boolean;
  executingTool: null;
  chatConfig: { chat: { model?: string } };
}>({ isGenerating: false, executingTool: null, chatConfig: { chat: {} } });

jest.mock('@/components/VoiceButton', () => ({ VoiceButton: () => null }));
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({ settings: {}, updateSettings: jest.fn(), resetSettings: jest.fn() }),
}));
jest.mock('@/hooks/useServerDefaultWorkspace', () => ({
  useServerDefaultWorkspaceLabel: () => undefined,
}));
jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: {},
    isConnected$: mockConnected$,
    connectionConfig: { baseUrl: mockBaseUrl, authToken: null, useAuthToken: false },
  }),
}));
jest.mock('@/stores/conversations', () => ({
  conversations$: { get: jest.fn(() => mockConversation$) },
  addPendingSteer: jest.fn(),
  removePendingSteer: jest.fn(),
  setMaxTokens: jest.fn(),
  setTemperature: jest.fn(),
  setTopP: jest.fn(),
}));
jest.mock('@/utils/providerStatus', () => ({
  fetchProviderConfigured: () => new Promise(() => {}),
}));
jest.mock('@/hooks/useModels', () => ({
  useModels: () => ({ models: [], defaultModel: '', availableModels: [], recommendedModels: [] }),
}));
jest.mock('@/hooks/useNewChatWorkspaces', () => ({
  useNewChatWorkspaces: () => ({
    workspaces: [],

    addCustomWorkspace: jest.fn(),
  }),
}));
jest.mock('@/components/ModelPicker', () => ({
  ModelPicker: ({ onSelect }: { onSelect: (id: string) => void }) => (
    <div data-testid="pick-groq" onClick={() => onSelect('groq/llama')} />
  ),
  ModelPickerField: () => null,
}));
jest.mock('@/hooks/useFileAutocomplete', () => ({
  useFileAutocomplete: () => ({
    state: { files: [], selectedIndex: -1, isOpen: false, query: '' },
    handleInputChange: jest.fn(),
    handleKeyDown: jest.fn(() => false),
  }),
}));
jest.mock('@/components/WorkspaceSelector', () => ({ WorkspaceSelector: () => null }));
jest.mock('@/components/FileAutocomplete', () => ({ FileAutocomplete: () => null }));
jest.mock('@/hooks/useAgents', () => ({ useAgents: () => ({ agents: [] }) }));

describe('while the host says the server would refuse the next message', () => {
  beforeEach(() => {
    window.localStorage.clear();
    mockBaseUrl = 'http://localhost:5700';
    mockConversation$.set({ isGenerating: false, executingTool: null, chatConfig: { chat: {} } });
  });

  const reason = 'No free credits left. They are back at 01:00.';
  const composer = (blocked: boolean, props: Partial<ComponentProps<typeof ChatInput>>) => (
    <EmbeddedContextProvider
      getSendBlockedReason={(url, model) =>
        blocked && url === 'http://localhost:5700' && !model?.startsWith('groq/')
          ? reason
          : undefined
      }
    >
      <ChatInput conversationId="blocked-chat" autoFocus$={observable(false)} {...props} />
    </EmbeddedContextProvider>
  );
  const textbox = () => screen.getByRole('textbox', { name: 'Chat message' });

  it('says why, keeps the text, and sends again without a reload', async () => {
    const onSend = jest.fn().mockResolvedValue(undefined);
    const { rerender } = render(composer(true, { onSend }));
    expect(textbox()).toHaveAccessibleDescription(expect.stringContaining(reason));
    fireEvent.change(textbox(), { target: { value: 'and now a chart' } });
    fireEvent.keyDown(textbox(), { key: 'Enter' });
    expect(screen.getByRole('button', { name: 'Send message' })).toBeDisabled();
    expect(screen.getByTestId('model-selector')).toBeEnabled();
    expect(onSend).not.toHaveBeenCalled();
    expect(textbox()).toHaveValue('and now a chart');

    rerender(composer(false, { onSend }));
    expect(screen.queryByText(reason)).not.toBeInTheDocument();
    fireEvent.keyDown(textbox(), { key: 'Enter' });
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(onSend.mock.calls[0][0]).toBe('and now a chart');
  });

  it('holds a queued message and sends it once the block is gone', async () => {
    const onSend = jest.fn().mockResolvedValue(undefined);
    act(() => mockConversation$.isGenerating.set(true));
    const { rerender } = render(composer(false, { onSend }));
    fireEvent.change(textbox(), { target: { value: 'then the summary' } });
    fireEvent.keyDown(textbox(), { key: 'Enter' });
    expect(screen.getByText('Queued: then the summary')).toBeInTheDocument();

    rerender(composer(true, { onSend }));
    act(() => mockConversation$.isGenerating.set(false));
    expect(screen.getByText('Queued: then the summary')).toBeInTheDocument();
    expect(onSend).not.toHaveBeenCalled();

    rerender(composer(false, { onSend }));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(onSend.mock.calls[0][0]).toBe('then the summary');
  });

  it('holds a queued message by the model it will run on, not the one the menu shows now', async () => {
    mockConversation$.chatConfig.set({ chat: { model: 'openai/gpt-4o' } });
    const onSend = jest.fn().mockResolvedValue(undefined);
    act(() => mockConversation$.isGenerating.set(true));
    const { rerender } = render(composer(false, { onSend }));
    fireEvent.change(textbox(), { target: { value: 'then the summary' } });
    fireEvent.keyDown(textbox(), { key: 'Enter' });
    expect(screen.getByText('Queued: then the summary')).toBeInTheDocument();

    // Credits run out, then the user picks a model on their own key.
    rerender(composer(true, { onSend }));
    fireEvent.click(screen.getByTestId('model-selector'));
    fireEvent.click(await screen.findByTestId('pick-groq'));
    act(() => mockConversation$.isGenerating.set(false));
    expect(screen.getByText('Queued: then the summary')).toBeInTheDocument();
    expect(onSend).not.toHaveBeenCalled();

    rerender(composer(false, { onSend }));
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
  });

  it('queues instead of steering a running turn that the host would refuse', async () => {
    mockConversation$.chatConfig.set({ chat: { model: 'openai/gpt-4o' } });
    act(() => mockConversation$.isGenerating.set(true));
    const onSteer = jest.fn().mockResolvedValue(true);
    render(composer(true, { onSend: jest.fn(), onSteer }));
    fireEvent.click(screen.getByTestId('model-selector'));
    fireEvent.click(await screen.findByTestId('pick-groq'));
    fireEvent.change(textbox(), { target: { value: 'on my own key' } });
    expect(screen.queryByRole('button', { name: /steer/i })).not.toBeInTheDocument();
    fireEvent.keyDown(textbox(), { key: 'Enter' });
    expect(await screen.findByText('Queued: on my own key')).toBeInTheDocument();
    expect(onSteer).not.toHaveBeenCalled();
  });

  it('still stops the running turn', async () => {
    const onInterrupt = jest.fn().mockResolvedValue(undefined);
    act(() => mockConversation$.isGenerating.set(true));
    render(composer(true, { onSend: jest.fn(), onInterrupt }));
    fireEvent.submit(textbox().closest('form')!);
    await waitFor(() => expect(onInterrupt).toHaveBeenCalled());
  });

  it('leaves a conversation on another server alone', () => {
    mockBaseUrl = 'https://remote.example.test';
    render(composer(true, { onSend: jest.fn() }));
    expect(screen.queryByText(reason)).not.toBeInTheDocument();
  });

  it('sends to a model the host does not pay for', async () => {
    mockConversation$.chatConfig.set({ chat: { model: 'groq/llama' } });
    const onSend = jest.fn().mockResolvedValue(undefined);
    render(composer(true, { onSend }));
    expect(screen.queryByText(reason)).not.toBeInTheDocument();
    fireEvent.change(textbox(), { target: { value: 'on my own key' } });
    fireEvent.keyDown(textbox(), { key: 'Enter' });
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
  });

  it('saves an edit but does not re-run it', () => {
    const onEditSave = jest.fn();
    render(composer(true, { editMode: true, value: 'edited', onChange: jest.fn(), onEditSave }));
    expect(screen.getByRole('button', { name: 'Save & Re-run' })).toBeDisabled();
    expect(screen.getByText(reason)).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(onEditSave).toHaveBeenCalledWith('edited', [], [], false);
  });
});
