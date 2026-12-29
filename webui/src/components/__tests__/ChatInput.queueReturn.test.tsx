import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { ChatInput } from '../ChatInput';
import {
  conversations$,
  initConversation,
  setConnected,
  setConnectionStatus,
} from '@/stores/conversations';

jest.mock('@/hooks/useServerDefaultWorkspace', () => ({
  useServerDefaultWorkspaceLabel: () => undefined,
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: {},
    isConnected$: observable(true),
    connectionConfig: { baseUrl: 'http://localhost:5700', authToken: null, useAuthToken: false },
  }),
}));
jest.mock('@/contexts/SettingsContext', () => ({
  useSettings: () => ({ settings: {}, updateSettings: jest.fn() }),
}));
jest.mock('@/hooks/useModels', () => ({
  useModels: () => ({
    models: [],
    availableModels: [],
    recommendedModels: [],
    defaultModel: '',
    isLoading: false,
  }),
}));
jest.mock('@/hooks/useNewChatWorkspaces', () => ({
  useNewChatWorkspaces: () => ({ workspaces: [], addCustomWorkspace: jest.fn() }),
}));
jest.mock('@/hooks/useAgents', () => ({ useAgents: () => ({ agents: [], isLoading: false }) }));
jest.mock('@/hooks/useFileAutocomplete', () => ({
  useFileAutocomplete: () => ({
    state: { files: [], selectedIndex: -1, isOpen: false, query: '' },
    handleInputChange: jest.fn(),
    handleKeyDown: () => false,
    selectFile: () => '',
    setSelectedIndex: jest.fn(),
  }),
}));
jest.mock('@/components/ModelPicker', () => ({
  ModelPicker: () => null,
  ModelPickerField: () => null,
}));
jest.mock('@/components/WorkspaceSelector', () => ({ WorkspaceSelector: () => null }));
jest.mock('@/components/FileAutocomplete', () => ({ FileAutocomplete: () => null }));
jest.mock('@/components/VoiceButton', () => ({ VoiceButton: () => null }));
jest.mock('@/components/SpeechInputButton', () => ({ SpeechInputButton: () => null }));
jest.mock('@/utils/providerStatus', () => ({
  fetchProviderConfigured: () => new Promise(() => {}),
}));

beforeEach(() => {
  localStorage.clear();
  conversations$.set(new Map());
  initConversation('chat-a');
  initConversation('chat-b');
  setConnected('chat-a', true);
});

it.each(['another page', 'another chat'])(
  'sends the queue once its stream is back after a visit to %s',
  async (place) => {
    const chat = conversations$.get('chat-a')!;
    chat.isGenerating.set(true);
    const onSend = jest.fn().mockResolvedValue(undefined);
    const composer = (id: string) => (
      <ChatInput conversationId={id} autoFocus$={observable(false)} onSend={onSend} />
    );
    const { rerender } = render(composer('chat-a'));
    const input = screen.getByRole('textbox', { name: 'Chat message' });
    fireEvent.change(input, { target: { value: 'queued while busy' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    rerender(place === 'another page' ? <p>Settings</p> : composer('chat-b'));
    act(() => {
      setConnected('chat-a', false);
      chat.isGenerating.set(false);
    });
    rerender(composer('chat-a'));
    expect(screen.getByText('Queued: queued while busy')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Retry send' })).not.toBeInTheDocument();
    expect(onSend).not.toHaveBeenCalled();
    act(() => setConnected('chat-a', true));
    await waitFor(() =>
      expect(onSend).toHaveBeenCalledWith('queued while busy', expect.any(Object))
    );
    await waitFor(() => expect(screen.queryByText(/^Queued:/)).not.toBeInTheDocument());
    expect(onSend).toHaveBeenCalledTimes(1);
  }
);

it('offers a retry when the stream does not come back and the send fails', async () => {
  const chat = conversations$.get('chat-a')!;
  chat.isGenerating.set(true);
  const onSend = jest.fn().mockRejectedValue(new Error('offline'));
  const composer = (
    <ChatInput conversationId="chat-a" autoFocus$={observable(false)} onSend={onSend} />
  );
  const { rerender } = render(composer);
  const input = screen.getByRole('textbox', { name: 'Chat message' });
  fireEvent.change(input, { target: { value: 'queued while busy' } });
  fireEvent.keyDown(input, { key: 'Enter' });
  rerender(<p>Settings</p>);
  act(() => {
    setConnectionStatus('chat-a', 'connecting');
    chat.isGenerating.set(false);
  });
  rerender(composer);
  expect(onSend).not.toHaveBeenCalled();
  act(() => setConnectionStatus('chat-a', 'disconnected'));
  expect(await screen.findByRole('button', { name: 'Retry send' })).toBeInTheDocument();
  expect(onSend).toHaveBeenCalledTimes(1);
});
