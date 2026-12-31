import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { observable } from '@legendapp/state';
import { ChatInput } from '../ChatInput';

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
    connectionConfig: { baseUrl: 'http://localhost:5700', authToken: null, useAuthToken: false },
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
const mockListWorkspace = jest
  .fn()
  .mockResolvedValue([{ name: 'main.py', path: 'src/main.py', type: 'file' }]);
jest.mock('@/utils/workspaceApi', () => ({
  useWorkspaceApi: () => ({ listWorkspace: mockListWorkspace }),
}));
jest.mock('@/components/WorkspaceSelector', () => ({ WorkspaceSelector: () => null }));
jest.mock('@/hooks/useAgents', () => ({ useAgents: () => ({ agents: [] }) }));

const composer = () => {
  render(<ChatInput conversationId="chat" autoFocus$={observable(false)} onSend={jest.fn()} />);
  return screen.getByRole('textbox', { name: 'Chat message' }) as HTMLTextAreaElement;
};

beforeEach(() => {
  window.localStorage.clear();
  Element.prototype.scrollIntoView = jest.fn();
});

describe('the cursor after an @ completion in the middle of a sentence', () => {
  it.each([
    ['Enter', (box: HTMLElement) => fireEvent.keyDown(box, { key: 'Enter' })],
    ['a click', () => userEvent.click(screen.getByText('src/main.py'))],
  ])('stays behind the file name when chosen with %s', async (_, choose) => {
    const box = composer();
    box.focus();
    fireEvent.change(box, {
      target: { value: 'look at @ma and explain', selectionStart: 11, selectionEnd: 11 },
    });
    await screen.findByText('src/main.py');
    await choose(box);

    expect(box).toHaveValue('look at @src/main.py and explain');
    expect(box).toHaveFocus();
    expect(box.selectionStart).toBe('look at @src/main.py'.length);
    expect(box.selectionEnd).toBe(box.selectionStart);
  });
});

describe('pasting', () => {
  const png = new File(['x'], 'image.png', { type: 'image/png' });
  const text = (type: string) => ({ kind: 'string', type, getAsFile: () => null });
  const image = { kind: 'file', type: 'image/png', getAsFile: () => png };
  // false: preventDefault was called, so the browser inserts nothing
  const paste = (items: object[]) => fireEvent.paste(composer(), { clipboardData: { items } });

  it('leaves text that comes with a picture of it, as from Excel or Word, to the browser', () => {
    expect(paste([text('text/plain'), text('text/html'), image])).toBe(true);
    expect(screen.queryByText('image.png')).not.toBeInTheDocument();
  });

  it.each([
    ['copied in a browser', [text('text/html'), image]],
    ['file', [text('text/plain'), image]],
    ['on its own', [image]],
  ])('attaches an image %s', async (_, items) => {
    expect(paste(items)).toBe(false);
  });
});
