import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { ActiveVoiceCallBar } from '../ActiveVoiceCallBar';

const mockStop = jest.fn();
const mockToggleMute = jest.fn();
let mockCall: {
  state: string;
  conversationId: string | null;
  serverId: string | null;
  muted?: boolean;
} | null = null;
jest.mock('@/contexts/VoiceCallContext', () => ({
  useOptionalVoiceCall: () =>
    mockCall ? { muted: false, ...mockCall, stop: mockStop, toggleMute: mockToggleMute } : null,
}));

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <ActiveVoiceCallBar />
    </MemoryRouter>
  );
}

describe('ActiveVoiceCallBar', () => {
  beforeEach(() => {
    mockStop.mockReset();
    mockToggleMute.mockReset();
    mockCall = { state: 'recording', conversationId: 'chat-1', serverId: null };
  });

  it('shows a live call on other pages, toggles mute, and ends it', () => {
    renderAt('/settings');
    expect(screen.getByRole('status', { name: 'Voice call active' })).toBeInTheDocument();
    screen.getByRole('button', { name: 'Mute microphone' }).click();
    expect(mockToggleMute).toHaveBeenCalled();
    screen.getByRole('button', { name: 'End voice call' }).click();
    expect(mockStop).toHaveBeenCalled();
  });

  it('keeps its end button while a lost call reconnects', () => {
    mockCall = { state: 'reconnecting', conversationId: 'chat-1', serverId: null };
    renderAt('/settings');
    expect(screen.getByText('Reconnecting voice call…')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'End voice call' })).toBeInTheDocument();
  });

  it("stays out of the way on the call's own chat", () => {
    renderAt('/chat/chat-1');
    expect(screen.queryByRole('status')).toBeNull();
  });

  it('renders nothing without a live call', () => {
    mockCall = { state: 'idle', conversationId: 'chat-1', serverId: null };
    renderAt('/settings');
    expect(screen.queryByRole('status')).toBeNull();
  });
});
