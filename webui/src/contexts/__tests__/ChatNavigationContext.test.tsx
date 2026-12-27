import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, useLocation, useNavigate } from 'react-router-dom';
import { ChatNavigationProvider, useChatReturnPath } from '../ChatNavigationContext';
import { serverRegistry$ } from '@/stores/servers';
import type { ServerConfig } from '@/types/servers';

const one: ServerConfig = {
  id: 'one',
  name: 'Local',
  baseUrl: 'http://localhost:5700',
  authToken: 'account-a',
  useAuthToken: true,
  createdAt: 0,
  lastUsedAt: 0,
};
const two: ServerConfig = { ...one, id: 'two', name: 'Remote', baseUrl: 'http://localhost:5799' };

function Navigation() {
  const navigate = useNavigate();
  const location = useLocation();
  const returnPath = useChatReturnPath();
  return (
    <>
      <output data-testid="location">
        {location.pathname}
        {location.search}
      </output>
      <output data-testid="return">{returnPath}</output>
      <button onClick={() => navigate('/external-sessions?external=unrelated&split=a,b')}>
        External
      </button>
      <button onClick={() => navigate(returnPath)}>Chat</button>
      <button onClick={() => navigate('/chat')}>New chat</button>
      <button onClick={() => navigate('/chat?server=removed')}>Unknown server</button>
      <button onClick={() => navigate('/chat/deep-link?server=two')}>Deep link</button>
      <button onClick={() => navigate('/chat?external=external-session')}>Transcript</button>
      <button onClick={() => navigate('/chat/remote-only?split=remote-only,other')}>Split</button>
      <button onClick={() => navigate(-1)}>Back</button>
      <button onClick={() => navigate(1)}>Forward</button>
    </>
  );
}
function setup(path = '/chat/original?server=two') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <ChatNavigationProvider>
        <Navigation />
      </ChatNavigationProvider>
    </MemoryRouter>
  );
}
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const path = () => screen.getByTestId('location').textContent;
const target = () => screen.getByTestId('return').textContent;

beforeEach(() => {
  serverRegistry$.set({
    servers: [{ ...one }, { ...two }],
    activeServerId: 'one',
    connectedServerIds: ['one', 'two'],
  });
});

it('remembers a secondary-server conversation across non-chat routes', () => {
  setup();
  click('External');
  expect(path()).toContain('/external-sessions');
  click('Chat');
  expect(path()).toBe('/chat/original?server=two');
});

it('keeps the chat server and agent path without URLSearchParams.size', () => {
  const size = Object.getOwnPropertyDescriptor(URLSearchParams.prototype, 'size');
  Reflect.deleteProperty(URLSearchParams.prototype, 'size');
  try {
    setup('/chat/original?server=two&agentPath=%2Fagents%2Fbuilder&search=unrelated');
    click('External');
    click('Chat');
    expect(path()).toBe('/chat/original?agentPath=%2Fagents%2Fbuilder&server=two');
  } finally {
    if (size) Object.defineProperty(URLSearchParams.prototype, 'size', size);
  }
});

it('keeps only safe agent context, without replaying step, split, or external selection', () => {
  setup(
    '/chat/original?server=two&agentPath=%2Fagents%2Fbuilder&step=true&split=a,b&search=unrelated'
  );
  click('External');
  click('Chat');
  expect(path()).toBe('/chat/original?agentPath=%2Fagents%2Fbuilder&server=two');
});

it('does not replace native chat history when viewing an external transcript', () => {
  setup();
  click('Transcript');
  click('External');
  click('Chat');
  expect(path()).toBe('/chat/original?server=two');
});

it('does not replace a resolved native owner with an ambiguous split-view destination', () => {
  setup();
  click('Split');
  click('External');
  click('Chat');
  expect(path()).toBe('/chat/original?server=two');
});

it('lets explicit new-chat and deep links override remembered chat history', () => {
  setup();
  click('New chat');
  expect(path()).toBe('/chat');
  click('External');
  click('Chat');
  expect(path()).toBe('/chat?server=one');
  click('Deep link');
  expect(path()).toBe('/chat/deep-link?server=two');
  click('External');
  click('Chat');
  expect(path()).toBe('/chat/deep-link?server=two');
});

it('keeps back and forward authoritative rather than redirecting bare chat URLs', () => {
  setup();
  click('New chat');
  click('Back');
  expect(path()).toBe('/chat/original?server=two');
  click('Forward');
  expect(path()).toBe('/chat');
});

it.each(['authToken', 'baseUrl', 'useAuthToken'] as const)(
  'invalidates remembered history when owner %s changes',
  (key) => {
    setup();
    click('External');
    act(() => {
      const servers = serverRegistry$.servers
        .peek()
        .map((server) =>
          server.id === 'two'
            ? { ...server, [key]: key === 'useAuthToken' ? false : 'different-account' }
            : server
        );
      serverRegistry$.servers.set(servers);
    });
    expect(target()).toBe('/chat');
    click('Chat');
    expect(path()).toBe('/chat');
  }
);

it('does not recapture an old visible chat when the primary account changes', () => {
  setup();
  act(() => serverRegistry$.servers[0].authToken.set('account-b'));
  expect(target()).toBe('/chat');
  click('External');
  expect(target()).toBe('/chat');
});

it('falls back to new chat if the remembered server was removed', () => {
  setup();
  click('External');
  act(() => serverRegistry$.servers.set([{ ...one }]));
  click('Chat');
  expect(path()).toBe('/chat');
});

it.each(['authToken', 'baseUrl', 'remove'] as const)(
  'invalidates unresolved multi-server history when a possible owner changes %s',
  (change) => {
    setup('/chat/remote-only');
    click('External');
    expect(target()).toBe('/chat/remote-only');
    act(() => {
      if (change === 'remove') serverRegistry$.servers.set([{ ...one }]);
      else serverRegistry$.servers[1][change].set('different-account');
    });
    expect(target()).toBe('/chat');
    click('Chat');
    expect(path()).toBe('/chat');
  }
);

it('keeps separate return locations for each active server', async () => {
  setup('/chat/first?server=one');
  click('External');
  act(() => serverRegistry$.activeServerId.set('two'));
  expect(target()).toBe('/chat');
  click('Deep link');
  await waitFor(() => expect(target()).toBe('/chat/deep-link?server=two'));
  click('External');
  act(() => serverRegistry$.activeServerId.set('one'));
  click('Chat');
  expect(path()).toBe('/chat/first?server=one');
});

it('does not persist destinations across provider lifetimes', () => {
  const first = setup();
  click('External');
  first.unmount();
  setup('/external-sessions');
  expect(target()).toBe('/chat');
});

it('does not resurrect a destination after logout and re-login with the same credential', () => {
  setup();
  click('External');
  act(() => serverRegistry$.servers[1].authToken.set(null));
  expect(target()).toBe('/chat');
  act(() => serverRegistry$.servers[1].authToken.set('account-a'));
  expect(target()).toBe('/chat');
});

it('forgets the previous destination on an explicit unknown-server new-chat URL', () => {
  setup();
  click('Unknown server');
  expect(path()).toBe('/chat?server=removed');
  click('External');
  expect(target()).toBe('/chat');
});
