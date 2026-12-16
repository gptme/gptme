import { render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { appRoutes } from '@/appRoutes';
import { chatRoute } from '@/utils/routes';
import Index from '../Index';

jest.mock('@/components/MenuBar', () => ({ MenuBar: () => null }));
jest.mock('@/components/MainLayout', () => ({
  __esModule: true,
  default: ({ conversationId }: { conversationId?: string }) => (
    <div data-testid="conversation-id">{conversationId ?? '<none>'}</div>
  ),
}));

const renderAt = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path={appRoutes.chat} element={<Index />} />
        <Route path={appRoutes.chatConversation} element={<Index />} />
      </Routes>
    </MemoryRouter>
  );

describe('Index conversation id', () => {
  // Ids with a literal %XX sequence used to be decoded twice (a%20b -> "a b"),
  // and react-router rewrites %2F to "/" in params (report%2Fv2 -> "report/v2").
  it.each(['conv-123', 'a b', 'demo/conv-123', 'a%20b', '100%25', 'report%2Fv2', '50%', 'ü'])(
    'round-trips %s through chatRoute',
    (conversationId) => {
      renderAt(chatRoute(conversationId, ''));
      expect(screen.getByTestId('conversation-id').textContent).toBe(conversationId);
    }
  );

  it('decodes the id exactly once when the route casing differs', () => {
    renderAt('/CHAT/report%252Fv2');
    expect(screen.getByTestId('conversation-id').textContent).toBe('report%2Fv2');
  });

  it('passes no conversation id on the bare chat route', () => {
    renderAt(appRoutes.chat);
    expect(screen.getByTestId('conversation-id').textContent).toBe('<none>');
  });
});
