import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { observable } from '@legendapp/state';
import { ProfileQuestions, YouSettings } from '../YouSettings';

const mockSuccess = jest.fn();
const mockError = jest.fn();
const mockApi = { baseUrl: 'http://127.0.0.1:5700', authHeader: 'Bearer test-token' };
const mockConnected = observable(true);

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ api: mockApi, isConnected$: mockConnected }),
}));
jest.mock('sonner', () => ({
  toast: {
    success: (...args: unknown[]) => mockSuccess(...args),
    error: (...args: unknown[]) => mockError(...args),
  },
}));

const nuts = { path: '/m/nuts.md', text: 'Allergic to nuts', scope: 'user', folder: null };
const oven = { path: '/w/oven.md', text: 'The oven runs hot', scope: 'cc', folder: '/home/a/shop' };
let profile = { name: '', about: '', response_preference: '' };
let memories = [nuts, oven];
let refuse: { status: number; error: string } | null = null;
const sent: { url: string; method: string; body: Record<string, string> }[] = [];

beforeEach(() => {
  jest.clearAllMocks();
  mockConnected.set(true);
  profile = { name: '', about: '', response_preference: '' };
  memories = [nuts, oven];
  refuse = null;
  sent.length = 0;
  global.fetch = jest.fn(async (url: string, init: RequestInit) => {
    const reply = (status: number, data: object) => ({
      ok: status < 400,
      status,
      json: async () => data,
    });
    if (init.method !== 'GET') {
      const body = JSON.parse(init.body as string);
      sent.push({ url, method: init.method as string, body });
      if (refuse) return reply(refuse.status, { error: refuse.error });
      if (url.endsWith('/profile')) profile = { ...profile, ...body };
      else if (body.text === undefined) memories = memories.filter((m) => m.path !== body.path);
      else memories = memories.map((m) => (m.path === body.path ? { ...m, text: body.text } : m));
    }
    return reply(200, url.endsWith('/profile') ? profile : { memories });
  }) as unknown as typeof fetch;
});

it('saves only what was changed', async () => {
  render(<YouSettings />);
  const about = await screen.findByLabelText('What you do');
  expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
  fireEvent.change(about, { target: { value: 'I bake.' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() => expect(mockSuccess).toHaveBeenCalled());
  expect(sent).toEqual([
    {
      url: 'http://127.0.0.1:5700/api/v2/user/profile',
      method: 'PUT',
      body: { about: 'I bake.' },
    },
  ]);
  expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
});

it('forgets a memory only after a second click', async () => {
  render(<YouSettings />);
  expect(await screen.findByText('Only in /home/a/shop')).toBeInTheDocument();
  fireEvent.click(screen.getAllByRole('button', { name: 'Forget' })[0]);
  expect(sent).toEqual([]);
  expect(screen.getByText('Forget this for good?')).toBeInTheDocument();
  fireEvent.click(screen.getAllByRole('button', { name: 'Forget' })[0]);
  await waitFor(() => expect(screen.queryByText('Allergic to nuts')).not.toBeInTheDocument());
  expect(sent[0].body).toEqual({ path: '/m/nuts.md', shown_text: 'Allergic to nuts' });
  expect(screen.getByText('The oven runs hot')).toBeInTheDocument();
});

it('shows a change made meanwhile before replacing it', async () => {
  refuse = { status: 409, error: 'This memory has changed since' };
  render(<YouSettings />);
  fireEvent.click((await screen.findAllByRole('button', { name: 'Edit' }))[0]);
  fireEvent.change(screen.getByLabelText('Memory'), { target: { value: 'Allergic to eggs' } });
  memories = [{ ...nuts, text: 'Allergic to milk' }, oven];
  fireEvent.click(screen.getAllByRole('button', { name: 'Save' })[1]);
  await waitFor(() => expect(mockError).toHaveBeenCalledWith('This memory has changed since'));
  expect(await screen.findByText('Allergic to milk')).toBeInTheDocument();
  expect(screen.getByText(/It now says/)).toBeInTheDocument();
  expect(screen.getByLabelText('Memory')).toHaveValue('Allergic to eggs');
});

it('says when the server is too old', async () => {
  global.fetch = jest.fn(async () => ({
    ok: false,
    status: 404,
    json: async () => ({ error: 'The requested URL was not found on the server.' }),
  })) as unknown as typeof fetch;
  render(<YouSettings />);
  expect(await screen.findAllByText(/too old for this page/)).toHaveLength(2);
});

it('asks for a connection first', () => {
  mockConnected.set(false);
  render(<YouSettings />);
  expect(screen.getByText(/Connect to a server/)).toBeInTheDocument();
  expect(global.fetch).not.toHaveBeenCalled();
});

it('saves the setup questions when they are left', async () => {
  render(
    <>
      <ProfileQuestions />
      <button>Start</button>
    </>
  );
  const about = await screen.findByLabelText('What you do');
  const answers = screen.getByLabelText('How you like answers');
  fireEvent.change(about, { target: { value: 'I bake.' } });
  fireEvent.blur(about, { relatedTarget: answers });
  expect(sent).toEqual([]);
  fireEvent.blur(answers, { relatedTarget: screen.getByText('Start') });
  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].body).toEqual({ about: 'I bake.' });
});

it('saves the setup questions when Escape closes the dialog', async () => {
  const { unmount } = render(<ProfileQuestions />);
  fireEvent.change(await screen.findByLabelText('What you do'), { target: { value: 'I bake.' } });
  unmount();
  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0].body).toEqual({ about: 'I bake.' });
});

it('saves the setup questions once when Start closes the dialog', async () => {
  const { unmount } = render(<ProfileQuestions />);
  const about = await screen.findByLabelText('What you do');
  fireEvent.change(about, { target: { value: 'I bake.' } });
  fireEvent.blur(about, { relatedTarget: document.body });
  unmount();
  await waitFor(() => expect(mockSuccess).toHaveBeenCalled());
  expect(sent).toHaveLength(1);
});
