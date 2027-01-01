import '@testing-library/jest-dom';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { LocalModelSetup } from '../LocalModelSetup';

const mockFetch = jest.fn();
const URL_ = 'http://127.0.0.1:5700/api/v2/user/local-models';
const ollama = { name: 'ollama', display_name: 'Ollama', models: ['qwen3.5:9b', 'llama3.1:8b'] };
const reply = (body: unknown, status = 200) => ({
  ok: status < 400,
  status,
  json: async () => body,
});

function show() {
  const onReady = jest.fn();
  const view = render(
    <LocalModelSetup baseUrl="http://127.0.0.1:5700" authHeader="Bearer t" onReady={onReady} />
  );
  return { onReady, ...view };
}

beforeEach(() => {
  mockFetch.mockReset();
  global.fetch = mockFetch as unknown as typeof fetch;
});

it('saves the chosen local model and finishes', async () => {
  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  const { onReady } = show();

  fireEvent.change(await screen.findByLabelText('Model'), {
    target: { value: 'ollama/llama3.1:8b' },
  });
  mockFetch.mockResolvedValueOnce(reply({ status: 'ok', restart_required: false }));
  fireEvent.click(screen.getByRole('button', { name: 'Use this model' }));

  await waitFor(() => expect(onReady).toHaveBeenCalledTimes(1));
  const [url, init] = mockFetch.mock.calls[1];
  expect(url).toBe(URL_);
  expect(init.headers.Authorization).toBe('Bearer t');
  expect(JSON.parse(init.body)).toEqual({ provider: 'ollama', model: 'llama3.1:8b' });
});

it.each([
  ['no server runs', reply({ servers: [] })],
  ['the gptme server is older', reply({ error: 'Not found' }, 404)],
])('shows nothing when %s', async (_, response) => {
  mockFetch.mockResolvedValueOnce(response);
  const { container } = show();
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(1));
  await Promise.resolve();
  expect(container).toBeEmptyDOMElement();
});

it.each([
  [reply({ error: 'qwen3.5:9b is not running here any more' }, 404), /not running here any more/],
  [reply({ status: 'ok', restart_required: true }), /Restart the gptme server/],
])('says what is wrong and stays', async (response, text) => {
  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  const { onReady } = show();
  await screen.findByLabelText('Model');
  mockFetch.mockResolvedValueOnce(response);
  fireEvent.click(screen.getByRole('button', { name: 'Use this model' }));

  expect(await screen.findByRole('alert')).toHaveTextContent(text);
  expect(onReady).not.toHaveBeenCalled();
});

it('ignores a save that ends after the server was switched', async () => {
  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  const { onReady, rerender } = show();
  await screen.findByLabelText('Model');
  let finish: (value: unknown) => void = () => {};
  mockFetch.mockReturnValueOnce(new Promise((resolve) => (finish = resolve)));
  fireEvent.click(screen.getByRole('button', { name: 'Use this model' }));

  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  rerender(<LocalModelSetup baseUrl="http://127.0.0.1:5701" authHeader={null} onReady={onReady} />);
  finish(reply({ status: 'ok', restart_required: false }));

  expect(await screen.findByRole('button', { name: 'Use this model' })).toBeEnabled();
  expect(onReady).not.toHaveBeenCalled();
});

it('says the window is too small and lets the user insist', async () => {
  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  const { onReady } = show();
  await screen.findByLabelText('Model');
  mockFetch.mockResolvedValueOnce(
    reply(
      { error: 'Ollama gives qwen3.5:9b a window of 4,096 tokens', code: 'context_too_small' },
      422
    )
  );
  fireEvent.click(screen.getByRole('button', { name: 'Use this model' }));

  expect(await screen.findByRole('alert')).toHaveTextContent(/window of 4,096 tokens/);
  expect(onReady).not.toHaveBeenCalled();
  expect(screen.getByRole('button', { name: 'Try again' })).toBeEnabled();

  mockFetch.mockResolvedValueOnce(reply({ status: 'ok', restart_required: false }));
  fireEvent.click(screen.getByRole('button', { name: 'Use it anyway' }));

  await waitFor(() => expect(onReady).toHaveBeenCalledTimes(1));
  expect(JSON.parse(mockFetch.mock.calls[2][1].body)).toEqual({
    provider: 'ollama',
    model: 'qwen3.5:9b',
    allow_small_context: true,
  });
});

it("doesn't offer 'use it anyway' for a server that was switched to", async () => {
  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  const { onReady, rerender } = show();
  await screen.findByLabelText('Model');
  mockFetch.mockResolvedValueOnce(
    reply({ error: 'a window of 4,096 tokens', code: 'context_too_small' }, 422)
  );
  fireEvent.click(screen.getByRole('button', { name: 'Use this model' }));
  await screen.findByRole('button', { name: 'Use it anyway' });

  mockFetch.mockResolvedValueOnce(reply({ servers: [ollama] }));
  rerender(<LocalModelSetup baseUrl="http://127.0.0.1:5701" authHeader={null} onReady={onReady} />);

  expect(await screen.findByRole('button', { name: 'Use this model' })).toBeEnabled();
  expect(screen.queryByRole('button', { name: 'Use it anyway' })).not.toBeInTheDocument();
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
});
