jest.mock('@/utils/connectionConfig', () => ({
  getApiBaseUrl: jest.fn(() => 'http://127.0.0.1:5700'),
  CLOUD_BASE_URL: 'https://gptme.ai',
}));
jest.mock('@/stores/conversations', () => ({
  initConversation: jest.fn(),
  setGenerating: jest.fn(),
  conversations$: { get: jest.fn() },
}));
jest.mock('@/stores/servers', () => ({
  serverRegistry$: { get: jest.fn(() => ({ servers: [], activeServerId: null })) },
  getActiveServer: jest.fn(),
  getPrimaryClient: jest.fn(),
}));

import { ApiClient, ApiClientError } from '../api';

describe('ApiClient non-JSON HTTP error responses', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const setup = (response: Partial<Response>) => {
    global.fetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 502,
      headers: new Headers(),
      ...response,
    } as unknown as Response);
    const client = new ApiClient('http://127.0.0.1:5700');
    client.isConnected$.set(true);
    return client;
  };

  const nonJsonErrorResponse = (status: number) => ({
    ok: false,
    status,
    json: async () => {
      throw new SyntaxError('Unexpected token < in JSON at position 0');
    },
    text: async () => '<html><body>502 Bad Gateway</body></html>',
  });

  it('fetchJson throws ApiClientError with HTTP status on non-JSON error body', async () => {
    const client = setup(nonJsonErrorResponse(502));
    await expect(client.getSkills()).rejects.toMatchObject({
      name: 'ApiClientError',
      status: 502,
      message: 'HTTP error! status: 502',
    });
  });

  it('uploadFiles throws ApiClientError with HTTP status on non-JSON error body', async () => {
    const client = setup(nonJsonErrorResponse(503));
    const file = new File(['hello'], 'hello.txt', { type: 'text/plain' });
    await expect(client.uploadFiles('conv-1', [file])).rejects.toMatchObject({
      name: 'ApiClientError',
      status: 503,
      message: 'Upload failed: 503',
    });
  });

  it('transcribeAudio throws ApiClientError with HTTP status on non-JSON error body', async () => {
    const client = setup(nonJsonErrorResponse(504));
    const audio = new Blob(['audio'], { type: 'audio/webm' });
    await expect(client.transcribeAudio(audio)).rejects.toMatchObject({
      name: 'ApiClientError',
      status: 504,
      message: 'Transcription failed: 504',
    });
  });

  it('preserves structured JSON error messages when !response.ok', async () => {
    const client = setup({
      ok: false,
      status: 400,
      json: async () => ({ error: 'Invalid request payload' }),
    });
    const err = await client.getSkills().catch((e) => e);
    expect(err).toBeInstanceOf(ApiClientError);
    expect(err.status).toBe(400);
    expect(err.message).toBe('Invalid request payload');
  });

  const abortErrorResponse = (status: number) => ({
    ok: false,
    status,
    json: async () => {
      throw new DOMException('The operation was aborted.', 'AbortError');
    },
  });

  it('fetchJson rethrows AbortError when error body read is aborted', async () => {
    const client = setup(abortErrorResponse(504));
    await expect(client.getSkills()).rejects.toMatchObject({
      name: 'AbortError',
    });
  });

  it('uploadFiles rethrows AbortError when error body read is aborted', async () => {
    const client = setup(abortErrorResponse(504));
    const file = new File(['hello'], 'hello.txt', { type: 'text/plain' });
    await expect(client.uploadFiles('conv-1', [file])).rejects.toMatchObject({
      name: 'AbortError',
    });
  });

  it('transcribeAudio rethrows AbortError when error body read is aborted', async () => {
    const client = setup(abortErrorResponse(504));
    const audio = new Blob(['audio'], { type: 'audio/webm' });
    await expect(client.transcribeAudio(audio)).rejects.toMatchObject({
      name: 'AbortError',
    });
  });
});
