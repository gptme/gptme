import { ApiClient } from '../api';

describe('ApiClient.checkConnection', () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('connects without waiting for the conversation list', async () => {
    // The server reads every conversation for the list, even with limit=1.
    const urls: string[] = [];
    global.fetch = jest.fn().mockImplementation(async (input: RequestInfo) => {
      urls.push(String(input));
      if (String(input).includes('/conversations')) return new Promise(() => {});
      return { ok: true, json: async () => ({}) } as Response;
    });

    const client = new ApiClient('http://127.0.0.1:5700');

    await expect(client.checkConnection()).resolves.toBe(true);
    expect(urls).toEqual(['http://127.0.0.1:5700/api/v2', 'http://127.0.0.1:5700/api/v2/user']);
  });
});
