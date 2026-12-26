// The extension's settings page: which server address it saves.

import { readFileSync } from 'fs';
import { join } from 'path';

const set = jest.fn(async (_items: Record<string, unknown>) => {});
const area = { get: async () => ({}), set, remove: async () => {} };

beforeAll(async () => {
  Object.assign(globalThis, { chrome: { storage: { sync: area, local: area } } });
  const html = readFileSync(join(__dirname, '../../../extension/options/options.html'), 'utf8');
  document.body.innerHTML = html.slice(html.indexOf('<body>') + 6, html.indexOf('<script'));
  await import('../../../extension/options/options');
  document.dispatchEvent(new Event('DOMContentLoaded'));
  await new Promise((resolve) => setTimeout(resolve));
});
beforeEach(() => set.mockClear());

const save = async (url: string) => {
  document.querySelector<HTMLInputElement>('#serverUrl')!.value = url;
  document.querySelector<HTMLButtonElement>('#save-btn')!.click();
  await new Promise((resolve) => setTimeout(resolve));
  return set.mock.calls[0]?.[0];
};

it.each([
  ['localhost:5700', 'http://localhost:5700'],
  ['http://127.0.0.1:5700/', 'http://127.0.0.1:5700'],
  ['https://example.org/gptme/', 'https://example.org/gptme'],
  ['', 'http://localhost:5700'],
])('saves %p as %p', async (typed, saved) => {
  expect(await save(typed)).toEqual({ serverUrl: saved });
});

it('says why an address is not saved', async () => {
  expect(await save('ftp://localhost')).toBeUndefined();
  expect(document.querySelector('#saved')).toHaveTextContent('Not saved');
});

it('keeps the error shown when it follows a successful save', async () => {
  jest.useFakeTimers();
  try {
    const click = async (url: string) => {
      document.querySelector<HTMLInputElement>('#serverUrl')!.value = url;
      document.querySelector<HTMLButtonElement>('#save-btn')!.click();
      await jest.advanceTimersByTimeAsync(0);
    };
    await click('localhost:5700');
    await jest.advanceTimersByTimeAsync(1000);
    await click('ftp://localhost');
    await jest.advanceTimersByTimeAsync(2000);
    expect(document.querySelector('#saved')).toHaveClass('visible', 'error');
  } finally {
    jest.useRealTimers();
  }
});

describe('pairing with a code', () => {
  const realChrome = (globalThis as { chrome?: unknown }).chrome;
  let local: Record<string, unknown>;
  let sync: Record<string, unknown>;

  // Storage that remembers, so the test sees what is left in it.
  const stateful = (store: () => Record<string, unknown>, refuse?: string) => ({
    get: async (keys: string[]) =>
      Object.fromEntries(keys.filter((k) => k in store()).map((k) => [k, store()[k]])),
    set: async (items: Record<string, unknown>) => {
      if (refuse && refuse in items) throw new Error('QUOTA_BYTES_PER_ITEM quota exceeded');
      Object.assign(store(), items);
    },
    remove: async (key: string) => {
      delete store()[key];
    },
  });

  const pair = async () => {
    document.querySelector<HTMLInputElement>('#serverUrl')!.value = 'http://b:5700';
    document.querySelector<HTMLInputElement>('#pairCode')!.value = 'ABCD-EFGH';
    document.querySelector<HTMLButtonElement>('#pair-btn')!.click();
    await new Promise((resolve) => setTimeout(resolve));
  };

  beforeEach(() => {
    local = { apiKey: 'old-key' };
    sync = { serverUrl: 'http://a:5700' };
    Object.assign(globalThis, {
      chrome: {
        storage: { local: stateful(() => local), sync: stateful(() => sync, 'serverUrl') },
      },
      fetch: jest.fn(async () => ({ ok: true, json: async () => ({ key: 'new-key' }) })),
    });
  });
  afterEach(() => {
    Object.assign(globalThis, { chrome: realChrome });
  });

  it('leaves no key beside another address when the address cannot be stored', async () => {
    await pair();
    // Storage is as it was: server A with its own key.
    expect(local).toEqual({ apiKey: 'old-key' });
    expect(sync).toEqual({ serverUrl: 'http://a:5700' });
    expect(document.querySelector('#paired')).toHaveTextContent('Press Save');
    // The new key is in the field, so Save stores key and address together.
    expect(document.querySelector<HTMLInputElement>('#apiKey')!.value).toBe('new-key');
  });

  it('does not let the address or the key change while the code is out', async () => {
    let release!: () => void;
    (globalThis.fetch as jest.Mock).mockImplementation(
      () =>
        new Promise((resolve) => {
          release = () => resolve({ ok: true, json: async () => ({ key: 'new-key' }) });
        })
    );
    await pair();
    expect(document.querySelector<HTMLInputElement>('#serverUrl')).toBeDisabled();
    expect(document.querySelector<HTMLButtonElement>('#save-btn')).toBeDisabled();
    release();
    await new Promise((resolve) => setTimeout(resolve));
    expect(document.querySelector<HTMLInputElement>('#serverUrl')).toBeEnabled();
  });
});
