// options.ts — server URL syncs, API key stays local-only
export {};

const DEFAULT_URL = 'http://localhost:5700';

interface StorageSync {
  serverUrl?: string;
  apiKey?: string;
}

interface StorageLocal {
  apiKey?: string;
}

function el<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

async function loadSettings(): Promise<{ serverUrl: string; apiKey: string }> {
  const [syncData, localData] = await Promise.all([
    chrome.storage.sync.get(['serverUrl', 'apiKey']) as Promise<StorageSync>,
    chrome.storage.local.get(['apiKey']) as Promise<StorageLocal>,
  ]);

  let apiKey = localData.apiKey ?? '';
  if (!apiKey && syncData.apiKey) {
    apiKey = syncData.apiKey;
    await chrome.storage.local.set({ apiKey });
  }
  if (syncData.apiKey) {
    await chrome.storage.sync.remove('apiKey');
  }

  return {
    serverUrl: syncData.serverUrl ?? DEFAULT_URL,
    apiKey,
  };
}

/** The server's base URL, or null if the input is not an http(s) address. */
function normalizeServerUrl(input: string): string | null {
  const text = input.trim() || DEFAULT_URL;
  try {
    // `localhost:5700` would parse as a URL with the scheme `localhost:`.
    const url = new URL(text.includes('://') ? text : `http://${text}`);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return null;
    return (url.origin + url.pathname).replace(/\/+$/, '');
  } catch {
    return null;
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  const data = await loadSettings();

  el<HTMLInputElement>('serverUrl').value = data.serverUrl ?? DEFAULT_URL;
  el<HTMLInputElement>('apiKey').value = data.apiKey ?? '';

  let hideSaved: ReturnType<typeof setTimeout> | undefined;
  el('save-btn').addEventListener('click', async () => {
    const saved = el('saved');
    // A pending hide from an earlier save must not take this message away.
    clearTimeout(hideSaved);
    const serverUrl = normalizeServerUrl(el<HTMLInputElement>('serverUrl').value);
    if (!serverUrl) {
      saved.textContent = 'Not saved: enter an address like http://localhost:5700';
      saved.classList.add('visible', 'error');
      return;
    }
    el<HTMLInputElement>('serverUrl').value = serverUrl;
    const apiKey = el<HTMLInputElement>('apiKey').value.trim() || undefined;

    await chrome.storage.sync.set({ serverUrl });
    if (apiKey) {
      await chrome.storage.local.set({ apiKey });
    } else {
      await chrome.storage.local.remove('apiKey');
    }
    await chrome.storage.sync.remove('apiKey');

    saved.textContent = 'Saved ✓';
    saved.classList.remove('error');
    saved.classList.add('visible');
    hideSaved = setTimeout(() => saved.classList.remove('visible'), 2500);
  });
});
