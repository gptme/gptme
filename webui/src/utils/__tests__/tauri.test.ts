import { isTauriEnvironment, isTauriMacOS } from '../tauri';

describe('tauri utils', () => {
  const originalTauri = window.__TAURI__;
  const originalTauriInternals = window.__TAURI_INTERNALS__;
  const originalPlatform = Object.getOwnPropertyDescriptor(navigator, 'platform');
  const originalUserAgent = Object.getOwnPropertyDescriptor(navigator, 'userAgent');
  const originalMaxTouchPoints = Object.getOwnPropertyDescriptor(navigator, 'maxTouchPoints');

  afterEach(() => {
    window.__TAURI__ = originalTauri;
    window.__TAURI_INTERNALS__ = originalTauriInternals;
    if (originalPlatform) {
      Object.defineProperty(navigator, 'platform', originalPlatform);
    }
    if (originalUserAgent) {
      Object.defineProperty(navigator, 'userAgent', originalUserAgent);
    }
    if (originalMaxTouchPoints) {
      Object.defineProperty(navigator, 'maxTouchPoints', originalMaxTouchPoints);
    } else {
      Object.defineProperty(navigator, 'maxTouchPoints', {
        value: 0,
        configurable: true,
      });
    }
  });

  function setPlatform(platform: string, userAgent = '', maxTouchPoints = 0) {
    Object.defineProperty(navigator, 'platform', {
      value: platform,
      configurable: true,
    });
    Object.defineProperty(navigator, 'userAgent', {
      value: userAgent,
      configurable: true,
    });
    Object.defineProperty(navigator, 'maxTouchPoints', {
      value: maxTouchPoints,
      configurable: true,
    });
  }

  it('returns false for isTauriMacOS outside Tauri even on macOS', () => {
    window.__TAURI__ = undefined;
    window.__TAURI_INTERNALS__ = undefined;
    setPlatform('MacIntel');
    expect(isTauriEnvironment()).toBe(false);
    expect(isTauriMacOS()).toBe(false);
  });

  it('returns true for isTauriMacOS in Tauri on macOS', () => {
    window.__TAURI_INTERNALS__ = { invoke: jest.fn() };
    setPlatform('MacIntel');
    expect(isTauriMacOS()).toBe(true);
  });

  it('returns false for isTauriMacOS in Tauri on Linux or iOS', () => {
    window.__TAURI_INTERNALS__ = { invoke: jest.fn() };
    setPlatform('Linux x86_64');
    expect(isTauriMacOS()).toBe(false);

    setPlatform('iPhone', 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)');
    expect(isTauriMacOS()).toBe(false);

    // iPadOS 13+ desktop mode reports MacIntel/Macintosh with maxTouchPoints > 1
    setPlatform('MacIntel', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', 5);
    expect(isTauriMacOS()).toBe(false);
  });
});
