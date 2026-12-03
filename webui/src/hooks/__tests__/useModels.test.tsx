import { observable } from '@legendapp/state';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { useModels } from '../useModels';
import { bumpProviderStatusVersion } from '@/stores/setupWizard';

const mockConnected$ = observable(true);
const mockApi = { baseUrl: 'http://models.test', authHeader: 'Bearer test' };
const mockFetch = jest.fn();

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ api: mockApi, isConnected$: mockConnected$ }),
}));
jest.mock('@/utils/connectionConfig', () => ({ isDemoMode: () => false }));

function setup(withAppMutationDefaults = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  if (withAppMutationDefaults) {
    // Mirror App.tsx: every mutation invalidates all queries on success.
    client.setDefaultOptions({
      queries: { retry: false },
      mutations: { onSuccess: () => void client.invalidateQueries() },
    });
  }
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  return { wrapper, client };
}

beforeEach(() => {
  mockApi.baseUrl = 'http://models.test';
  mockApi.authHeader = 'Bearer test';
  mockConnected$.set(true);
  mockFetch.mockReset();
  let serverDefault = 'initial/model';
  mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url.endsWith('/default-model') && init?.method === 'POST') {
      serverDefault = JSON.parse(init.body as string).model;
    }
    return {
      ok: true,
      json: async () =>
        init?.method === 'POST'
          ? JSON.parse(init.body as string)
          : { models: [], default: serverDefault, favorites: [], recommended: [] },
    };
  });
  global.fetch = mockFetch;
});

it('shares favorites between mounted consumers without overwriting earlier saves', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  const settings = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.isLoading).toBe(false));
  await waitFor(() => expect(settings.result.current.isLoading).toBe(false));

  await act(async () => {
    await composer.result.current.toggleFavorite('model/A');
  });
  await waitFor(() => expect(settings.result.current.favorites).toEqual(['model/A']));
  await act(async () => {
    await settings.result.current.toggleFavorite('model/B');
  });
  await waitFor(() => expect(composer.result.current.favorites).toEqual(['model/A', 'model/B']));
  expect(mockFetch).toHaveBeenLastCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('updates the composer default after saving from another mounted consumer', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  const settings = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  await act(async () => {
    await settings.result.current.saveDefaultModel('new/model');
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('new/model'));
});

it('serializes rapid toggles from separate consumers', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  const settings = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.isLoading).toBe(false));
  let finishFirst!: (value: unknown) => void;
  const firstSave = new Promise((resolve) => {
    finishFirst = resolve;
  });
  mockFetch.mockReturnValueOnce(firstSave);
  let first!: Promise<boolean>;
  let second!: Promise<boolean>;
  act(() => {
    first = composer.result.current.toggleFavorite('model/A');
    second = settings.result.current.toggleFavorite('model/B');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  await act(async () => {
    finishFirst({ ok: true, json: async () => ({ favorites: ['model/A'] }) });
    await Promise.all([first, second]);
  });
  await waitFor(() => expect(settings.result.current.favorites).toEqual(['model/A', 'model/B']));
  expect(mockFetch).toHaveBeenLastCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('rolls back failed favorites for every consumer', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  const settings = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.isLoading).toBe(false));
  const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  mockFetch.mockResolvedValueOnce({ ok: false, status: 500 });
  await act(async () => {
    expect(await composer.result.current.toggleFavorite('model/A')).toBe(false);
  });
  await waitFor(() => expect(settings.result.current.favorites).toEqual([]));
  consoleError.mockRestore();
});

it.each(['baseUrl', 'authHeader'] as const)('isolates cached settings by %s', async (field) => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.isLoading).toBe(false));
  await act(async () => {
    await composer.result.current.toggleFavorite('model/A');
  });
  await waitFor(() => expect(composer.result.current.favorites).toEqual(['model/A']));
  mockApi[field] = field === 'baseUrl' ? 'http://other.test' : 'Bearer other-user';
  composer.rerender();
  await waitFor(() => expect(composer.result.current.isLoading).toBe(false));
  expect(composer.result.current.favorites).toEqual([]);
});

it('refreshes every consumer after Settings changes the server default directly', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  const settings = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => ({
      models: [],
      default: 'settings/model',
      favorites: ['model/A'],
      recommended: [],
    }),
  });
  await act(async () => {
    await settings.result.current.refetch();
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('settings/model'));
  expect(composer.result.current.favorites).toEqual(['model/A']);
});

it('refreshes preferences when returning to an already-connected server before toggling', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  mockApi.baseUrl = 'http://other.test';
  composer.rerender();
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => ({
      models: [],
      default: 'external/model',
      favorites: ['model/A'],
      recommended: [],
    }),
  });
  mockApi.baseUrl = 'http://models.test';
  composer.rerender();
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('external/model'));
  await act(async () => {
    await composer.result.current.toggleFavorite('model/B');
  });
  expect(mockFetch).toHaveBeenCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('does not let a catalog fetch started during a default save restore the old default', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishSave!: (value: unknown) => void;
  let finishRead!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishSave = resolve;
    })
  );
  let save!: ReturnType<typeof composer.result.current.saveDefaultModel>;
  act(() => {
    save = composer.result.current.saveDefaultModel('new/model');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishRead = resolve;
    })
  );
  let read!: ReturnType<typeof composer.result.current.refetch>;
  act(() => {
    read = composer.result.current.refetch();
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(3));
  const signal = mockFetch.mock.calls[2][1].signal as AbortSignal;
  await act(async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ default: 'new/model' }),
    });
    finishSave({ ok: true, json: async () => ({ restart_required: false }) });
    finishRead({
      ok: true,
      json: async () => ({
        models: [],
        default: 'initial/model',
        favorites: ['model/A'],
        recommended: [],
      }),
    });
    await Promise.all([save, read]);
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('new/model'));
  expect(composer.result.current.favorites).toEqual(['model/A']);
  expect(signal.aborted).toBe(false);
});

it('waits for a Settings refresh before replacing favorites', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishRead!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishRead = resolve;
    })
  );
  let read!: ReturnType<typeof composer.result.current.refetch>;
  act(() => {
    read = composer.result.current.refetch();
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  let save!: Promise<boolean>;
  act(() => {
    save = composer.result.current.toggleFavorite('model/B');
  });
  await act(async () => {
    finishRead({
      ok: true,
      json: async () => ({
        models: [],
        default: 'settings/model',
        favorites: ['model/A'],
        recommended: [],
      }),
    });
    await read;
    await save;
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('settings/model'));
  expect(mockFetch).toHaveBeenCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('preserves a saved favorite when an older catalog read completes after the POST', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishSave!: (value: unknown) => void;
  let finishRead!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishSave = resolve;
    })
  );
  let save!: Promise<boolean>;
  act(() => {
    save = composer.result.current.toggleFavorite('model/A');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishRead = resolve;
    })
  );
  let read!: ReturnType<typeof composer.result.current.refetch>;
  act(() => {
    read = composer.result.current.refetch();
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(3));
  await act(async () => {
    finishSave({ ok: true, json: async () => ({ favorites: ['model/A'] }) });
    // Let the POST response publish before the older catalog read arrives.
    await new Promise((resolve) => setTimeout(resolve, 0));
    finishRead({
      ok: true,
      json: async () => ({ models: [], default: 'initial/model', favorites: [], recommended: [] }),
    });
    await Promise.all([save, read]);
  });
  await waitFor(() => expect(composer.result.current.favorites).toEqual(['model/A']));
  await act(async () => {
    await composer.result.current.toggleFavorite('model/B');
  });
  expect(mockFetch).toHaveBeenLastCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('keeps pending favorites in the visible catalog across provider setup refreshes', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishSave!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishSave = resolve;
    })
  );
  let save!: Promise<boolean>;
  act(() => {
    save = composer.result.current.toggleFavorite('model/A');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  act(() => {
    bumpProviderStatusVersion();
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(3));
  await act(async () => {
    finishSave({ ok: true, json: async () => ({ favorites: ['model/A'] }) });
    await save;
  });
  await waitFor(() => expect(composer.result.current.favorites).toEqual(['model/A']));
  await act(async () => {
    await composer.result.current.toggleFavorite('model/B');
  });
  expect(mockFetch).toHaveBeenLastCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('retries a canceled catalog refresh before saving a favorite', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  mockFetch.mockReturnValueOnce(new Promise(() => {}));
  act(() => {
    void composer.result.current.refetch();
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  let save!: Promise<boolean>;
  act(() => {
    save = composer.result.current.toggleFavorite('model/B');
  });
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  mockFetch.mockResolvedValueOnce({
    ok: true,
    json: async () => ({
      models: [],
      default: 'setup/model',
      favorites: ['model/A'],
      recommended: [],
    }),
  });
  await act(async () => {
    bumpProviderStatusVersion();
  });
  await act(async () => {
    expect(await save).toBe(true);
  });
  expect(mockFetch).toHaveBeenCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({ body: JSON.stringify({ favorites: ['model/A', 'model/B'] }) })
  );
});

it('finishes the initial catalog load when saving a default before it arrives', async () => {
  let finishRead!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishRead = resolve;
    })
  );
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(1));
  let save!: ReturnType<typeof composer.result.current.saveDefaultModel>;
  act(() => {
    save = composer.result.current.saveDefaultModel('new/model');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  await act(async () => {
    finishRead({
      ok: true,
      json: async () => ({
        models: [{ id: 'model/A', provider: 'model', model: 'A', context: 1000 }],
        default: 'initial/model',
        favorites: ['model/A'],
        recommended: [],
      }),
    });
    expect(await save).toEqual({ ok: true, restartRequired: false });
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('new/model'));
  expect(composer.result.current.availableModels).toEqual(['model/A']);
  expect(composer.result.current.favorites).toEqual(['model/A']);
});

it('reports a confirmed default save even if the initial catalog read fails', async () => {
  let finishRead!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishRead = resolve;
    })
  );
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(1));
  mockFetch.mockResolvedValueOnce({ ok: true, json: async () => ({ restart_required: true }) });
  let save!: ReturnType<typeof composer.result.current.saveDefaultModel>;
  act(() => {
    save = composer.result.current.saveDefaultModel('new/model');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  await act(async () => {
    finishRead({ ok: false, status: 503, json: async () => ({}), text: async () => '' });
    expect(await save).toEqual({ ok: true, restartRequired: true });
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('new/model'));
  consoleError.mockRestore();
});

it('keeps a confirmed default save when its post-save confirmation fails', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  mockFetch.mockResolvedValueOnce({ ok: true, json: async () => ({ restart_required: false }) });
  mockFetch.mockRejectedValueOnce(new Error('confirmation unavailable'));
  await act(async () => {
    expect(await composer.result.current.saveDefaultModel('new/model')).toEqual({
      ok: true,
      restartRequired: false,
    });
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('new/model'));
  expect(consoleError).toHaveBeenCalledWith(
    'Failed to confirm default model after saving:',
    expect.any(Error)
  );
  consoleError.mockRestore();
});

it('keeps queued favorite toggles bound to the account that requested them', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishFirst!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishFirst = resolve;
    })
  );
  let first!: Promise<boolean>;
  let second!: Promise<boolean>;
  act(() => {
    first = composer.result.current.toggleFavorite('model/A');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  act(() => {
    second = composer.result.current.toggleFavorite('model/B');
  });
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  mockApi.authHeader = 'Bearer other-user';
  composer.rerender();
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(3));
  await act(async () => {
    finishFirst({ ok: true, json: async () => ({ favorites: ['model/A'] }) });
    expect(await first).toBe(true);
    expect(await second).toBe(true);
  });
  expect(mockFetch).toHaveBeenLastCalledWith(
    'http://models.test/api/v2/user/favorites',
    expect.objectContaining({
      headers: expect.objectContaining({ Authorization: 'Bearer test' }),
      body: JSON.stringify({ favorites: ['model/A', 'model/B'] }),
    })
  );
  expect(composer.result.current.favorites).toEqual([]);
});

it('publishes a successful default save after an older changed catalog arrives', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishRead!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishRead = resolve;
    })
  );
  let read!: ReturnType<typeof composer.result.current.refetch>;
  act(() => {
    read = composer.result.current.refetch();
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  let save!: ReturnType<typeof composer.result.current.saveDefaultModel>;
  act(() => {
    save = composer.result.current.saveDefaultModel('new/model');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(3));
  await act(async () => {
    finishRead({
      ok: true,
      json: async () => ({
        models: [],
        default: 'external/model',
        favorites: ['model/A'],
        recommended: [],
      }),
    });
    await read;
    expect(await save).toEqual({ ok: true, restartRequired: false });
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('new/model'));
  expect(composer.result.current.favorites).toEqual(['model/A']);
});

it('does not overwrite a newer Settings default with a delayed save response', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishSave!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishSave = resolve;
    })
  );
  let save!: ReturnType<typeof composer.result.current.saveDefaultModel>;
  act(() => {
    save = composer.result.current.saveDefaultModel('older/model');
  });
  await waitFor(() => expect(mockFetch).toHaveBeenCalledTimes(2));
  mockFetch.mockImplementation(async () => ({
    ok: true,
    json: async () => ({
      models: [],
      default: 'settings/model',
      favorites: [],
      recommended: [],
    }),
  }));
  await act(async () => {
    await composer.result.current.refetch();
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('settings/model'));
  await act(async () => {
    finishSave({ ok: true, json: async () => ({ restart_required: false }) });
    expect((await save).ok).toBe(true);
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  expect(composer.result.current.defaultModel).toBe('settings/model');
});

it('serializes default-model saves from separate consumers', async () => {
  const { wrapper } = setup();
  const composer = renderHook(() => useModels(), { wrapper });
  const settings = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));
  let finishFirst!: (value: unknown) => void;
  mockFetch.mockReturnValueOnce(
    new Promise((resolve) => {
      finishFirst = resolve;
    })
  );
  let first!: ReturnType<typeof composer.result.current.saveDefaultModel>;
  let second!: ReturnType<typeof settings.result.current.saveDefaultModel>;
  act(() => {
    first = composer.result.current.saveDefaultModel('model/A');
    second = settings.result.current.saveDefaultModel('model/B');
  });
  await waitFor(() =>
    expect(mockFetch).toHaveBeenCalledWith(
      'http://models.test/api/v2/user/default-model',
      expect.objectContaining({ body: JSON.stringify({ model: 'model/A' }) })
    )
  );
  // A restart-required save publishes its own model without a confirming read,
  // so a late first save would overwrite the second one in every consumer.
  await act(async () => {
    finishFirst({ ok: true, json: async () => ({ restart_required: true }) });
    await Promise.all([first, second]);
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('model/B'));
  expect(settings.result.current.defaultModel).toBe('model/B');
});

it('keeps a restart-required default after the inherited success refresh', async () => {
  const { wrapper } = setup(true);
  const composer = renderHook(() => useModels(), { wrapper });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('initial/model'));

  // The running server keeps reporting the old default until it restarts.
  mockFetch.mockImplementation(async (url: string, init?: RequestInit) => {
    if (url.endsWith('/default-model') && init?.method === 'POST') {
      return { ok: true, json: async () => ({ restart_required: true }) };
    }
    return {
      ok: true,
      json: async () => ({ models: [], default: 'initial/model', favorites: [], recommended: [] }),
    };
  });

  await act(async () => {
    expect(await composer.result.current.saveDefaultModel('restart/model')).toEqual({
      ok: true,
      restartRequired: true,
    });
    // Let the app-wide mutation onSuccess invalidation refetch settle.
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  await waitFor(() => expect(composer.result.current.defaultModel).toBe('restart/model'));
});
