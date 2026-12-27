import { renderHook } from '@testing-library/react';
import { useFolderDialog } from '../useFolderDialog';

let baseUrl: string;
let status: { managesLocalServer: boolean | null; serverStatus: { port: number } | null };
const mockInvoke = jest.fn();

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({ connectionConfig: { baseUrl } }),
}));
jest.mock('@/hooks/useTauriServerStatus', () => ({ useTauriServerStatus: () => status }));
jest.mock('@/utils/tauri', () => ({
  invokeTauri: (...args: unknown[]) => mockInvoke(...args),
}));

beforeEach(() => {
  baseUrl = 'http://127.0.0.1:5702';
  status = { managesLocalServer: true, serverStatus: { port: 5702 } };
});

it("opens a folder dialog for the desktop app's own server, whatever port it got", async () => {
  mockInvoke.mockResolvedValue('/home/me/bills');
  const { result } = renderHook(() => useFolderDialog());
  await expect(result.current?.()).resolves.toBe('/home/me/bills');
  expect(mockInvoke).toHaveBeenCalledWith('plugin:dialog|open', {
    options: expect.objectContaining({ directory: true }),
  });
});

it('has no dialog for another server, whose folders are not on this computer', () => {
  baseUrl = 'https://fleet.gptme.ai/api/v1/instances/1';
  expect(renderHook(() => useFolderDialog()).result.current).toBeUndefined();
});

it('has no dialog in a browser or on a phone', () => {
  status = { managesLocalServer: false, serverStatus: null };
  expect(renderHook(() => useFolderDialog()).result.current).toBeUndefined();
});
