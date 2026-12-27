import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { PanelsPanel } from '../PanelsPanel';
import type { PanelEntry } from '@/types/panels';

const mockListPanels = jest.fn();
const mockPanelsApi = { listPanels: mockListPanels };

jest.mock('@/utils/panelsApi', () => ({
  usePanelsApi: () => mockPanelsApi,
}));

jest.mock('@/contexts/ApiContext', () => ({
  useApi: () => ({
    api: { authHeader: null },
    connectionConfig: { baseUrl: 'http://127.0.0.1:5700' },
  }),
}));

function iframePanel(id: string, src: string): PanelEntry {
  return {
    id,
    kind: 'iframe',
    title: `Panel ${id}`,
    src,
    sandbox: ['allow-scripts'],
    bootstrap: { tool_token: `token-${id}` },
  } as PanelEntry;
}

function ready(source: Window | null) {
  window.dispatchEvent(
    new MessageEvent('message', { data: { type: 'gptme:ready' }, origin: 'null', source })
  );
}

describe('PanelsPanel', () => {
  it.each([
    ['different pages', 'http://localhost:8081'],
    ['the same page', 'http://localhost:8080'],
  ])('gives each panel its own frame and payload when they show %s', async (_, srcB) => {
    mockListPanels.mockResolvedValue([
      iframePanel('A', 'http://localhost:8080'),
      iframePanel('B', srcB),
    ]);
    render(<PanelsPanel conversationId="c1" />);

    const frameA = (await screen.findByTitle('Panel A')) as HTMLIFrameElement;
    const windowA = frameA.contentWindow as Window;
    const postToA = jest.spyOn(windowA, 'postMessage').mockImplementation(() => undefined);

    fireEvent.click(screen.getByRole('button', { name: 'Panel B' }));
    const frameB = (await screen.findByTitle('Panel B')) as HTMLIFrameElement;
    // Compare elements: jsdom swaps contentWindow on navigation, browsers keep it.
    expect(frameB).not.toBe(frameA);
    const windowB = frameB.contentWindow as Window;
    const postToB = jest.spyOn(windowB, 'postMessage').mockImplementation(() => undefined);

    // Panel A's page keeps asking after the switch, before panel B has loaded.
    ready(windowA);
    ready(windowB);

    await waitFor(() => expect(postToB).toHaveBeenCalledTimes(1));
    expect(postToB).toHaveBeenCalledWith(
      { type: 'gptme:bootstrap', payload: { tool_token: 'token-B', conversation_id: 'c1' } },
      '*'
    );
    expect(postToA).not.toHaveBeenCalled();
  });
});
