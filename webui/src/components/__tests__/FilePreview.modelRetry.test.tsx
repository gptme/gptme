import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { FilePreview } from '../workspace/FilePreview';
import type { FileType } from '@/types/workspace';

// Kept apart from FilePreview.test.tsx: once any test there loads the viewer
// module, the import is cached and can no longer fail.
const mockPreviewFile = jest.fn();

jest.mock('@/utils/workspaceApi', () => ({
  useWorkspaceApi: () => ({ previewFile: mockPreviewFile, downloadFile: jest.fn() }),
}));

jest.mock('lucide-react', () => ({
  Download: () => <span>Download</span>,
  Loader2: () => <span data-testid="loader">Loading</span>,
}));

// The first evaluation fails, like a chunk that 404s after a redeploy.
const mockViewerLoads = { count: 0 };
jest.mock('../workspace/ModelViewer', () => {
  mockViewerLoads.count += 1;
  if (mockViewerLoads.count === 1) {
    throw new Error('Failed to fetch dynamically imported module');
  }
  return {
    __esModule: true,
    default: ({ src }: { src: string }) => <div data-testid="model-viewer" data-src={src} />,
  };
});

const glbFile: FileType = {
  name: 'scene.glb',
  path: 'models/scene.glb',
  type: 'file',
  size: 4096,
  modified: '2026-03-28T12:00:00Z',
  mime_type: 'model/gltf-binary',
};

it('retries the 3D viewer chunk after a failed load', async () => {
  jest.spyOn(console, 'error').mockImplementation(() => {});
  mockPreviewFile.mockResolvedValue({ type: 'model3d', content: 'blob:scene' });

  render(<FilePreview file={glbFile} conversationId="conv" />);

  await waitFor(() => {
    expect(screen.getByText('Could not load the 3D viewer.')).toBeInTheDocument();
  });
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));

  await waitFor(() => {
    expect(screen.getByTestId('model-viewer')).toHaveAttribute('data-src', 'blob:scene');
  });
  expect(mockViewerLoads.count).toBe(2);
});
