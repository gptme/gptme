import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import { FilePreview } from '../workspace/FilePreview';
import type { FileType } from '@/types/workspace';

// Mock the workspace API
const mockPreviewFile = jest.fn();
const mockDownloadFile = jest.fn();

jest.mock('@/utils/workspaceApi', () => ({
  useWorkspaceApi: () => ({
    previewFile: mockPreviewFile,
    downloadFile: mockDownloadFile,
  }),
}));

// Mock CodeDisplay (avoid complex rendering)
jest.mock('@/components/CodeDisplay', () => ({
  CodeDisplay: ({ code, language }: { code: string; language: string }) => (
    <pre data-testid="code-display" data-language={language}>
      {code}
    </pre>
  ),
}));

// Mock lucide-react icons
jest.mock('lucide-react', () => ({
  ...jest.requireActual('lucide-react'),
  Download: () => <span data-testid="download-icon">Download</span>,
  Loader2: ({ className }: { className: string }) => (
    <span data-testid="loader" className={className}>
      Loading
    </span>
  ),
}));

// Mock the Button component
jest.mock('@/components/ui/button', () => ({
  Button: ({
    children,
    onClick,
    title,
    ...props
  }: {
    children: React.ReactNode;
    onClick?: () => void;
    title?: string;
    variant?: string;
    size?: string;
  }) => (
    <button onClick={onClick} title={title} {...props}>
      {children}
    </button>
  ),
}));

// Track whether the three.js-backed viewer package has been evaluated. The
// factory only runs when something actually requires the module. A global is
// used because the factory can run while imports are hoisted, before any
// module-level `let` in this file is initialized.
const modelViewerState = globalThis as { __modelViewerLoaded?: boolean };
// A mock function is the order-independent signal for the negative test:
// `jest.clearAllMocks()` resets its call count each test, while the global
// above stays set once the factory has run for the rest of the file.
const mockModelViewerLoad = jest.fn();
jest.mock('@google/model-viewer', () => {
  mockModelViewerLoad();
  (globalThis as { __modelViewerLoaded?: boolean }).__modelViewerLoaded = true;
  return {};
});

describe('FilePreview', () => {
  const textFile: FileType = {
    name: 'example.py',
    path: 'src/example.py',
    type: 'file',
    size: 1024,
    modified: '2026-03-28T12:00:00Z',
    mime_type: 'text/x-python',
  };

  const markdownFile: FileType = {
    name: 'README.md',
    path: 'README.md',
    type: 'file',
    size: 2048,
    modified: '2026-03-28T12:00:00Z',
    mime_type: 'text/markdown',
  };

  const imageFile: FileType = {
    name: 'photo.png',
    path: 'assets/photo.png',
    type: 'file',
    size: 51200,
    modified: '2026-03-28T12:00:00Z',
    mime_type: 'image/png',
  };

  const binaryFile: FileType = {
    name: 'data.bin',
    path: 'data.bin',
    type: 'file',
    size: 8192,
    modified: '2026-03-28T12:00:00Z',
    mime_type: 'application/octet-stream',
  };

  const conversationId = 'test-conversation';

  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('shows loading spinner initially', () => {
    mockPreviewFile.mockReturnValue(new Promise(() => {})); // Never resolves
    render(<FilePreview file={textFile} conversationId={conversationId} />);
    expect(screen.getByTestId('loader')).toBeInTheDocument();
  });

  it('renders text file preview with code display', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'print("hello world")',
    });

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByTestId('code-display')).toBeInTheDocument();
    });

    expect(screen.getByText('print("hello world")')).toBeInTheDocument();
    expect(screen.getByText('example.py')).toBeInTheDocument();
    expect(screen.getByText(/1\.0 KB/)).toBeInTheDocument();
  });

  it('renders markdown file with markdown preview', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: '# Hello\n\nWorld',
    });

    render(<FilePreview file={markdownFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: 'Hello' })).toBeInTheDocument();
    });

    // The panel opens on the rendered preview; the source stays one tab away.
    expect(screen.getByRole('tab', { name: /preview/i })).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByTestId('code-display')).toHaveTextContent('# Hello');
  });

  it('renders an HTML file as a static sandboxed preview (gptme/gptme#6581)', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: '<script>alert(1)</script><h1>Life</h1>',
    });

    render(
      <FilePreview
        file={{ ...textFile, name: 'game_of_life.html', mime_type: 'text/html' }}
        conversationId={conversationId}
      />
    );

    const frame = await screen.findByTitle('HTML Preview');
    expect(frame.getAttribute('sandbox')).toBe('');
    expect(frame.getAttribute('srcdoc')).toContain('Content-Security-Policy');
    expect(screen.getByRole('button', { name: /run scripts/i })).toBeInTheDocument();
  });

  it('says when the server sent only the start of the file', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'x = 1',
      truncated: true,
      total_size: 2 * 1024 * 1024,
    });

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    expect(await screen.findByText(/only the start of this file/i)).toHaveTextContent(
      '2048.0 KB in total'
    );
  });

  it('loads the start of a long file, then more on "Show more"', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'x = 1',
      truncated: true,
      total_size: 2 * 1024 * 1024,
    });

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Show more' }));
    await waitFor(() => expect(mockPreviewFile).toHaveBeenCalledTimes(2));
    expect(mockPreviewFile.mock.calls.map((call) => call[4])).toEqual([256 * 1024, 1024 * 1024]);
  });

  it('keeps the text view of a table while "Show more" loads', async () => {
    const csv = { ...textFile, name: 'budget.csv', path: 'budget.csv', mime_type: 'text/csv' };
    mockPreviewFile.mockResolvedValueOnce({ type: 'text', content: 'a,b\n1,2\n', truncated: true });
    let answer!: (preview: unknown) => void;
    mockPreviewFile.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    render(<FilePreview file={csv} conversationId={conversationId} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Show as text' }));
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }));
    expect(screen.getByTestId('loader')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Show as table' })).toBeInTheDocument();

    await act(async () => answer({ type: 'text', content: 'a,b\n1,2\n3,4\n' }));
    expect(screen.getByTestId('code-display')).toHaveTextContent('3,4');
    expect(screen.getByRole('button', { name: 'Show as table' })).toBeInTheDocument();
    expect(screen.queryByTestId('loader')).not.toBeInTheDocument();
  });

  it('tries again when "Show more" is pressed after a failed load', async () => {
    mockPreviewFile
      .mockResolvedValueOnce({ type: 'text', content: 'start', truncated: true, total_size: 9e6 })
      .mockRejectedValueOnce(new Error('Failed to fetch'))
      .mockResolvedValueOnce({ type: 'text', content: 'all of it', truncated: false });
    render(<FilePreview file={textFile} conversationId="conv-1" />);

    fireEvent.click(await screen.findByRole('button', { name: 'Show more' }));
    await waitFor(() => expect(screen.queryByTestId('loader')).not.toBeInTheDocument());
    expect(screen.getByText('start')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Show more' }));
    expect(await screen.findByText('all of it')).toBeInTheDocument();
    expect(mockPreviewFile).toHaveBeenCalledTimes(3);
  });

  it('keeps the view and the loaded length when gptme writes the open file again', async () => {
    const csv = { ...textFile, name: 'log.csv', path: 'log.csv', mime_type: 'text/csv' };
    mockPreviewFile.mockResolvedValue({ type: 'text', content: 'a,b\n1,2\n', truncated: true });
    const { rerender } = render(<FilePreview file={csv} conversationId={conversationId} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Show as text' }));
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }));
    await waitFor(() => expect(screen.queryByTestId('loader')).not.toBeInTheDocument());

    mockPreviewFile.mockResolvedValue({ type: 'text', content: 'a,b\n1,2\n3,4\n' });
    // A coarse clock can leave `modified` as it was.
    rerender(<FilePreview file={{ ...csv, size: csv.size + 4 }} conversationId={conversationId} />);
    expect(screen.getByRole('button', { name: 'Show as table' })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId('code-display')).toHaveTextContent('3,4'));
    expect(screen.getByRole('button', { name: 'Show as table' })).toBeInTheDocument();
    expect(mockPreviewFile.mock.calls.map((call) => call[4])).toEqual([
      256 * 1024,
      1024 * 1024,
      1024 * 1024,
    ]);
  });

  it('offers "Show more" under a table cut short by the first part', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'a,b\n1,2\n',
      truncated: true,
      total_size: 2 * 1024 * 1024,
    });
    const csv = { ...textFile, name: 'budget.csv', path: 'budget.csv', mime_type: 'text/csv' };

    render(<FilePreview file={csv} conversationId={conversationId} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Show more' }));
    await waitFor(() => expect(mockPreviewFile).toHaveBeenCalledTimes(2));
    expect(mockPreviewFile.mock.calls[1][4]).toBe(1024 * 1024);
  });

  it('shows no truncation notice for a complete file', async () => {
    mockPreviewFile.mockResolvedValue({ type: 'text', content: 'x = 1' });

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    await screen.findByTestId('code-display');
    expect(screen.queryByText(/only the start of this file/i)).not.toBeInTheDocument();
    // Plain code gets no tab bar: there is nothing to preview.
    expect(screen.queryByRole('tablist')).not.toBeInTheDocument();
  });

  it('renders image preview', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'image',
      content: 'blob:http://localhost/test-blob',
    });

    render(<FilePreview file={imageFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByAltText('photo.png')).toBeInTheDocument();
    });

    const img = screen.getByAltText('photo.png') as HTMLImageElement;
    expect(img.src).toBe('blob:http://localhost/test-blob');
  });

  it('renders binary file message', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'binary',
      metadata: binaryFile,
    });

    render(<FilePreview file={binaryFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByText(/can't be shown here/)).toBeInTheDocument();
    });

    expect(screen.getByRole('button', { name: 'Download' })).toBeInTheDocument();
  });

  it('plays a sound file', async () => {
    mockPreviewFile.mockResolvedValue({ type: 'audio', content: 'blob:http://localhost/sound' });

    render(<FilePreview file={binaryFile} conversationId={conversationId} />);

    const player = await screen.findByLabelText(binaryFile.name);
    expect(player.tagName).toBe('AUDIO');
    expect(player).toHaveAttribute('src', 'blob:http://localhost/sound');
  });

  it('shows error message on preview failure', async () => {
    mockPreviewFile.mockRejectedValue(new Error('File not found'));

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByText('File not found')).toBeInTheDocument();
    });
  });

  it('shows download button in file header', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'content',
    });

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByTitle('Download file')).toBeInTheDocument();
    });
  });

  it('triggers download on button click', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'content',
    });
    mockDownloadFile.mockResolvedValue(undefined);

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByTitle('Download file')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTitle('Download file'));

    await waitFor(() => {
      expect(mockDownloadFile).toHaveBeenCalledWith(conversationId, textFile.path, 'workspace');
    });
  });

  it('shows download error', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'content',
    });
    mockDownloadFile.mockRejectedValue(new Error('Download failed'));

    render(<FilePreview file={textFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByTitle('Download file')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTitle('Download file'));

    await waitFor(() => {
      expect(screen.getByText('Download failed')).toBeInTheDocument();
    });
  });

  it('clears download error on file switch', async () => {
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'content',
    });
    mockDownloadFile.mockRejectedValue(new Error('Download failed'));

    const { rerender } = render(<FilePreview file={textFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByTitle('Download file')).toBeInTheDocument();
    });

    // Trigger a download error
    fireEvent.click(screen.getByTitle('Download file'));
    await waitFor(() => {
      expect(screen.getByText('Download failed')).toBeInTheDocument();
    });

    // Switch to a different file — download error should be cleared
    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: 'other content',
    });

    rerender(<FilePreview file={markdownFile} conversationId={conversationId} />);

    await waitFor(() => {
      expect(screen.getByText('README.md')).toBeInTheDocument();
    });
    expect(screen.queryByText('Download failed')).not.toBeInTheDocument();
  });

  it('detects markdown by .markdown extension', async () => {
    const mdFile: FileType = {
      name: 'notes.markdown',
      path: 'notes.markdown',
      type: 'file',
      size: 512,
      modified: '2026-03-28T12:00:00Z',
      mime_type: null,
    };

    mockPreviewFile.mockResolvedValue({
      type: 'text',
      content: '## Notes',
    });

    render(<FilePreview file={mdFile} conversationId={conversationId} />);

    expect(await screen.findByRole('tab', { name: /preview/i })).toHaveAttribute(
      'aria-selected',
      'true'
    );
  });

  describe('3D model preview', () => {
    const glbFile: FileType = {
      name: 'scene.glb',
      path: 'models/scene.glb',
      type: 'file',
      size: 4096,
      modified: '2026-03-28T12:00:00Z',
      mime_type: 'model/gltf-binary',
    };

    const objFile: FileType = {
      name: 'mesh.obj',
      path: 'models/mesh.obj',
      type: 'file',
      size: 4096,
      modified: '2026-03-28T12:00:00Z',
      mime_type: 'model/obj',
    };

    it('does not load the 3D viewer package for non-model previews', async () => {
      mockPreviewFile.mockResolvedValue({ type: 'text', content: 'print(1)' });

      render(<FilePreview file={textFile} conversationId={conversationId} />);

      await waitFor(() => {
        expect(screen.getByTestId('code-display')).toBeInTheDocument();
      });
      // Order-independent: a fresh call count, unlike the once-set global.
      expect(mockModelViewerLoad).not.toHaveBeenCalled();
    });

    it('lazy-loads the viewer for glTF-like files', async () => {
      mockPreviewFile.mockResolvedValue({ type: 'model3d', content: 'blob:scene' });

      const { container } = render(<FilePreview file={glbFile} conversationId={conversationId} />);

      await waitFor(() => {
        expect(container.querySelector('model-viewer')).not.toBeNull();
      });
      expect(container.querySelector('model-viewer')).toHaveAttribute('src', 'blob:scene');
      expect(modelViewerState.__modelViewerLoaded).toBe(true);
    });

    it('shows a download prompt for OBJ/STL instead of the viewer', async () => {
      mockPreviewFile.mockResolvedValue({ type: 'model3d', content: 'blob:mesh' });

      const { container } = render(<FilePreview file={objFile} conversationId={conversationId} />);

      await waitFor(() => {
        expect(screen.getByText('OBJ/STL preview not available inline.')).toBeInTheDocument();
      });
      expect(container.querySelector('model-viewer')).toBeNull();
    });
  });
});
