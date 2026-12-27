import { render, screen } from '@testing-library/react';
import { ErrorBoundary } from '../ErrorBoundary';

// Component that throws on first render
function Bomb({ shouldThrow }: { shouldThrow: boolean }) {
  if (shouldThrow) throw new Error('Test render error');
  return <div data-testid="ok">rendered</div>;
}

// Suppress expected React error boundary console output in tests
beforeEach(() => {
  jest.spyOn(console, 'error').mockImplementation(() => {});
});

afterEach(() => {
  (console.error as jest.Mock).mockRestore();
});

describe('ErrorBoundary', () => {
  it('renders children when no error', () => {
    render(
      <ErrorBoundary>
        <Bomb shouldThrow={false} />
      </ErrorBoundary>
    );
    expect(screen.getByTestId('ok')).toBeInTheDocument();
  });

  it('shows fallback UI on render error', () => {
    // Clear any record from an earlier test so the assertion proves a fresh write.
    localStorage.removeItem('gptme-last-render-error');
    render(
      <ErrorBoundary>
        <Bomb shouldThrow={true} />
      </ErrorBoundary>
    );
    expect(screen.queryByTestId('ok')).not.toBeInTheDocument();
    expect(screen.getByText('Something went wrong')).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem('gptme-last-render-error')!)).toMatchObject({
      name: 'Error',
      message: 'Test render error',
    });
    expect(screen.getByRole('button', { name: /reload/i })).toBeInTheDocument();
  });

  it('shows chunk-load message for chunk errors', () => {
    function ChunkBomb(): never {
      throw new Error('Failed to fetch dynamically imported module');
    }
    render(
      <ErrorBoundary>
        <ChunkBomb />
      </ErrorBoundary>
    );
    expect(screen.getByText('Failed to load page')).toBeInTheDocument();
  });

  it('renders custom fallback when provided', () => {
    render(
      <ErrorBoundary fallback={<div data-testid="custom-fallback">oops</div>}>
        <Bomb shouldThrow={true} />
      </ErrorBoundary>
    );
    expect(screen.getByTestId('custom-fallback')).toBeInTheDocument();
  });

  it('catches a view that fails right after a resetKey change only once', () => {
    const Bad = () => {
      throw new Error('bad view');
    };
    const { rerender } = render(<ErrorBoundary resetKey="a">fine</ErrorBoundary>);
    rerender(
      <ErrorBoundary resetKey="b">
        <Bad />
      </ErrorBoundary>
    );
    const calls = (console.error as jest.Mock).mock.calls;
    const caught = calls.filter(([m]) => m === 'ErrorBoundary caught:');
    expect(caught).toHaveLength(1);
  });
});
