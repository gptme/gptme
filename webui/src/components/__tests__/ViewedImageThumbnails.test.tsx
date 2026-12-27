import '@testing-library/jest-dom';
import { observable } from '@legendapp/state';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { Message } from '@/types/conversation';
import { ReplyImages, ViewedImageThumbnails } from '../ViewedImageThumbnails';

let authHeader: string | null = null;
const getClient = jest.fn(() => ({ baseUrl: 'http://owner:5700/', authHeader }));
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ getClient }) }));

const images = [{ path: 'shot.png', hash: 'abc', source: '/ws/shot.png', name: 'shot.png' }];

describe('ViewedImageThumbnails', () => {
  it('loads the hashed snapshot from the owning server', () => {
    render(<ViewedImageThumbnails images={images} conversationId="c 1" serverId="s2" />);
    expect(getClient).toHaveBeenCalledWith('s2');
    expect(screen.getByRole('img')).toHaveAttribute(
      'src',
      'http://owner:5700/api/v2/conversations/c%201/files/files/abc.png'
    );
  });

  it('opens the full image in a dialog', () => {
    render(<ViewedImageThumbnails images={images} conversationId="c" />);
    fireEvent.click(screen.getByRole('button', { name: 'View shot.png at full size' }));
    expect(screen.getByRole('dialog')).toHaveTextContent('Saved copy of the attached image.');
  });

  it('does not claim an unhashed file is what the agent saw', () => {
    render(
      <ViewedImageThumbnails
        images={[{ path: 'shot.png', source: '/ws/shot.png', name: 'shot.png' }]}
        conversationId="c"
      />
    );
    fireEvent.click(screen.getByRole('button', { name: 'View shot.png at full size' }));
    expect(screen.getByRole('dialog')).toHaveTextContent('may differ');
  });

  it('says so when the preview cannot be loaded', () => {
    render(<ViewedImageThumbnails images={images} conversationId="c" />);
    fireEvent.error(screen.getByRole('img'));
    expect(screen.getByText('Preview unavailable: shot.png')).toBeInTheDocument();
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });

  it('fetches with the bearer token when the server needs one', async () => {
    authHeader = 'Bearer t';
    const fetchMock = jest.fn().mockResolvedValue({ ok: true, blob: async () => new Blob() });
    global.fetch = fetchMock;
    URL.createObjectURL = jest.fn(() => 'blob:shot');
    URL.revokeObjectURL = jest.fn();
    const { unmount } = render(<ViewedImageThumbnails images={images} conversationId="c" />);
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:shot'));
    expect(fetchMock.mock.calls[0][1].headers).toEqual({ Authorization: 'Bearer t' });
    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:shot');
    authHeader = null;
  });

  it('retries the preview after a refreshed token', async () => {
    authHeader = 'Bearer expired';
    const fetchMock = jest
      .fn()
      .mockResolvedValueOnce({ ok: false, status: 401 })
      .mockResolvedValue({ ok: true, blob: async () => new Blob() });
    global.fetch = fetchMock;
    URL.createObjectURL = jest.fn(() => 'blob:fresh');
    URL.revokeObjectURL = jest.fn();
    const { rerender } = render(<ViewedImageThumbnails images={images} conversationId="c" />);
    expect(await screen.findByText('Preview unavailable: shot.png')).toBeInTheDocument();

    authHeader = 'Bearer fresh';
    rerender(<ViewedImageThumbnails images={images} conversationId="c" />);
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:fresh'));
    expect(fetchMock.mock.calls[1][1].headers).toEqual({ Authorization: 'Bearer fresh' });
    authHeader = null;
  });

  it('does not show a revoked blob while a refreshed token loads', async () => {
    authHeader = 'Bearer a';
    const fetchMock = jest
      .fn()
      .mockResolvedValueOnce({ ok: true, blob: async () => new Blob() })
      .mockResolvedValueOnce({ ok: false, status: 401 })
      .mockResolvedValue({ ok: true, blob: async () => new Blob() });
    global.fetch = fetchMock;
    let n = 0;
    URL.createObjectURL = jest.fn(() => `blob:${++n}`);
    URL.revokeObjectURL = jest.fn();
    const view = () => <ViewedImageThumbnails images={images} conversationId="c" />;
    const { rerender } = render(view());
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:1'));

    authHeader = 'Bearer b';
    rerender(view());
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:1');
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
    expect(await screen.findByText('Preview unavailable: shot.png')).toBeInTheDocument();

    authHeader = 'Bearer c';
    rerender(view());
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:2'));
    authHeader = null;
  });

  it.each([
    ['a tokenless render', null],
    ['a token still loading', 'Bearer b'],
  ])('retries a failed token that returns after %s', async (_, other) => {
    authHeader = 'Bearer a';
    let aCalls = 0;
    global.fetch = jest.fn((_url, init) => {
      if ((init?.headers as Record<string, string>).Authorization === 'Bearer b')
        return new Promise<Response>(() => {});
      return Promise.resolve(
        ++aCalls === 1
          ? ({ ok: false, status: 503 } as Response)
          : ({ ok: true, blob: async () => new Blob() } as Response)
      );
    });
    URL.createObjectURL = jest.fn(() => 'blob:retry');
    URL.revokeObjectURL = jest.fn();
    const view = () => <ViewedImageThumbnails images={images} conversationId="c" />;
    const { rerender } = render(view());
    expect(await screen.findByText('Preview unavailable: shot.png')).toBeInTheDocument();

    authHeader = other;
    rerender(view());
    authHeader = 'Bearer a';
    rerender(view());
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:retry'));
    expect(screen.queryByText('Preview unavailable: shot.png')).not.toBeInTheDocument();
    authHeader = null;
  });

  it.each([
    ['a tokenless render', null],
    ['a token still loading', 'Bearer b'],
  ])('does not reuse a revoked blob when a token returns after %s', async (_, other) => {
    authHeader = 'Bearer a';
    global.fetch = jest.fn((_url, init) =>
      (init?.headers as Record<string, string>).Authorization === 'Bearer b'
        ? new Promise<Response>(() => {})
        : Promise.resolve({ ok: true, blob: async () => new Blob() } as Response)
    );
    let n = 0;
    URL.createObjectURL = jest.fn(() => `blob:${++n}`);
    URL.revokeObjectURL = jest.fn();
    const view = () => <ViewedImageThumbnails images={images} conversationId="c" />;
    const { rerender } = render(view());
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:1'));

    authHeader = other;
    rerender(view());
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:1');

    authHeader = 'Bearer a';
    rerender(view());
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole('img')).toHaveAttribute('src', 'blob:2'));
    authHeader = null;
  });
});

describe('ReplyImages', () => {
  it('shows the image a reply names, once the reply is finished', () => {
    const message$ = observable<Message>({ role: 'assistant', content: 'Saved shot' });
    const isGenerating$ = observable(true);
    render(
      <ReplyImages
        images={images}
        message$={message$}
        isUnfinished={() => isGenerating$.get()}
        conversationId="c"
      />
    );
    act(() => message$.content.set('Saved shot.png'));
    expect(screen.queryByRole('img')).not.toBeInTheDocument();

    act(() => isGenerating$.set(false));
    expect(screen.getByTestId('reply-image')).toContainElement(screen.getByAltText('shot.png'));
  });

  it.each([
    [images[0], 'Saved copy of the image, as it was during this reply.'],
    [{ ...images[0], hash: undefined }, 'Current file; it may have changed since this reply.'],
  ])('does not call an image the agent made an attachment (%#)', (image, text) => {
    const message$ = observable<Message>({ role: 'assistant', content: 'See shot.png' });
    render(<ReplyImages images={[image]} message$={message$} conversationId="c" />);
    fireEvent.click(screen.getByTestId('reply-image'));
    expect(screen.getByRole('dialog')).toHaveTextContent(text);
  });

  it('shows nothing for a reply that names no image', () => {
    const message$ = observable<Message>({ role: 'assistant', content: 'Done.' });
    const { container, rerender } = render(
      <ReplyImages images={images} message$={message$} conversationId="c" />
    );
    expect(container).toBeEmptyDOMElement();

    // Loading older messages puts another message in the same row.
    const other$ = observable<Message>({ role: 'assistant', content: 'See shot.png' });
    rerender(<ReplyImages images={images} message$={other$} conversationId="c" />);
    expect(screen.getByAltText('shot.png')).toBeInTheDocument();
  });
});
