import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { ViewedImageThumbnails } from '../ViewedImageThumbnails';

const getClient = jest.fn(() => ({ baseUrl: 'http://owner:5700/' }));
jest.mock('@/contexts/ApiContext', () => ({ useApi: () => ({ getClient }) }));

const images = [{ path: 'shot.png', hash: 'abc', name: 'shot.png' }];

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
    expect(screen.getByRole('dialog')).toHaveTextContent('The image the agent was given.');
  });

  it('does not claim an unhashed file is what the agent saw', () => {
    render(
      <ViewedImageThumbnails images={[{ path: 'shot.png', name: 'shot.png' }]} conversationId="c" />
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
});
