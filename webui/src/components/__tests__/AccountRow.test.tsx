import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { AccountRow } from '../AccountRow';

const account = { name: 'ada', avatarUrl: 'https://x.test/a.png', usageLabel: '$4 left' };

describe('AccountRow', () => {
  it('shows name and labeled usage, linking to the host page', () => {
    render(<AccountRow account={{ ...account, href: '/account' }} isExpanded />);
    expect(screen.getByRole('link', { name: 'ada, $4 left' })).toHaveAttribute('href', '/account');
    expect(screen.getByText('$4 left')).toBeInTheDocument();
  });

  it('shows no usage when the host gives none', () => {
    render(<AccountRow account={{ name: 'ada' }} isExpanded />);
    expect(screen.getByRole('group', { name: 'ada' })).toHaveTextContent(/^Aada$/);
  });

  it('falls back to an initial when the avatar fails to load', () => {
    const { container } = render(<AccountRow account={account} isExpanded={false} />);
    fireEvent.error(container.querySelector('img')!);
    expect(container.querySelector('img')).toBeNull();
    expect(screen.getByText('A')).toBeInTheDocument();
  });
});
