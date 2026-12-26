import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { CodeDisplay } from '../CodeDisplay';

test('numbers the lines in one text, so a long log does not freeze the page', () => {
  const { container } = render(<CodeDisplay code={'line\n'.repeat(4999) + 'line'} />);
  const numbers = screen.getByText(/^1\s2\s3\s/);
  expect(numbers.textContent!.split('\n')).toHaveLength(5000);
  expect(numbers.children).toHaveLength(0);
  expect(container.querySelectorAll('div').length).toBeLessThan(20);
});

test('shows no number for a single line', () => {
  render(<CodeDisplay code="one line" />);
  expect(screen.queryByText('1')).not.toBeInTheDocument();
});
