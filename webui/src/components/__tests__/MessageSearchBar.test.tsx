import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { MessageSearchBar } from '../MessageSearchBar';

it('leaves Enter and Escape to the IME while a word is being composed', () => {
  const onNext = jest.fn();
  const onClose = jest.fn();
  render(
    <MessageSearchBar
      query="日本"
      matchCount={2}
      currentMatch={1}
      onQueryChange={jest.fn()}
      onNext={onNext}
      onPrev={jest.fn()}
      onClose={onClose}
    />
  );
  const input = screen.getByRole('textbox');

  fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
  fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 }); // WebKit
  fireEvent.keyDown(input, { key: 'Escape', isComposing: true });
  expect(onNext).not.toHaveBeenCalled();
  expect(onClose).not.toHaveBeenCalled();

  fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 });
  fireEvent.keyDown(input, { key: 'Escape', keyCode: 27 });
  expect(onNext).toHaveBeenCalledTimes(1);
  expect(onClose).toHaveBeenCalledTimes(1);
});
