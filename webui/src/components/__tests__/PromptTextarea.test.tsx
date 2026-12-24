import { render, screen, fireEvent } from '@testing-library/react';
import { PromptTextarea } from '../PromptTextarea';

describe('PromptTextarea', () => {
  it('submits on Enter without Shift', () => {
    const onSubmit = jest.fn();
    render(
      <PromptTextarea
        value="hi"
        onValueChange={jest.fn()}
        onSubmit={onSubmit}
        aria-label="Prompt"
      />
    );
    fireEvent.keyDown(screen.getByLabelText('Prompt'), { key: 'Enter' });
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it('does not submit on Shift+Enter', () => {
    const onSubmit = jest.fn();
    render(
      <PromptTextarea
        value="hi"
        onValueChange={jest.fn()}
        onSubmit={onSubmit}
        aria-label="Prompt"
      />
    );
    fireEvent.keyDown(screen.getByLabelText('Prompt'), { key: 'Enter', shiftKey: true });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it.each(['Enter', 'ArrowDown', 'Escape'])('leaves %s to the IME while composing', (key) => {
    const onSubmit = jest.fn();
    const onEscape = jest.fn();
    const onKeyDownCapture = jest.fn(() => false);
    render(
      <PromptTextarea
        value="@ni"
        onValueChange={jest.fn()}
        onSubmit={onSubmit}
        onEscape={onEscape}
        onKeyDownCapture={onKeyDownCapture}
        aria-label="Prompt"
      />
    );
    fireEvent.keyDown(screen.getByLabelText('Prompt'), { key, isComposing: true });
    expect(onKeyDownCapture).not.toHaveBeenCalled();
    expect(onSubmit).not.toHaveBeenCalled();
    expect(onEscape).not.toHaveBeenCalled();
  });

  it('does not submit on the Enter that accepts an IME candidate in WebKit', () => {
    // Safari sends it after compositionend: isComposing is already false.
    const onSubmit = jest.fn();
    const onKeyDownCapture = jest.fn(() => false);
    render(
      <PromptTextarea
        value="こんにちは"
        onValueChange={jest.fn()}
        onSubmit={onSubmit}
        onKeyDownCapture={onKeyDownCapture}
        aria-label="Prompt"
      />
    );
    fireEvent.keyDown(screen.getByLabelText('Prompt'), {
      key: 'Enter',
      keyCode: 229,
      isComposing: false,
    });
    expect(onKeyDownCapture).not.toHaveBeenCalled();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('calls onEscape on Escape', () => {
    const onEscape = jest.fn();
    render(
      <PromptTextarea
        value="hi"
        onValueChange={jest.fn()}
        onSubmit={jest.fn()}
        onEscape={onEscape}
        aria-label="Prompt"
      />
    );
    fireEvent.keyDown(screen.getByLabelText('Prompt'), { key: 'Escape' });
    expect(onEscape).toHaveBeenCalledTimes(1);
  });

  it('lets onKeyDownCapture intercept and skip default handling', () => {
    const onSubmit = jest.fn();
    const onKeyDownCapture = jest.fn(() => true);
    render(
      <PromptTextarea
        value="hi"
        onValueChange={jest.fn()}
        onSubmit={onSubmit}
        onKeyDownCapture={onKeyDownCapture}
        aria-label="Prompt"
      />
    );
    fireEvent.keyDown(screen.getByLabelText('Prompt'), { key: 'Enter' });
    expect(onKeyDownCapture).toHaveBeenCalledTimes(1);
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('reports value and cursor position on change', () => {
    const onValueChange = jest.fn();
    render(
      <PromptTextarea
        value=""
        onValueChange={onValueChange}
        onSubmit={jest.fn()}
        aria-label="Prompt"
      />
    );
    const textarea = screen.getByLabelText('Prompt') as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: 'hello' } });
    expect(onValueChange).toHaveBeenCalledWith('hello', expect.any(Number));
  });
});
