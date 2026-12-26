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

  it('sizes to a value it mounts with, without any input event', () => {
    // Split view / draft restore mount the composer with a multi-line draft.
    const spy = jest
      .spyOn(HTMLTextAreaElement.prototype, 'scrollHeight', 'get')
      .mockReturnValue(344);
    try {
      render(
        <PromptTextarea
          value={'line 1\nline 2\nline 3'}
          onValueChange={jest.fn()}
          onSubmit={jest.fn()}
          aria-label="Prompt"
        />
      );
      expect((screen.getByLabelText('Prompt') as HTMLTextAreaElement).style.height).toBe('344px');
    } finally {
      spy.mockRestore();
    }
  });

  it('caps the height at 400px and follows a programmatic value change', () => {
    let height = 120;
    const spy = jest
      .spyOn(HTMLTextAreaElement.prototype, 'scrollHeight', 'get')
      .mockImplementation(() => height);
    try {
      const { rerender } = render(
        <PromptTextarea
          value="a"
          onValueChange={jest.fn()}
          onSubmit={jest.fn()}
          aria-label="Prompt"
        />
      );
      const el = screen.getByLabelText('Prompt') as HTMLTextAreaElement;
      expect(el.style.height).toBe('120px');
      height = 900;
      rerender(
        <PromptTextarea
          value="a\nb"
          onValueChange={jest.fn()}
          onSubmit={jest.fn()}
          aria-label="Prompt"
        />
      );
      expect(el.style.height).toBe('400px');
    } finally {
      spy.mockRestore();
    }
  });

  it('still forwards the ref to the textarea', () => {
    const ref = { current: null as HTMLTextAreaElement | null };
    render(
      <PromptTextarea
        ref={ref}
        value=""
        onValueChange={jest.fn()}
        onSubmit={jest.fn()}
        aria-label="Prompt"
      />
    );
    expect(ref.current).toBe(screen.getByLabelText('Prompt'));
  });

  it('follows the direction of the typed text', () => {
    render(
      <PromptTextarea
        value="اكتب قائمة"
        onValueChange={jest.fn()}
        onSubmit={jest.fn()}
        aria-label="Prompt"
      />
    );
    expect(screen.getByLabelText('Prompt').getAttribute('dir')).toBe('auto');
  });
});
