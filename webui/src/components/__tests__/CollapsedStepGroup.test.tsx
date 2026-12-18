import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { CollapsedStepGroup } from '../CollapsedStepGroup';

const base = { count: 3, tools: ['shell'], isExpanded: false };

describe('CollapsedStepGroup', () => {
  it('opens the side panel on plain click instead of expanding inline', () => {
    const onToggle = jest.fn();
    const onOpenInPanel = jest.fn();
    render(<CollapsedStepGroup {...base} onToggle={onToggle} onOpenInPanel={onOpenInPanel} />);
    fireEvent.click(screen.getByRole('button'));
    expect(onOpenInPanel).toHaveBeenCalledTimes(1);
    expect(onToggle).not.toHaveBeenCalled();
  });

  it.each(['shiftKey', 'altKey', 'ctrlKey', 'metaKey'])(
    'expands inline on %s-click',
    (modifier) => {
      const onToggle = jest.fn();
      const onOpenInPanel = jest.fn();
      render(<CollapsedStepGroup {...base} onToggle={onToggle} onOpenInPanel={onOpenInPanel} />);
      fireEvent.click(screen.getByRole('button'), { [modifier]: true });
      expect(onToggle).toHaveBeenCalledTimes(1);
      expect(onOpenInPanel).not.toHaveBeenCalled();
    }
  );

  it('collapses an inline-expanded group on plain click', () => {
    const onToggle = jest.fn();
    const onOpenInPanel = jest.fn();
    render(
      <CollapsedStepGroup {...base} isExpanded onToggle={onToggle} onOpenInPanel={onOpenInPanel} />
    );
    fireEvent.click(screen.getByRole('button'));
    expect(onToggle).toHaveBeenCalledTimes(1);
    expect(onOpenInPanel).not.toHaveBeenCalled();
  });

  it('keeps inline toggling when no panel handler is provided', () => {
    const onToggle = jest.fn();
    render(<CollapsedStepGroup {...base} onToggle={onToggle} />);
    fireEvent.click(screen.getByRole('button'));
    expect(onToggle).toHaveBeenCalledTimes(1);
  });

  it('marks the selected group', () => {
    render(<CollapsedStepGroup {...base} onToggle={jest.fn()} isSelected />);
    expect(screen.getByRole('button')).toHaveAttribute('aria-pressed', 'true');
  });

  it('shows previews only while collapsed', () => {
    const { rerender } = render(
      <CollapsedStepGroup {...base} onToggle={jest.fn()}>
        <span>preview</span>
      </CollapsedStepGroup>
    );
    expect(screen.getByText('preview')).toBeInTheDocument();
    rerender(
      <CollapsedStepGroup {...base} isExpanded onToggle={jest.fn()}>
        <span>preview</span>
      </CollapsedStepGroup>
    );
    expect(screen.queryByText('preview')).not.toBeInTheDocument();
  });
});
