import '@testing-library/jest-dom';
import type { ReactNode } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { WorkspaceSelector } from '../WorkspaceSelector';

// Radix's popup doesn't open in jsdom; show its content in place.
jest.mock('@/components/ui/select', () => {
  const Show = ({ children }: { children?: ReactNode }) => <div>{children}</div>;
  return {
    Select: Show,
    SelectContent: Show,
    SelectItem: Show,
    SelectTrigger: Show,
    SelectValue: Show,
  };
});

it('does not add the path on the Enter that accepts an IME candidate', () => {
  const onAddWorkspace = jest.fn();
  render(
    <WorkspaceSelector
      selectedWorkspace="."
      onWorkspaceChange={jest.fn()}
      workspaces={[]}
      onAddWorkspace={onAddWorkspace}
      allowCustomPath
    />
  );
  fireEvent.click(screen.getByText('Add new workspace path'));
  const input = screen.getByRole('textbox');
  fireEvent.change(input, { target: { value: '/home/me/書類' } });

  fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
  fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 }); // WebKit
  expect(onAddWorkspace).not.toHaveBeenCalled();

  fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 });
  expect(onAddWorkspace).toHaveBeenCalledWith('/home/me/書類');
});

it('says what happens without a choice: the chat gets a folder of its own', () => {
  render(<WorkspaceSelector selectedWorkspace="." onWorkspaceChange={jest.fn()} workspaces={[]} />);
  expect(screen.getByText('New folder for this chat')).toBeInTheDocument();
  expect(screen.queryByText(/Current directory/)).not.toBeInTheDocument();
});
