import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { ServerDefaultWorkspaceSelector, WorkspaceSelector } from '../WorkspaceSelector';

const mockLabel = jest.fn<string | undefined, []>();
jest.mock('@/hooks/useServerDefaultWorkspace', () => ({
  useServerDefaultWorkspaceLabel: () => mockLabel(),
}));

const renderSelector = (selectedWorkspace: string, defaultWorkspaceLabel?: string) =>
  render(
    <WorkspaceSelector
      selectedWorkspace={selectedWorkspace}
      onWorkspaceChange={() => {}}
      workspaces={[]}
      defaultWorkspaceLabel={defaultWorkspaceLabel}
    />
  );

describe('WorkspaceSelector default workspace label', () => {
  it('shows the server default for the unset choice before the first send', () => {
    renderSelector('.', 'Bob (/srv/agents/bob)');
    expect(screen.getByRole('combobox')).toHaveTextContent('Bob (/srv/agents/bob)');
  });

  it('keeps the current-directory label without a server default', () => {
    renderSelector('.');
    expect(screen.getByRole('combobox')).toHaveTextContent('Current directory (.)');
  });
});

describe('ServerDefaultWorkspaceSelector', () => {
  it('labels the unset choice with the advertised server default', () => {
    mockLabel.mockReturnValue('Bob (/srv/agents/bob)');
    render(
      <ServerDefaultWorkspaceSelector
        selectedWorkspace="."
        onWorkspaceChange={() => {}}
        workspaces={[]}
      />
    );
    expect(screen.getByRole('combobox')).toHaveTextContent('Bob (/srv/agents/bob)');
  });
});
