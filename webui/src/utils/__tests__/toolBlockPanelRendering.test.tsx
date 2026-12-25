import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import * as smd from '@/utils/smd';
import { customRenderer } from '@/utils/markdownRenderer';
import { attachToolBlockPanelOpener } from '@/utils/toolBlockPanel';
import { StepPanel } from '@/components/StepPanel';
import { rightSidebarVisible$, selectedToolBlock$ } from '@/stores/sidebar';

it.each(['native', 'legacy'])(
  'opens %s shell commands with decoded text and exact clipboard content',
  async (kind) => {
    const command = "cat <<'EOF'\na; b\nEOF\nprintf done\n";
    const markdown =
      kind === 'native'
        ? `\`\`\`tool-call shell\n${JSON.stringify({ command, background: true })}\n\`\`\``
        : `\`\`\`shell\n${command}\n\`\`\``;
    const root = document.createElement('div');
    root.setAttribute('data-tool-panel-host', '');
    const detach = attachToolBlockPanelOpener(root, () => ({ conversationId: 'render-test' }));
    const parser = smd.parser(customRenderer(root, false, true, false));
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    await act(async () => {
      smd.parser_write(parser, markdown);
      smd.parser_end(parser);
      root.querySelector('summary')!.click();
    });
    const view = render(<StepPanel conversationId="render-test" />);
    const panel = screen.getByTestId('step-panel-tool-block');
    expect(panel.querySelector('pre')?.textContent).toBe(command);
    if (kind === 'native') expect(within(panel).getByText('Background')).toBeInTheDocument();
    fireEvent.click(within(panel).getByRole('button', { name: 'Copy command' }));
    expect(writeText).toHaveBeenCalledWith(command);
    await act(async () => {
      rightSidebarVisible$.set(false);
      selectedToolBlock$.set(null);
    });
    view.unmount();
    detach();
  }
);
