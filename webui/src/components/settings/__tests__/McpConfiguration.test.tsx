import { render, screen } from '@testing-library/react';
import { useFieldArray, useForm } from 'react-hook-form';
import { Form } from '@/components/ui/form';
import { chatConfigToFormValues } from '@/hooks/useConversationSettings';
import type { FormSchema } from '@/schemas/conversationSettings';
import type { ChatConfig, InheritedMcpConfig } from '@/types/api';
import { McpConfiguration } from '../McpConfiguration';

jest.mock('@/contexts/ApiContext', () => ({ useApi: jest.fn() }));

const Harness = ({ inherited }: { inherited?: InheritedMcpConfig }) => {
  const form = useForm<FormSchema>({
    defaultValues: chatConfigToFormValues({ chat: {}, inherited_mcp: inherited } as ChatConfig),
  });
  const serverFields = useFieldArray({ control: form.control, name: 'mcp.servers' });
  return (
    <Form {...form}>
      <McpConfiguration
        form={form}
        serverFields={serverFields}
        isSubmitting={false}
        inherited={inherited}
      />
    </Form>
  );
};

describe('McpConfiguration', () => {
  it('shows inherited servers read-only with the effective switch state', () => {
    render(
      <Harness
        inherited={{
          enabled: true,
          auto_start: false,
          servers: [
            { name: 'search', enabled: true },
            { name: 'remote', enabled: false },
          ],
        }}
      />
    );

    expect(screen.getByRole('switch', { name: 'Enable MCP' })).toBeChecked();
    expect(screen.getByRole('switch', { name: 'Auto-Start MCP Servers' })).not.toBeChecked();
    expect(screen.getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'search',
      'remote (disabled)',
    ]);
    expect(screen.queryByRole('button', { name: 'Remove Server' })).not.toBeInTheDocument();
  });

  it('shows no inherited section for a conversation with its own config', () => {
    render(<Harness />);
    expect(screen.queryByTestId('inherited-mcp')).not.toBeInTheDocument();
  });
});
