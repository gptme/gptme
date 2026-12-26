import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { SessionCostSummary } from '../SessionCostSummary';
import {
  conversations$,
  initConversation,
  prependLogPage,
  updateConversationData,
} from '@/stores/conversations';
import type { ConversationResponse } from '@/types/api';
import type { Message } from '@/types/conversation';

const reply = (cost: number): Message => ({
  role: 'assistant',
  content: 'step',
  metadata: { cost, usage: { input_tokens: 1000, output_tokens: 10 } },
});

describe('SessionCostSummary', () => {
  const id = 'long-job';
  // The server sends the latest page as `log`, and the whole history in `branches.main`.
  const all = [reply(0.1), reply(0.2), reply(0.04), reply(0.02)];
  const page = {
    id,
    name: id,
    logfile: '',
    workspace: '',
    log: all.slice(2),
    branches: { main: all },
    has_more: true,
    before: 2,
  } as ConversationResponse;

  beforeEach(() => {
    conversations$.set(new Map());
    initConversation(id);
    updateConversationData(id, page);
  });

  it('counts the messages before the loaded page', () => {
    render(<SessionCostSummary conversationId={id} />);
    expect(screen.getByText('$0.36')).toBeInTheDocument();
    expect(screen.getByText('· 4,040 tokens')).toBeInTheDocument();
  });

  it('counts each message once when older pages load and new replies arrive', () => {
    render(<SessionCostSummary conversationId={id} />);
    act(() => prependLogPage(id, all.slice(1, 2), 1, true));
    expect(screen.getByText('$0.36')).toBeInTheDocument();
    act(() => {
      conversations$.get(id)!.data.log.push(reply(0.5));
    });
    expect(screen.getByText('$0.86')).toBeInTheDocument();
  });
});
