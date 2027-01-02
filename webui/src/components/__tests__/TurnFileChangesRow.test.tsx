import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TurnFileChangesRow } from '../TurnFileChangesRow';
import { startsTurn, turnBefore } from '@/hooks/useTurnFileChanges';
import type { TurnFileChanges } from '@/utils/fileChangesApi';
import type { Message } from '@/types/conversation';

const restoreFiles = jest.fn();
const listFileChanges = jest.fn();
jest.mock('@/utils/fileChangesApi', () => ({
  useFileChangesApi: () => ({ restoreFiles, listFileChanges }),
}));

const changes: TurnFileChanges = {
  turn: '20260101T000000000000',
  message_timestamp: '2026-01-01T00:00:00+00:00',
  files: [
    { path: 'letter.md', status: 'changed', changed_since: false, diff: null },
    { path: 'new.csv', status: 'created', changed_since: false, diff: null },
  ],
  commands: ['sed -i s/a/b/ notes.txt'],
};

const row = (value = changes, onRestored = jest.fn()) =>
  render(<TurnFileChangesRow changes={value} conversationId="conv" onRestored={onRestored} />);

beforeEach(() => jest.clearAllMocks());

test('takes back with one action and asks before overwriting', async () => {
  restoreFiles.mockResolvedValueOnce({
    done: ['new.csv'],
    changed_since: ['letter.md'],
    failed: [],
  });
  restoreFiles.mockResolvedValueOnce({ done: ['letter.md'], changed_since: [], failed: [] });
  const onRestored = jest.fn();
  row(changes, onRestored);

  expect(screen.getByText('2 files changed')).toBeInTheDocument();
  expect(screen.getByText(/sed -i/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Take back' }));
  await screen.findByText(/it was changed again since: letter\.md/);
  expect(restoreFiles).toHaveBeenLastCalledWith('conv', changes.turn, 'take-back', false);

  fireEvent.click(screen.getByRole('button', { name: 'Overwrite' }));
  await waitFor(() => expect(onRestored).toHaveBeenCalledTimes(2));
  expect(restoreFiles).toHaveBeenLastCalledWith('conv', changes.turn, 'take-back', true);
});

test('offers to put back what was taken back, and shows differences on demand', async () => {
  const files = changes.files.map((f) => ({ ...f, status: 'taken_back' as const }));
  listFileChanges.mockResolvedValue([{ ...changes, files: [{ ...files[0], diff: '+hello' }] }]);
  row({ ...changes, files, commands: [] });

  expect(screen.queryByRole('button', { name: 'Take back' })).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Put back' })).toBeInTheDocument();
  fireEvent.click(screen.getByText('Changes to 2 files taken back'));
  expect(await screen.findByText('+hello')).toBeInTheDocument();
});

test('a turn ends before the next message the person sends', () => {
  const turns = new Map([[Date.parse(changes.message_timestamp), changes]]);
  const log: Message[] = [
    { role: 'user', content: 'change it', timestamp: '2026-01-01T00:00:00.000Z' },
    { role: 'assistant', content: 'done' },
    { role: 'user', content: '/help', timestamp: '2026-01-01T00:01:00.000Z' },
  ];
  expect(turnBefore(turns, log, log.length)).toBe(changes);
  expect(turnBefore(turns, log, 0)).toBeUndefined();
  // A prompt that starts with a path is a message, not a command: it starts its own turn.
  log.push({ role: 'user', content: '/home/me/app.py fix it', timestamp: '2026-01-01T00:02:00Z' });
  expect(turnBefore(turns, log, log.length)).toBeUndefined();
});

test.each([{ compaction_checkpoint_view: '' }, { harness_nudge: true }])(
  'a prompt gptme wrote mid-turn does not end the turn: %j',
  (metadata) => {
    const turns = new Map([[Date.parse(changes.message_timestamp), changes]]);
    const written: Message = {
      role: 'user',
      content: 'Write a checkpoint.',
      timestamp: '2026-01-01T00:01:00Z',
      metadata,
    };
    const log: Message[] = [
      { role: 'user', content: 'change it', timestamp: changes.message_timestamp },
      written,
      { role: 'assistant', content: 'done' },
    ];
    expect(startsTurn(turns, written)).toBe(false);
    expect(turnBefore(turns, log, log.length)).toBe(changes);

    // An older version kept files under it: they get a row of their own.
    const later = { ...changes, turn: '20260101T000100000000' };
    turns.set(Date.parse('2026-01-01T00:01:00Z'), later);
    expect(startsTurn(turns, written)).toBe(true);
    expect(turnBefore(turns, log, 1)).toBe(changes);
    expect(turnBefore(turns, log, log.length)).toBe(later);
  }
);

test('a turn whose prompt was compacted away is the one the chat begins in', () => {
  const compacted = { ...changes, prompt_compacted: true };
  const turns = new Map([[Date.parse(changes.message_timestamp), compacted]]);
  const log: Message[] = [
    { role: 'system', content: 'Summary so far.' },
    { role: 'assistant', content: 'done' },
    { role: 'user', content: 'next', timestamp: '2026-01-01T00:02:00Z' },
    { role: 'assistant', content: 'nothing changed' },
  ];
  expect(turnBefore(turns, log, 2)).toBe(compacted);
  expect(turnBefore(turns, log, log.length)).toBeUndefined();
  expect(turnBefore(turns, log, 1)).toBeUndefined();
  // Older messages are not loaded, so the prompt may be among them.
  expect(turnBefore(turns, log, 2, false)).toBeUndefined();
});

test('finds the turn of a message sent from here, which keeps its own time until a reload', () => {
  const turns = new Map([[Date.parse(changes.message_timestamp), changes]]);
  const sent: Message = {
    role: 'user',
    content: 'change it',
    timestamp: '2025-12-31T23:59:59.400Z',
    _savedAt: changes.message_timestamp,
  };
  expect(turnBefore(turns, [sent, { role: 'assistant', content: 'done' }], 2)).toBe(changes);
});
