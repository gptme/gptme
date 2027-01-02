import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { SEARCH_OLDER, TextSearchResults, withoutTextHits } from '../TextSearchResults';
import type { ConversationSummary, TextHit } from '@/types/conversation';

const hit: TextHit = {
  id: 'letter',
  name: 'Letter to the landlord',
  modified: 1,
  message_index: 1,
  role: 'user',
  before: 'The ',
  match: 'boiler',
  after: ' is broken',
};
const search = {
  query: 'boiler',
  hits: [hit],
  isSearching: false,
  hasOlder: true,
  searchOlder: jest.fn(),
};

it('shows the line with the word marked, opens the hit and searches further back', () => {
  const onOpen = jest.fn();
  render(<TextSearchResults search={search} onOpen={onOpen} />);
  expect(screen.getByText('boiler').tagName).toBe('MARK');
  fireEvent.click(screen.getByRole('button', { name: /You: The boiler is broken/ }));
  expect(onOpen).toHaveBeenCalledWith(hit);
  fireEvent.click(screen.getByRole('button', { name: SEARCH_OLDER }));
  expect(search.searchOlder).toHaveBeenCalled();
});

it('lists a conversation once: a text hit replaces its title row, even when the title matches too', () => {
  const rows = [
    { id: 'letter', name: 'Letter to the landlord' },
    { id: 'b', name: 'Boiler manual' },
    { id: 'c', name: 'Only its last message matched' },
  ] as ConversationSummary[];
  expect(
    withoutTextHits(rows, { ...search, hits: [hit, { ...hit, id: 'b' }] }).map((c) => c.id)
  ).toEqual(['c']);
});

it('keeps a matching title row on another server when a text hit shares its id', () => {
  const rows = [
    { id: 'letter', serverId: 'server-a', name: 'Letter on A' },
    { id: 'letter', serverId: 'server-b', name: 'Letter on B' },
  ] as ConversationSummary[];
  expect(
    withoutTextHits(rows, { hits: [{ ...hit, serverId: 'server-a' }] }).map((c) => c.serverId)
  ).toEqual(['server-b']);
});
