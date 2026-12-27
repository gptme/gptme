import {
  displayNameFromId,
  generateConversationId,
  rememberConversationIds,
} from '@/utils/conversationId';

describe('generateConversationId', () => {
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('uses the CLI format with the UTC date', () => {
    jest.useFakeTimers().setSystemTime(new Date('2026-12-19T23:30:00Z'));
    const id = generateConversationId();
    expect(id).toMatch(/^2026-12-19-[a-z]+-[a-z]+-[a-z]+-[a-f0-9]{32}$/);
    expect(displayNameFromId(id)).not.toBe(id);
  });

  it('uses different IDs across clients even when the date and words match', () => {
    jest.useFakeTimers().setSystemTime(new Date('2026-12-17T12:00:00Z'));
    jest.spyOn(Math, 'random').mockReturnValue(0);
    jest
      .spyOn(crypto, 'randomUUID')
      .mockReturnValueOnce('01234567-89ab-4cde-8f01-23456789abcd')
      .mockReturnValueOnce('01234567-89ab-4cde-8f01-23456789abce');
    const first = generateConversationId();
    // A separate module has no knowledge of the first client's reservations.
    let second = '';
    jest.isolateModules(() => {
      const other = jest.requireActual<typeof import('../conversationId')>('../conversationId');
      second = other.generateConversationId();
    });
    expect(first).not.toBe(second);
    expect(displayNameFromId(first)).toBe('Running Funny Cat');
    expect(displayNameFromId(second)).toBe('Running Funny Cat');
  });

  it('numbers an ID that the server listed or that was generated before', () => {
    jest.useFakeTimers().setSystemTime(new Date('2026-12-18T12:00:00Z'));
    jest.spyOn(Math, 'random').mockReturnValue(0);
    jest.spyOn(crypto, 'randomUUID').mockReturnValue('01234567-89ab-4cde-8f01-23456789abcd');
    const base = '2026-12-18-running-funny-cat-0123456789ab4cde8f0123456789abcd';
    rememberConversationIds([base]);
    expect(generateConversationId()).toBe(`${base}-2`);
    expect(generateConversationId()).toBe(`${base}-3`);
  });
});

describe('displayNameFromId', () => {
  it.each([
    ['2026-12-19-dancing-blue-walrus', 'Dancing Blue Walrus'],
    ['2026-12-19-dancing-blue-walrus-2', 'Dancing Blue Walrus 2'],
    ['2026-12-19-dancing-blue-walrus-0123456789ab4cde8f0123456789abcd', 'Dancing Blue Walrus'],
    ['2026-12-19-fix-login-bug', '2026-12-19-fix-login-bug'],
    ['chat-2026-12-19T19-54-14-013Z', 'chat-2026-12-19T19-54-14-013Z'],
  ])('shows %s as %s', (id, name) => {
    expect(displayNameFromId(id)).toBe(name);
  });
});
