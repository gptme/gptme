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
    expect(id).toMatch(/^2026-12-19-[a-z]+-[a-z]+-[a-z]+$/);
    expect(displayNameFromId(id)).not.toBe(id);
  });

  it('numbers an ID that the server listed or that was generated before', () => {
    jest.useFakeTimers().setSystemTime(new Date('2026-12-18T12:00:00Z'));
    jest.spyOn(Math, 'random').mockReturnValue(0);
    rememberConversationIds(['2026-12-18-running-funny-cat']);
    expect(generateConversationId()).toBe('2026-12-18-running-funny-cat-2');
    expect(generateConversationId()).toBe('2026-12-18-running-funny-cat-3');
  });
});

describe('displayNameFromId', () => {
  it.each([
    ['2026-12-19-dancing-blue-walrus', 'Dancing Blue Walrus'],
    ['2026-12-19-dancing-blue-walrus-2', 'Dancing Blue Walrus 2'],
    ['2026-12-19-fix-login-bug', '2026-12-19-fix-login-bug'],
    ['chat-2026-12-19T19-54-14-013Z', 'chat-2026-12-19T19-54-14-013Z'],
  ])('shows %s as %s', (id, name) => {
    expect(displayNameFromId(id)).toBe(name);
  });
});
