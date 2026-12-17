import { parseEmbeddedAccount, parseEmbeddedContextMessage } from '@/lib/embeddedContext';

const message = (account?: unknown) => ({
  type: 'gptme-host:embedded-context',
  payload: { menuItems: [], account },
});

describe('embedded account', () => {
  it('is read from the host context message', () => {
    const account = { name: 'Ada', avatarUrl: 'https://x.test/a.png', usageLabel: '$4 left' };
    expect(parseEmbeddedAccount(message(account))).toEqual(account);
  });

  it('is absent unless the host sends one', () => {
    expect(parseEmbeddedAccount(message())).toBeNull();
    expect(parseEmbeddedAccount(message({ name: '  ' }))).toBeNull();
  });

  it('drops an unsafe link without dropping the name or the menu', () => {
    const data = message({ name: 'Ada', href: 'javascript:alert(1)' });
    expect(parseEmbeddedAccount(data)).toEqual({ name: 'Ada', href: undefined });
    expect(parseEmbeddedContextMessage(data)).toEqual([]);
  });
});
