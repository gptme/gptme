import { parseEmbeddedAccount, parseEmbeddedContextMessage } from '@/lib/embeddedContext';

const message = (account?: unknown) => ({
  type: 'gptme-host:embedded-context',
  payload: { menuItems: [], account },
});

const HOST = 'https://host.test';

describe('embedded account', () => {
  it('is read from the host context message', () => {
    const account = { name: 'Ada', avatarUrl: 'https://x.test/a.png', usageLabel: '$4 left' };
    expect(parseEmbeddedAccount(message(account), HOST)).toEqual(account);
  });

  it('is absent unless the host sends one', () => {
    expect(parseEmbeddedAccount(message(), HOST)).toBeNull();
    expect(parseEmbeddedAccount(message({ name: '  ' }), HOST)).toBeNull();
  });

  it('drops an unsafe link without dropping the name or the menu', () => {
    const data = message({ name: 'Ada', href: 'javascript:alert(1)' });
    expect(parseEmbeddedAccount(data, HOST)).toEqual({ name: 'Ada', href: undefined });
    expect(parseEmbeddedContextMessage(data)).toEqual([]);
  });

  it('resolves relative links against the host, not this app', () => {
    const data = message({ name: 'Ada', href: '/account', avatarUrl: '/a.png' });
    expect(parseEmbeddedAccount(data, HOST)).toEqual({
      name: 'Ada',
      href: 'https://host.test/account',
      avatarUrl: 'https://host.test/a.png',
    });
  });

  it('drops a link relative to a host page it cannot know', () => {
    const data = message({ name: 'Ada', href: '#billing' });
    expect(parseEmbeddedAccount(data, HOST)).toEqual({ name: 'Ada', href: undefined });
  });

  // A sandboxed iframe, file:// page or srcdoc host posts with event.origin === 'null',
  // which isEmbeddedContextEventAllowed accepts under allowUnknownParentOrigin.
  it('keeps absolute links from a host whose origin is the opaque "null"', () => {
    const data = message({
      name: 'Ada',
      href: 'https://host.test/account',
      avatarUrl: 'https://cdn.test/a.png',
    });
    expect(parseEmbeddedAccount(data, 'null')).toEqual({
      name: 'Ada',
      href: 'https://host.test/account',
      avatarUrl: 'https://cdn.test/a.png',
    });
  });

  it('drops root-relative links from an opaque-origin host, which has no origin to resolve against', () => {
    const data = message({ name: 'Ada', href: '/account', avatarUrl: '/a.png' });
    expect(parseEmbeddedAccount(data, 'null')).toEqual({
      name: 'Ada',
      href: undefined,
      avatarUrl: undefined,
    });
  });
});
