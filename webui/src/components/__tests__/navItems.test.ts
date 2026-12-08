import { NAV_ITEMS, getNavItems } from '../navItems';

describe('getNavItems', () => {
  it('returns every item by default', () => {
    expect(getNavItems()).toEqual(NAV_ITEMS);
    expect(getNavItems().some((i) => i.section === 'admin')).toBe(true);
  });

  it('drops only the Admin entry when hideAdmin is set', () => {
    const items = getNavItems({ hideAdmin: true });
    expect(items.some((i) => i.section === 'admin')).toBe(false);
    expect(items).toHaveLength(NAV_ITEMS.length - 1);
  });
});
