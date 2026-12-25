import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { Brain, Rocket } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { iconForLangtag } from '../codeBlockIcons';
import { iconHtml } from '../iconHtml';

const drawn = (Icon: LucideIcon) => renderToStaticMarkup(createElement(Icon, { size: 14 }));

describe('iconHtml', () => {
  // One langtag for each icon that iconForLangtag can return.
  it.each(['shell', 'python', 'save', '/a/b.py', 'browser', 'vision', 'stdout', 'complete', ''])(
    'draws the icon of %p as lucide-react does',
    (langtag) => {
      const Icon = iconForLangtag(langtag);
      expect(iconHtml(Icon)).toBe(drawn(Icon));
    }
  );

  it('draws the icon of a thinking block as lucide-react does', () => {
    expect(iconHtml(Brain)).toBe(drawn(Brain));
  });

  it('is empty for an icon without an entry, and says so', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect(iconHtml(Rocket)).toBe('');
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('Rocket'));
    warn.mockRestore();
  });
});
