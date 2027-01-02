import type { FileType } from '@/types/workspace';
import {
  linkWorkspacePaths,
  parseLinkHref,
  parsePathToken,
  toWorkspacePath,
  WORKSPACE_PATH_LINK_CLASS,
} from '../workspacePathLinks';

const entry = (name: string, type: FileType['type'] = 'file'): FileType => ({
  name,
  path: name,
  type,
  size: 1,
  modified: '2026-12-20T12:00:00Z',
  mime_type: null,
});

describe('parsePathToken', () => {
  it.each([
    ['report.md', 'report.md'],
    ['./out/report.md', './out/report.md'],
    ['/ws/My Report.md', '/ws/My Report.md'],
    ['/ws/Makefile', '/ws/Makefile'],
    ['src/app.py:42', 'src/app.py'],
    ['src/app.py:42-50', 'src/app.py'],
    ['src/app.py#L4-L9', 'src/app.py'],
    ['app/[id]/page.tsx', 'app/[id]/page.tsx'],
    ['.gitignore', '.gitignore'],
  ])('accepts inline code %s', (text, path) => {
    expect(parsePathToken(text, true)).toBe(path);
  });

  it.each([
    'python scripts/run.py',
    'https://example.com/a.html',
    '//cdn.example.com/a.js',
    'owner/repo',
    'v1.2.3',
    'foo.bar()',
    'src/*.ts',
    '~other/notes.md',
    'out/',
    '..',
    '',
  ])('rejects inline code %j', (text) => {
    expect(parsePathToken(text, true)).toBeNull();
  });

  it('needs a directory in plain text', () => {
    expect(parsePathToken('report.md', false)).toBeNull();
    expect(parsePathToken('out/report.md', false)).toBe('out/report.md');
  });
});

describe('parseLinkHref', () => {
  it.each([
    ['report.md', 'report.md'],
    ['./out/a.md#summary', './out/a.md'],
    ['src/app.py:42', 'src/app.py'],
    ['/ws/My%20Report.md', '/ws/My Report.md'],
    ['My Report.md', 'My Report.md'],
    ['100%.md', '100%.md'],
  ])('reads %s as a path', (href, path) => {
    expect(parseLinkHref(href)).toBe(path);
  });

  it.each(['https://example.com/a.md', '//example.com/a.md', 'mailto:a@b.c', '#top', ''])(
    'leaves %j to the browser',
    (href) => {
      expect(parseLinkHref(href)).toBeNull();
    }
  );
});

describe('toWorkspacePath', () => {
  it('splits relative and absolute paths', () => {
    expect(toWorkspacePath('./b//c.md', [])).toEqual({ dir: 'b', name: 'c.md' });
    expect(toWorkspacePath('/ws/a/c.md', ['/ws/'])).toEqual({ dir: 'a', name: 'c.md' });
    for (const path of ['~/ws/c.md', '/home/me/ws/c.md']) {
      expect(toWorkspacePath(path, ['~/ws', '/home/me/ws'])).toEqual({ dir: '', name: 'c.md' });
    }
  });

  it.each([
    ['../secret.md', ['/ws']],
    ['link/../report.md', ['/ws']],
    ['/ws/../etc/passwd', ['/ws']],
    ['/ws-other/a.md', ['/ws']],
    ['/etc/passwd', ['/ws']],
    ['/ws/a.md', []],
    ['/ws/a.md', ['']],
    ['~/ws/a.md', ['/home/me/ws']],
  ])('rejects %s outside of %j', (path, roots) => {
    expect(toWorkspacePath(path, roots)).toBeNull();
  });
});

describe('linkWorkspacePaths', () => {
  const listings: Record<string, FileType[]> = {
    '': [entry('report.md'), entry('out', 'directory')],
    out: [entry('a.md'), entry('b.html'), entry('dir.d', 'directory')],
  };

  async function run(html: string, isCurrent = () => true) {
    const root = document.createElement('div');
    root.innerHTML = html;
    const listDirectory = jest.fn((dir: string) =>
      listings[dir] ? Promise.resolve(listings[dir]) : Promise.reject(new Error('not found'))
    );
    const getWorkspaceRoots = jest.fn().mockResolvedValue(['/ws']);
    const onOpen = jest.fn();
    const options = { listDirectory, getWorkspaceRoots, onOpen, isCurrent };
    await linkWorkspacePaths(root, options);
    const links = () =>
      Array.from(root.querySelectorAll<HTMLElement>(`.${WORKSPACE_PATH_LINK_CLASS}`));
    return { root, listDirectory, getWorkspaceRoots, onOpen, links, options };
  }

  it('links existing files in inline code and opens them on click and Enter', async () => {
    const { links, onOpen } = await run('<p>Wrote <code>/ws/out/a.md</code>.</p>');
    expect(links().map((l) => l.innerHTML)).toEqual(['<code>/ws/out/a.md</code>']);
    links()[0].click();
    links()[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    expect(onOpen.mock.calls).toEqual([
      [{ dir: 'out', name: 'a.md' }],
      [{ dir: 'out', name: 'a.md' }],
    ]);
  });

  it('links several plain-text paths without changing the text', async () => {
    const { root, links, listDirectory } = await run('<p>See (out/a.md), then out/b.html.</p>');
    expect(links().map((l) => l.textContent)).toEqual(['out/a.md', 'out/b.html']);
    expect(root.textContent).toBe('See (out/a.md), then out/b.html.');
    expect(listDirectory).toHaveBeenCalledTimes(1);
  });

  it('finds a path that streaming split over text nodes', async () => {
    const root = document.createElement('p');
    root.append('see out', '/a', '.md now');
    await linkWorkspacePaths(root, {
      listDirectory: () => Promise.resolve(listings.out),
      getWorkspaceRoots: () => Promise.reject(new Error('unused')),
      onOpen: jest.fn(),
      isCurrent: () => true,
    });
    expect(root.querySelector(`.${WORKSPACE_PATH_LINK_CLASS}`)?.textContent).toBe('out/a.md');
  });

  it('keeps the streamed text nodes of a run without a link', async () => {
    const root = document.createElement('div');
    root.innerHTML = '<p></p><p></p>';
    const [plain, linked] = Array.from(root.children);
    plain.append('nothing here, ', 'not even gone.md', ' to link');
    linked.append('see out/a.md', ' and out/b', '.html now');
    const nodes = Array.from(plain.childNodes);
    await linkWorkspacePaths(root, {
      listDirectory: (dir) => Promise.resolve(listings[dir]),
      getWorkspaceRoots: () => Promise.reject(new Error('unused')),
      onOpen: jest.fn(),
      isCurrent: () => true,
    });
    expect(Array.from(plain.childNodes)).toEqual(nodes);
    expect(plain.childNodes[0]).toBe(nodes[0]);
    const links = Array.from(root.querySelectorAll(`.${WORKSPACE_PATH_LINK_CLASS}`));
    expect(links.map((l) => l.textContent)).toEqual(['out/a.md', 'out/b.html']);
    expect(linked.textContent).toBe('see out/a.md and out/b.html now');
  });

  it('leaves missing files, directories and outside paths as they were', async () => {
    const html =
      '<p><code>gone.md</code> <code>out/dir.d</code> <code>nodir/a.md</code> <code>/etc/a.md</code></p>';
    const { root, links } = await run(html);
    expect(links()).toHaveLength(0);
    expect(root.innerHTML).toBe(html);
  });

  it('opens a markdown link to a workspace file in the side panel, not in the browser', async () => {
    const { root, links, onOpen } = await run(
      '<p>Saved. <a href="out/a.md" target="_blank">Download the <b>table</b></a>, ' +
        '<a href="/ws/report.md"><code>report.md</code></a>.</p>'
    );
    expect(links().map((l) => l.innerHTML)).toEqual([
      'Download the <b>table</b>',
      '<code>report.md</code>',
    ]);
    expect(root.querySelector('a')).toBeNull();
    links().forEach((l) => l.click());
    expect(onOpen.mock.calls).toEqual([
      [{ dir: 'out', name: 'a.md' }],
      [{ dir: '', name: 'report.md' }],
    ]);
  });

  it('leaves links to web pages and missing files as they were', async () => {
    const html =
      '<p><a href="https://example.com/report.md">report.md</a> <a href="gone.md">gone</a></p>';
    const { root } = await run(html);
    expect(root.innerHTML).toBe(html);
  });

  it('ignores fenced blocks, anchors, tool blocks and React previews', async () => {
    const { links, listDirectory } = await run(
      '<pre><code>report.md</code></pre>' +
        '<a href="#"><code>report.md</code></a>' +
        '<div class="inline-codeblock"><code>report.md</code></div>' +
        '<div class="tabbed-code-block-placeholder"><code>report.md</code></div>' +
        '<details><summary data-langtag="save report.md">save</summary><code>report.md</code></details>'
    );
    expect(links()).toHaveLength(0);
    expect(listDirectory).not.toHaveBeenCalled();
  });

  it('is idempotent, and drops answers for content that was replaced', async () => {
    const { root, links, options } = await run('<p><code>report.md</code></p>');
    await linkWorkspacePaths(root, options);
    expect(links()).toHaveLength(1);
    const stale = await run('<p><code>report.md</code></p>', () => false);
    expect(stale.links()).toHaveLength(0);
  });

  it('asks for the workspace root only for absolute paths', async () => {
    const { getWorkspaceRoots } = await run('<p><code>report.md</code></p>');
    expect(getWorkspaceRoots).not.toHaveBeenCalled();
  });
});
