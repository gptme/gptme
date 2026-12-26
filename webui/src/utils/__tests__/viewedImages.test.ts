import type { Message } from '@/types/conversation';
import { buildStepRoles } from '@/utils/stepGrouping';
import { imagesNamedInReply, viewedImageFile, viewedImages } from '@/utils/viewedImages';

const view = (content: string, files = ['shot.png']): Message => ({
  role: 'system',
  content,
  files,
  file_hashes: { [files[0]]: 'abc123' },
});

describe('viewedImages', () => {
  it.each([
    'Viewing image at `/ws/out/shot.png`\nImage size: 10x10',
    'Viewing normalized image (10x10) from `/ws/out/shot.png`\nImage size: 10x10',
    'Viewing compressed image (10x10) from /ws/out/shot.png\nImage size: 10x10',
    'Viewing scaled and compressed image (10x10) from /ws/out/shot.png\nImage size: 9x9',
  ])('recognises the view_image result %s', (content) => {
    expect(viewedImages(view(content))).toEqual([
      { path: 'shot.png', hash: 'abc123', source: '/ws/out/shot.png', name: 'shot.png' },
    ]);
  });

  it('ignores images the agent produced or a user attached', () => {
    expect(viewedImages(view('Ran command: `plot.py`'))).toEqual([]);
    expect(viewedImages({ ...view('Viewing image at `a.png`'), role: 'user' })).toEqual([]);
    expect(viewedImages({ role: 'system', content: 'Viewing image at `a.png`' })).toEqual([]);
  });

  it('loads the snapshot of the viewed bytes, falling back to the path', () => {
    expect(
      viewedImageFile({ path: 'a/b.PNG', hash: 'f00', source: '/a/b.PNG', name: 'b.PNG' })
    ).toBe('files/f00.PNG');
    expect(viewedImageFile({ path: 'a/b.png', source: '/a/b.png', name: 'b.png' })).toBe('a/b.png');
  });

  it('is collected onto the collapsed step group', () => {
    const roles = buildStepRoles(
      [
        { role: 'user', content: 'look' },
        { role: 'assistant', content: "```ipython\nview_image('shot.png')\n```" },
        view('Viewing image at `/ws/shot.png`'),
        { role: 'assistant', content: 'done' },
      ],
      () => false
    );
    expect(roles.get(1)).toMatchObject({ viewed: [{ hash: 'abc123', name: 'shot.png' }] });
  });
});

describe('images a reply is about', () => {
  const chart = { path: 'chart.png', hash: 'new', source: '/ws/chart.png', name: 'chart.png' };

  it.each([
    'Done. `chart.png` is in the workspace.',
    'Saved to out/chart.png.',
    'See **chart.png**',
    '<think>ok</think>Here is chart.png',
  ])('picks the image named in: %s', (reply) => {
    expect(imagesNamedInReply([chart], reply)).toEqual([chart]);
  });

  it.each([
    'Done.',
    'Saved my-chart.png and chart.png.bak',
    '<think>chart.png looks right</think>Done.',
  ])('picks nothing in: %s', (reply) => {
    expect(imagesNamedInReply([chart], reply)).toEqual([]);
  });

  it('shows only the last version of a file viewed twice', () => {
    expect(imagesNamedInReply([{ ...chart, hash: 'old' }, chart], 'chart.png')).toEqual([chart]);
  });

  it('shows two files that share a name', () => {
    const before = { ...chart, path: 'before/chart.png', source: '/ws/before/chart.png' };
    const after = { ...chart, path: 'after/chart.png', source: '/ws/after/chart.png' };
    expect(imagesNamedInReply([before, after], 'before/chart.png is now after/chart.png')).toEqual([
      before,
      after,
    ]);
  });

  it('picks between files that share a name by the directory in the reply', () => {
    const before = { ...chart, source: '/ws/before/chart.png' };
    const after = { ...chart, source: '/ws/after/chart.png' };
    const pick = (reply: string) =>
      imagesNamedInReply([before, after], reply).map(({ source }) => source);
    expect(pick('See `./before/chart.png`.')).toEqual([before.source]);
    expect(pick('See /ws/after/chart.png')).toEqual([after.source]);
    expect(pick('See fore/chart.png')).toEqual([before.source, after.source]);
    const windows = { ...before, source: 'C:\\ws\\before\\chart.png' };
    expect(imagesNamedInReply([windows, after], 'See before/chart.png')).toEqual([windows]);
    expect(pick('See chart.png')).toEqual([before.source, after.source]);
    expect(pick('See /mnt/other/chart.png')).toEqual([before.source, after.source]);
  });

  it('include an output that shares its name with an upload', () => {
    const roles = buildStepRoles(
      [
        { role: 'user', content: 'redo it', files: ['attachments/chart.png'] },
        { role: 'assistant', content: "```ipython\nview_image('chart.png')\n```" },
        view('Viewing image at `/ws/chart.png`', ['chart.png']),
        { role: 'assistant', content: 'chart.png is ready' },
      ],
      () => false
    );
    expect(roles.get(3)).toMatchObject({ viewed: [{ source: '/ws/chart.png' }] });
  });

  it('include an output saved in a directory called attachments', () => {
    const roles = buildStepRoles(
      [
        { role: 'user', content: 'chart it' },
        { role: 'assistant', content: "```ipython\nview_image('attachments/chart.png')\n```" },
        view('Viewing image at `/ws/attachments/chart.png`', ['chart.png']),
        { role: 'assistant', content: 'chart.png is ready' },
      ],
      () => false
    );
    expect(roles.get(3)).toMatchObject({ viewed: [{ source: '/ws/attachments/chart.png' }] });
  });

  it('leave out an upload from before the loaded messages', () => {
    const roles = buildStepRoles(
      [
        { role: 'user', content: 'what was on that photo?' },
        { role: 'assistant', content: "```ipython\nview_image('photo.bmp')\n```" },
        view('Viewing normalized image (9x9) from `/logs/c/attachments/photo.bmp`', ['/tmp/x.png']),
        { role: 'assistant', content: 'photo.bmp shows a cat' },
      ],
      () => false,
      40
    );
    expect(roles.get(43)).toEqual({ type: 'response' });
  });

  it('are handed to the response, without the ones the user attached', () => {
    const messages: Message[] = [
      { role: 'user', content: 'restyle this', files: ['attachments/old.png'] },
      { role: 'assistant', content: "```ipython\nview_image('old.png')\n```" },
      view('Viewing image at `/ws/attachments/old.png`', ['attachments/old.png']),
      { role: 'assistant', content: "```ipython\nview_image('new.png')\n```" },
      view('Viewing image at `/ws/new.png`', ['new.png']),
      { role: 'assistant', content: 'old.png is now new.png' },
      { role: 'user', content: 'thanks' },
      { role: 'assistant', content: 'new.png is yours' },
    ];
    const roles = buildStepRoles(messages, () => false);
    expect(roles.get(5)).toEqual({
      type: 'response',
      viewed: [{ path: 'new.png', hash: 'abc123', source: '/ws/new.png', name: 'new.png' }],
    });
    expect(roles.get(7)).toBeUndefined();
  });
});

describe('imagesNamedInReply in text written without spaces', () => {
  const viewed = [{ path: '/w/chart.png', source: '/w/chart.png', name: 'chart.png' }];

  it.each(['图表已保存为chart.png。', 'chart.pngを作成しました', '결과는chart.png를 보세요'])(
    'finds the file name in %s',
    (reply) => {
      expect(imagesNamedInReply(viewed, reply)).toHaveLength(1);
    }
  );

  it('still does not take a longer name in the same script', () => {
    const chinese = [{ path: '/w/图表.png', source: '/w/图表.png', name: '图表.png' }];
    expect(imagesNamedInReply(chinese, '见旧图表.png')).toHaveLength(0);
    expect(imagesNamedInReply(chinese, '见 图表.png')).toHaveLength(1);
  });
});
