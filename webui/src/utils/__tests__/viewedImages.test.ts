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
      { path: 'shot.png', hash: 'abc123', name: 'shot.png' },
    ]);
  });

  it('ignores images the agent produced or a user attached', () => {
    expect(viewedImages(view('Ran command: `plot.py`'))).toEqual([]);
    expect(viewedImages({ ...view('Viewing image at `a.png`'), role: 'user' })).toEqual([]);
    expect(viewedImages({ role: 'system', content: 'Viewing image at `a.png`' })).toEqual([]);
  });

  it('loads the snapshot of the viewed bytes, falling back to the path', () => {
    expect(viewedImageFile({ path: 'a/b.PNG', hash: 'f00', name: 'b.PNG' })).toBe('files/f00.PNG');
    expect(viewedImageFile({ path: 'a/b.png', name: 'b.png' })).toBe('a/b.png');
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
  const chart = { path: 'chart.png', hash: 'new', name: 'chart.png' };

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
      viewed: [{ path: 'new.png', hash: 'abc123', name: 'new.png' }],
    });
    expect(roles.get(7)).toBeUndefined();
  });
});
