import type { Message } from '@/types/conversation';
import { buildStepRoles } from '@/utils/stepGrouping';
import { viewedImageFile, viewedImages } from '@/utils/viewedImages';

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
