import { toast } from '@/components/ui/use-toast';
import { fittingFiles, MAX_ATTACHMENT_BYTES, withoutFolders } from '../attachments';

jest.mock('@/components/ui/use-toast', () => ({ toast: jest.fn() }));

const MB = 1024 * 1024;

/** A file that reports `size` bytes without holding them. */
function sized(name: string, size: number): File {
  const file = new File([], name);
  Object.defineProperty(file, 'size', { value: size });
  return file;
}

/** What a drop hands over: `files` and the matching `items`, folders marked. */
function drop(entries: { file: File; isDirectory?: boolean }[]): DataTransfer {
  return {
    files: entries.map((e) => e.file),
    items: entries.map((e) => ({
      kind: 'file',
      webkitGetAsEntry: () => ({ isDirectory: !!e.isDirectory }),
    })),
  } as unknown as DataTransfer;
}

beforeEach(() => jest.mocked(toast).mockClear());

describe('withoutFolders', () => {
  it('leaves a dropped folder out and says what to do instead', () => {
    const note = new File(['a'], 'note.txt');
    const folder = new File([], 'project');

    expect(withoutFolders(drop([{ file: folder, isDirectory: true }, { file: note }]))).toEqual([
      note,
    ]);
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ description: expect.stringContaining('"project" as a ZIP') })
    );
  });

  it('keeps plain files without a message', () => {
    const note = new File(['a'], 'note.txt');

    expect(withoutFolders(drop([{ file: note }]))).toEqual([note]);
    expect(toast).not.toHaveBeenCalled();
  });

  it('keeps the files where the browser has no entry API', () => {
    const note = new File(['a'], 'note.txt');

    expect(withoutFolders({ files: [note] } as unknown as DataTransfer)).toEqual([note]);
  });
});

describe('fittingFiles', () => {
  it('keeps files up to the limit without a message', () => {
    const file = sized('exactly.bin', MAX_ATTACHMENT_BYTES);

    expect(fittingFiles([file], [])).toEqual([file]);
    expect(toast).not.toHaveBeenCalled();
  });

  it('names the file and the limit when a file is too large', () => {
    const small = sized('small.txt', 10);
    const large = sized('video.mov', 500 * MB);

    expect(fittingFiles([large, small], [])).toEqual([small]);
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({
        description:
          '"video.mov" (500 MB) was left out: one message carries at most 255 MB of files.',
      })
    );
  });

  it('counts the files already attached, since they travel in the same request', () => {
    const attached = [{ file: sized('first.zip', 200 * MB) }, {}];

    expect(fittingFiles([sized('second.zip', 80 * MB)], attached)).toEqual([]);
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ description: expect.stringContaining('"second.zip" (80 MB)') })
    );
  });
});
