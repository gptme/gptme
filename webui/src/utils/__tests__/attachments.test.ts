import { toast } from '@/components/ui/use-toast';
import { acceptFiles, droppedFolders, MAX_FILE_BYTES } from '../attachments';

jest.mock('@/components/ui/use-toast', () => ({ toast: jest.fn() }));

const MB = 1024 * 1024;

/** A file that reports `size` bytes without holding them. */
function sized(name: string, size: number): File {
  const file = new File([], name);
  Object.defineProperty(file, 'size', { value: size });
  return file;
}

/**
 * Names of the files. `toEqual` on the files themselves cannot tell one `File`
 * from another, so it would pass even if the wrong one was kept.
 */
const names = (files: Iterable<File>) => Array.from(files, (file) => file.name);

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

const notice = () => jest.mocked(toast).mock.calls[0][0].description;

beforeEach(() => jest.mocked(toast).mockClear());

describe('droppedFolders', () => {
  it('picks out the folders among the dropped items', () => {
    const data = drop([
      { file: new File([], 'project'), isDirectory: true },
      { file: new File(['a'], 'note.txt') },
    ]);

    expect(names(droppedFolders(data))).toEqual(['project']);
  });

  it('finds none where the browser has no entry API', () => {
    const data = { files: [new File(['a'], 'note.txt')] } as unknown as DataTransfer;

    expect(droppedFolders(data).size).toBe(0);
  });
});

describe('acceptFiles', () => {
  it('keeps files up to the limit without a message', () => {
    const file = sized('exactly.bin', MAX_FILE_BYTES);

    expect(names(acceptFiles([file], []))).toEqual(['exactly.bin']);
    expect(toast).not.toHaveBeenCalled();
  });

  it('names the file and the limit when a file is too large', () => {
    const files = [sized('video.mov', 80 * MB), sized('small.txt', 10)];

    expect(names(acceptFiles(files, []))).toEqual(['small.txt']);
    expect(notice()).toBe('A file can be at most 50 MB ("video.mov").');
  });

  it('counts the files already attached, since they travel in the same request', () => {
    const attached = [...Array(5)].map(() => ({ file: sized('part.bin', 50 * MB) }));

    expect(names(acceptFiles([sized('sixth.bin', 6 * MB)], [...attached, {}]))).toEqual([]);
    expect(notice()).toBe('One message carries at most 255 MB of files ("sixth.bin").');
  });

  it('says every reason in one notice, since a second one would replace it', () => {
    const folder = new File([], 'project');
    const files = [folder, sized('.env', 1), sized('a.mov', 60 * MB), sized('b.mov', 60 * MB)];

    expect(names(acceptFiles(files, [], new Set([folder])))).toEqual([]);
    expect(toast).toHaveBeenCalledTimes(1);
    expect(notice()).toBe(
      'Folders cannot be attached: pack it as a ZIP file instead ("project"). ' +
        'Hidden files (names starting with a dot) cannot be attached (".env"). ' +
        'A file can be at most 50 MB ("a.mov" and 1 more).'
    );
  });
});
