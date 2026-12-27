import { describe, it, expect } from '@jest/globals';
import { mountPath, mountUrl } from '../basePath';

describe('mountPath', () => {
  it.each([
    ['/', ''],
    ['/chat/', '/chat'],
    ['/a/b/', '/a/b'],
    ['./', ''],
    ['', ''],
  ])('normalizes base %j to %j', (base, expected) => {
    expect(mountPath(base)).toBe(expected);
  });
});

describe('mountUrl', () => {
  it('prefixes root-relative paths with the mount point', () => {
    expect(mountUrl('/api/v2/audio/speech', '/chat/')).toBe('/chat/api/v2/audio/speech');
    expect(mountUrl('logo.png', '/chat/')).toBe('/chat/logo.png');
  });

  it('is the identity at the root', () => {
    expect(mountUrl('/api/v2/audio/speech', '/')).toBe('/api/v2/audio/speech');
    expect(mountUrl('/logo.png', './')).toBe('/logo.png');
  });
});
