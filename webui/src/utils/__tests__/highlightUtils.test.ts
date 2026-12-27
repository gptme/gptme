import hljs from 'highlight.js/lib/core';
import { highlightCode, detectLanguageFromContent } from '../highlightUtils';

describe('highlightCode', () => {
  const code = 'x = 1\ny = 2\n';

  it('handles empty input', () => {
    expect(highlightCode('')).toEqual({ code: '' });
  });

  it('highlights known languages correctly', () => {
    const result = highlightCode(code, 'python');
    expect(result.language).toBe('python');
    expect(result.code).toContain('class');
  });

  it('highlights Kotlin with its own grammar', () => {
    const result = highlightCode('fun main() { val x = 1 }', 'kt');
    // Auto-detection would report the grammar it guessed instead.
    expect(result.language).toBe('kt');
    expect(result.code).toContain('hljs-keyword');
  });

  // gptme tool invocation tag mappings
  it('maps ipython → python', () => {
    const result = highlightCode(code, 'ipython');
    expect(result.language).toBe('python');
  });

  it('maps tmux → bash', () => {
    const result = highlightCode('ls -la', 'tmux');
    expect(result.language).toBe('bash');
  });

  it('maps patch → diff', () => {
    const patchContent = '<<<<<<< ORIGINAL\nold line\n=======\nnew line\n>>>>>>> UPDATED';
    const result = highlightCode(patchContent, 'patch');
    expect(result.language).toBe('diff');
  });

  it.each([
    [
      'ls -la output',
      '-rw------- 1 me me 65 Dec 27 fib.py\n-rw------- 1 me me 96 Dec 27 table.csv\n',
    ],
    ['a dash list', '- first item\n- second item\n- third item\n'],
    [
      'a shell trace followed by ls output',
      '+ ls -l\n-rw------- 1 appuser appuser  586 Dec 27 19:58 report.pdf\n-rw------- 1 appuser appuser   96 Dec 27 19:58 table.csv\n',
    ],
  ])('does not colour %s as deleted lines', (_name, text) => {
    const result = highlightCode(text);
    expect(result.language).not.toBe('diff');
    expect(result.code).not.toContain('hljs-deletion');
  });

  it.each([
    ['with a header', '@@ -1,2 +1,1 @@\n-old line\n context\n'],
    ['without a header', '-timeout: 10\n-retries: 1\n+timeout: 30\n+retries: 3\n'],
  ])('still guesses a diff %s', (_name, text) => {
    expect(highlightCode(text).code).toContain('hljs-deletion');
  });

  it('maps morph → diff', () => {
    // morph invocations use "// ... existing code ..." markers (morphllm.com format)
    const morphContent =
      '// ... existing code ...\ndef updated_fn():\n    return True\n// ... existing code ...';
    const result = highlightCode(morphContent, 'morph');
    expect(result.language).toBe('diff');
  });

  // gptme tool output tags: must return plain escaped text without auto-detection
  it('returns escaped plain text for stdout without running hljs.highlightAuto', () => {
    const highlightAutoSpy = jest.spyOn(hljs, 'highlightAuto');
    const output = 'Hello, world!\n<not-html>\n';
    const result = highlightCode(output, 'stdout');
    expect(result.language).toBe('stdout');
    // HTML entities escaped
    expect(result.code).toContain('&lt;not-html&gt;');
    // No hljs span tags
    expect(result.code).not.toContain('<span');
    // Performance guarantee: auto-detection must be bypassed entirely
    expect(highlightAutoSpy).not.toHaveBeenCalled();
    highlightAutoSpy.mockRestore();
  });

  it('returns escaped plain text for stderr', () => {
    const highlightAutoSpy = jest.spyOn(hljs, 'highlightAuto');
    const output = 'Error: something went wrong\n<traceback>\n';
    const result = highlightCode(output, 'stderr');
    expect(result.language).toBe('stderr');
    expect(result.code).toContain('&lt;traceback&gt;');
    expect(result.code).not.toContain('<span');
    expect(highlightAutoSpy).not.toHaveBeenCalled();
    highlightAutoSpy.mockRestore();
  });

  it('returns escaped plain text for output', () => {
    const highlightAutoSpy = jest.spyOn(hljs, 'highlightAuto');
    const result = highlightCode('plain output', 'output');
    expect(result.language).toBe('output');
    expect(result.code).not.toContain('<span');
    expect(highlightAutoSpy).not.toHaveBeenCalled();
    highlightAutoSpy.mockRestore();
  });

  it('escapes HTML entities in plain text output', () => {
    const result = highlightCode('<b>bold</b> & "quoted"', 'stdout');
    expect(result.code).toBe('&lt;b&gt;bold&lt;/b&gt; &amp; "quoted"');
  });
});

describe('detectLanguageFromContent', () => {
  it('returns undefined for undefined input without throwing', () => {
    expect(() => detectLanguageFromContent(undefined)).not.toThrow();
    expect(detectLanguageFromContent(undefined)).toBeUndefined();
  });

  it('returns undefined for empty string', () => {
    expect(detectLanguageFromContent('')).toBeUndefined();
  });
});
