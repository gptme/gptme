import hljs from 'highlight.js/lib/core';
import bash from 'highlight.js/lib/languages/bash';
import c from 'highlight.js/lib/languages/c';
import cpp from 'highlight.js/lib/languages/cpp';
import csharp from 'highlight.js/lib/languages/csharp';
import css from 'highlight.js/lib/languages/css';
import diff from 'highlight.js/lib/languages/diff';
import dockerfile from 'highlight.js/lib/languages/dockerfile';
import go from 'highlight.js/lib/languages/go';
import ini from 'highlight.js/lib/languages/ini';
import java from 'highlight.js/lib/languages/java';
import javascript from 'highlight.js/lib/languages/javascript';
import json from 'highlight.js/lib/languages/json';
import kotlin from 'highlight.js/lib/languages/kotlin';
import lua from 'highlight.js/lib/languages/lua';
import makefile from 'highlight.js/lib/languages/makefile';
import markdown from 'highlight.js/lib/languages/markdown';
import php from 'highlight.js/lib/languages/php';
import perl from 'highlight.js/lib/languages/perl';
import plaintext from 'highlight.js/lib/languages/plaintext';
import powershell from 'highlight.js/lib/languages/powershell';
import python from 'highlight.js/lib/languages/python';
import r from 'highlight.js/lib/languages/r';
import ruby from 'highlight.js/lib/languages/ruby';
import rust from 'highlight.js/lib/languages/rust';
import scss from 'highlight.js/lib/languages/scss';
import sql from 'highlight.js/lib/languages/sql';
import swift from 'highlight.js/lib/languages/swift';
import typescript from 'highlight.js/lib/languages/typescript';
import xml from 'highlight.js/lib/languages/xml';
import yaml from 'highlight.js/lib/languages/yaml';

// Register common languages synchronously so the first code block renders
// highlighted immediately without pulling all ~190 highlight.js grammars
// (~950 kB uncompressed) into the initial bundle.
hljs.registerLanguage('bash', bash);
hljs.registerLanguage('c', c);
hljs.registerLanguage('cpp', cpp);
hljs.registerLanguage('csharp', csharp);
hljs.registerLanguage('css', css);
hljs.registerLanguage('diff', diff);
hljs.registerLanguage('dockerfile', dockerfile);
hljs.registerLanguage('go', go);
hljs.registerLanguage('ini', ini);
hljs.registerLanguage('java', java);
hljs.registerLanguage('javascript', javascript);
hljs.registerLanguage('json', json);
hljs.registerLanguage('markdown', markdown);
hljs.registerLanguage('php', php);
hljs.registerLanguage('plaintext', plaintext);
hljs.registerLanguage('python', python);
hljs.registerLanguage('ruby', ruby);
hljs.registerLanguage('rust', rust);
hljs.registerLanguage('scss', scss);
hljs.registerLanguage('sql', sql);
hljs.registerLanguage('typescript', typescript);
hljs.registerLanguage('xml', xml);
hljs.registerLanguage('yaml', yaml);

// Auto-detection guesses among the set above only. The grammars below are for
// fences that name them; letting them compete changes how unnamed blocks look.
const NOT_DIFF = hljs.listLanguages().filter((name) => name !== 'diff');
// The diff grammar colours every line that starts with `-` or `+`, so a guess paints
// `ls -l` output or a dash list as deleted lines. Guess diff only for text with a
// header, or with both kinds of line. A `-rw-r--r--` mode string is not a removed
// line, and `+ cmd` is a `set -x` trace line, not an added one. Diff then goes first
// in the list, because the first language wins a tie.
const looksLikeDiff = (code: string) =>
  /^(?:@@ |diff --git )/m.test(code) ||
  (/^-(?![-rwxsStT]{9}\s)/m.test(code) && /^\+(?! \S)/m.test(code));
hljs.registerLanguage('kotlin', kotlin);
hljs.registerLanguage('lua', lua);
hljs.registerLanguage('makefile', makefile);
hljs.registerLanguage('perl', perl);
hljs.registerLanguage('powershell', powershell);
hljs.registerLanguage('r', r);
hljs.registerLanguage('swift', swift);

export interface HighlightResult {
  // The highlighted code
  code: string;
  // The detected language of the code
  language?: string;
}

/**
 * Highlight code with syntax highlighting
 * @param code The code to highlight
 * @param language Optional language specification
 * @param autoDetect Whether to attempt language auto-detection if language not specified
 * @param maxDetectionLength Maximum length for auto-detection (for performance)
 * @returns HighlightResult object with highlighted code and language
 */
export function highlightCode(
  code: string,
  language?: string,
  autoDetect = true,
  maxDetectionLength = 10000
): HighlightResult {
  if (!code) return { code: '' };

  const escapeHtml = (s: string) =>
    s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  // gptme tool-output blocks contain plain text (command output, error messages, etc.).
  // Calling hljs.highlightAuto on these is expensive (runs all grammars) and wrong —
  // it mis-detects random languages in arbitrary command output. Return escaped text.
  const GPTME_PLAIN_OUTPUT = new Set(['stdout', 'stderr', 'output']);

  try {
    // Normalize language name
    if (language) {
      // Handle common aliases
      if (language === 'shell') language = 'bash';
      if (language === 'result') language = 'markdown';
      // Map gptme tool invocation tags to their correct hljs equivalents
      if (language === 'ipython') language = 'python';
      if (language === 'tmux') language = 'bash';
      if (language === 'patch' || language === 'morph') language = 'diff';

      // Tool output: plain text, skip expensive auto-detection
      if (GPTME_PLAIN_OUTPUT.has(language)) {
        return { code: escapeHtml(code), language };
      }

      // Check if language is supported
      if (hljs.getLanguage(language)) {
        return { code: hljs.highlight(code, { language }).value, language };
      }
    }

    // Auto-detect language for shorter code blocks if requested. This includes
    // fences naming a grammar we don't ship: a guess beats no colour there.
    if (autoDetect && code.length < maxDetectionLength) {
      const result = hljs.highlightAuto(
        code,
        looksLikeDiff(code) ? ['diff', ...NOT_DIFF] : NOT_DIFF
      );
      return { code: result.value, language: result.language };
    }

    // Return escaped plain text for larger blocks or when auto-detect is disabled
    return { code: escapeHtml(code) };
  } catch (error) {
    console.warn('Syntax highlighting error:', error);
    // Return escaped text on error
    return { code: escapeHtml(code) };
  }
}

/**
 * Detect language from filename or file extension
 * @param filename Filename or path
 * @returns Detected language or undefined
 */
export function detectLanguageFromFilename(filename: string): string | undefined {
  if (!filename) return undefined;

  // Extract extension
  const extension = filename.split('.').pop()?.toLowerCase();
  if (!extension) return undefined;

  // Map extensions to languages
  const extensionMap: Record<string, string> = {
    js: 'javascript',
    jsx: 'javascript',
    ts: 'typescript',
    tsx: 'typescript',
    py: 'python',
    rb: 'ruby',
    java: 'java',
    c: 'c',
    cpp: 'cpp',
    cs: 'csharp',
    go: 'go',
    rs: 'rust',
    php: 'php',
    html: 'html',
    css: 'css',
    scss: 'scss',
    json: 'json',
    md: 'markdown',
    yaml: 'yaml',
    yml: 'yaml',
    sh: 'bash',
    bash: 'bash',
    sql: 'sql',
  };

  return extensionMap[extension];
}

/**
 * Detect language from content heuristics
 * @param content Code content
 * @returns Detected language or undefined
 */
export function detectLanguageFromContent(content: string | undefined): string | undefined {
  if (!content) return undefined;

  const firstLine = content.split('\n')[0].trim();

  // Check for common patterns
  if (firstLine.startsWith('#!/bin/bash') || firstLine.startsWith('$')) return 'bash';
  if (
    firstLine.startsWith('#!/usr/bin/env python') ||
    firstLine.startsWith('import ') ||
    firstLine.startsWith('from ')
  )
    return 'python';
  if (
    firstLine.includes('function ') ||
    firstLine.includes('const ') ||
    firstLine.includes('let ') ||
    firstLine.includes('export ')
  )
    return 'javascript';
  if (firstLine.startsWith('using ') && firstLine.includes(';')) return 'csharp';
  if (firstLine.startsWith('package ') && firstLine.includes(';')) return 'java';

  return undefined;
}

/**
 * Detect language based on tool name, arguments, and content
 * @param tool Tool name (shell, ipython, etc.)
 * @param args Tool arguments (often includes filenames)
 * @param content Code content
 * @returns Detected language or undefined
 */
export function detectToolLanguage(
  tool?: string,
  args?: string[],
  content?: string
): string | undefined {
  if (!tool) return undefined;

  // Check by tool name first
  switch (tool.toLowerCase()) {
    case 'shell':
    case 'tmux':
      return 'bash';
    case 'ipython':
      return 'python';
    case 'patch':
      // For patch tool, check filename then default to diff
      return args && args[0] ? detectLanguageFromFilename(args[0]) || 'diff' : 'diff';
    case 'save':
    case 'append':
      // For save/append tools, check filename
      return args && args[0] ? detectLanguageFromFilename(args[0]) : undefined;
  }

  // Try to detect from content as fallback
  return content ? detectLanguageFromContent(content) : undefined;
}
