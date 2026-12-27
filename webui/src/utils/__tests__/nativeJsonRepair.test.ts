/**
 * Native tool-call JSON: webui vs. server parity (gptme/gptme#6616).
 *
 * The server parses `@tool(call_id): {...}` with `json_repair`; the webui uses
 * strict `JSON.parse`. `tests/fixtures/native_json_repair.json` records what the
 * *server* actually produces for each input (regenerate with
 * `uv run python tests/test_native_json_repair_fixtures.py --write`). These tests
 * compare exact kwargs, not just whether either parser accepts the text, through
 * both entry points: `parseToolCalls` (approval/activity) and the historical
 * markdown renderer.
 *
 * A visual preview never proves execution: execution status comes from tool
 * results, so nothing here asserts that a rendered call ran.
 */
import '@testing-library/jest-dom';
import * as fs from 'fs';
import * as path from 'path';
import { act } from '@testing-library/react';
import * as smd from '@/utils/smd';
import type { ToolUse } from '@/types/conversation';
import { customRenderer } from '../markdownRenderer';
import { nativeToolCalls, renderNativeToolCalls } from '../nativeToolCalls';
import { parseToolCalls } from '../toolCallParser';

const previews: ToolUse[] = [];
jest.mock('@/components/ToolPreview', () => ({
  ToolPreview: ({ toolUse }: { toolUse: ToolUse }) => {
    previews.push(toolUse);
    return null;
  },
}));

interface ServerCall {
  tool: string;
  call_id: string;
  kwargs: Record<string, unknown>;
}
interface Case {
  id: string;
  category: 'valid' | 'repairable' | 'ambiguous';
  json: string;
  text: string;
  server_calls: ServerCall[];
}

const fixture = JSON.parse(
  fs.readFileSync(
    path.resolve(__dirname, '../../../../tests/fixtures/native_json_repair.json'),
    'utf8'
  )
) as { cases: Case[] };
const cases = fixture.cases;

/**
 * Malformed fixtures the webui is allowed to decode client-side. Empty on
 * purpose: no repair subset has been chosen yet. A future repair change must add
 * ids here (each is then held to exact server parity) instead of loosening the
 * assertions below. Anything not listed must keep its raw text.
 */
const SUPPORTED_REPAIR_IDS = new Set<string>();

const decodesFirstCall = (c: Case) => c.category === 'valid' || SUPPORTED_REPAIR_IDS.has(c.id);

/** kwargs the webui is expected to produce for a case, in order. */
function expectedWebuiKwargs(c: Case): Record<string, unknown>[] {
  const server = c.server_calls.map((call) => call.kwargs);
  if (server.length === 0) return [];
  // server_calls[0] is the fixture's call_1; the trailing well-formed call_2 is
  // decoded whenever the server saw it (strict JSON handles it).
  return decodesFirstCall(c) ? server : server.slice(1);
}

async function renderHistory(text: string, knownCallIds?: ReadonlySet<string>) {
  previews.length = 0;
  const div = document.createElement('div');
  const parser = smd.parser(customRenderer(div, false, true));
  await act(async () => {
    smd.parser_write(parser, renderNativeToolCalls(text, false, knownCallIds));
    smd.parser_end(parser);
  });
  return div;
}

describe('native JSON fixtures are server-derived', () => {
  it('covers every category and the known tricky shapes', () => {
    expect(new Set(cases.map((c) => c.category))).toEqual(
      new Set(['valid', 'repairable', 'ambiguous'])
    );
    const ids = new Set(cases.map((c) => c.id));
    for (const id of [
      'missing_comma_spaced',
      'missing_comma_unspaced',
      'trailing_comma_object',
      'trailing_comma_array',
      'empty_array_comma',
      'raw_newline_in_string',
      'backslash_newline',
      'valid_escaped_quotes_backslashes',
      'missing_comma_nested_object',
      'missing_comma_nested_arrays',
      'inner_quotes_unescaped',
    ]) {
      expect(ids).toContain(id);
    }
  });

  it('server accepted every fixture whose JSON it can delimit', () => {
    for (const c of cases) {
      for (const call of c.server_calls) expect(call.kwargs).toEqual(expect.any(Object));
    }
  });
});

describe('parseToolCalls vs. server kwargs', () => {
  it.each(cases.map((c) => [c.id, c] as const))('%s', (_id, c) => {
    const parsed = parseToolCalls(c.text)
      .filter((call) => call.kwargs)
      .map((call) => call.kwargs);
    expect(parsed).toEqual(expectedWebuiKwargs(c));
  });

  it('never decodes a call differently from the server', () => {
    for (const c of cases) {
      const serverKwargs = c.server_calls.map((call) => call.kwargs);
      for (const kwargs of parseToolCalls(c.text).flatMap((call) =>
        call.kwargs ? [call.kwargs] : []
      )) {
        expect(serverKwargs).toContainEqual(kwargs);
      }
    }
  });

  it('keeps the JSON extent the server used for every call it parsed', () => {
    for (const c of cases) {
      if (c.server_calls.length === 0) continue;
      const calls = nativeToolCalls(c.text);
      expect(calls).toHaveLength(c.server_calls.length);
      expect(calls[0].json).toBe(c.json);
      expect(calls.every((call) => call.complete)).toBe(true);
    }
  });

  it('treats JSON the server sees as still streaming as incomplete, too', () => {
    const incomplete = cases.filter((c) => c.server_calls.length === 0);
    expect(incomplete.length).toBeGreaterThan(0);
    for (const c of incomplete) {
      expect(nativeToolCalls(c.text).some((call) => !call.complete)).toBe(true);
      expect(parseToolCalls(c.text)).toEqual([]);
    }
  });
});

describe('historical rendering vs. server kwargs', () => {
  it.each(cases.map((c) => [c.id, c] as const))('%s', async (_id, c) => {
    const div = await renderHistory(c.text);
    expect(previews.map((toolUse) => toolUse.kwargs)).toEqual(expectedWebuiKwargs(c));
    if (!decodesFirstCall(c)) {
      // Anything we do not decode keeps its exact raw argument text: nothing
      // dropped, nothing invented (e.g. no extra array elements).
      expect(div.textContent).toContain(c.json);
    }
  });

  it('keeps raw text for ambiguous inputs, with no invented elements', async () => {
    for (const c of cases.filter((x) => x.category === 'ambiguous' && !decodesFirstCall(x))) {
      const div = await renderHistory(c.text);
      expect(div.textContent).toContain(c.json);
      expect(previews.some((toolUse) => toolUse.kwargs && 'items' in toolUse.kwargs)).toBe(false);
    }
  });
});
