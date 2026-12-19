import type { Message } from '@/types/conversation';
import { buildConversationSummary, latestRun } from '../conversationSummary';

const user = (content: string): Message => ({ role: 'user', content });
const assistant = (content: string): Message => ({ role: 'assistant', content });
const result = (content: string, tool = 'ipython'): Message => ({
  role: 'system',
  content,
  metadata: { tool },
});
const ipython = (code: string) => `Running it.\n\n\`\`\`ipython\n${code}\n\`\`\``;
const completion = (agentId: string, status: string): Message => ({
  role: 'system',
  content: `Subagent '${agentId}' finished`,
  metadata: { subagent_completion: { agent_id: agentId, status } },
});

describe('buildConversationSummary', () => {
  it('returns empty groups for a chat with no tools', () => {
    const summary = buildConversationSummary([user('hi'), assistant('hello')]);
    expect(summary).toEqual({ subagents: [], sources: [], providers: [] });
  });

  it('keeps two runs of the same subagent together, in order, with their statuses', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(ipython('subagent("research", "look into X")')),
      result('Subagent started'),
      completion('research', 'failure'),
      assistant(ipython('subagent(agent_id="research", prompt="try again")')),
      result('Subagent started'),
      completion('research', 'success'),
      assistant('done'),
    ]);

    expect(summary.subagents).toHaveLength(1);
    const [agent] = summary.subagents;
    expect(agent.agentId).toBe('research');
    expect(agent.runs).toEqual([
      { status: 'failure', spawnIndex: 1, completionIndex: 3 },
      { status: 'success', spawnIndex: 4, completionIndex: 6 },
    ]);
    expect(latestRun(agent).status).toBe('success');
  });

  it('reports a spawn with no completion notice as started, not done', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(ipython('subagent("fib", "compute fib 13")\nsubagent_wait("fib")')),
      result('Subagent started'),
    ]);
    expect(summary.subagents.map((a) => [a.agentId, latestRun(a).status])).toEqual([
      ['fib', 'started'],
    ]);
  });

  it('does not count subagent helper calls, method calls or unexecuted spawns', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(ipython('subagent_wait("a")\nsubagent_status("b")\nobj.subagent("c")')),
      result('ok'),
      // Written but never executed: no result follows before the next user turn.
      assistant(ipython('subagent("never-ran", "x")')),
    ]);
    expect(summary.subagents).toEqual([]);
  });

  it('uses completion metadata, not notice text, and keeps out-of-window completions', () => {
    const summary = buildConversationSummary(
      [
        { role: 'system', content: "✅ Subagent 'fake' completed: text only" },
        completion('earlier', 'timeout'),
      ],
      40
    );
    expect(summary.subagents).toEqual([
      {
        agentId: 'earlier',
        runs: [{ status: 'timeout', spawnIndex: null, completionIndex: 41 }],
        lastIndex: 41,
      },
    ]);
  });

  it('maps an unrecognised status to unknown', () => {
    const summary = buildConversationSummary([completion('x', 'something-new')]);
    expect(latestRun(summary.subagents[0]).status).toBe('unknown');
  });

  it('collects browser URLs and searches, deduplicated, most recent first', () => {
    const summary = buildConversationSummary(
      [
        user('research'),
        assistant(ipython('search("gptme agents")\nread_url("https://gptme.org/docs/")')),
        result('results'),
        assistant(ipython('re.search("not a source", s)\nread_url(url="https://gptme.org/docs/")')),
        result('page'),
        assistant('summary'),
      ],
      10
    );
    expect(summary.sources).toEqual([
      { kind: 'url', value: 'https://gptme.org/docs/', count: 2, lastIndex: 13 },
      { kind: 'search', value: 'gptme agents', count: 1, lastIndex: 11 },
    ]);
  });

  it('reads native ipython and function-style tool calls', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant('@browser.read_url(call_1): {"url": "https://example.com/a"}'),
      {
        role: 'system',
        content: 'page',
        call_id: 'call_1',
        metadata: { tool: 'browser.read_url' },
      },
      assistant('@subagent.subagent(call_2): {"agent_id": "native", "prompt": "x"}'),
      {
        role: 'system',
        content: 'started',
        call_id: 'call_2',
        metadata: { tool: 'subagent.subagent' },
      },
      assistant('@ipython(call_3): {"code": "search(\\"native query\\")"}'),
      { role: 'system', content: 'results', call_id: 'call_3', metadata: { tool: 'ipython' } },
      assistant('ok'),
    ]);
    expect(summary.sources.map((s) => s.value)).toEqual(['native query', 'https://example.com/a']);
    expect(summary.subagents.map((a) => a.agentId)).toEqual(['native']);
  });

  it('reads multi-line ipython blocks without counting the first line twice', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(ipython('x = 1\nsubagent("a", "p")\nread_url("https://a.example/")')),
      result('ok'),
      assistant(ipython('subagent("b", "p")\nprint(1)')),
      result('ok'),
    ]);
    expect(summary.subagents.map((a) => [a.agentId, a.runs.length])).toEqual([
      ['b', 1],
      ['a', 1],
    ]);
    expect(summary.sources.map((s) => s.count)).toEqual([1]);
  });

  it('lists searches whose query contains the other quote character', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(
        ipython(
          'search("what\'s new in python 3.14")\nsearch(\'"gptme agents" docs\')\nsearch(query="it\'s fine")'
        )
      ),
      result('ok'),
    ]);
    expect(summary.sources.map((s) => [s.kind, s.value]).sort()).toEqual(
      [
        ['search', "what's new in python 3.14"],
        ['search', '"gptme agents" docs'],
        ['search', "it's fine"],
      ].sort()
    );
  });

  it('ignores calls that only appear in comments or string literals', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(
        ipython(
          [
            '# read_url("https://commented.example")',
            '# subagent("ghost", "never spawned")',
            'print("search(\'in a string\')")',
            '"""',
            'read_url("https://docstring.example")',
            '"""',
            'read_url("https://real.example")  # trailing comment',
            'x = f"{search(\'in an f-string\')}"',
          ].join('\n')
        )
      ),
      result('ok'),
    ]);
    expect(summary.subagents).toEqual([]);
    expect(summary.sources.map((s) => s.value).sort()).toEqual([
      'https://real.example',
      'in an f-string',
    ]);
  });

  it('skips calls the user or policy denied', () => {
    const denied = (tool: string): Message => ({
      role: 'system',
      content: 'Execution denied',
      metadata: { tool, tool_status: 'denied' },
    });
    const summary = buildConversationSummary([
      user('go'),
      assistant(ipython('subagent("blocked", "x")\nread_url("https://blocked.example")')),
      denied('ipython'),
      assistant(ipython('read_url("https://ran.example")')),
      result('ok'),
    ]);
    expect(summary.subagents).toEqual([]);
    expect(summary.sources.map((s) => s.value)).toEqual(['https://ran.example']);
  });

  it('ignores literal text of f-strings but keeps their replacement fields', () => {
    const summary = buildConversationSummary([
      user('go'),
      assistant(
        ipython(
          [
            'print(f"Example: read_url(\'https://example.example\')")',
            "print(f\"{{read_url('https://escaped.example')}} {read_url('https://field.example')}\")",
          ].join('\n')
        )
      ),
      result('ok'),
    ]);
    expect(summary.sources.map((s) => s.value)).toEqual(['https://field.example']);
  });

  it('claims nothing from a failed cell that may have stopped early', () => {
    const failed = (tool: string): Message => ({
      role: 'system',
      content: 'RuntimeError: stop',
      metadata: { tool, tool_status: 'failed' },
    });
    const summary = buildConversationSummary([
      user('go'),
      assistant(
        ipython(
          'raise RuntimeError("stop")\nsubagent("late", "x")\nread_url("https://late.example")'
        )
      ),
      failed('ipython'),
      assistant(ipython('read_url("https://ran.example")')),
      result('ok'),
    ]);
    expect(summary.subagents).toEqual([]);
    expect(summary.sources.map((s) => s.value)).toEqual(['https://ran.example']);
  });

  describe('tool-declared sources', () => {
    const declared = (provider: string, label: string, read_only?: boolean): Message => ({
      role: 'system',
      content: 'raw personal record',
      metadata: { tool: `${provider}.x`, sources: [{ provider, label, read_only }] },
    });

    it('does not mistake generated user messages for the request', () => {
      const { providers } = buildConversationSummary(
        [
          user('How did I spend Monday?'),
          { ...user('{"mcp_servers": []}'), metadata: { context_only: true } },
          declared('activitywatch', 'Query events', true),
          { ...user('Write a checkpoint'), metadata: { compaction_checkpoint_view: 'v1' } },
          declared('activitywatch', 'List buckets', true),
          // the master view is marked with an empty string: presence is the signal
          { ...user('Write the master checkpoint'), metadata: { compaction_checkpoint_view: '' } },
          declared('activitywatch', 'Get settings', true),
        ],
        0
      );
      expect(providers[0].lookups.map((l) => l.requestedBy)).toEqual([
        'How did I spend Monday?',
        'How did I spend Monday?',
        'How did I spend Monday?',
      ]);
    });

    it('groups lookups by provider with the turn that asked, newest first', () => {
      const { providers } = buildConversationSummary(
        [
          user('How did I spend\nMonday?'),
          declared('activitywatch', 'Query events', true),
          declared('activitywatch', 'List buckets', true),
          declared('calendar', 'List events'),
          { ...user('Keep going'), metadata: { harness_nudge: true } },
          declared('activitywatch', 'Query events', true),
          user('And Tuesday?'),
          declared('activitywatch', 'Query events', true),
        ],
        10
      );
      expect(providers).toEqual([
        {
          provider: 'activitywatch',
          count: 4,
          lastIndex: 17,
          readOnly: true,
          lookups: [
            { label: 'Query events', count: 3, lastIndex: 17, requestedBy: 'And Tuesday?' },
            {
              label: 'List buckets',
              count: 1,
              lastIndex: 12,
              requestedBy: 'How did I spend Monday?',
            },
          ],
        },
        {
          provider: 'calendar',
          count: 1,
          lastIndex: 13,
          readOnly: false,
          lookups: [
            {
              label: 'List events',
              count: 1,
              lastIndex: 13,
              requestedBy: 'How did I spend Monday?',
            },
          ],
        },
      ]);
      expect(JSON.stringify(providers)).not.toContain('raw personal record');
    });

    it('does not attribute a lookup to a turn outside the loaded messages', () => {
      const { providers } = buildConversationSummary([declared('notes', 'Search', true)], 40);
      expect(providers[0].lookups[0]).toMatchObject({ lastIndex: 40, requestedBy: null });
    });
  });
});
