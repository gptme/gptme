import { buildStepRoles, groupMemberIndices } from '../stepGrouping';
import type { Message } from '@/types/conversation';

function msg(role: Message['role'], content = ''): Message {
  return { role, content };
}

describe('buildStepRoles', () => {
  const neverHidden = () => false;

  it('keeps mixed native and fenced steps in source order and ignores payload examples', () => {
    const content =
      '@shell(call_1): {"command":"first"}\n```save next.py\nsecond\n```\n@save(call_2): {"path":"last.py","content":"```shell\\necho example\\n```"}';
    const roles = buildStepRoles(
      [
        msg('user', 'go'),
        msg('assistant', content),
        msg('system', 'saved'),
        msg('assistant', 'done'),
      ],
      neverHidden
    );
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.steps?.map((step) => step.tool)).toEqual(['shell', 'save', 'save']);
    }
  });

  it('groups MCP names with slashes the backend preserves', () => {
    const content = '@docs/team.search(call_1): {"query":"hello"}';
    const roles = buildStepRoles(
      [msg('user', 'go'), msg('assistant', content), msg('system', 'ok'), msg('assistant', 'done')],
      neverHidden
    );
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.steps).toEqual([
        {
          tool: 'docs/team.search',
          arg: 'hello',
          snippet: '{"query":"hello"}',
        },
      ]);
    }
  });

  it('summarizes a bare plugin tool name matched by a following tool-result call_id', () => {
    const content = '@feedback-extra(call_plugin_1): {"rating":5}';
    const roles = buildStepRoles(
      [
        msg('user', 'go'),
        msg('assistant', content),
        { role: 'system', content: 'recorded', call_id: 'call_plugin_1' },
        msg('assistant', 'done'),
      ],
      neverHidden
    );
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.steps?.map((step) => step.tool)).toEqual(['feedback-extra']);
    }
  });

  it('keeps native MCP payloads whose kwargs are only url/input', () => {
    const content = '@goldfish.navigate(call_1): {"url":"https://gptme.org"}';
    const roles = buildStepRoles(
      [msg('user', 'go'), msg('assistant', content), msg('system', 'ok'), msg('assistant', 'done')],
      neverHidden
    );
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.steps).toEqual([
        {
          tool: 'goldfish.navigate',
          arg: 'https://gptme.org',
          snippet: '{"url":"https://gptme.org"}',
        },
      ]);
    }
  });

  it('returns empty map for no messages', () => {
    expect(buildStepRoles([], neverHidden).size).toBe(0);
  });

  it('returns empty map for simple user-assistant exchange', () => {
    const messages = [msg('user', 'hi'), msg('assistant', 'hello')];
    expect(buildStepRoles(messages, neverHidden).size).toBe(0);
  });

  it('returns empty map when only an assistant response and no intermediates', () => {
    const messages = [msg('user', 'do something'), msg('assistant', 'done')];
    // 0 intermediate steps — no grouping needed
    expect(buildStepRoles(messages, neverHidden).size).toBe(0);
  });

  it('groups a single tool call (2 intermediate steps)', () => {
    const messages = [
      msg('user', 'do something'), // 0
      msg('assistant', 'using tool'), // 1 - step
      msg('system', 'saved file'), // 2 - step
      msg('assistant', 'done'), // 3 - response
    ];
    const roles = buildStepRoles(messages, neverHidden);
    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(2)?.type).toBe('tool-result'); // system msg with recognised tool output
    expect(roles.get(3)?.type).toBe('response');
  });

  it('groups multiple tool calls (4 intermediate steps) between user messages', () => {
    const messages = [
      msg('user', 'fix the bug'), // 0
      msg('assistant', 'looking at code'), // 1 - step
      msg('system', 'saved file.py'), // 2 - step
      msg('assistant', 'running tests'), // 3 - step
      msg('system', 'All tests passed'), // 4 - step
      msg('assistant', 'Fixed the bug'), // 5 - response
      msg('user', 'thanks'), // 6
    ];

    const roles = buildStepRoles(messages, neverHidden);

    // Index 1 should be group-start
    const start = roles.get(1);
    expect(start).toBeDefined();
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.count).toBe(2); // 2 tool calls (system messages at indices 2, 4)
      expect(start.tools).toContain('save');
    }

    // Index 2: system msg with 'saved' content → tool-result; indices 3, 4: assistant/non-tool-output → grouped
    expect(roles.get(2)?.type).toBe('tool-result');
    expect(roles.get(3)?.type).toBe('grouped');
    expect(roles.get(4)?.type).toBe('grouped');

    // Index 5 (last assistant) should be response
    expect(roles.get(5)?.type).toBe('response');
  });

  it('detects tool names from system messages', () => {
    const messages = [
      msg('user', 'do work'),
      msg('assistant', 'step 1'),
      msg('system', 'saved file.py'),
      msg('system', 'Patch applied successfully'),
      msg('system', '$ echo hello\nhello'),
      msg('assistant', 'done'),
    ];

    const roles = buildStepRoles(messages, neverHidden);
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.tools).toContain('save');
      expect(start.tools).toContain('patch');
      expect(start.tools).toContain('shell');
    }
  });

  it('skips hidden messages and groups remaining visible steps', () => {
    const messages = [
      msg('user', 'do work'), // 0
      msg('assistant', 'step 1'), // 1
      msg('system', 'hidden'), // 2 - hidden
      msg('system', 'saved'), // 3
      msg('assistant', 'done'), // 4
    ];

    const isHidden = (idx: number) => idx === 2;
    const roles = buildStepRoles(messages, isHidden);
    // 2 visible intermediate steps (1, 3) — meets threshold
    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(3)?.type).toBe('tool-result'); // system msg 'saved' → tool-result
    expect(roles.get(4)?.type).toBe('response');
  });

  it('collapses single pre-response system hook (agent_awareness / lessons injection)', () => {
    // Core issue scenario: a hook fires after the user message and emits a system
    // message before the assistant reply. It's noise — collapse it.
    const messages = [
      msg('user', 'write a fibonacci function'), // 0
      msg('system', '# Relevant Lessons\n## Testing Patterns'), // 1 - pre-hook (visible)
      msg('assistant', 'Here is a fibonacci function...'), // 2 - response
    ];

    const roles = buildStepRoles(messages, neverHidden);
    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(2)?.type).toBe('response');
  });

  it('groups a single visible intermediate system step when assistant step is hidden', () => {
    const messages = [
      msg('user', 'do work'), // 0
      msg('assistant', 'step 1'), // 1 - hidden
      msg('system', 'saved'), // 2 - visible system step
      msg('assistant', 'done'), // 3 - response
    ];

    const isHidden = (idx: number) => idx === 1;
    const roles = buildStepRoles(messages, isHidden);
    // 1 visible intermediate system message — collapsed as a step group
    expect(roles.get(2)?.type).toBe('group-start');
    expect(roles.get(3)?.type).toBe('response');
  });

  it('does not group when single intermediate step is an assistant message', () => {
    // A lone intermediate assistant message should stay visible (it is real content)
    const messages = [
      msg('user', 'what is X?'), // 0
      msg('assistant', 'thinking...'), // 1 - intermediate assistant
      msg('assistant', 'X is Y'), // 2 - response
    ];

    const roles = buildStepRoles(messages, neverHidden);
    // Single intermediate assistant — not a hook, do not collapse
    expect(roles.size).toBe(0);
  });

  it('handles multiple user turns independently', () => {
    const messages = [
      msg('user', 'first'), // 0
      msg('assistant', 'a'), // 1
      msg('system', 'b'), // 2
      msg('system', 'c'), // 3
      msg('assistant', 'd'), // 4 - response
      msg('user', 'second'), // 5
      msg('assistant', 'e'), // 6
      msg('assistant', 'f'), // 7 - response (only 1 step before, no group)
    ];

    const roles = buildStepRoles(messages, neverHidden);
    // First turn: 3 steps (1, 2, 3), response at 4
    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(2)?.type).toBe('grouped');
    expect(roles.get(3)?.type).toBe('grouped');
    expect(roles.get(4)?.type).toBe('response');

    // Second turn: only 1 intermediate assistant step — not a system/hook, no grouping
    expect(roles.has(6)).toBe(false);
    expect(roles.has(7)).toBe(false);
  });

  it('handles no assistant response (all system messages)', () => {
    const messages = [
      msg('user', 'run tests'),
      msg('system', 'output 1'),
      msg('system', 'output 2'),
      msg('system', 'output 3'),
      msg('user', 'ok'),
    ];

    const roles = buildStepRoles(messages, neverHidden);
    // 3 steps, no response — all should be grouped
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.count).toBe(3);
    }
    expect(roles.get(2)?.type).toBe('grouped');
    expect(roles.get(3)?.type).toBe('grouped');
  });

  it('response shown when followed by system post-hooks (walking-sad-alien case)', () => {
    // Real scenario: assistant responds, then system adds "Relevant Lessons" etc.
    // The assistant message must NOT be collapsed — it's the actual response.
    const messages = [
      msg('system', 'You are gptme...'), // 0 (hidden initial)
      msg('system', 'Agent Instructions'), // 1 (hidden initial)
      msg('system', 'Selected files'), // 2 (hidden initial)
      msg('system', 'workspace-agents-warning'), // 3
      msg('system', '<budget:token_budget>'), // 4 (hidden)
      msg('user', 'write a fibonacci function'), // 5
      msg('system', '# Relevant Lessons'), // 6 (hidden)
      msg('assistant', 'Here is a fibonacci function:\n```python\ndef fib(n)...```'), // 7 - response
      msg('system', 'Executed code block.\nfib(10) = 55'), // 8
      msg('system', '# Relevant Lessons\n## Git Workflow'), // 9
    ];

    // System messages 0-4, 6 are hidden (initial system or hide flag)
    const isHidden = (idx: number) => idx <= 4 || idx === 6;
    const roles = buildStepRoles(messages, isHidden);

    // Response must be visible, not collapsed
    expect(roles.get(7)?.type).toBe('response');
    // The system messages after it are steps
    expect(roles.get(8)?.type).not.toBe('response');
    expect(roles.get(9)?.type).not.toBe('response');
  });

  it('uses stable group IDs based on message index', () => {
    const messages = [
      msg('user', 'first'), // 0
      msg('assistant', 'a'), // 1
      msg('system', 'b'), // 2
      msg('assistant', 'done'), // 3
      msg('user', 'second'), // 4
      msg('assistant', 'c'), // 5
      msg('system', 'd'), // 6
      msg('assistant', 'done'), // 7
    ];

    const roles = buildStepRoles(messages, neverHidden);
    // Group IDs should be the message index of the first step, not a counter
    const start1 = roles.get(1);
    const start2 = roles.get(5);
    expect(start1?.type).toBe('group-start');
    expect(start2?.type).toBe('group-start');
    if (start1?.type === 'group-start' && start2?.type === 'group-start') {
      expect(start1.groupId).toBe(1); // first step's index
      expect(start2.groupId).toBe(5); // first step's index
      expect(start1.groupId).not.toBe(start2.groupId);
    }
  });

  it('counts tool-call steps (system messages) not raw messages', () => {
    const messages = [
      msg('user', 'do work'), // 0
      msg('assistant', 'thinking'), // 1
      msg('assistant', 'running tool'), // 2
      msg('system', 'tool output'), // 3
      msg('assistant', 'running another'), // 4
      msg('system', 'more output'), // 5
      msg('assistant', 'done'), // 6
    ];

    const roles = buildStepRoles(messages, neverHidden);
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      // 2 system messages = 2 tool-call steps, not 5 raw intermediate messages
      expect(start.count).toBe(2);
    }
  });

  it('last turn without next user message still shows response', () => {
    // Common case: conversation ends mid-turn (no trailing user message)
    const messages = [
      msg('user', 'help me'), // 0
      msg('assistant', 'running tool'), // 1
      msg('system', 'output'), // 2
      msg('assistant', 'Here is the answer'), // 3 - response (last in conversation)
    ];

    const roles = buildStepRoles(messages, neverHidden);
    expect(roles.get(3)?.type).toBe('response');
    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(2)?.type).toBe('grouped');
  });

  it('keeps assistant response visible when a post-hook system message is collapsed', () => {
    // The assistant response (with a runnable fence as a *suggestion*) must stay visible;
    // the trailing system message (hook/context) is collapsed into a 1-step group.
    const messages = [
      msg('user', 'how do I init a git repo?'), // 0
      msg('assistant', 'Run:\n\n```shell\ngit init\n```\n\nThen add a README.'), // 1 - response
      msg('system', '# Relevant Lessons\n## Git Workflow'), // 2 - post-hook, collapsed
    ];

    const roles = buildStepRoles(messages, neverHidden);
    // Response is still the assistant message at index 1 — NOT collapsed
    expect(roles.get(1)?.type).toBe('response');
    // The trailing system hook becomes a collapsed 1-step group
    expect(roles.get(2)?.type).toBe('group-start');
  });

  it('keeps assistant tool-use messages collapsed when later tool output follows', () => {
    // Regression test for the demo conversation: assistant messages can include prose
    // plus runnable tool blocks. Those are still intermediate steps, not the response.
    const messages = [
      msg('user', 'show me how you can help with Python'), // 0
      msg('assistant', 'First, let\'s create a file:\n\n```save hello.py\nprint("hi")\n```'), // 1
      msg('system', 'Saved to hello.py'), // 2
      msg('assistant', "Now let's run it:\n\n```shell\npython hello.py\n```"), // 3
      msg('system', '```stdout\nhi\n```'), // 4
      msg('assistant', 'We can also use Python interactively:\n\n```ipython\nprint(2 + 2)\n```'), // 5
      msg('system', '```stdout\n4\n```'), // 6
      msg('user', 'thanks'), // 7
    ];

    const roles = buildStepRoles(messages, neverHidden);

    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(2)?.type).toBe('tool-result'); // 'Saved to hello.py' → tool-result
    expect(roles.get(3)?.type).toBe('grouped'); // assistant step → grouped
    expect(roles.get(4)?.type).toBe('tool-result'); // '```stdout' → tool-result
    expect(roles.get(5)?.type).toBe('grouped'); // assistant step → grouped
    expect(roles.get(6)?.type).toBe('tool-result'); // '```stdout' → tool-result
    expect(Array.from(roles.values()).some((role) => role.type === 'response')).toBe(false);
  });

  it('ignores non-tool fenced codeblocks when building step summaries', () => {
    const messages = [
      msg('user', 'save this example'), // 0
      msg(
        'assistant',
        'Example first:\n\n```typescript\nconsole.log("demo");\n```\n\nThen save it:\n\n```save hello.ts\nconsole.log("hi");\n```'
      ), // 1
      msg('system', 'Saved to hello.ts'), // 2
      msg('assistant', 'Done'), // 3
    ];

    const roles = buildStepRoles(messages, neverHidden);
    const start = roles.get(1);
    expect(start?.type).toBe('group-start');
    if (start?.type === 'group-start') {
      expect(start.steps).toEqual([
        {
          tool: 'save',
          arg: 'hello.ts',
          snippet: 'console.log("hi");',
        },
      ]);
    }
  });

  describe('logOffset', () => {
    // These tests verify Slice 1 of windowed pagination:
    // buildStepRoles emits absolute indices (logOffset + localIndex) so that
    // edit/delete/rerun targeting the correct server-side message position.

    it('defaults to logOffset=0, producing local indices (backward-compat)', () => {
      const messages = [
        msg('user', 'do something'), // local 0
        msg('assistant', 'using tool'), // local 1 - step
        msg('system', 'saved file'), // local 2 - step
        msg('assistant', 'done'), // local 3 - response
      ];
      const roles = buildStepRoles(messages, neverHidden);
      // With logOffset=0, absolute == local
      expect(roles.get(1)?.type).toBe('group-start');
      expect(roles.get(2)?.type).toBe('tool-result'); // 'saved file' → tool-result
      expect(roles.get(3)?.type).toBe('response');
      // Local indices 0..3 should NOT appear under different keys
      expect(roles.has(0)).toBe(false);
    });

    it('offsets all map keys by logOffset', () => {
      const messages = [
        msg('user', 'do something'), // local 0, absolute 150
        msg('assistant', 'using tool'), // local 1, absolute 151 - step
        msg('system', 'saved file'), // local 2, absolute 152 - step
        msg('assistant', 'done'), // local 3, absolute 153 - response
      ];
      const logOffset = 150;
      const roles = buildStepRoles(messages, neverHidden, logOffset);

      // Local indices must NOT appear as keys
      expect(roles.has(1)).toBe(false);
      expect(roles.has(2)).toBe(false);
      expect(roles.has(3)).toBe(false);

      // Absolute indices must be present
      expect(roles.get(151)?.type).toBe('group-start');
      expect(roles.get(152)?.type).toBe('tool-result'); // 'saved file' → tool-result
      expect(roles.get(153)?.type).toBe('response');
    });

    it('uses absolute index as groupId for stable expansion tracking', () => {
      const messages = [
        msg('user', 'do something'), // local 0, absolute 50
        msg('assistant', 'using tool'), // local 1, absolute 51 - step
        msg('system', 'saved file'), // local 2, absolute 52 - step
        msg('assistant', 'done'), // local 3, absolute 53 - response
      ];
      const roles = buildStepRoles(messages, neverHidden, 50);

      const start = roles.get(51);
      expect(start?.type).toBe('group-start');
      if (start?.type === 'group-start') {
        // groupId = absolute index of first step (51)
        expect(start.groupId).toBe(51);
      }

      const grouped = roles.get(52);
      expect(grouped?.type).toBe('tool-result'); // 'saved file' → tool-result
      if (grouped?.type === 'tool-result') {
        // tool-result also references the same absolute groupId
        expect(grouped.groupId).toBe(51);
      }
    });

    it('isHidden receives local indices regardless of logOffset', () => {
      // isHidden must still work with local array indices (0-based in messages[])
      const hiddenLocalIdx = new Set([1]); // hide local index 1
      const isHidden = (idx: number) => hiddenLocalIdx.has(idx);

      const messages = [
        msg('user', 'do something'), // local 0, absolute 100
        msg('assistant', 'using tool'), // local 1 — HIDDEN, absolute 101
        msg('system', 'saved file'), // local 2, absolute 102 - step
        msg('assistant', 'step 2'), // local 3, absolute 103 - step
        msg('assistant', 'done'), // local 4, absolute 104 - response
      ];
      const roles = buildStepRoles(messages, isHidden, 100);

      // With local idx 1 hidden, only 2 visible intermediate steps remain
      // (local 2 and 3), so grouping triggers — group-start at absolute 102
      expect(roles.get(102)?.type).toBe('group-start');
      expect(roles.get(103)?.type).toBe('grouped');
      expect(roles.get(104)?.type).toBe('response');
      // The hidden message at absolute 101 should not appear in the map
      expect(roles.has(101)).toBe(false);
    });

    it('marks isToolOutput when the first step is a bare tool output (absolute-keyed)', () => {
      // Regression for the "first tool-result loses its indent" fix: a turn that
      // begins with a tool-result system message (no leading assistant step) must
      // flag the group-start so the expanded view indents it like the other
      // tool-result rows. The flag is computed from the LOCAL index (firstIdx),
      // so it must still resolve correctly under a nonzero logOffset.
      const messages = [
        msg('user', 'continue'), // local 0, absolute 200
        msg('system', '```stdout\nhi\n```'), // local 1, absolute 201 — first step
        msg('assistant', 'running another tool'), // local 2, absolute 202 - step
        msg('system', 'Saved to file.py'), // local 3, absolute 203 - step
        msg('assistant', 'done'), // local 4, absolute 204 - response
      ];
      const roles = buildStepRoles(messages, neverHidden, 200);

      const start = roles.get(201);
      expect(start?.type).toBe('group-start');
      if (start?.type === 'group-start') {
        expect(start.isToolOutput).toBe(true);
        expect(start.groupId).toBe(201);
      }
      expect(roles.get(202)?.type).toBe('grouped');
      expect(roles.get(203)?.type).toBe('tool-result');
      expect(roles.get(204)?.type).toBe('response');
    });

    it('does not set isToolOutput when the first step is an assistant message', () => {
      const messages = [
        msg('user', 'continue'), // local 0, absolute 300
        msg('assistant', 'using tool'), // local 1, absolute 301 — first step
        msg('system', 'saved file'), // local 2, absolute 302 - step
        msg('assistant', 'done'), // local 3, absolute 303 - response
      ];
      const roles = buildStepRoles(messages, neverHidden, 300);

      const start = roles.get(301);
      expect(start?.type).toBe('group-start');
      if (start?.type === 'group-start') {
        expect(start.isToolOutput).toBeUndefined();
      }
    });
  });
});

describe('groupMemberIndices', () => {
  it('maps each group to its hidden absolute message indices, excluding the response', () => {
    const roles = buildStepRoles(
      [
        msg('user', 'go'),
        msg('assistant', '```shell\nls\n```'),
        msg('system', 'Ran command: `ls`\n```stdout\na\n```'),
        msg('assistant', '```save a.py\nx\n```'),
        msg('system', 'Saved to a.py'),
        msg('assistant', 'done'),
      ],
      () => false,
      10
    );
    expect(groupMemberIndices(roles)).toEqual({ 11: [11, 12, 13, 14] });
    expect(roles.get(11)).toMatchObject({ responseIndex: 15 });
  });

  it('accepts the plain-record form stored in the step-roles observable', () => {
    const roles = buildStepRoles(
      [msg('user', 'go'), msg('assistant', 'a'), msg('system', 'Saved x'), msg('assistant', 'b')],
      () => false
    );
    const record = Object.fromEntries(roles);
    expect(groupMemberIndices(record)).toEqual(groupMemberIndices(roles));
  });

  it('accepts iterators as declared by its iterable input type', () => {
    const roles = buildStepRoles(
      [msg('user', 'go'), msg('assistant', 'a'), msg('system', 'Saved x'), msg('assistant', 'b')],
      () => false
    );
    expect(groupMemberIndices(roles.entries())).toEqual({ 1: [1, 2] });
  });
});

describe('a request error that ends the turn', () => {
  const refusal = msg('system', 'Error: Payment required — no credits left.');
  const call: Message = { ...msg('assistant', '@shell(c1): {"command":"make"}') };
  const result: Message = {
    ...msg('system', 'Ran command: `make`'),
    call_id: 'c1',
    metadata: { tool_call: 0 },
  };
  const build = (messages: Message[]) => buildStepRoles(messages, () => false);

  it('stays visible below the steps that ran before it', () => {
    const roles = build([msg('user', 'go'), call, result, call, result, refusal]);
    expect(roles.get(1)).toMatchObject({ type: 'group-start', count: 2 });
    expect(roles.get(4)).toMatchObject({ type: 'tool-result' });
    expect(roles.has(5)).toBe(false);
  });

  it('keeps every error of retries that failed too', () => {
    const roles = build([msg('user', 'go'), call, result, refusal, refusal]);
    expect(roles.has(3)).toBe(false);
    expect(roles.has(4)).toBe(false);
  });

  it('is a step again once a retry went on', () => {
    const roles = build([msg('user', 'go'), call, result, refusal, msg('assistant', 'done')]);
    expect(roles.get(3)).toMatchObject({ groupId: 1 });
    expect(roles.get(4)).toEqual({ type: 'response' });
  });

  it("does not take a tool's own error for it", () => {
    for (const toolError of [
      { ...msg('system', 'Error: no such file'), call_id: 'c1' },
      { ...msg('system', 'Error: no such file'), metadata: { tool_call: 0 } },
    ] as Message[]) {
      const roles = build([msg('user', 'go'), call, toolError]);
      expect(roles.get(2)).toMatchObject({ type: 'tool-result', groupId: 1 });
    }
  });

  it('leaves an unmarked error a step when the last reply has no marked result', () => {
    // Older servers did not mark results, so this can be the tool's own error, also for a
    // tool the web UI does not know.
    const failed = msg('system', 'Error: exit 2');
    for (const block of ['```shell\nmake\n```', '```mytool\nx\n```']) {
      const fenced = msg('assistant', block);
      const roles = build([msg('user', 'go'), fenced, failed]);
      expect(roles.get(2)).toMatchObject({ groupId: 1 });

      // An earlier reply's mark says nothing about the last reply's results.
      const upgraded = build([msg('user', 'go'), call, result, fenced, failed]);
      expect(upgraded.get(4)).toMatchObject({ groupId: 1 });
    }
  });

  it('is not hidden by a call without a result or a hook message, once results say whose they are', () => {
    const fenced = msg('assistant', '```shell\nmake\n```\n```shell\nmake test\n```');
    const stamped = (content: string): Message => ({
      ...msg('system', content),
      metadata: { tool_call: 0 },
    });
    // Two calls, but the first one failed and the second never ran.
    const stopped = build([msg('user', 'go'), fenced, stamped('Error: exit 2'), refusal]);
    expect(stopped.get(2)).toMatchObject({ type: 'tool-result', groupId: 1 });
    expect(stopped.has(3)).toBe(false);

    const hook = msg('system', '# Relevant Lessons');
    const roles = build([msg('user', 'go'), fenced, hook, stamped('Error: exit 2')]);
    expect(roles.has(3)).toBe(true);
  });

  it('leaves the text of a reply that broke off in view, and the error below it', () => {
    const half = msg('assistant', 'Once upon a time [INTERRUPTED]');
    expect(build([msg('user', 'a story'), half, refusal]).size).toBe(0);
  });

  it('leaves an error right after the prompt to the prompt', () => {
    const roles = build([msg('user', 'go'), refusal]);
    expect(roles.get(1)).toMatchObject({ type: 'group-start', count: 1 });
  });
});

describe('a command that a restart ended', () => {
  const call = msg('assistant', '@shell(call_a): {"command":"make"}');
  const ended: Message = {
    ...msg(
      'system',
      'Tool call interrupted before it returned a result: the process that made it has ended.'
    ),
    call_id: 'call_a',
  };

  it('stays visible after its call, and earlier steps are still folded', () => {
    expect(buildStepRoles([msg('user', 'go'), call, ended], () => false).size).toBe(0);
    const done = { ...msg('system', 'Ran command: `ls`'), call_id: 'call_0' };
    const roles = buildStepRoles(
      [msg('user', 'go'), msg('assistant', '@shell(call_0): {"command":"ls"}'), done, call, ended],
      () => false
    );
    expect(roles.get(1)?.type).toBe('group-start');
    expect(roles.get(3)?.type).toBe('response');
    expect(roles.has(4)).toBe(false);
  });

  it('stays visible for a background job, whose call was answered', () => {
    const started = {
      ...msg('system', 'Started background job **#1**: `make`'),
      call_id: 'call_a',
    };
    const waiting = msg('assistant', 'I will wait for it.');
    const lost = msg(
      'system',
      'The gptme server restarted before it could report background shell job #1: `make`'
    );
    const roles = buildStepRoles([msg('user', 'go'), call, started, waiting, lost], () => false);
    expect(roles.get(3)?.type).toBe('response');
    expect(roles.has(4)).toBe(false);
  });

  it('is a step like any other once the work went on', () => {
    const roles = buildStepRoles(
      [msg('user', 'go'), call, ended, msg('assistant', 'Trying again worked.')],
      () => false
    );
    expect(roles.get(2)).toMatchObject({ groupId: 1 });
  });
});

describe('the answer to a slash command', () => {
  it('stays visible after the reply instead of being folded into steps', () => {
    const note: Message = {
      role: 'system',
      content: 'Output of `/tools`:',
      timestamp: '2026-01-01T00:00:02Z',
      metadata: { command_output: true },
    };
    const messages: Message[] = [
      { role: 'user', content: 'hello', timestamp: '2026-01-01T00:00:00Z' },
      { role: 'assistant', content: 'hi', timestamp: '2026-01-01T00:00:01Z' },
      note,
      { ...note, content: 'Output of `/tokens`:' },
    ];
    expect(buildStepRoles(messages, () => false).size).toBe(0);
  });
});
