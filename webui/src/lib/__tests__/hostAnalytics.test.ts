import {
  HOST_ANALYTICS_EVENT,
  emitHostAnalytics,
  emitHostAnalyticsOnce,
  emitToolConfirmationResolved,
  emitUserMessageSent,
  type HostAnalyticsDetail,
} from '../hostAnalytics';

describe('hostAnalytics', () => {
  let received: HostAnalyticsDetail[];
  const listener = (event: Event) => {
    received.push((event as CustomEvent<HostAnalyticsDetail>).detail);
  };

  beforeEach(() => {
    received = [];
    window.addEventListener(HOST_ANALYTICS_EVENT, listener);
  });

  afterEach(() => {
    window.removeEventListener(HOST_ANALYTICS_EVENT, listener);
    jest.restoreAllMocks();
  });

  it('dispatches a window CustomEvent with the event name and properties', () => {
    emitHostAnalytics('some_event', { a: 1, b: 'x', c: true, d: undefined });
    expect(HOST_ANALYTICS_EVENT).toBe('gptme:analytics');
    expect(received).toEqual([
      { event: 'some_event', properties: { a: 1, b: 'x', c: true, d: undefined } },
    ]);
  });

  it('is a no-op without a listener', () => {
    window.removeEventListener(HOST_ANALYTICS_EVENT, listener);
    expect(() => emitHostAnalytics('some_event', {})).not.toThrow();
    expect(received).toEqual([]);
  });

  it('never throws, even if dispatching fails', () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    jest.spyOn(window, 'dispatchEvent').mockImplementation(() => {
      throw new Error('host listener exploded');
    });
    expect(() => emitHostAnalytics('some_event', {})).not.toThrow();
    expect(warn).toHaveBeenCalled();
  });

  it('emits a keyed event only once', () => {
    expect(emitHostAnalyticsOnce('once:1', 'e', { n: 1 })).toBe(true);
    expect(emitHostAnalyticsOnce('once:1', 'e', { n: 2 })).toBe(false);
    expect(emitHostAnalyticsOnce('once:2', 'e', { n: 3 })).toBe(true);
    expect(received.map((r) => r.properties.n)).toEqual([1, 3]);
  });

  it('forgets the oldest keys past its bound', () => {
    emitHostAnalyticsOnce('bound:first', 'e', {});
    for (let i = 0; i < 1000; i++) emitHostAnalyticsOnce(`bound:${i}`, 'e', {});
    received = [];
    expect(emitHostAnalyticsOnce('bound:first', 'e', {})).toBe(true);
    expect(emitHostAnalyticsOnce('bound:999', 'e', {})).toBe(false);
  });

  it('reports a tool approval once per tool call, without tool content', () => {
    const report = () =>
      emitToolConfirmationResolved({
        conversationId: 'conv-a',
        toolId: 'tool-1',
        tool: 'shell',
        decision: 'accept_once',
        approvalSource: 'prompt',
      });
    report();
    report();
    expect(received).toEqual([
      {
        event: 'tool_confirmation_resolved',
        properties: {
          conversation_id: 'conv-a',
          tool: 'shell',
          decision: 'accept_once',
          approval_source: 'prompt',
        },
      },
    ]);
  });

  it('reports a sent user message with metadata only', () => {
    emitUserMessageSent({
      conversationId: 'conv-b',
      hasFiles: true,
      newConversation: false,
      source: 'queue',
    });
    expect(received).toEqual([
      {
        event: 'user_message_sent',
        properties: {
          conversation_id: 'conv-b',
          has_files: true,
          new_conversation: false,
          source: 'queue',
        },
      },
    ]);
  });
});
