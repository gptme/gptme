import { observable } from '@legendapp/state';
import type { Message } from '@/types/conversation';
import type { ExecutingTool, PendingElicitation } from '@/stores/conversations';

// Minimal ConversationState observable for component tests.
export function makeConversationState() {
  return observable({
    loadError: null as string | null,
    data: {
      log: [] as Message[],
      logdir: 'demo/test',
      name: 'Test',
      id: 'demo/test',
      logfile: 'demo/test',
      branches: {},
      workspace: '/demo',
      agent: {},
    },
    connectionStatus: 'connected',
    reconnectAttempt: null,
    reconnectMaxAttempts: null,
    reconnectRetryInMs: null,
    reconnectRetryStartedAt: null,
    connectionError: null as string | null,
    hasMoreBefore: false,
    isConnected: true,
    isGenerating: false,
    pendingTool: null,
    pendingElicitation: null as PendingElicitation | null,
    executingTool: null as ExecutingTool | null,
    lastCompletedTool: null,
    showInitialSystem: false,
    chatConfig: null,
    needsInitialStep: false,
    currentBranch: 'main',
    logRevision: 0,
    logOffset: 0,
    isWindowHydrated: true,
    lastMessage: undefined,
    maxTokens: undefined,
    temperature: undefined,
    topP: undefined,
  });
}
