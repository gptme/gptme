import {
  conversations$,
  replaceLog,
  setCurrentBranch,
  updateBranches,
} from '@/stores/conversations';
import type { ConversationResponse } from '@/types/api';
import type { IApiClient } from './api';

export function retainViewedBranch(id: string, branches: ConversationResponse['branches']) {
  updateBranches(id, branches);
  const viewed = conversations$.get(id)?.currentBranch.peek() ?? 'main';
  setCurrentBranch(id, branches?.[viewed] ? viewed : 'main');
}

// Capture the selected branch when the action starts, before file uploads or queues.
export function branchMessageMutations(api: IApiClient, id: string, branch: string) {
  // Keep legacy calls unchanged for main, including the shorter truncation call.
  const branchArg: [] | [string] = branch === 'main' ? [] : [branch];
  const isViewed = () => (conversations$.get(id)?.currentBranch.peek() ?? 'main') === branch;
  return {
    isViewed,
    edit: (index: number, content: string, truncate: boolean, files?: string[]) =>
      api.editMessage(id, index, content, truncate, files, ...branchArg),
    truncate: (index: number) =>
      branch === 'main'
        ? api.editMessage(id, index, undefined, true)
        : api.editMessage(id, index, undefined, true, undefined, branch),
    delete: (index: number) => api.deleteMessage(id, index, ...branchArg),
    rerun: () => api.rerunTools(id, ...branchArg),
    applyResult: (result: ConversationResponse) => {
      if (result.branches) updateBranches(id, result.branches);
      // The mutation can finish after the user has switched to another branch.
      if (isViewed()) {
        replaceLog(id, result.log);
      }
    },
  };
}
