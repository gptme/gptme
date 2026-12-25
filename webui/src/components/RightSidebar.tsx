import type { FC } from 'react';
import {
  openRightSidebarTab,
  rightSidebarActiveTab$,
  rightSidebarVisible$,
} from '@/stores/sidebar';
import type { RightSidebarPanelId } from '@/types/sidebar';
import { use$ } from '@legendapp/state/react';
import { ConversationSummary } from './ConversationSummary';
import { NavigationIcons } from './NavigationIcons';
import { rightSidebarPanels } from './rightSidebarPanels';

interface Props {
  conversationId: string;
  /** Server that owns the conversation; defaults to the primary server. */
  serverId?: string;
}

export const RightSidebar: FC<Props> = ({ conversationId, serverId }) => {
  const activeTab = use$(rightSidebarActiveTab$);
  const visible = use$(rightSidebarVisible$);

  const handleTabSelect = (tabId: string) => {
    if (tabId === activeTab && visible) {
      rightSidebarVisible$.set(false);
    } else {
      openRightSidebarTab(tabId as RightSidebarPanelId);
    }
  };

  return (
    <div className="flex h-full w-12 flex-col border-l bg-background p-1">
      {/* Independent of the selected tab: the summary only opens or focuses one. */}
      <div className="mb-1 flex justify-center border-b pb-1">
        <ConversationSummary conversationId={conversationId} serverId={serverId} />
      </div>
      <NavigationIcons
        navItems={rightSidebarPanels.filter((panel) => !panel.hidden)}
        activeTab={visible && activeTab ? activeTab : ''}
        onTabSelect={handleTabSelect}
      />
    </div>
  );
};
