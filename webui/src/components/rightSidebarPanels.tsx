import type { ReactNode } from 'react';
import {
  Bot,
  Cpu,
  GitBranch,
  Globe,
  FolderOpen,
  LayoutDashboard,
  Monitor,
  ListTree,
  Package,
  SlidersHorizontal,
  Wrench,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import type { RightSidebarPanelId } from '@/types/sidebar';
import { ArtifactsPanel } from './ArtifactsPanel';
import { BranchMapPanel } from './BranchMapPanel';
import { BrowserPreview } from './BrowserPreview';
import { ComputerPreview } from './ComputerPreview';
import { ConversationSettings } from './ConversationSettings';
import { FunctionBrowserPanel } from './FunctionBrowserPanel';
import { PanelsPanel } from './PanelsPanel';
import { StepPanel } from './StepPanel';
import { SubagentsPanel } from './SubagentsPanel';
import { ToolActivityPanel } from './ToolActivityPanel';
import { WorkspaceExplorer } from './workspace/WorkspaceExplorer';

interface RightSidebarPanelRenderProps {
  conversationId: string;
  serverId?: string;
}

export interface RightSidebarPanelDefinition {
  id: RightSidebarPanelId;
  label: string;
  icon: LucideIcon;
  render: (props: RightSidebarPanelRenderProps) => ReactNode;
  /** Opened programmatically (e.g. from a step row); no icon in the sidebar rail. */
  hidden?: boolean;
}

export const rightSidebarPanels: RightSidebarPanelDefinition[] = [
  {
    id: 'settings',
    label: 'Chat Settings',
    icon: SlidersHorizontal,
    render: ({ conversationId, serverId }) => (
      <ConversationSettings conversationId={conversationId} serverId={serverId} />
    ),
  },
  {
    id: 'workspace',
    label: 'Workspace',
    icon: FolderOpen,
    render: ({ conversationId, serverId }) => (
      <WorkspaceExplorer conversationId={conversationId} serverId={serverId} />
    ),
  },
  {
    id: 'artifacts',
    label: 'Artifacts',
    icon: Package,
    render: ({ conversationId, serverId }) => (
      <ArtifactsPanel conversationId={conversationId} serverId={serverId} />
    ),
  },
  {
    id: 'subagents',
    label: 'Subagents',
    icon: Bot,
    render: ({ conversationId, serverId }) => (
      <SubagentsPanel conversationId={conversationId} serverId={serverId} />
    ),
  },
  {
    id: 'branches',
    label: 'Branches',
    icon: GitBranch,
    render: ({ conversationId }) => <BranchMapPanel conversationId={conversationId} />,
  },
  {
    id: 'panels',
    label: 'Panels',
    icon: LayoutDashboard,
    render: ({ conversationId }) => <PanelsPanel conversationId={conversationId} />,
  },
  {
    id: 'functions',
    label: 'Functions',
    icon: Cpu,
    render: ({ conversationId, serverId }) => (
      <FunctionBrowserPanel conversationId={conversationId} serverId={serverId} />
    ),
  },
  {
    id: 'tools',
    label: 'Tool Activity',
    icon: Wrench,
    render: ({ conversationId }) => <ToolActivityPanel conversationId={conversationId} />,
  },
  {
    id: 'browser',
    label: 'Browser',
    icon: Globe,
    render: () => <BrowserPreview />,
  },
  {
    id: 'computer',
    label: 'Computer',
    icon: Monitor,
    render: () => <ComputerPreview />,
  },
  {
    id: 'step',
    label: 'Step Details',
    icon: ListTree,
    hidden: true,
    render: ({ conversationId, serverId }) => (
      <StepPanel conversationId={conversationId} serverId={serverId} />
    ),
  },
];

export function getRightSidebarPanel(
  panelId: RightSidebarPanelId
): RightSidebarPanelDefinition | undefined {
  return rightSidebarPanels.find((panel) => panel.id === panelId);
}
