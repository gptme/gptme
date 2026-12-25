import { type FC, useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Textarea } from '@/components/ui/textarea';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Switch } from '@/components/ui/switch';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Folder, Settings } from 'lucide-react';
import { WorkspaceSelector } from '@/components/WorkspaceSelector';
import { useWorkspaces } from '@/hooks/useWorkspaces';
import type { CreateTaskRequest, TargetType } from '@/types/task';

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Rejects when the task could not be created; the dialog then shows why and keeps the input. */
  onTaskCreated: (task: CreateTaskRequest) => Promise<void>;
}

const TaskCreationDialog: FC<Props> = ({ open, onOpenChange, onTaskCreated }) => {
  const [formData, setFormData] = useState<CreateTaskRequest>({
    content: '',
    target_type: 'pr',
    target_repo: '',
    workspace: '',
  });
  const [useExistingWorkspace, setUseExistingWorkspace] = useState(true);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // The dialog stays mounted while closed, so the last failure would greet the next task
  useEffect(() => {
    if (open) setError(null);
  }, [open]);

  // Get available workspaces
  const { workspaces, addCustomWorkspace } = useWorkspaces();

  // The picker's "." means that no folder was chosen
  const workspace = formData.workspace === '.' ? '' : (formData.workspace ?? '').trim();
  const worksIn =
    workspace ||
    (formData.target_repo ? `New clone of ${formData.target_repo}` : 'New folder for this task');

  const handleSubmit = async () => {
    if (!formData.content.trim()) return;

    setIsLoading(true);
    setError(null);
    try {
      const taskData: CreateTaskRequest = {
        ...formData,
        content: formData.content.trim(),
        workspace,
      };

      await onTaskCreated(taskData);

      // Reset form
      setFormData({
        content: '',
        target_type: 'pr',
        target_repo: '',
        workspace: '',
      });
      setUseExistingWorkspace(true);
    } catch (error) {
      console.error('Error creating task:', error);
      setError(error instanceof Error ? error.message : String(error));
    } finally {
      setIsLoading(false);
    }
  };

  const handleInputChange = (field: keyof CreateTaskRequest, value: string) => {
    setFormData((prev) => ({ ...prev, [field]: value }));
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90vh] max-w-2xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Create New Task</DialogTitle>
          <DialogDescription>
            Describe the task and choose the folder it works in.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-6">
          {/* Task Description */}
          <div className="space-y-2">
            <Label htmlFor="content">Task Description *</Label>
            <Textarea
              id="content"
              placeholder="Describe what you want to accomplish..."
              value={formData.content}
              onChange={(e) => handleInputChange('content', e.target.value)}
              rows={4}
              className="resize-none"
            />
          </div>

          {/* Target Type */}
          <div className="space-y-2">
            <Label htmlFor="target-type">Target Type</Label>
            <Select
              value={formData.target_type}
              onValueChange={(value) => handleInputChange('target_type', value as TargetType)}
            >
              <SelectTrigger>
                <SelectValue placeholder="Select target type" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="pr">Pull Request</SelectItem>
                <SelectItem value="stdout">Console Output</SelectItem>
                <SelectItem value="email">Email</SelectItem>
                <SelectItem value="tweet">Tweet</SelectItem>
              </SelectContent>
            </Select>
          </div>

          {/* Target Repository (for PR tasks) */}
          {formData.target_type === 'pr' && (
            <div className="space-y-2">
              <Label htmlFor="target-repo">Target Repository</Label>
              <Input
                id="target-repo"
                placeholder="e.g., username/repository-name"
                value={formData.target_repo}
                onChange={(e) => handleInputChange('target_repo', e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                GitHub repository where the PR will be created. It is cloned for the task unless you
                choose a workspace below.
              </p>
            </div>
          )}

          {/* Workspace Settings */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Settings className="h-4 w-4" />
                Workspace Settings
              </CardTitle>
              <CardDescription>The folder on the server that the task works in</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Workspace Selection Mode Toggle */}
              <div className="flex items-center justify-between">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <Folder className="h-4 w-4" />
                    <Label htmlFor="use-existing-workspace">Use Existing Workspace</Label>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    Choose from recent workspaces or enter custom path
                  </p>
                </div>
                <Switch
                  id="use-existing-workspace"
                  checked={useExistingWorkspace}
                  onCheckedChange={setUseExistingWorkspace}
                />
              </div>

              {/* Workspace Selection */}
              {useExistingWorkspace ? (
                <WorkspaceSelector
                  label="Select Workspace"
                  selectedWorkspace={formData.workspace || '.'}
                  onWorkspaceChange={(workspace) => handleInputChange('workspace', workspace)}
                  workspaces={workspaces}
                  placeholder="Choose a workspace"
                  defaultWorkspaceLabel="New folder for this task"
                  showConversationCount={true}
                  allowCustomPath={true}
                  onAddWorkspace={(path: string) => {
                    console.log('[TaskCreationDialog] Adding new workspace:', path);
                    addCustomWorkspace(path);
                  }}
                />
              ) : (
                <div className="space-y-2">
                  <Label htmlFor="workspace">Custom Workspace Path</Label>
                  <Input
                    id="workspace"
                    placeholder="Enter custom workspace path or leave empty for auto-generated"
                    value={formData.workspace}
                    onChange={(e) => handleInputChange('workspace', e.target.value)}
                  />
                </div>
              )}
            </CardContent>
          </Card>

          {/* Task Preview */}
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Task Preview</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Type:</span>
                  <span className="capitalize">{formData.target_type}</span>
                </div>
                {formData.target_repo && (
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Repository:</span>
                    <span>{formData.target_repo}</span>
                  </div>
                )}
                <div className="flex justify-between gap-4">
                  <span className="text-muted-foreground">Works in:</span>
                  <span className="break-all text-right">{worksIn}</span>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button onClick={handleSubmit} disabled={!formData.content.trim() || isLoading}>
            {isLoading ? 'Creating...' : 'Create Task'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};

export { TaskCreationDialog };
