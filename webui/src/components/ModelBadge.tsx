import { useRef, useState, type FC } from 'react';
import { Bookmark, BookmarkCheck, ChevronDown } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { ModelGallery } from '@/components/ModelGallery';
import { ModelPicker } from '@/components/ModelPicker';
import { ProviderIcon } from '@/components/ProviderIcon';
import { useToast } from '@/components/ui/use-toast';
import type { useModels } from '@/hooks/useModels';

export const ModelBadge: FC<{
  model?: string;
  catalog: ReturnType<typeof useModels>;
  onModelChange: (model: string) => void;
  isDisabled: boolean;
  isLoading?: boolean;
  /** The server has no LLM provider, so no model can answer. */
  noProvider?: boolean;
}> = ({ model, catalog, onModelChange, isDisabled, isLoading, noProvider }) => {
  const [open, setOpen] = useState(false);
  const [galleryOpen, setGalleryOpen] = useState(false);
  const openingGallery = useRef(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const { defaultModel, saveDefaultModel } = catalog;
  const { toast } = useToast();
  const [saving, setSaving] = useState(false);
  const handleSetDefault = async (id: string) => {
    setSaving(true);
    const { ok, restartRequired } = await saveDefaultModel(id);
    setSaving(false);
    if (ok) {
      toast({
        title: 'Default model updated',
        description: restartRequired
          ? 'Restart the gptme server for it to take full effect.'
          : 'New chats will use this model.',
      });
    } else {
      toast({ variant: 'destructive', title: 'Failed to set default model' });
    }
  };
  const modelInfo = catalog.models.find((m) => m.id === model);
  const displayName =
    modelInfo?.model ||
    model?.split('/').pop() ||
    model ||
    (noProvider ? 'No provider' : 'Server default');

  // Show a skeleton pill while the conversation's chatConfig is still loading,
  // so we never display the wrong fallback model to the user.
  if (isLoading) {
    return (
      <div
        data-testid="model-selector"
        className="h-5 w-24 animate-pulse rounded-sm bg-muted"
        aria-label="Loading model..."
      />
    );
  }

  return (
    <>
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <Button
            ref={triggerRef}
            type="button"
            variant="ghost"
            size="sm"
            className="h-5 max-w-[200px] rounded-sm px-1.5 text-[10px] text-muted-foreground transition-all hover:bg-accent hover:text-muted-foreground hover:opacity-100 coarse:h-11 coarse:min-w-11 coarse:text-xs"
            disabled={isDisabled}
            data-testid="model-selector"
          >
            <span className="sr-only">Model: </span>
            {modelInfo?.provider && <ProviderIcon provider={modelInfo.provider} size={10} />}
            <span className="ml-1 truncate">{displayName}</span>
            <ChevronDown className="ml-0.5 h-2 w-2 flex-shrink-0" />
          </Button>
        </PopoverTrigger>
        <PopoverContent
          className="w-80 p-0"
          align="start"
          onCloseAutoFocus={(event) => {
            // Do not steal focus back from the dialog when moving between layers.
            if (openingGallery.current) {
              event.preventDefault();
              openingGallery.current = false;
            }
          }}
        >
          <ModelPicker
            catalog={catalog}
            value={model}
            onSelect={(id) => {
              onModelChange(id);
              setOpen(false);
            }}
          />
          <div className="border-t p-1">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="h-8 w-full justify-start text-xs"
              onClick={() => {
                openingGallery.current = true;
                setOpen(false);
                setGalleryOpen(true);
              }}
            >
              Browse all models
            </Button>
            {model && (
              <SetDefaultModelFooter
                isDefault={defaultModel === model}
                saving={saving}
                onSave={() => void handleSetDefault(model)}
              />
            )}
          </div>
        </PopoverContent>
      </Popover>
      <Dialog open={galleryOpen} onOpenChange={setGalleryOpen}>
        {galleryOpen && (
          <ModelGallery
            catalog={catalog}
            value={model}
            onSelect={(id) => {
              onModelChange(id);
              setGalleryOpen(false);
            }}
            onSetDefault={(id) => void handleSetDefault(id)}
            defaultSaving={saving}
            onCloseAutoFocus={(event) => {
              event.preventDefault();
              triggerRef.current?.focus();
            }}
          />
        )}
      </Dialog>
    </>
  );
};

/** Footer in the model dropdown to make the current model the default for new chats.
 *
 * Uses a Bookmark icon (not the Star used for favorites) so the two controls
 * are visually distinct: ⭐ = add to favorites, 🔖 = set as default model.
 */
const SetDefaultModelFooter: FC<{ isDefault: boolean; saving: boolean; onSave: () => void }> = ({
  isDefault,
  saving,
  onSave,
}) => {
  // Use Bookmark/BookmarkCheck (distinct from the Star used for favorites)
  // so users can tell the two controls apart at a glance.
  const DefaultIcon = isDefault ? BookmarkCheck : Bookmark;
  const title = isDefault ? 'This is already your default model' : 'Set as default for new chats';

  return (
    <div>
      {/* Title lives on a non-disabled wrapper. Button uses
          `disabled:pointer-events-none`, so a title on the button itself
          cannot appear when this model is already the default. */}
      <span className="block w-full" title={title}>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 w-full justify-start text-xs font-normal"
          disabled={isDefault || saving}
          data-testid="set-default-model"
          onClick={onSave}
        >
          <DefaultIcon
            className={`mr-2 h-3.5 w-3.5 ${isDefault ? 'fill-current text-primary' : ''}`}
          />
          {isDefault ? 'Default for new chats' : 'Set as default for new chats'}
        </Button>
      </span>
    </div>
  );
};
