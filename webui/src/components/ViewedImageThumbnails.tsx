import { useState, type FC } from 'react';
import { ImageOff } from 'lucide-react';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog';
import { useApi } from '@/contexts/ApiContext';
import { viewedImageFile, type ViewedImage } from '@/utils/viewedImages';

interface Props {
  images: ViewedImage[];
  conversationId: string;
  serverId?: string;
}

const Thumbnail: FC<{ image: ViewedImage; url: string }> = ({ image, url }) => {
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);

  if (failed) {
    return (
      <span className="inline-flex h-14 items-center gap-1.5 rounded border border-dashed border-border px-2 text-xs text-muted-foreground">
        <ImageOff className="h-3.5 w-3.5 shrink-0" />
        Preview unavailable: {image.name}
      </span>
    );
  }

  return (
    <>
      <button
        type="button"
        data-testid="viewed-image-thumbnail"
        className="block cursor-zoom-in overflow-hidden rounded border border-border/60 transition-colors hover:border-foreground/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        aria-label={`View ${image.name} at full size`}
        title={image.name}
        onClick={() => setOpen(true)}
      >
        <img
          src={url}
          alt={image.name}
          className="h-14 w-24 object-cover"
          onError={() => setFailed(true)}
        />
      </button>
      {/* A dialog, so the conversation stays where it is behind it. */}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-h-[90vh] w-auto max-w-[90vw] gap-2 p-3">
          <DialogTitle className="truncate pr-8 text-sm font-medium">{image.name}</DialogTitle>
          <DialogDescription className="text-xs">
            {image.hash
              ? 'The image the agent was given.'
              : 'Current file; it may differ from what the agent saw.'}
          </DialogDescription>
          <img
            src={url}
            alt={image.name}
            className="max-h-[75vh] max-w-full justify-self-center object-contain"
          />
        </DialogContent>
      </Dialog>
    </>
  );
};

/** Small previews of the images a tool call showed the agent, under its row. */
export const ViewedImageThumbnails: FC<Props> = ({ images, conversationId, serverId }) => {
  const { getClient } = useApi();
  if (images.length === 0) return null;
  const base = `${getClient(serverId).baseUrl.replace(/\/+$/, '')}/api/v2/conversations/${encodeURIComponent(conversationId)}/files`;

  return (
    <div className="ml-[7px] flex flex-wrap gap-2 border-l border-border py-1 pl-4">
      {images.map((image, i) => {
        const file = viewedImageFile(image)
          .split('/')
          .filter((part) => part !== '..')
          .map(encodeURIComponent)
          .join('/');
        const url = `${base}/${file}`;
        return <Thumbnail key={`${i}:${url}`} image={image} url={url} />;
      })}
    </div>
  );
};
