import { useCallback, useEffect, useState, type FC } from 'react';
import type { Observable } from '@legendapp/state';
import { use$ } from '@legendapp/state/react';
import { ImageOff } from 'lucide-react';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog';
import { useApi } from '@/contexts/ApiContext';
import type { Message } from '@/types/conversation';
import { withLocalAddressSpace } from '@/utils/addressSpace';
import { imagesNamedInReply, viewedImageFile, type ViewedImage } from '@/utils/viewedImages';

interface Props {
  images: ViewedImage[];
  conversationId: string;
  serverId?: string;
}

/**
 * A plain `<img src>` can't send an `Authorization` header, so a server that
 * needs one gets the image fetched like any other API call.
 */
function useImageSrc(url: string, authHeader: string | null, onError: () => void) {
  // The blob is tied to the request that made it: a refresh revokes the old
  // one, so serving it meanwhile would show (and fail) a dead URL.
  const request = `${url}\n${authHeader ?? ''}`;
  const [blob, setBlob] = useState<{ request: string; url: string }>();

  useEffect(() => {
    if (!authHeader) return;
    const controller = new AbortController();
    let created: string | undefined;
    fetch(
      url,
      withLocalAddressSpace(url, {
        headers: { Authorization: authHeader },
        signal: controller.signal,
      })
    )
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        created = URL.createObjectURL(blob);
        setBlob({ request: `${url}\n${authHeader}`, url: created });
      })
      .catch(() => {
        if (!controller.signal.aborted) onError();
      });
    return () => {
      controller.abort();
      if (!created) return;
      URL.revokeObjectURL(created);
      // Forget it too: the same token can come back and match this request again.
      setBlob(undefined);
    };
  }, [url, authHeader, onError]);

  return authHeader ? (blob?.request === request ? blob.url : undefined) : url;
}

interface ThumbnailProps {
  image: ViewedImage;
  url: string;
  authHeader: string | null;
  /** Reading size, uncropped, instead of a small preview. */
  large?: boolean;
}

const Thumbnail: FC<ThumbnailProps> = ({ image, url, authHeader, large }) => {
  // A failure belongs to one request: a refreshed token or a new URL gets a fresh try.
  const request = `${url}\n${authHeader ?? ''}`;
  const [failedRequest, setFailedRequest] = useState<string>();
  // Forget it once the request moves on, so the same token returning can try again.
  if (failedRequest !== undefined && failedRequest !== request) setFailedRequest(undefined);
  const failed = failedRequest === request;
  const [open, setOpen] = useState(false);
  const fail = useCallback(() => setFailedRequest(request), [request]);
  const src = useImageSrc(url, authHeader, fail);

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
        data-testid={large ? 'reply-image' : 'viewed-image-thumbnail'}
        className="block cursor-zoom-in overflow-hidden rounded border border-border/60 transition-colors hover:border-foreground/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        aria-label={`View ${image.name} at full size`}
        title={image.name}
        onClick={() => setOpen(true)}
      >
        {src ? (
          <img
            src={src}
            alt={image.name}
            className={large ? 'max-h-96 max-w-full object-contain' : 'h-14 w-24 object-cover'}
            onError={fail}
          />
        ) : (
          <span
            className={`block animate-pulse bg-muted ${large ? 'h-48 w-72 max-w-full' : 'h-14 w-24'}`}
          />
        )}
      </button>
      {/* A dialog, so the conversation stays where it is behind it. */}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-h-[90vh] w-auto max-w-[90vw] gap-2 p-3">
          <DialogTitle className="truncate pr-8 text-sm font-medium">{image.name}</DialogTitle>
          <DialogDescription className="text-xs">
            {image.hash
              ? large
                ? 'Saved copy of the image, as it was during this reply.'
                : 'Saved copy of the attached image.'
              : large
                ? 'Current file; it may have changed since this reply.'
                : 'Current file; it may differ from what the agent saw.'}
          </DialogDescription>
          <img
            src={src}
            alt={image.name}
            className="max-h-[75vh] max-w-full justify-self-center object-contain"
          />
        </DialogContent>
      </Dialog>
    </>
  );
};

const ImageList: FC<Props & { large?: boolean }> = ({
  images,
  conversationId,
  serverId,
  large,
}) => {
  const { getClient } = useApi();
  const client = getClient(serverId);
  const base = `${client.baseUrl.replace(/\/+$/, '')}/api/v2/conversations/${encodeURIComponent(conversationId)}/files`;

  return (
    <>
      {images.map((image, i) => {
        const file = viewedImageFile(image)
          .split('/')
          .filter((part) => part !== '..')
          .map(encodeURIComponent)
          .join('/');
        const url = `${base}/${file}`;
        return (
          <Thumbnail
            key={`${i}:${url}`}
            image={image}
            url={url}
            authHeader={client.authHeader}
            large={large}
          />
        );
      })}
    </>
  );
};

/** Small previews of the images a tool call showed the agent, under its row. */
export const ViewedImageThumbnails: FC<Props> = (props) =>
  props.images.length === 0 ? null : (
    <div className="ml-[7px] flex flex-wrap gap-2 border-l border-border py-1 pl-4">
      <ImageList {...props} />
    </div>
  );

interface ReplyImagesProps extends Props {
  message$: Observable<Message>;
  /** Whether the turn is still going (tracked); nothing shows until it is over. */
  isUnfinished?: () => boolean;
  /** An image finished loading and made the row taller. */
  onImageLoad?: () => void;
}

/** The images a finished reply is about, at reading size under its text. */
export const ReplyImages: FC<ReplyImagesProps> = ({
  images,
  message$,
  isUnfinished,
  onImageLoad,
  ...props
}) => {
  // Waiting for the end keeps an image from appearing and then moving away.
  const reply = use$(() => (isUnfinished?.() ? '' : (message$.content.get() ?? '')));
  const named = imagesNamedInReply(images, reply);
  if (named.length === 0) return null;
  return (
    // `load` does not bubble, so capture it from the images below.
    <div className="mx-auto max-w-3xl px-4" onLoadCapture={onImageLoad}>
      <div className="md:px-12">
        <div className="flex flex-wrap gap-2 px-3 pb-2">
          <ImageList {...props} images={named} large />
        </div>
      </div>
    </div>
  );
};
