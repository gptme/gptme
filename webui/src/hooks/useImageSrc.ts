import { useEffect, useState } from 'react';
import { withLocalAddressSpace } from '@/utils/addressSpace';

/**
 * A plain `<img src>` can't send an `Authorization` header, so a server that
 * needs one gets the image fetched like any other API call.
 */
export function useImageSrc(url: string, authHeader: string | null, onError: () => void) {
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
