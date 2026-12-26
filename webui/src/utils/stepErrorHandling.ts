import { getApiErrorPresentation, isProviderRefusalTitle } from '@/utils/api';

type StepErrorToast = (props: {
  variant: 'destructive';
  title: string;
  description: string;
}) => void;

export function getStepStartErrorMessage(error: unknown): string {
  if (error instanceof Error && error.message.trim()) {
    return error.message;
  }

  if (typeof error === 'string' && error.trim()) {
    return error;
  }

  return 'Failed to start generation';
}

export function toastStepStartError(toast: StepErrorToast, error: unknown): void {
  // Say the same as the message the refusal is kept on, and as later sends do.
  const { title, description } = getApiErrorPresentation(error);
  if (isProviderRefusalTitle(title)) {
    toast({ variant: 'destructive', title, description });
    return;
  }
  toast({
    variant: 'destructive',
    title: 'Generation failed',
    description: getStepStartErrorMessage(error),
  });
}

// Delays between step() retries when the server still holds the generating
// reservation (409) after the message is persisted.
export const STEP_409_BACKOFF_MS = [250, 500, 1000, 2000];
