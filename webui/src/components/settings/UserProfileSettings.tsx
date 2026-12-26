import { useCallback, useEffect, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Separator } from '@/components/ui/separator';
import { useApi } from '@/contexts/ApiContext';
import { Loader2, Pencil, Trash2, Check, X } from 'lucide-react';
import { toast } from 'sonner';

export interface UserProfile {
  name: string;
  about: string;
  response_preference: string;
}

export interface MemoryItem {
  name: string;
  description: string;
  body: string;
  type: string;
  scope: string;
}

export function UserProfileSettings() {
  const { api, isConnected$ } = useApi();
  const isConnected = use$(isConnected$);
  const owner = JSON.stringify([api.baseUrl, api.authHeader, isConnected]);
  return <OwnedUserProfileSettings key={owner} isConnected={isConnected} />;
}

function OwnedUserProfileSettings({ isConnected }: { isConnected: boolean }) {
  const { api } = useApi();

  const [name, setName] = useState('');
  const [about, setAbout] = useState('');
  const [responsePreference, setResponsePreference] = useState('');
  const [profileLoading, setProfileLoading] = useState(true);
  const [savingProfile, setSavingProfile] = useState(false);

  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [memoriesLoading, setMemoriesLoading] = useState(true);
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [editDescription, setEditDescription] = useState('');
  const [editBody, setEditBody] = useState('');
  const [busyMemoryKey, setBusyMemoryKey] = useState<string | null>(null);

  const buildHeaders = useCallback(
    (json = false): Record<string, string> => {
      const headers: Record<string, string> = {};
      if (json) headers['Content-Type'] = 'application/json';
      if (api.authHeader) headers.Authorization = api.authHeader;
      return headers;
    },
    [api.authHeader]
  );

  useEffect(() => {
    if (!isConnected) {
      setProfileLoading(false);
      setMemoriesLoading(false);
      return;
    }

    let cancelled = false;
    setProfileLoading(true);
    setMemoriesLoading(true);

    fetch(`${api.baseUrl}/api/v2/user/profile`, { headers: buildHeaders() })
      .then(async (res) => {
        if (!res.ok) throw new Error('Failed to load profile');
        return (await res.json()) as UserProfile;
      })
      .then((data) => {
        if (cancelled) return;
        setName(data.name ?? '');
        setAbout(data.about ?? '');
        setResponsePreference(data.response_preference ?? '');
      })
      .catch(() => {
        if (!cancelled) toast.error('Could not load your profile');
      })
      .finally(() => {
        if (!cancelled) setProfileLoading(false);
      });

    fetch(`${api.baseUrl}/api/v2/user/memories`, { headers: buildHeaders() })
      .then(async (res) => {
        if (!res.ok) throw new Error('Failed to load memories');
        return (await res.json()) as { memories: MemoryItem[] };
      })
      .then((data) => {
        if (cancelled) return;
        setMemories(Array.isArray(data.memories) ? data.memories : []);
      })
      .catch(() => {
        if (!cancelled) toast.error('Could not load memories');
      })
      .finally(() => {
        if (!cancelled) setMemoriesLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [api.baseUrl, buildHeaders, isConnected]);

  const handleSaveProfile = async () => {
    setSavingProfile(true);
    try {
      const res = await fetch(`${api.baseUrl}/api/v2/user/profile`, {
        method: 'PUT',
        headers: buildHeaders(true),
        body: JSON.stringify({
          name,
          about,
          response_preference: responsePreference,
        }),
      });
      const data = (await res.json()) as UserProfile | { error?: string };
      if (!res.ok) {
        throw new Error('error' in data && data.error ? data.error : 'Failed to save profile');
      }
      const saved = data as UserProfile;
      setName(saved.name ?? '');
      setAbout(saved.about ?? '');
      setResponsePreference(saved.response_preference ?? '');
      toast.success('Profile saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save profile');
    } finally {
      setSavingProfile(false);
    }
  };

  const memoryKey = (item: MemoryItem) => `${item.scope}:${item.name}`;

  const startEdit = (item: MemoryItem) => {
    setEditingKey(memoryKey(item));
    setEditDescription(item.description);
    setEditBody(item.body);
  };

  const cancelEdit = () => {
    setEditingKey(null);
    setEditDescription('');
    setEditBody('');
  };

  const handleSaveMemory = async (item: MemoryItem) => {
    const key = memoryKey(item);
    setBusyMemoryKey(key);
    try {
      const res = await fetch(
        `${api.baseUrl}/api/v2/user/memories/${encodeURIComponent(item.name)}`,
        {
          method: 'PUT',
          headers: buildHeaders(true),
          body: JSON.stringify({
            description: editDescription,
            body: editBody,
            scope: item.scope,
          }),
        }
      );
      const data = (await res.json()) as MemoryItem | { error?: string };
      if (!res.ok) {
        throw new Error('error' in data && data.error ? data.error : 'Failed to update memory');
      }
      const updated = data as MemoryItem;
      setMemories((prev) => prev.map((m) => (memoryKey(m) === key ? updated : m)));
      cancelEdit();
      toast.success('Memory updated');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to update memory');
    } finally {
      setBusyMemoryKey(null);
    }
  };

  const handleForgetMemory = async (item: MemoryItem) => {
    const key = memoryKey(item);
    setBusyMemoryKey(key);
    try {
      const params = new URLSearchParams({ scope: item.scope });
      const res = await fetch(
        `${api.baseUrl}/api/v2/user/memories/${encodeURIComponent(item.name)}?${params.toString()}`,
        {
          method: 'DELETE',
          headers: buildHeaders(),
        }
      );
      const data = (await res.json()) as { status?: string; error?: string };
      if (!res.ok) {
        throw new Error(data.error || 'Failed to forget memory');
      }
      setMemories((prev) => prev.filter((m) => memoryKey(m) !== key));
      if (editingKey === key) cancelEdit();
      toast.success('Memory forgotten');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to forget memory');
    } finally {
      setBusyMemoryKey(null);
    }
  };

  if (!isConnected) {
    return (
      <div className="space-y-2">
        <h3 className="text-lg font-medium">You</h3>
        <p className="text-sm text-muted-foreground">
          Connect to a server to view and edit your profile and what gptme remembers.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h3 className="mb-1 text-lg font-medium">You</h3>
        <p className="mb-4 text-sm text-muted-foreground">
          Tell gptme who you are and how you like answers. Saved on the server so the terminal, app,
          and browser stay in sync.
        </p>

        {profileLoading ? (
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading profile…
          </div>
        ) : (
          <div className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="user-profile-name">Your name</Label>
              <Input
                id="user-profile-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="User"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="user-profile-about">What you do</Label>
              <Input
                id="user-profile-about"
                value={about}
                onChange={(e) => setAbout(e.target.value)}
                placeholder="e.g. Baker running a small shop, or software developer"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="user-profile-preference">How you like your answers</Label>
              <Input
                id="user-profile-preference"
                value={responsePreference}
                onChange={(e) => setResponsePreference(e.target.value)}
                placeholder="e.g. Explain things simply, or keep answers concise"
              />
            </div>

            <div>
              <Button onClick={() => void handleSaveProfile()} disabled={savingProfile}>
                {savingProfile ? (
                  <>
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    Saving…
                  </>
                ) : (
                  'Save'
                )}
              </Button>
            </div>
          </div>
        )}
      </div>

      <Separator />

      <div>
        <h4 className="mb-1 text-base font-medium">What gptme remembers</h4>
        <p className="mb-4 text-sm text-muted-foreground">
          Saved memories that gptme can recall in future conversations.
        </p>

        {memoriesLoading ? (
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading memories…
          </div>
        ) : memories.length === 0 ? (
          <p className="text-sm text-muted-foreground">Nothing remembered yet.</p>
        ) : (
          <div className="space-y-3">
            {memories.map((item) => {
              const key = memoryKey(item);
              const isEditing = editingKey === key;
              const isBusy = busyMemoryKey === key;

              return (
                <div key={key} className="space-y-2 rounded-md border p-3">
                  {isEditing ? (
                    <div className="space-y-2">
                      <Input
                        aria-label={`Edit summary for ${item.name}`}
                        value={editDescription}
                        onChange={(e) => setEditDescription(e.target.value)}
                        placeholder="Short summary"
                      />
                      <textarea
                        aria-label={`Edit details for ${item.name}`}
                        className="min-h-[72px] w-full rounded-md border bg-background px-3 py-2 text-sm"
                        value={editBody}
                        onChange={(e) => setEditBody(e.target.value)}
                        placeholder="Details (optional)"
                      />
                      <div className="flex items-center gap-2">
                        <Button
                          size="sm"
                          onClick={() => void handleSaveMemory(item)}
                          disabled={isBusy || !editDescription.trim()}
                        >
                          <Check className="mr-1 h-3.5 w-3.5" />
                          Save
                        </Button>
                        <Button size="sm" variant="ghost" onClick={cancelEdit} disabled={isBusy}>
                          <X className="mr-1 h-3.5 w-3.5" />
                          Cancel
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 space-y-1">
                        <div className="text-sm font-medium">{item.description || item.name}</div>
                        {item.body && (
                          <p className="whitespace-pre-wrap text-xs text-muted-foreground">
                            {item.body}
                          </p>
                        )}
                        <div className="text-[11px] text-muted-foreground">
                          {item.name} · {item.scope}
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-1">
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => startEdit(item)}
                          disabled={isBusy}
                        >
                          <Pencil className="mr-1 h-3.5 w-3.5" />
                          Edit
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => void handleForgetMemory(item)}
                          disabled={isBusy}
                        >
                          <Trash2 className="mr-1 h-3.5 w-3.5" />
                          Forget
                        </Button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
