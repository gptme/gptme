import { useCallback, useEffect, useRef, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Separator } from '@/components/ui/separator';
import { Textarea } from '@/components/ui/textarea';
import { useApi } from '@/contexts/ApiContext';

type Profile = { name: string; about: string; response_preference: string };
type Memory = { path: string; text: string; scope: string; folder: string | null };

/** JSON requests to the connected server; a failure throws the server's message. */
function useUserApi() {
  const { api } = useApi();
  const { baseUrl, authHeader } = api;
  return useCallback(
    async <T,>(path: string, method = 'GET', body?: object): Promise<T> => {
      const response = await fetch(`${baseUrl}/api/v2/user/${path}`, {
        method,
        headers: {
          ...(body ? { 'Content-Type': 'application/json' } : {}),
          ...(authHeader ? { Authorization: authHeader } : {}),
        },
        body: body && JSON.stringify(body),
      });
      const data = await response.json().catch(() => null);
      // These reads always answer; only a server without this page says 404.
      if (response.status === 404 && method === 'GET') {
        throw new Error('This server is too old for this page. Update gptme on it.');
      }
      if (!response.ok || !data) throw new Error(data?.error || 'The server did not answer');
      return data as T;
    },
    [baseUrl, authHeader]
  );
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** Remounts its content when the server or the account changes. */
function useOwner() {
  const { api, isConnected$ } = useApi();
  const isConnected = use$(isConnected$);
  return { isConnected, key: JSON.stringify([api.baseUrl, api.authHeader, isConnected]) };
}

function ProfileForm({ short = false }: { short?: boolean }) {
  const request = useUserApi();
  const [saved, setSaved] = useState<Profile | null>(null);
  const [draft, setDraft] = useState<Profile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    let current = true;
    request<Profile>('profile')
      .then((profile) => {
        if (!current) return;
        setSaved(profile);
        setDraft(profile);
      })
      .catch((e) => current && setError(message(e)));
    return () => {
      current = false;
    };
  }, [request]);

  const changed =
    saved && draft
      ? (Object.keys(draft) as (keyof Profile)[]).filter((k) => draft[k] !== saved[k])
      : [];
  const save = async () => {
    if (!draft) return;
    setIsSaving(true);
    try {
      const change = Object.fromEntries(changed.map((k) => [k, draft[k]]));
      const profile = await request<Profile>('profile', 'PUT', change);
      setSaved(profile);
      setDraft(profile);
      toast.success('Saved. New conversations use it.');
    } catch (e) {
      toast.error(message(e));
    } finally {
      setIsSaving(false);
    }
  };
  // In the setup nothing has to be saved by hand: leaving the questions does it,
  // also when Escape closes the dialog, which sends no blur.
  const leave = useRef(() => {});
  useEffect(() => {
    leave.current = () => {
      if (short && changed.length > 0 && !isSaving) void save();
    };
  });
  useEffect(() => () => leave.current(), []);

  // The setup asks only what it can save; it can be skipped anyway.
  if (error) return short ? null : <p className="text-sm text-destructive">{error}</p>;
  if (!saved || !draft) {
    return short ? null : <p className="text-sm text-muted-foreground">Loading…</p>;
  }

  const edit = (key: keyof Profile) => (e: { target: { value: string } }) =>
    setDraft({ ...draft, [key]: e.target.value });

  return (
    <form
      className="space-y-4"
      onSubmit={(e) => {
        e.preventDefault();
        void save();
      }}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) leave.current();
      }}
    >
      {short ? (
        <p className="text-sm text-muted-foreground">
          If you like, tell gptme about yourself. You can change it later under Settings → You.
        </p>
      ) : (
        <div className="space-y-2">
          <Label htmlFor="you-name">Your name</Label>
          <Input
            id="you-name"
            value={draft.name}
            maxLength={100}
            autoComplete="name"
            disabled={isSaving}
            onChange={edit('name')}
          />
        </div>
      )}
      <div className="space-y-2">
        <Label htmlFor="you-about">What you do</Label>
        <Textarea
          id="you-about"
          rows={2}
          value={draft.about}
          maxLength={4000}
          placeholder="I run a small bakery."
          disabled={isSaving}
          onChange={edit('about')}
        />
      </div>
      <div className="space-y-2">
        <Label htmlFor="you-answers">How you like answers</Label>
        <Textarea
          id="you-answers"
          rows={2}
          value={draft.response_preference}
          maxLength={4000}
          placeholder="Short, and explain technical terms."
          disabled={isSaving}
          onChange={edit('response_preference')}
        />
      </div>
      {!short && (
        <Button type="submit" variant="outline" disabled={isSaving || changed.length === 0}>
          {isSaving ? 'Saving…' : 'Save'}
        </Button>
      )}
    </form>
  );
}

function MemoryItem({
  memory,
  onChange,
}: {
  memory: Memory;
  onChange: (memory: Memory, text?: string) => Promise<boolean>;
}) {
  const [mode, setMode] = useState<'show' | 'edit' | 'forget'>('show');
  const [text, setText] = useState(memory.text);
  // What the text was when the edit began: it can change meanwhile.
  const [original, setOriginal] = useState(memory.text);
  const [isBusy, setIsBusy] = useState(false);
  const apply = async (newText?: string) => {
    setIsBusy(true);
    if (await onChange(memory, newText)) setMode('show');
    setIsBusy(false);
  };

  return (
    <li className="space-y-2 rounded-lg border p-3">
      {mode === 'edit' && memory.text !== original && (
        <div className="space-y-1 text-sm">
          <p className="text-destructive">This changed meanwhile. It now says:</p>
          <p className="max-h-40 overflow-y-auto whitespace-pre-wrap break-words">{memory.text}</p>
          <p className="text-muted-foreground">Save replaces it with your text:</p>
        </div>
      )}
      {mode === 'edit' ? (
        <Textarea
          aria-label="Memory"
          autoFocus
          rows={Math.min(10, text.split('\n').length + 1)}
          value={text}
          disabled={isBusy}
          onChange={(e) => setText(e.target.value)}
        />
      ) : (
        <p className="max-h-40 overflow-y-auto whitespace-pre-wrap break-words text-sm">
          {memory.text}
        </p>
      )}
      {memory.folder && (
        <p className="break-all text-xs text-muted-foreground">Only in {memory.folder}</p>
      )}
      <div className="flex flex-wrap items-center gap-2">
        {mode === 'show' && (
          <>
            <Button
              size="sm"
              variant="outline"
              onClick={() => {
                setText(memory.text);
                setOriginal(memory.text);
                setMode('edit');
              }}
            >
              Edit
            </Button>
            <Button size="sm" variant="ghost" onClick={() => setMode('forget')}>
              Forget
            </Button>
          </>
        )}
        {mode === 'edit' && (
          <Button
            size="sm"
            disabled={isBusy || !text.trim() || text === memory.text}
            onClick={() => void apply(text)}
          >
            Save
          </Button>
        )}
        {mode === 'forget' && (
          <>
            <span className="text-sm">Forget this for good?</span>
            <Button
              size="sm"
              variant="destructive"
              autoFocus
              disabled={isBusy}
              onClick={() => void apply()}
            >
              Forget
            </Button>
          </>
        )}
        {mode !== 'show' && (
          <Button size="sm" variant="ghost" disabled={isBusy} onClick={() => setMode('show')}>
            Cancel
          </Button>
        )}
      </div>
    </li>
  );
}

function Memories() {
  const request = useUserApi();
  const [memories, setMemories] = useState<Memory[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mounted = useRef(true);

  const load = useCallback(async () => {
    try {
      const data = await request<{ memories: Memory[] }>('memories');
      if (mounted.current) setMemories(data.memories);
    } catch (e) {
      if (mounted.current) setError(message(e));
    }
  }, [request]);

  useEffect(() => {
    mounted.current = true;
    void load();
    return () => {
      mounted.current = false;
    };
  }, [load]);

  const change = async (memory: Memory, text?: string) => {
    try {
      const data = await request<{ memories: Memory[] }>('memories', 'POST', {
        path: memory.path,
        shown_text: memory.text,
        ...(text === undefined ? {} : { text }),
      });
      if (mounted.current) setMemories(data.memories);
      toast.success(text === undefined ? 'Forgotten.' : 'Saved.');
      return true;
    } catch (e) {
      toast.error(message(e));
      // It may have changed or gone meanwhile: show what is there now.
      void load();
      return false;
    }
  };

  if (error) return <p className="text-sm text-destructive">{error}</p>;
  if (!memories) return <p className="text-sm text-muted-foreground">Loading…</p>;
  if (memories.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">
        Nothing yet. Say &quot;remember that …&quot; in a conversation.
      </p>
    );
  }
  return (
    <ul className="space-y-2">
      {memories.map((memory) => (
        <MemoryItem key={memory.path} memory={memory} onChange={change} />
      ))}
    </ul>
  );
}

/** The two optional questions at the end of the first setup. */
export function ProfileQuestions() {
  const { key } = useOwner();
  return <ProfileForm key={key} short />;
}

export function YouSettings() {
  const { isConnected, key } = useOwner();
  return (
    <div className="space-y-6" key={key}>
      <div>
        <h3 className="mb-1 text-lg font-medium">You</h3>
        <p className="text-sm text-muted-foreground">
          gptme reads this at the start of each new conversation. It is saved on the server you are
          connected to.
        </p>
      </div>
      {isConnected ? (
        <>
          <ProfileForm />
          <Separator />
          <div className="space-y-3">
            <h4 className="text-sm font-medium">What gptme remembers</h4>
            <Memories />
          </div>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">Connect to a server to see and change it.</p>
      )}
    </div>
  );
}
