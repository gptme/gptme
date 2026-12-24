import { useApi } from '@/contexts/ApiContext';
import { conversations$, updateConversation } from '@/stores/conversations';
import { useForm, useFieldArray } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { formSchema, type FormSchema } from '@/schemas/conversationSettings';
import { toast } from 'sonner';
import type { ChatConfig } from '@/types/api';
import { useEffect, useRef, useState } from 'react';
import { use$ } from '@legendapp/state/react';
import { demoConversations } from '@/democonversations';

export const chatConfigToFormValues = (config: ChatConfig | null | undefined): FormSchema => ({
  chat: {
    name: config?.chat.name || '',
    model: config?.chat.model || '',
    tools: config?.chat.tools?.map((tool) => ({ name: tool })) || [],
    // Preserve the absence of an explicit format: null means "use the model default".
    tool_format: config?.chat.tool_format ?? null,
    stream: config?.chat.stream ?? true,
    interactive: config?.chat.interactive ?? false,
    workspace: config?.chat.workspace || '',
    system_prompt: config?.chat.system_prompt || '',
    temperature: config?.chat.temperature ?? undefined,
    top_p: config?.chat.top_p ?? undefined,
    max_tokens: config?.chat.max_tokens ?? undefined,
    env: config?.env ? Object.entries(config.env).map(([key, value]) => ({ key, value })) : [],
  },
  mcp: {
    // Without its own [mcp] a conversation runs the user/project config, so the
    // switches show that. Inherited servers are listed separately, read-only.
    enabled: (config?.mcp ?? config?.inherited_mcp)?.enabled ?? false,
    auto_start: (config?.mcp ?? config?.inherited_mcp)?.auto_start ?? false,
    servers:
      config?.mcp?.servers?.map((server) => ({
        ...server,
        name: server.name || '',
        enabled: server.enabled ?? false,
        command: server.command || '',
        args: formatServerArgs(server.args),
        // Carry the original argv with the form row so renames, reorders and
        // removals cannot make an unchanged field resolve to another server.
        originalArgs: server.args ?? [],
        // Keep unedited transport settings with their row across renames/reorders.
        originalServer: { ...server },
        env: server.env ? Object.entries(server.env).map(([key, value]) => ({ key, value })) : [],
      })) || [],
  },
});

const formatServerArgs = (args: string[] | null | undefined): string => args?.join(', ') ?? '';

/**
 * Resolve the argv array for a server from its editable text field.
 *
 * The text field is a display representation, so an unchanged field must map
 * back to the exact original argv. Only a deliberately edited field is parsed
 * on commas, and that parse is documented as lossy for arguments that contain
 * commas, significant whitespace, or empty strings.
 */
const resolveServerArgs = (text: string, originalArgs: string[] | undefined): string[] => {
  if (originalArgs && text === formatServerArgs(originalArgs)) {
    return originalArgs;
  }
  return text
    .split(',')
    .map((arg) => arg.trim())
    .filter(Boolean);
};

export const formValuesToChatConfig = (
  values: FormSchema,
  originalConfig: ChatConfig
): ChatConfig => {
  const originalSystemPrompt = originalConfig.chat.system_prompt || '';

  const toolsStringArray = values.chat.tools?.map((tool) => tool.name);
  const newTools = toolsStringArray?.length ? toolsStringArray : null;
  const systemPromptInput = values.chat.system_prompt || '';
  const newSystemPrompt = systemPromptInput.trim()
    ? systemPromptInput
    : originalSystemPrompt
      ? ''
      : null;
  const newEnv =
    values.chat.env?.reduce(
      (acc, { key, value }) => {
        if (key.trim()) acc[key.trim()] = value;
        return acc;
      },
      {} as Record<string, string>
    ) || {};

  const newMcpServers = values.mcp?.servers?.map((server) => ({
    ...server.originalServer,
    ...(server.url !== undefined ? { url: server.url } : {}),
    ...(server.headers !== undefined ? { headers: server.headers } : {}),
    name: server.name,
    enabled: server.enabled,
    command: server.command,
    args: resolveServerArgs(server.args, server.originalArgs),
    env:
      server.env?.reduce(
        (acc, { key, value }) => {
          if (key.trim()) acc[key.trim()] = value;
          return acc;
        },
        {} as Record<string, string>
      ) || {},
  }));

  const result: ChatConfig = {
    ...originalConfig,
    chat: {
      ...originalConfig.chat,
      name: values.chat.name || null,
      model: values.chat.model || null,
      tools: newTools,
      tool_format: values.chat.tool_format ?? null,
      stream: values.chat.stream,
      interactive: values.chat.interactive,
      workspace: values.chat.workspace,
      system_prompt: newSystemPrompt,
      temperature: values.chat.temperature ?? null,
      top_p: values.chat.top_p ?? null,
      max_tokens: values.chat.max_tokens ?? null,
    },
    env: newEnv,
  };

  // New conversations omit [mcp] so they inherit user/project servers (#5467).
  // Only a changed section is sent: echoing the untouched form on an unrelated
  // save would end that inheritance, while a changed one (including enabled=false)
  // is an explicit override (#5490).
  const defaults = chatConfigToFormValues(originalConfig).mcp;
  const inheritingMcp =
    originalConfig.mcp == null &&
    values.mcp.enabled === defaults.enabled &&
    values.mcp.auto_start === defaults.auto_start &&
    !values.mcp.servers?.length;
  if (inheritingMcp) {
    delete (result as Partial<ChatConfig>).mcp;
  } else {
    delete result.inherited_mcp;
    result.mcp = {
      enabled: values.mcp.enabled,
      auto_start: values.mcp.auto_start,
      servers: newMcpServers || [],
    };
  }
  return result;
};

export const useConversationSettings = (conversationId: string, serverId?: string) => {
  const { api: primaryApi, getClient } = useApi();
  const conversation$ = conversations$.get(conversationId);
  // Load and save through the server that owns the conversation, as
  // useConversation does. The primary client would 404, or overwrite a
  // same-id conversation's config on the primary server (#6149).
  const storedOwner = use$(conversation$?.serverId);
  const ownerId = serverId ?? storedOwner;
  const api = ownerId ? getClient(ownerId) : primaryApi;
  // The connection that matters is the owning server's: waiting on the primary's
  // would stall the load while the owner is reachable and the primary is not.
  const isConnected = use$(api.isConnected$);
  const storedConfig = use$(conversation$?.chatConfig);
  // The conversation cache is keyed by ID alone, so its config belongs to
  // whichever server last wrote the entry. A same-ID conversation on another
  // server must not be shown, or saved over, with that config.
  // An owner-less entry is trusted only when no owner is requested either;
  // otherwise its config may have come from any server.
  const cacheBelongsToOwner = storedOwner === ownerId;
  // Writes re-read the live owner instead of reusing the render's answer: a load
  // or save can resolve after the entry moved to a same-ID conversation on
  // another server, and the entry is keyed by ID alone, so a captured decision
  // would write that server's config or transcript into the wrong entry.
  const ownsCacheEntry = () => conversation$?.serverId.peek() === ownerId;
  // A config loaded for an owner the cache entry does not belong to stays local.
  const [ownerConfig, setOwnerConfig] = useState<{ ownerId?: string; config: ChatConfig } | null>(
    null
  );
  const chatConfig = cacheBelongsToOwner
    ? storedConfig
    : ownerConfig && ownerConfig.ownerId === ownerId
      ? ownerConfig.config
      : undefined;
  const [configError, setConfigError] = useState<string | null>(null);
  const [isLoadingConfig, setIsLoadingConfig] = useState(false);
  const loadRequestIdRef = useRef(0);

  const form = useForm<FormSchema>({
    resolver: zodResolver(formSchema),
    defaultValues: chatConfigToFormValues(chatConfig),
  });

  const toolFields = useFieldArray({
    control: form.control,
    name: 'chat.tools',
  });

  const envFields = useFieldArray({
    control: form.control,
    name: 'chat.env',
  });

  const serverFields = useFieldArray({
    control: form.control,
    name: 'mcp.servers',
  });

  // Reset form when chatConfig loads or changes, or when conversation changes
  // Note: We intentionally exclude 'form' from dependencies to prevent multiple resets
  useEffect(() => {
    form.reset(chatConfigToFormValues(chatConfig));
  }, [chatConfig, conversationId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Reset error and loading state when the conversation or its owning server
  // changes. The hook instance survives switches, so an in-flight load for the
  // previous conversation or server must not keep the next one from loading its
  // own config, or fill it with the old owner's response.
  useEffect(() => {
    loadRequestIdRef.current += 1;
    setConfigError(null);
    setIsLoadingConfig(false);
    setOwnerConfig(null);
  }, [conversationId, ownerId]);

  // A config that arrived by another path (e.g. useConversation) supersedes an
  // earlier failed load; otherwise the panel keeps showing the stale error.
  // Depend on configError too: both hooks may request the same config, and a
  // failure that lands after the other path supplied it must not latch.
  useEffect(() => {
    if (chatConfig && configError) setConfigError(null);
  }, [chatConfig, configError]);

  // A request issued on a previous connection can fail or hang once it drops,
  // and the load below only runs while configError is null and nothing is in
  // flight. On every connection change, invalidate the in-flight request (its
  // late result is ignored) and clear a stale error, so a (re)connect retries.
  useEffect(() => {
    loadRequestIdRef.current += 1;
    setIsLoadingConfig(false);
    if (isConnected) setConfigError(null);
  }, [isConnected]);

  // Load the chat config if it's not already loaded
  useEffect(() => {
    // Skip loading config for demo conversations
    const isDemo = demoConversations.some((conv) => conv.id === conversationId);

    // Wait for the API connection: getChatConfig throws "Not connected to API"
    // before it, and the error would latch until the conversation changes.
    if (isConnected && !chatConfig && !isLoadingConfig && !isDemo && !configError) {
      const requestId = ++loadRequestIdRef.current;
      setIsLoadingConfig(true);
      setConfigError(null);

      api
        .getChatConfig(conversationId)
        .then((config) => {
          if (requestId !== loadRequestIdRef.current) return;
          if (ownsCacheEntry()) updateConversation(conversationId, { chatConfig: config });
          else setOwnerConfig({ ownerId, config });
          setConfigError(null);
        })
        .catch((error) => {
          if (requestId !== loadRequestIdRef.current) return;
          // Another path (e.g. useConversation) may have supplied the config
          // while this request was in flight. A late failure must not hide
          // valid settings behind "Failed to Load Configuration". Read the live
          // value: the effect's `chatConfig` closure may predate that update.
          // A cached config that belongs to another server is not this owner's
          // config: ignoring the error for it would leave neither a config nor
          // an error, and the load would retry forever.
          if (ownsCacheEntry() && conversation$?.chatConfig.peek()) return;
          console.error('Failed to load chat config:', error);
          const errorMessage =
            error instanceof Error ? error.message : 'Failed to load configuration';
          setConfigError(errorMessage);
        })
        .finally(() => {
          if (requestId !== loadRequestIdRef.current) return;
          setIsLoadingConfig(false);
        });
    }
    // `chatConfig` mirrors `conversation$?.chatConfig`; the catch reads the
    // observable live to avoid a stale closure, and re-running the whole load
    // on that node's identity is not wanted.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    api,
    isConnected,
    chatConfig,
    conversationId,
    isLoadingConfig,
    configError,
    cacheBelongsToOwner,
    ownerId,
  ]);

  const onSubmit = async (values: FormSchema) => {
    const originalConfig = chatConfig;
    if (!originalConfig) {
      console.error('Original chatConfig not found, cannot submit.');
      toast.error('Cannot save settings: Original configuration missing.');
      return;
    }

    const originalTools = originalConfig.chat.tools;
    const originalSystemPrompt = originalConfig.chat.system_prompt || '';
    const newConfig: ChatConfig = formValuesToChatConfig(values, originalConfig);

    try {
      await api.updateChatConfig(conversationId, newConfig);

      // Another workspace can bring another project config, so the inherited
      // MCP state shown in the form must be read again.
      let savedConfig = newConfig;
      if (newConfig.inherited_mcp && originalConfig.chat.workspace !== newConfig.chat.workspace) {
        try {
          savedConfig = await api.getChatConfig(conversationId);
        } catch (error) {
          // The save itself succeeded; only the inherited state stays stale.
          console.warn('Failed to reload chat config:', error);
        }
      }

      const toolsChanged =
        JSON.stringify(originalTools?.slice().sort()) !==
        JSON.stringify(newConfig.chat.tools?.slice().sort());
      const mcpChanged =
        originalConfig.mcp?.enabled !== newConfig.mcp?.enabled ||
        originalConfig.mcp?.auto_start !== newConfig.mcp?.auto_start;
      const mcpServersChanged =
        JSON.stringify(originalConfig.mcp?.servers?.slice().sort()) !==
        JSON.stringify(newConfig.mcp?.servers?.slice().sort());
      const systemPromptChanged = originalSystemPrompt !== (newConfig.chat.system_prompt || '');

      if (toolsChanged || mcpChanged || mcpServersChanged || systemPromptChanged) {
        const conversationData = await api.getConversation(conversationId);
        if (ownsCacheEntry()) updateConversation(conversationId, { data: conversationData });
      }
      // Replace instead of merging: a merge keeps keys the saved config dropped
      // (such as inherited_mcp) and does not reset the form.
      if (ownsCacheEntry()) conversations$.get(conversationId)?.chatConfig.set(savedConfig);
      else setOwnerConfig({ ownerId, config: savedConfig });
      toast.success('Settings updated successfully!');
    } catch (error) {
      console.error('Failed to update chat config:', error);
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';
      toast.error(`Failed to update settings: ${errorMessage}`);
    }
  };

  return {
    form,
    toolFields,
    envFields,
    serverFields,
    onSubmit,
    chatConfig,
    configError,
    isLoadingConfig,
  };
};
