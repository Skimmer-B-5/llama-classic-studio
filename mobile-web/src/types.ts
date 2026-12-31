export type AccentSeed = 'sage' | 'cobalt' | 'terracotta' | 'obsidian';
export type ThemeMode = 'system' | 'dark' | 'light';

export interface ModelLite {
  id: string;
  display_name: string;
  path: string;
  quant: string;
  size_bytes: number;
  thinking_enabled: boolean;
}

export interface ServerStateLite {
  status: 'stopped' | 'starting' | 'ready' | 'error';
  loaded_model_path: string;
  loaded_model_name: string;
  thinking_enabled: boolean;
  error_msg?: string | null;
}

export interface MessageVersionLite {
  content: string;
  reasoning?: string | null;
  tokens_per_sec?: number | null;
  ttft_ms?: number | null;
  stop_reason?: string | null;
}

export interface ChatMessageLite {
  id: number;
  role: 'user' | 'assistant' | 'system';
  versions: MessageVersionLite[];
  selected_version: number;
}

export interface StoryFolderLite {
  id: string;
  name: string;
}

export interface ChatSummaryLite {
  id: string;
  title: string;
  story_folder_id?: string | null;
  message_count: number;
  last_model_path: string;
  has_summary: boolean;
  summary_tokens: number;
  created_at: number;
}

export interface ChatDetailLite {
  id: string;
  title: string;
  system_prompt: string;
  last_model_path: string;
  n_ctx: number;
  temp: number;
  n_predict: number;
  reasoning_budget: number;
  messages: ChatMessageLite[];
  summary_content?: string | null;
  summary_tokens: number;
}

export interface BootstrapPayload {
  version: string;
  server: ServerStateLite;
  models: ModelLite[];
  folders: StoryFolderLite[];
  chats: ChatSummaryLite[];
  active_chat_id: string;
  is_generating: boolean;
  active_stream_chat_id?: string | null;
}
