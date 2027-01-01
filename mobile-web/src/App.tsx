import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Drawer } from './components/Drawer';
import { Markdown } from './components/Markdown';
import type {
  AccentSeed,
  BootstrapPayload,
  ChatDetailLite,
  ChatMessageLite,
  ThemeMode,
} from './types';

const TOKEN_KEY = 'orchord_remote_token';
const ACCENT_KEY = 'orchord_remote_accent';
const THEME_KEY = 'orchord_remote_theme';

function apiHeaders(token: string, json = true): HeadersInit {
  const h: Record<string, string> = {
    'ngrok-skip-browser-warning': 'true',
  };
  if (token) h['Authorization'] = `Bearer ${token}`;
  if (json) h['Content-Type'] = 'application/json';
  return h;
}

function fmtSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  return `${Math.round(bytes / 1024 ** 2)} MB`;
}

const ACCENT_DOTS: { id: AccentSeed; label: string; color: string }[] = [
  { id: 'sage', label: 'Sage', color: '#2f6b55' },
  { id: 'cobalt', label: 'Cobalt', color: '#2457a7' },
  { id: 'terracotta', label: 'Terracotta', color: '#a14b32' },
  { id: 'obsidian', label: 'Obsidian', color: '#3c4248' },
];

export function App() {
  const [token, setToken] = useState<string>(() => {
    // Prefer URL fragment (#token=...) so secrets are never sent to HTTP proxies/ngrok logs.
    const hashParams = new URLSearchParams(window.location.hash.replace(/^#/, ''));
    const hashTok = hashParams.get('token');
    if (hashTok) {
      localStorage.setItem(TOKEN_KEY, hashTok);
      window.history.replaceState({}, '', `${window.location.pathname}${window.location.search}`);
      return hashTok;
    }
    const params = new URLSearchParams(window.location.search);
    const urlTok = params.get('token');
    if (urlTok) {
      localStorage.setItem(TOKEN_KEY, urlTok);
      params.delete('token');
      const clean = params.toString();
      window.history.replaceState({}, '', `${window.location.pathname}${clean ? `?${clean}` : ''}`);
      return urlTok;
    }
    return localStorage.getItem(TOKEN_KEY) || '';
  });
  const [pinInput, setPinInput] = useState('');
  const [authError, setAuthError] = useState('');
  const [authBusy, setAuthBusy] = useState(false);

  const [accent, setAccent] = useState<AccentSeed>(
    () => (localStorage.getItem(ACCENT_KEY) as AccentSeed) || 'sage'
  );
  const [themeMode, setThemeMode] = useState<ThemeMode>(
    () => (localStorage.getItem(THEME_KEY) as ThemeMode) || 'system'
  );

  const [boot, setBoot] = useState<BootstrapPayload | null>(null);
  const [activeChat, setActiveChat] = useState<ChatDetailLite | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [modelSheetOpen, setModelSheetOpen] = useState(false);
  const [summarySheetOpen, setSummarySheetOpen] = useState(false);
  const [settingsSheetOpen, setSettingsSheetOpen] = useState(false);
  const [summaryDraft, setSummaryDraft] = useState('');
  const [summaryBusy, setSummaryBusy] = useState(false);
  const [sysPromptDraft, setSysPromptDraft] = useState('');
  const [tempDraft, setTempDraft] = useState(0.8);
  const [maxTokDraft, setMaxTokDraft] = useState(1024);
  const [thinkBudgetDraft, setThinkBudgetDraft] = useState(256);
  const [chatSearch, setChatSearch] = useState('');
  const [draft, setDraft] = useState('');
  const [editingMsgId, setEditingMsgId] = useState<number | null>(null);
  const [editingDraft, setEditingDraft] = useState('');
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [expandedThink, setExpandedThink] = useState<Record<number, boolean>>({});
  const [streaming, setStreaming] = useState(false);
  const [toast, setToast] = useState('');
  const [showJumpBottom, setShowJumpBottom] = useState(false);

  const scrollerRef = useRef<HTMLDivElement>(null);
  const bottomSentinelRef = useRef<HTMLDivElement>(null);
  const modelDialogRef = useRef<HTMLDialogElement>(null);
  const summaryDialogRef = useRef<HTMLDialogElement>(null);
  const settingsDialogRef = useRef<HTMLDialogElement>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? '' : cur)), 2600);
  }, []);

  // Theme & dynamic Material 3 accent sync
  useEffect(() => {
    localStorage.setItem(ACCENT_KEY, accent);
    document.documentElement.setAttribute('data-accent', accent);
  }, [accent]);

  useEffect(() => {
    localStorage.setItem(THEME_KEY, themeMode);
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const apply = () => {
      const dark = themeMode === 'dark' || (themeMode === 'system' && mq.matches);
      document.documentElement.setAttribute('data-theme', dark ? 'dark' : 'light');
    };
    apply();
    mq.addEventListener('change', apply);
    return () => mq.removeEventListener('change', apply);
  }, [themeMode]);

  // Modal dialogs sync
  useEffect(() => {
    const d = modelDialogRef.current;
    if (!d) return;
    if (modelSheetOpen && !d.open) d.showModal();
    else if (!modelSheetOpen && d.open) d.close();
  }, [modelSheetOpen]);

  useEffect(() => {
    const d = summaryDialogRef.current;
    if (!d) return;
    if (summarySheetOpen && !d.open) d.showModal();
    else if (!summarySheetOpen && d.open) d.close();
  }, [summarySheetOpen]);

  useEffect(() => {
    const d = settingsDialogRef.current;
    if (!d) return;
    if (settingsSheetOpen && !d.open) d.showModal();
    else if (!settingsSheetOpen && d.open) d.close();
  }, [settingsSheetOpen]);

  // Scroll-position-aware jump-to-bottom pill (IntersectionObserver)
  useEffect(() => {
    const root = scrollerRef.current;
    const sent = bottomSentinelRef.current;
    if (!root || !sent) return;
    const obs = new IntersectionObserver(
      (entries) => setShowJumpBottom(!entries[0]?.isIntersecting),
      { root, threshold: 0.05 }
    );
    obs.observe(sent);
    return () => obs.disconnect();
  }, [activeChat?.id]);

  const scrollToBottom = useCallback((smooth = true) => {
    bottomSentinelRef.current?.scrollIntoView({ behavior: smooth ? 'smooth' : 'instant' });
  }, []);

  const loadChatDetail = useCallback(
    async (chatId: string, tok = token) => {
      const res = await fetch(`/api/chats/${encodeURIComponent(chatId)}`, {
        headers: apiHeaders(tok, false),
      });
      if (res.status === 401) {
        setToken('');
        localStorage.removeItem(TOKEN_KEY);
        return;
      }
      if (!res.ok) return;
      const data: ChatDetailLite = await res.json();
      setActiveChat(data);
      setSummaryDraft(data.summary_content || '');
      setSysPromptDraft(data.system_prompt || '');
      setTempDraft(data.temp ?? 0.8);
      setMaxTokDraft(data.n_predict ?? 1024);
      setThinkBudgetDraft(data.reasoning_budget ?? 256);
      requestAnimationFrame(() => scrollToBottom(false));
    },
    [token, scrollToBottom]
  );

  const refreshBootstrap = useCallback(
    async (tok = token, loadActive = false) => {
      if (!tok) return;
      try {
        const res = await fetch('/api/bootstrap', { headers: apiHeaders(tok, false) });
        if (res.status === 401) {
          setToken('');
          localStorage.removeItem(TOKEN_KEY);
          setBoot(null);
          return;
        }
        if (!res.ok) return;
        const data: BootstrapPayload = await res.json();
        setBoot(data);
        if (loadActive && data.active_chat_id) {
          await loadChatDetail(data.active_chat_id, tok);
        }
      } catch {
        // transient network hiccup
      }
    },
    [token, loadChatDetail]
  );

  useEffect(() => {
    if (!token) return;
    refreshBootstrap(token, true);
    const id = window.setInterval(() => {
      if (!streaming) refreshBootstrap(token, false);
    }, 4500);
    return () => window.clearInterval(id);
  }, [token, streaming, refreshBootstrap]);

  const submitPin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError('');
    setAuthBusy(true);
    try {
      const res = await fetch('/api/auth/pin', {
        method: 'POST',
        headers: apiHeaders('', true),
        body: JSON.stringify({ pin: pinInput.trim() }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.token) {
        setAuthError(data.error || 'Invalid PIN');
        return;
      }
      localStorage.setItem(TOKEN_KEY, data.token);
      setToken(data.token);
      setPinInput('');
    } catch {
      setAuthError('Could not reach Orchord on PC');
    } finally {
      setAuthBusy(false);
    }
  };

  const runStreamRequest = useCallback(
    async (endpoint: string, payload: Record<string, unknown>) => {
      if (!token || streaming) return;
      streamAbortRef.current?.abort();
      const ctrl = new AbortController();
      streamAbortRef.current = ctrl;
      setStreaming(true);

      try {
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: apiHeaders(token, true),
          body: JSON.stringify(payload),
          signal: ctrl.signal,
        });
        if (!res.ok || !res.body) {
          const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
          notify(err.error || 'Generation failed');
          return;
        }
        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let buf = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const raw of lines) {
            const line = raw.trim();
            if (!line.startsWith('data:')) continue;
            const jsonStr = line.slice(5).trim();
            if (!jsonStr || jsonStr === '[DONE]') continue;
            try {
              const ev = JSON.parse(jsonStr);
              if (ev.type === 'snapshot' && ev.chat) {
                setActiveChat(ev.chat);
                requestAnimationFrame(() => scrollToBottom(false));
              } else if (ev.type === 'delta') {
                setActiveChat((prev) => {
                  if (!prev || prev.id !== ev.chat_id) return prev;
                  const msgs = prev.messages.map((m) => {
                    if (m.id !== ev.msg_id) return m;
                    const vs = m.versions.map((v, idx) =>
                      idx === m.selected_version
                        ? {
                            ...v,
                            content:
                              typeof ev.content_delta === 'string'
                                ? v.content + ev.content_delta
                                : (ev.content ?? v.content),
                            reasoning:
                              typeof ev.reasoning_delta === 'string' && ev.reasoning_delta.length > 0
                                ? (v.reasoning || '') + ev.reasoning_delta
                                : v.reasoning,
                          }
                        : v
                    );
                    return { ...m, versions: vs };
                  });
                  return { ...prev, messages: msgs };
                });
                const root = scrollerRef.current;
                if (root && root.scrollHeight - root.scrollTop - root.clientHeight < 160) {
                  scrollToBottom(false);
                }
              } else if (ev.type === 'done' && ev.chat) {
                setActiveChat(ev.chat);
              } else if (ev.type === 'error') {
                notify(ev.message || 'Backend error');
              }
            } catch {
              // ignore partial frame
            }
          }
        }
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          notify('Connection interrupted');
        }
      } finally {
        setStreaming(false);
        streamAbortRef.current = null;
        refreshBootstrap(token, false);
      }
    },
    [token, streaming, notify, refreshBootstrap, scrollToBottom]
  );

  const sendMessage = () => {
    const text = draft.trim();
    if (!text || !activeChat || streaming) return;
    setDraft('');
    if (composerRef.current) composerRef.current.style.height = 'auto';
    runStreamRequest(`/api/chats/${encodeURIComponent(activeChat.id)}/send`, { content: text });
  };

  const stopGeneration = async () => {
    streamAbortRef.current?.abort();
    await fetch('/api/stream/stop', { method: 'POST', headers: apiHeaders(token, false) }).catch(() => {});
    setStreaming(false);
  };

  const createNewChat = async () => {
    const res = await fetch('/api/chats', {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({ title: 'Untitled Chat' }),
    });
    if (res.ok) {
      const data: ChatDetailLite = await res.json();
      setActiveChat(data);
      setDrawerOpen(false);
      await refreshBootstrap(token, false);
      notify('New chat created');
    }
  };

  const deleteChat = async (id: string) => {
    const res = await fetch(`/api/chats/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      headers: apiHeaders(token, false),
    });
    if (res.ok) {
      const data = await res.json();
      await refreshBootstrap(token, false);
      if (data.active_chat_id) await loadChatDetail(data.active_chat_id, token);
      notify('Chat deleted');
    }
  };

  const renameChat = async (id: string, title: string) => {
    const clean = title.trim();
    setRenamingId(null);
    if (!clean) return;
    await fetch(`/api/chats/${encodeURIComponent(id)}/rename`, {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({ title: clean }),
    });
    setActiveChat((prev) => (prev && prev.id === id ? { ...prev, title: clean } : prev));
    refreshBootstrap(token, false);
  };

  const loadModel = async (path: string) => {
    setModelSheetOpen(false);
    notify('Loading model on PC...');
    await fetch('/api/models/load', {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({ path }),
    });
    setTimeout(() => refreshBootstrap(token, false), 600);
  };

  const ejectModel = async () => {
    await fetch('/api/models/eject', { method: 'POST', headers: apiHeaders(token, false) });
    notify('Model ejected');
    refreshBootstrap(token, false);
  };

  const toggleThinking = async (enabled: boolean) => {
    await fetch('/api/models/thinking', {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({ enabled }),
    });
    setBoot((prev) =>
      prev ? { ...prev, server: { ...prev.server, thinking_enabled: enabled } } : prev
    );
    notify(enabled ? 'Thinking ON' : 'Thinking OFF');
  };

  const saveEditMessage = async (msgId: number) => {
    if (!activeChat) return;
    const res = await fetch(
      `/api/chats/${encodeURIComponent(activeChat.id)}/messages/${msgId}/edit`,
      {
        method: 'POST',
        headers: apiHeaders(token, true),
        body: JSON.stringify({ content: editingDraft }),
      }
    );
    if (res.ok) {
      setActiveChat(await res.json());
      setEditingMsgId(null);
      setEditingDraft('');
    }
  };

  const deleteMessage = async (msgId: number) => {
    if (!activeChat) return;
    const res = await fetch(
      `/api/chats/${encodeURIComponent(activeChat.id)}/messages/${msgId}`,
      { method: 'DELETE', headers: apiHeaders(token, false) }
    );
    if (res.ok) setActiveChat(await res.json());
  };

  const switchVersion = async (msgId: number, dir: number) => {
    if (!activeChat) return;
    const res = await fetch(
      `/api/chats/${encodeURIComponent(activeChat.id)}/messages/${msgId}/version`,
      {
        method: 'POST',
        headers: apiHeaders(token, true),
        body: JSON.stringify({ delta: dir }),
      }
    );
    if (res.ok) setActiveChat(await res.json());
  };

  const saveSummary = async () => {
    if (!activeChat) return;
    const res = await fetch(`/api/chats/${encodeURIComponent(activeChat.id)}/summary`, {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({ content: summaryDraft }),
    });
    if (res.ok) {
      setActiveChat(await res.json());
      notify('Summary saved & synced to PC');
    }
  };

  const continueFromSummary = async () => {
    if (!activeChat) return;
    const res = await fetch(`/api/chats/${encodeURIComponent(activeChat.id)}/summary/continue`, {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({ content: summaryDraft }),
    });
    if (res.ok) {
      const next: ChatDetailLite = await res.json();
      setActiveChat(next);
      setSummarySheetOpen(false);
      refreshBootstrap(token, false);
      notify('Opened continuation chat');
    }
  };

  const generateSummary = async () => {
    if (!activeChat || summaryBusy) return;
    setSummaryBusy(true);
    try {
      const res = await fetch(`/api/chats/${encodeURIComponent(activeChat.id)}/summary/generate`, {
        method: 'POST',
        headers: apiHeaders(token, true),
        body: JSON.stringify({ mode: 'balanced' }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        notify(data.error || 'Summary generation failed');
        return;
      }
      setActiveChat(data);
      setSummaryDraft(data.summary_content || '');
      refreshBootstrap(token, false);
      notify('Summary generated & synced');
    } finally {
      setSummaryBusy(false);
    }
  };

  const saveChatSettings = async () => {
    if (!activeChat) return;
    const res = await fetch(`/api/chats/${encodeURIComponent(activeChat.id)}/settings`, {
      method: 'POST',
      headers: apiHeaders(token, true),
      body: JSON.stringify({
        system_prompt: sysPromptDraft,
        temp: tempDraft,
        n_predict: maxTokDraft,
        reasoning_budget: thinkBudgetDraft,
      }),
    });
    if (res.ok) {
      setActiveChat(await res.json());
      setSettingsSheetOpen(false);
      notify('Chat settings saved to PC');
    }
  };

  const branchChat = async () => {
    if (!activeChat) return;
    const res = await fetch(`/api/chats/${encodeURIComponent(activeChat.id)}/branch`, {
      method: 'POST',
      headers: apiHeaders(token, false),
    });
    if (res.ok) {
      const next: ChatDetailLite = await res.json();
      setActiveChat(next);
      setSettingsSheetOpen(false);
      refreshBootstrap(token, false);
      notify('Branched chat');
    }
  };

  const filteredChats = useMemo(() => {
    const list = boot?.chats ?? [];
    const q = chatSearch.trim().toLowerCase();
    if (!q) return list;
    return list.filter((c) => c.title.toLowerCase().includes(q));
  }, [boot?.chats, chatSearch]);

  // ---------- Pairing PIN Screen ----------
  if (!token) {
    return (
      <main
        className="min-h-dvh flex items-center justify-center p-5 safe-top safe-bottom"
        style={{ background: 'var(--m3-surface)' }}
      >
        <form
          onSubmit={submitPin}
          className="w-full max-w-sm rounded-[28px] p-6 border flex flex-col gap-4"
          style={{
            background: 'var(--m3-surface-low)',
            borderColor: 'var(--m3-outline-soft)',
          }}
        >
          <div className="flex items-center gap-3">
            <div
              className="w-11 h-11 rounded-2xl flex items-center justify-center font-semibold text-lg"
              style={{ background: 'var(--m3-primary-container)', color: 'var(--m3-on-primary-container)' }}
            >
              O
            </div>
            <div>
              <h1 className="text-xl font-semibold leading-tight font-display">Orchord Lite</h1>
              <p className="text-xs" style={{ color: 'var(--m3-on-surface-variant)' }}>
                Enter the 6-digit PIN shown on your PC
              </p>
            </div>
          </div>

          <label htmlFor="pin-field" className="sr-only">
            6-digit pairing PIN
          </label>
          <input
            id="pin-field"
            type="text"
            inputMode="numeric"
            autoComplete="one-time-code"
            maxLength={6}
            value={pinInput}
            onChange={(e) => setPinInput(e.target.value.replace(/\D/g, '').slice(0, 6))}
            placeholder="000000"
            className="w-full text-center text-2xl tracking-[0.35em] font-mono rounded-2xl px-4 py-3 border outline-none"
            style={{
              background: 'var(--m3-surface-container)',
              borderColor: 'var(--m3-outline)',
              color: 'var(--m3-on-surface)',
            }}
          />

          {authError && (
            <p className="text-xs text-center font-medium" style={{ color: 'var(--m3-error)' }}>
              {authError}
            </p>
          )}

          <button
            type="submit"
            disabled={authBusy || pinInput.length < 6}
            className="w-full rounded-full py-3 text-sm font-semibold cursor-pointer disabled:opacity-50"
            style={{ background: 'var(--m3-primary)', color: 'var(--m3-on-primary)' }}
          >
            {authBusy ? 'Connecting...' : 'Pair & Open Chats'}
          </button>
        </form>
      </main>
    );
  }

  const srv = boot?.server;
  const serverReady = srv?.status === 'ready';
  const modelLabel =
    srv?.status === 'starting'
      ? 'Loading...'
      : srv?.loaded_model_name
        ? srv.loaded_model_name.slice(0, 22)
        : 'Select model';

  return (
    <div className="h-dvh flex flex-col overflow-hidden" style={{ background: 'var(--m3-surface)' }}>
      {/* Top Expressive App Bar */}
      <header
        className="safe-top pb-2 flex items-center justify-between gap-2 border-b shrink-0"
        style={{
          background: 'var(--m3-surface-low)',
          borderColor: 'var(--m3-outline-soft)',
        }}
      >
        <div className="flex items-center gap-1 min-w-0">
          <button
            type="button"
            className="tap-icon cursor-pointer"
            aria-label="Open chats menu"
            onClick={() => setDrawerOpen(true)}
          >
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M4 7h16M4 12h16M4 17h10" strokeLinecap="round" />
            </svg>
          </button>
          <button
            type="button"
            onClick={() => setModelSheetOpen(true)}
            className="px-3.5 py-2 rounded-full flex items-center gap-2 text-[13px] font-medium cursor-pointer truncate max-w-[54vw]"
            style={{
              background: 'var(--m3-primary-container)',
              color: 'var(--m3-on-primary-container)',
            }}
            aria-label="Select model and thinking mode"
          >
            <span
              className={`w-2 h-2 rounded-full shrink-0 ${srv?.status === 'starting' ? 'pulse-dot' : ''}`}
              style={{
                background:
                  srv?.status === 'ready'
                    ? 'var(--m3-primary)'
                    : srv?.status === 'error'
                      ? 'var(--m3-error)'
                      : 'var(--m3-on-surface-variant)',
              }}
            />
            <span className="truncate">{modelLabel}</span>
          </button>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {activeChat && (
            <>
              <button
                type="button"
                onClick={() => {
                  setSummaryDraft(activeChat.summary_content || '');
                  setSummarySheetOpen(true);
                }}
                className="px-3 py-1.5 rounded-full text-xs font-medium cursor-pointer border"
                style={{
                  background: activeChat.summary_content ? 'var(--m3-surface-high)' : 'transparent',
                  borderColor: 'var(--m3-outline-soft)',
                  color: 'var(--m3-on-surface)',
                }}
              >
                {activeChat.summary_tokens > 0 ? `Summary ${activeChat.summary_tokens}t` : 'Summary'}
              </button>
              <button
                type="button"
                className="tap-icon cursor-pointer"
                aria-label="Chat settings"
                onClick={() => {
                  setSysPromptDraft(activeChat.system_prompt || '');
                  setTempDraft(activeChat.temp ?? 0.8);
                  setMaxTokDraft(activeChat.n_predict ?? 1024);
                  setThinkBudgetDraft(activeChat.reasoning_budget ?? 256);
                  setSettingsSheetOpen(true);
                }}
              >
                <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6" strokeLinecap="round" />
                </svg>
              </button>
            </>
          )}
          <button
            type="button"
            className="tap-icon cursor-pointer"
            aria-label="New chat"
            onClick={createNewChat}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M12 5v14M5 12h14" strokeLinecap="round" />
            </svg>
          </button>
        </div>
      </header>

      {/* Chat Messages Thread */}
      <main
        ref={scrollerRef}
        className="chat-scroll flex-1 overflow-y-auto px-3 py-3 space-y-3 relative"
      >
        {!activeChat || activeChat.messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center px-6 gap-3">
            <div
              className="w-14 h-14 rounded-[20px] flex items-center justify-center text-xl font-semibold"
              style={{ background: 'var(--m3-primary-container)', color: 'var(--m3-on-primary-container)' }}
            >
              O
            </div>
            <h2 className="text-lg font-semibold">Ready to talk</h2>
            <p className="text-sm max-w-xs" style={{ color: 'var(--m3-on-surface-variant)' }}>
              {serverReady
                ? 'Synced live with Orchord on your PC. Pick up any thread or start something new.'
                : 'Tap the model pill above to load a GGUF model on your PC.'}
            </p>
          </div>
        ) : (
          activeChat.messages.map((msg: ChatMessageLite, idx: number) => {
            const cur = msg.versions[msg.selected_version] ?? msg.versions[0];
            if (!cur) return null;
            const isUser = msg.role === 'user';
            const isEditing = editingMsgId === msg.id;
            const hasThink = !!cur.reasoning && cur.reasoning.trim().length > 0;
            const thinkOpen = !!expandedThink[msg.id];
            const isLast = idx === activeChat.messages.length - 1;

            return (
              <article
                key={msg.id}
                className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
              >
                <div
                  className={`max-w-[92%] sm:max-w-[78%] px-4 py-3 ${
                    isUser ? 'rounded-[24px] rounded-br-md' : 'rounded-[24px] rounded-bl-md w-full sm:w-auto'
                  }`}
                  style={{
                    background: isUser ? 'var(--m3-primary-container)' : 'var(--m3-surface-container)',
                    color: isUser ? 'var(--m3-on-primary-container)' : 'var(--m3-on-surface)',
                  }}
                >
                  {hasThink && !isUser && (
                    <div className="mb-2">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedThink((prev) => ({ ...prev, [msg.id]: !prev[msg.id] }))
                        }
                        className="px-2.5 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 cursor-pointer"
                        style={{
                          background: 'var(--m3-surface-high)',
                          color: 'var(--m3-on-surface-variant)',
                        }}
                      >
                        <span>{thinkOpen ? 'Hide thinking' : 'Show thinking'}</span>
                        <span className="text-[10px]">{thinkOpen ? '▲' : '▼'}</span>
                      </button>
                      {thinkOpen && (
                        <div
                          className="mt-2 p-3 rounded-2xl text-xs whitespace-pre-wrap leading-relaxed"
                          style={{
                            background: 'var(--m3-surface-low)',
                            color: 'var(--m3-on-surface-variant)',
                          }}
                        >
                          {cur.reasoning}
                        </div>
                      )}
                    </div>
                  )}

                  {isEditing ? (
                    <div className="flex flex-col gap-2 min-w-[220px]">
                      <textarea
                        value={editingDraft}
                        onChange={(e) => setEditingDraft(e.target.value)}
                        rows={4}
                        className="w-full rounded-2xl p-2.5 text-sm border outline-none"
                        style={{
                          background: 'var(--m3-surface)',
                          borderColor: 'var(--m3-outline)',
                          color: 'var(--m3-on-surface)',
                        }}
                      />
                      <div className="flex gap-2 justify-end">
                        <button
                          type="button"
                          onClick={() => setEditingMsgId(null)}
                          className="px-3 py-1.5 rounded-full text-xs cursor-pointer"
                          style={{ background: 'var(--m3-surface-high)' }}
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          onClick={() => saveEditMessage(msg.id)}
                          className="px-3.5 py-1.5 rounded-full text-xs font-medium cursor-pointer"
                          style={{ background: 'var(--m3-primary)', color: 'var(--m3-on-primary)' }}
                        >
                          Save
                        </button>
                      </div>
                    </div>
                  ) : isUser ? (
                    <p className="text-[15.5px] whitespace-pre-wrap leading-[1.55]">{cur.content}</p>
                  ) : (
                    <div className="font-reading">
                      <Markdown content={cur.content} />
                      {streaming && isLast && <span className="stream-caret" aria-hidden="true" />}
                    </div>
                  )}

                  {!isEditing && !isUser && cur.tokens_per_sec && (
                    <div
                      className="mt-1.5 text-[11px] font-mono"
                      style={{ color: 'var(--m3-on-surface-variant)' }}
                    >
                      {cur.tokens_per_sec.toFixed(1)} tok/s
                      {cur.ttft_ms ? ` · ${cur.ttft_ms}ms` : ''}
                    </div>
                  )}
                </div>

                {/* Compact action row */}
                {!isEditing && !(streaming && isLast) && (
                  <div
                    className="flex flex-wrap items-center gap-1 mt-1 px-1 text-[11px]"
                    style={{ color: 'var(--m3-on-surface-variant)' }}
                  >
                    {msg.versions.length > 1 && (
                      <span className="inline-flex items-center gap-0.5 mr-1 font-mono">
                        <button
                          type="button"
                          className="px-1.5 py-0.5 rounded-full cursor-pointer"
                          disabled={msg.selected_version === 0}
                          onClick={() => switchVersion(msg.id, -1)}
                          aria-label="Previous version"
                        >
                          ‹
                        </button>
                        <span>
                          {msg.selected_version + 1}/{msg.versions.length}
                        </span>
                        <button
                          type="button"
                          className="px-1.5 py-0.5 rounded-full cursor-pointer"
                          disabled={msg.selected_version >= msg.versions.length - 1}
                          onClick={() => switchVersion(msg.id, 1)}
                          aria-label="Next version"
                        >
                          ›
                        </button>
                      </span>
                    )}
                    <button
                      type="button"
                      className="px-2 py-1 rounded-full cursor-pointer"
                      onClick={() => {
                        navigator.clipboard?.writeText(cur.content).catch(() => {});
                        notify('Copied');
                      }}
                    >
                      Copy
                    </button>
                    <button
                      type="button"
                      className="px-2 py-1 rounded-full cursor-pointer"
                      onClick={() => {
                        setEditingMsgId(msg.id);
                        setEditingDraft(cur.content);
                      }}
                    >
                      Edit
                    </button>
                    {!isUser && !streaming && serverReady && (
                      <>
                        <button
                          type="button"
                          className="px-2 py-1 rounded-full cursor-pointer"
                          onClick={() =>
                            runStreamRequest(
                              `/api/chats/${encodeURIComponent(activeChat.id)}/regenerate`,
                              { msg_id: msg.id }
                            )
                          }
                        >
                          Regen
                        </button>
                        {isLast && (
                          <button
                            type="button"
                            className="px-2 py-1 rounded-full cursor-pointer"
                            onClick={() =>
                              runStreamRequest(
                                `/api/chats/${encodeURIComponent(activeChat.id)}/continue`,
                                {}
                              )
                            }
                          >
                            Continue
                          </button>
                        )}
                      </>
                    )}
                    {!streaming && (
                      <button
                        type="button"
                        className="px-2 py-1 rounded-full cursor-pointer"
                        style={{ color: 'var(--m3-error)' }}
                        onClick={() => deleteMessage(msg.id)}
                      >
                        Delete
                      </button>
                    )}
                  </div>
                )}
              </article>
            );
          })
        )}
        <div ref={bottomSentinelRef} className="h-1" />

        {showJumpBottom && (
          <button
            type="button"
            onClick={() => scrollToBottom(true)}
            className="sticky bottom-3 left-1/2 -translate-x-1/2 px-3.5 py-2 rounded-full text-xs font-medium shadow-md cursor-pointer border"
            style={{
              background: 'var(--m3-surface-high)',
              borderColor: 'var(--m3-outline-soft)',
              color: 'var(--m3-on-surface)',
            }}
          >
            Jump to latest ↓
          </button>
        )}
      </main>

      {/* Toast */}
      {toast && (
        <div
          role="status"
          className="mx-auto mb-2 px-4 py-1.5 rounded-full text-xs font-medium shadow-sm"
          style={{
            background: 'var(--m3-on-surface)',
            color: 'var(--m3-surface)',
          }}
        >
          {toast}
        </div>
      )}

      {/* IME-Safe Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          sendMessage();
        }}
        className="safe-bottom pt-2 border-t shrink-0"
        style={{
          background: 'var(--m3-surface-low)',
          borderColor: 'var(--m3-outline-soft)',
        }}
      >
        <div
          className="flex items-end gap-2 rounded-[28px] px-3 py-1.5 border"
          style={{
            background: 'var(--m3-surface-container)',
            borderColor: 'var(--m3-outline-soft)',
          }}
        >
          <label htmlFor="chat-composer" className="sr-only">
            Message
          </label>
          <textarea
            id="chat-composer"
            ref={composerRef}
            rows={1}
            value={draft}
            onChange={(e) => {
              setDraft(e.target.value);
              e.target.style.height = 'auto';
              e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                sendMessage();
              }
            }}
            placeholder={serverReady ? 'Message...' : 'Load a model above first...'}
            className="flex-1 bg-transparent resize-none outline-none py-2 px-1 text-[15.5px] leading-snug max-h-[140px]"
            style={{ color: 'var(--m3-on-surface)' }}
          />
          {streaming ? (
            <button
              type="button"
              onClick={stopGeneration}
              className="rounded-full px-4 h-10 text-xs font-semibold shrink-0 cursor-pointer"
              style={{
                background: 'var(--m3-error-container)',
                color: 'var(--m3-on-error-container)',
              }}
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!draft.trim() || !serverReady}
              className="rounded-full w-10 h-10 flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-40"
              style={{
                background: 'var(--m3-primary)',
                color: 'var(--m3-on-primary)',
              }}
              aria-label="Send message"
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
              </svg>
            </button>
          )}
        </div>
      </form>

      {/* Swipeable Chats & Theme Drawer */}
      <Drawer open={drawerOpen} onClose={() => setDrawerOpen(false)} title="Chats">
        <div className="flex items-center justify-between px-2 pb-2">
          <div className="flex items-center gap-2.5">
            <div
              className="w-8 h-8 rounded-xl flex items-center justify-center text-sm font-semibold"
              style={{ background: 'var(--m3-primary-container)', color: 'var(--m3-on-primary-container)' }}
            >
              O
            </div>
            <span className="font-semibold text-base">Orchord Lite</span>
          </div>
          <button
            type="button"
            className="tap-icon cursor-pointer"
            aria-label="Close chats menu"
            onClick={() => setDrawerOpen(false)}
          >
            ✕
          </button>
        </div>

        <button
          type="button"
          onClick={createNewChat}
          className="mx-1 mb-3 rounded-full py-2.5 text-sm font-semibold cursor-pointer"
          style={{ background: 'var(--m3-primary)', color: 'var(--m3-on-primary)' }}
        >
          + New Chat
        </button>

        <label htmlFor="chat-search" className="sr-only">
          Search chats
        </label>
        <input
          id="chat-search"
          type="search"
          value={chatSearch}
          onChange={(e) => setChatSearch(e.target.value)}
          placeholder="Search chats..."
          className="mx-1 mb-3 px-4 py-2 rounded-full text-sm border outline-none"
          style={{
            background: 'var(--m3-surface-container)',
            borderColor: 'var(--m3-outline-soft)',
            color: 'var(--m3-on-surface)',
          }}
        />

        <div className="flex-1 overflow-y-auto space-y-1 px-1">
          {filteredChats.map((c) => {
            const active = c.id === activeChat?.id;
            return (
              <div
                key={c.id}
                className="flex items-center gap-1 rounded-2xl px-2.5 py-1.5"
                style={{
                  background: active ? 'var(--m3-primary-container)' : 'transparent',
                  color: active ? 'var(--m3-on-primary-container)' : 'var(--m3-on-surface)',
                }}
              >
                {renamingId === c.id ? (
                  <input
                    autoFocus
                    value={renameDraft}
                    onChange={(e) => setRenameDraft(e.target.value)}
                    onBlur={() => renameChat(c.id, renameDraft)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !e.nativeEvent.isComposing && e.keyCode !== 229) {
                        renameChat(c.id, renameDraft);
                      }
                    }}
                    className="flex-1 bg-transparent outline-none text-sm border-b"
                  />
                ) : (
                  <button
                    type="button"
                    className="flex-1 text-left py-1.5 min-w-0 cursor-pointer"
                    onClick={() => {
                      setDrawerOpen(false);
                      loadChatDetail(c.id);
                    }}
                  >
                    <div className="text-sm font-medium truncate">{c.title}</div>
                    <div className="text-[11px] opacity-75">
                      {c.message_count} msgs{c.has_summary ? ` · ${c.summary_tokens}t sum` : ''}
                    </div>
                  </button>
                )}
                <button
                  type="button"
                  aria-label="Rename chat"
                  className="px-2 py-1 text-xs rounded-full cursor-pointer opacity-75"
                  onClick={() => {
                    setRenamingId(c.id);
                    setRenameDraft(c.title);
                  }}
                >
                  ✎
                </button>
                <button
                  type="button"
                  aria-label="Delete chat"
                  className="px-2 py-1 text-xs rounded-full cursor-pointer opacity-75"
                  style={{ color: 'var(--m3-error)' }}
                  onClick={() => deleteChat(c.id)}
                >
                  ✕
                </button>
              </div>
            );
          })}
        </div>

        {/* Material 3 Dynamic Accent & Theme Picker */}
        <div
          className="mt-3 pt-3 px-2 border-t flex flex-col gap-2.5"
          style={{ borderColor: 'var(--m3-outline-soft)' }}
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium" style={{ color: 'var(--m3-on-surface-variant)' }}>
              Theme
            </span>
            <div className="flex gap-1">
              {(['system', 'light', 'dark'] as ThemeMode[]).map((tm) => (
                <button
                  key={tm}
                  type="button"
                  onClick={() => setThemeMode(tm)}
                  className="px-2.5 py-1 rounded-full text-xs capitalize cursor-pointer"
                  style={{
                    background:
                      themeMode === tm ? 'var(--m3-primary-container)' : 'var(--m3-surface-container)',
                    color:
                      themeMode === tm
                        ? 'var(--m3-on-primary-container)'
                        : 'var(--m3-on-surface-variant)',
                  }}
                >
                  {tm}
                </button>
              ))}
            </div>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium" style={{ color: 'var(--m3-on-surface-variant)' }}>
              Accent
            </span>
            <div className="flex gap-2">
              {ACCENT_DOTS.map((d) => (
                <button
                  key={d.id}
                  type="button"
                  aria-label={`Accent ${d.label}`}
                  onClick={() => setAccent(d.id)}
                  className="w-7 h-7 rounded-full cursor-pointer border-2"
                  style={{
                    background: d.color,
                    borderColor: accent === d.id ? 'var(--m3-on-surface)' : 'transparent',
                  }}
                />
              ))}
            </div>
          </div>
          <button
            type="button"
            onClick={() => {
              localStorage.removeItem(TOKEN_KEY);
              setToken('');
              setDrawerOpen(false);
            }}
            className="mt-1 text-xs py-2 rounded-full cursor-pointer"
            style={{ color: 'var(--m3-error)' }}
          >
            Disconnect Phone
          </button>
        </div>
      </Drawer>

      {/* Model Selection & Universal Thinking Sheet */}
      <dialog
        ref={modelDialogRef}
        className="SheetDialog"
        onClose={() => setModelSheetOpen(false)}
        onClick={(e) => {
          if (e.target === modelDialogRef.current) setModelSheetOpen(false);
        }}
      >
        <div className="p-5 flex flex-col gap-3 safe-bottom">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold">Models & Thinking</h2>
            <button
              type="button"
              className="tap-icon cursor-pointer"
              onClick={() => setModelSheetOpen(false)}
              aria-label="Close"
            >
              ✕
            </button>
          </div>

          <div
            className="flex items-center justify-between px-4 py-3 rounded-2xl"
            style={{ background: 'var(--m3-surface-container)' }}
          >
            <div>
              <div className="text-sm font-medium">Thinking (per model)</div>
              <div className="text-xs" style={{ color: 'var(--m3-on-surface-variant)' }}>
                Synced universally with PC Chat & Summary
              </div>
            </div>
            <button
              type="button"
              onClick={() => toggleThinking(!srv?.thinking_enabled)}
              className="px-4 py-1.5 rounded-full text-xs font-semibold cursor-pointer"
              style={{
                background: srv?.thinking_enabled ? 'var(--m3-primary)' : 'var(--m3-surface-high)',
                color: srv?.thinking_enabled ? 'var(--m3-on-primary)' : 'var(--m3-on-surface)',
              }}
            >
              {srv?.thinking_enabled ? 'ON' : 'OFF'}
            </button>
          </div>

          <div className="max-h-[45dvh] overflow-y-auto space-y-2">
            {(boot?.models ?? []).map((m) => {
              const active = srv?.loaded_model_path === m.path;
              return (
                <button
                  key={m.path}
                  type="button"
                  onClick={() => loadModel(m.path)}
                  className="w-full text-left px-4 py-3 rounded-2xl border cursor-pointer"
                  style={{
                    background: active ? 'var(--m3-primary-container)' : 'var(--m3-surface-container)',
                    borderColor: active ? 'var(--m3-primary)' : 'var(--m3-outline-soft)',
                    color: active ? 'var(--m3-on-primary-container)' : 'var(--m3-on-surface)',
                  }}
                >
                  <div className="text-sm font-medium truncate">{m.display_name}</div>
                  <div className="text-xs opacity-75">
                    {m.quant} · {fmtSize(m.size_bytes)} · Think {m.thinking_enabled ? 'ON' : 'OFF'}
                  </div>
                </button>
              );
            })}
          </div>

          {srv?.status !== 'stopped' && (
            <button
              type="button"
              onClick={ejectModel}
              className="w-full py-2.5 rounded-full text-sm font-medium cursor-pointer"
              style={{
                background: 'var(--m3-error-container)',
                color: 'var(--m3-on-error-container)',
              }}
            >
              Eject Model
            </button>
          )}
        </div>
      </dialog>

      {/* Summary Dossier Sheet */}
      <dialog
        ref={summaryDialogRef}
        className="SheetDialog"
        onClose={() => setSummarySheetOpen(false)}
        onClick={(e) => {
          if (e.target === summaryDialogRef.current) setSummarySheetOpen(false);
        }}
      >
        <div className="p-5 flex flex-col gap-3 safe-bottom">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold">Chat Summary</h2>
            <button
              type="button"
              className="tap-icon cursor-pointer"
              onClick={() => setSummarySheetOpen(false)}
              aria-label="Close"
            >
              ✕
            </button>
          </div>
          <label htmlFor="summary-edit" className="sr-only">
            Summary text
          </label>
          <textarea
            id="summary-edit"
            rows={10}
            value={summaryDraft}
            onChange={(e) => setSummaryDraft(e.target.value)}
            placeholder="No summary saved yet. Write or paste continuity notes here, or generate from PC."
            className="w-full rounded-2xl p-3 text-sm border outline-none"
            style={{
              background: 'var(--m3-surface-container)',
              borderColor: 'var(--m3-outline-soft)',
              color: 'var(--m3-on-surface)',
            }}
          />
          <div className="flex gap-2 justify-end flex-wrap">
            <button
              type="button"
              disabled={summaryBusy || !serverReady}
              onClick={generateSummary}
              className="px-4 py-2 rounded-full text-xs font-semibold cursor-pointer disabled:opacity-40"
              style={{
                background: 'var(--m3-primary-container)',
                color: 'var(--m3-on-primary-container)',
              }}
            >
              {summaryBusy ? 'Summarizing...' : 'Generate Summary'}
            </button>
            <button
              type="button"
              onClick={saveSummary}
              className="px-4 py-2 rounded-full text-xs font-semibold cursor-pointer"
              style={{ background: 'var(--m3-surface-high)', color: 'var(--m3-on-surface)' }}
            >
              Save Notes
            </button>
            <button
              type="button"
              disabled={!summaryDraft.trim()}
              onClick={continueFromSummary}
              className="px-4 py-2 rounded-full text-xs font-semibold cursor-pointer disabled:opacity-40"
              style={{ background: 'var(--m3-primary)', color: 'var(--m3-on-primary)' }}
            >
              Continue in New Chat
            </button>
          </div>
        </div>
      </dialog>

      {/* Chat Settings & Branch Sheet (PC parity) */}
      <dialog
        ref={settingsDialogRef}
        className="SheetDialog"
        onClose={() => setSettingsSheetOpen(false)}
        onClick={(e) => {
          if (e.target === settingsDialogRef.current) setSettingsSheetOpen(false);
        }}
      >
        <div className="p-5 flex flex-col gap-3.5 safe-bottom">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold font-display">Chat Settings</h2>
            <button
              type="button"
              className="tap-icon cursor-pointer"
              onClick={() => setSettingsSheetOpen(false)}
              aria-label="Close"
            >
              ✕
            </button>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="sys-prompt" className="text-xs font-medium" style={{ color: 'var(--m3-on-surface-variant)' }}>
              System Prompt
            </label>
            <textarea
              id="sys-prompt"
              rows={4}
              value={sysPromptDraft}
              onChange={(e) => setSysPromptDraft(e.target.value)}
              className="w-full rounded-2xl p-3 text-sm border outline-none"
              style={{
                background: 'var(--m3-surface-container)',
                borderColor: 'var(--m3-outline-soft)',
                color: 'var(--m3-on-surface)',
              }}
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col gap-1">
              <label htmlFor="temp-input" className="text-xs" style={{ color: 'var(--m3-on-surface-variant)' }}>
                Temperature ({tempDraft.toFixed(2)})
              </label>
              <input
                id="temp-input"
                type="range"
                min="0"
                max="1.5"
                step="0.05"
                value={tempDraft}
                onChange={(e) => setTempDraft(parseFloat(e.target.value))}
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="max-tok-input" className="text-xs" style={{ color: 'var(--m3-on-surface-variant)' }}>
                Max Tokens ({maxTokDraft})
              </label>
              <input
                id="max-tok-input"
                type="range"
                min="128"
                max="4096"
                step="128"
                value={maxTokDraft}
                onChange={(e) => setMaxTokDraft(parseInt(e.target.value, 10))}
              />
            </div>
          </div>

          {srv?.thinking_enabled && (
            <div className="flex flex-col gap-1">
              <label htmlFor="think-budget-input" className="text-xs" style={{ color: 'var(--m3-on-surface-variant)' }}>
                Thinking Budget ({thinkBudgetDraft} tokens)
              </label>
              <input
                id="think-budget-input"
                type="range"
                min="64"
                max="2048"
                step="64"
                value={thinkBudgetDraft}
                onChange={(e) => setThinkBudgetDraft(parseInt(e.target.value, 10))}
              />
            </div>
          )}

          <div className="flex gap-2 justify-between pt-1 flex-wrap">
            <button
              type="button"
              onClick={branchChat}
              className="px-4 py-2 rounded-full text-xs font-medium cursor-pointer border"
              style={{ borderColor: 'var(--m3-outline-soft)', color: 'var(--m3-on-surface)' }}
            >
              Branch / Duplicate Chat
            </button>
            <button
              type="button"
              onClick={saveChatSettings}
              className="px-5 py-2 rounded-full text-xs font-semibold cursor-pointer"
              style={{ background: 'var(--m3-primary)', color: 'var(--m3-on-primary)' }}
            >
              Save to PC
            </button>
          </div>
        </div>
      </dialog>
    </div>
  );
}
