import { useState } from 'react';

function renderInline(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0;
  let idx = 0;
  for (const m of text.matchAll(regex)) {
    const start = m.index ?? 0;
    if (start > last) parts.push(text.slice(last, start));
    const tok = m[0];
    if (tok.startsWith('`')) {
      parts.push(
        <code
          key={idx++}
          className="px-1.5 py-0.5 rounded-md text-[0.88em] font-mono"
          style={{ background: 'var(--m3-surface-high)', color: 'var(--m3-on-surface)' }}
        >
          {tok.slice(1, -1)}
        </code>
      );
    } else if (tok.startsWith('**')) {
      parts.push(<strong key={idx++} className="font-semibold">{tok.slice(2, -2)}</strong>);
    } else {
      parts.push(<em key={idx++} className="italic">{tok.slice(1, -1)}</em>);
    }
    last = start + tok.length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

function CodeBlock({ code, lang }: { code: string; lang: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div
      className="my-2.5 rounded-2xl overflow-hidden border"
      style={{ background: 'var(--m3-surface-high)', borderColor: 'var(--m3-outline-soft)' }}
    >
      <div
        className="flex items-center justify-between px-3 py-1.5 text-xs"
        style={{ color: 'var(--m3-on-surface-variant)', background: 'var(--m3-surface-highest)' }}
      >
        <span className="font-mono uppercase tracking-wide">{lang || 'code'}</span>
        <button
          type="button"
          className="px-2.5 py-1 rounded-full text-xs font-medium cursor-pointer"
          style={{ color: 'var(--m3-primary)' }}
          onClick={() => {
            navigator.clipboard?.writeText(code).catch(() => {});
            setCopied(true);
            setTimeout(() => setCopied(false), 1200);
          }}
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre className="p-3 overflow-x-auto text-[13px] leading-relaxed font-mono">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function Markdown({ content }: { content: string }) {
  const blocks: React.ReactNode[] = [];
  const lines = content.split('\n');
  let i = 0;
  let k = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.trimStart().startsWith('```')) {
      const lang = line.trimStart().slice(3).trim();
      const buf: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trimStart().startsWith('```')) {
        buf.push(lines[i]);
        i++;
      }
      i++;
      blocks.push(<CodeBlock key={k++} code={buf.join('\n')} lang={lang} />);
      continue;
    }
    if (/^###\s+/.test(line)) {
      blocks.push(<h3 key={k++} className="text-[15px] font-semibold mt-3 mb-1">{renderInline(line.replace(/^###\s+/, ''))}</h3>);
      i++;
      continue;
    }
    if (/^##\s+/.test(line)) {
      blocks.push(<h2 key={k++} className="text-base font-semibold mt-3 mb-1">{renderInline(line.replace(/^##\s+/, ''))}</h2>);
      i++;
      continue;
    }
    if (/^#\s+/.test(line)) {
      blocks.push(<h1 key={k++} className="text-lg font-semibold mt-3 mb-1">{renderInline(line.replace(/^#\s+/, ''))}</h1>);
      i++;
      continue;
    }
    if (/^[-*]\s+/.test(line.trimStart())) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trimStart())) {
        items.push(lines[i].trimStart().replace(/^[-*]\s+/, ''));
        i++;
      }
      blocks.push(
        <ul key={k++} className="list-disc pl-5 my-1.5 space-y-1">
          {items.map((it, idx) => (
            <li key={idx}>{renderInline(it)}</li>
          ))}
        </ul>
      );
      continue;
    }
    if (line.trim() === '') {
      i++;
      continue;
    }
    const para: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !lines[i].trimStart().startsWith('```') &&
      !/^#{1,3}\s+/.test(lines[i]) &&
      !/^[-*]\s+/.test(lines[i].trimStart())
    ) {
      para.push(lines[i]);
      i++;
    }
    blocks.push(
      <p key={k++} className="my-1.5 leading-[1.6] whitespace-pre-wrap">
        {renderInline(para.join('\n'))}
      </p>
    );
  }
  return <div className="text-[15.5px]">{blocks}</div>;
}
