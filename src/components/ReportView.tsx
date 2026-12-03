import React, { useEffect, useMemo, useState } from 'react';
import katex from 'katex';
import { Download } from 'lucide-react';
import { parseMarkdown, type MarkdownBlock } from '../lib/markdown';

function renderInlineRich(text: string): React.ReactNode[] {
  const tokens: React.ReactNode[] = [];
  const regex = /(\$[^$\n]+\$|`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('$') && token.endsWith('$')) {
      const expr = token.slice(1, -1);
      try {
        const html = katex.renderToString(expr, { throwOnError: false, displayMode: false });
        tokens.push(
          <span
            key={key++}
            className="inline-math"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      } catch {
        tokens.push(<code key={key++}>{expr}</code>);
      }
    } else if (token.startsWith('`') && token.endsWith('`')) {
      tokens.push(
        <code
          key={key++}
          className="font-mono-code text-[0.88em] bg-[#EFECE5] text-[#14181F] px-1.5 py-0.5"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('**') && token.endsWith('**')) {
      tokens.push(
        <strong key={key++} className="font-semibold text-[#14181F]">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      tokens.push(
        <em key={key++} className="italic text-[#333C4A]">
          {token.slice(1, -1)}
        </em>
      );
    }
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < text.length) {
    tokens.push(text.slice(lastIndex));
  }
  return tokens;
}

const MathBlock: React.FC<{ content: string }> = ({ content }) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(content, { throwOnError: false, displayMode: true });
    } catch {
      return '';
    }
  }, [content]);

  if (!html) {
    return (
      <pre className="my-4 p-3 bg-[#F1EFEA] font-mono-code text-[12px] overflow-x-auto">
        {content}
      </pre>
    );
  }
  return (
    <div
      className="my-4 py-2 overflow-x-auto"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};

export const ReportView: React.FC = () => {
  const [rawMd, setRawMd] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/downloads/RealSR_实验报告.md')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.text();
      })
      .then((text) => {
        if (active) {
          setRawMd(text);
          setLoading(false);
        }
      })
      .catch(() => {
        if (active) {
          setError('未能加载实验报告原文，请尝试直接下载 Word 或 Markdown 版本。');
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const parsed = useMemo(() => parseMarkdown(rawMd), [rawMd]);

  const renderBlock = (block: MarkdownBlock, idx: number) => {
    switch (block.type) {
      case 'heading': {
        if (block.level === 1) {
          return (
            <h1
              key={idx}
              id={block.id}
              className="font-serif-editorial text-[26px] lg:text-[30px] font-bold text-[#14181F] leading-snug mb-4"
            >
              {renderInlineRich(block.text)}
            </h1>
          );
        }
        if (block.level === 2) {
          return (
            <h2
              key={idx}
              id={block.id}
              className="font-serif-editorial text-[20px] font-bold text-[#14181F] mt-10 mb-3 pt-6 border-t border-[#E0DDD5] scroll-mt-20"
            >
              {renderInlineRich(block.text)}
            </h2>
          );
        }
        if (block.level === 3) {
          return (
            <h3
              key={idx}
              id={block.id}
              className="font-serif-editorial text-[16.5px] font-semibold text-[#163A70] mt-6 mb-2 scroll-mt-20"
            >
              {renderInlineRich(block.text)}
            </h3>
          );
        }
        return (
          <h4 key={idx} id={block.id} className="text-[14.5px] font-semibold text-[#14181F] mt-4 mb-1.5">
            {renderInlineRich(block.text)}
          </h4>
        );
      }
      case 'paragraph':
        return (
          <p key={idx} className="my-3 text-[14.5px] leading-[1.82] text-[#2B3340]">
            {renderInlineRich(block.text)}
          </p>
        );
      case 'blockquote':
        return (
          <blockquote
            key={idx}
            className="my-4 py-3 px-4 bg-[#F1EFEA]/70 border-y border-[#E0DDD5] text-[13.5px] leading-[1.7] text-[#333C4A]"
          >
            {block.lines.map((line, i) => (
              <p key={i} className={i > 0 ? 'mt-1.5' : ''}>
                {renderInlineRich(line)}
              </p>
            ))}
          </blockquote>
        );
      case 'code':
        return (
          <pre
            key={idx}
            className="my-4 p-4 bg-[#0D1520] text-[#DCE4F0] font-mono-code text-[12px] leading-[1.6] overflow-x-auto"
          >
            <code>{block.content}</code>
          </pre>
        );
      case 'math':
        return <MathBlock key={idx} content={block.content} />;
      case 'list': {
        const Tag = block.ordered ? 'ol' : 'ul';
        return (
          <Tag
            key={idx}
            className={`my-3 pl-5 space-y-1.5 text-[14.5px] leading-[1.78] text-[#2B3340] ${
              block.ordered ? 'list-decimal' : 'list-disc'
            }`}
          >
            {block.items.map((item, i) => (
              <li key={i}>{renderInlineRich(item)}</li>
            ))}
          </Tag>
        );
      }
      case 'table':
        return (
          <div key={idx} className="my-5 overflow-x-auto bg-white border border-[#E0DDD5] p-3">
            <table className="w-full text-left border-collapse text-[12.5px]">
              <thead>
                <tr className="border-y border-[#14181F] text-[#14181F]">
                  {block.headers.map((h, i) => (
                    <th key={i} className="py-2 px-2.5 font-semibold whitespace-nowrap">
                      {renderInlineRich(h)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#ECEAE4] tabular-nums">
                {block.rows.map((row, rIdx) => (
                  <tr key={rIdx} className="hover:bg-[#F8F7F4]">
                    {row.map((cell, cIdx) => (
                      <td key={cIdx} className="py-1.5 px-2.5 text-[#333C4A]">
                        {renderInlineRich(cell)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      case 'figure':
        return (
          <figure key={idx} className="my-6 bg-white border border-[#E0DDD5] p-4">
            <img
              src={block.src}
              alt={block.alt}
              loading="lazy"
              className="w-full h-auto max-h-[460px] object-contain mx-auto"
            />
            {(block.caption || block.alt) && (
              <figcaption className="mt-2.5 pt-2 border-t border-[#E0DDD5] text-[12px] text-[#656E7C] leading-relaxed">
                {block.caption ?? block.alt}
              </figcaption>
            )}
          </figure>
        );
      case 'hr':
        return <hr key={idx} className="my-8 border-[#E0DDD5]" />;
    }
  };

  return (
    <div className="max-w-[1160px] mx-auto px-6 py-10">
      <header className="pb-6 border-b border-[#E0DDD5] flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-[11px] tracking-[0.14em] uppercase text-[#163A70] font-semibold">
            TECHNICAL REPORT · COMPLETE EXPERIMENT ARCHIVE
          </p>
          <h1 className="mt-1.5 font-serif-editorial text-[26px] font-bold text-[#14181F]">
            RealSR V3 ×2 完整实验报告全文
          </h1>
        </div>
        <div className="flex items-center gap-5 text-[13px] shrink-0">
          <a
            href="/downloads/RealSR_实验报告.docx"
            download="RealSR_实验报告.docx"
            className="inline-flex items-center gap-1.5 text-[#163A70] font-medium hover:underline"
          >
            <Download className="w-4 h-4" />
            下载 Word (.docx)
          </a>
          <a
            href="/downloads/RealSR_实验报告.md"
            download="RealSR_实验报告.md"
            className="inline-flex items-center gap-1.5 text-[#4B5563] hover:text-[#14181F] hover:underline"
          >
            <Download className="w-4 h-4" />
            下载 Markdown
          </a>
        </div>
      </header>

      {loading && (
        <div className="py-16 text-center text-[14px] text-[#656E7C]">正在加载实验报告...</div>
      )}
      {error && (
        <div className="py-16 text-center text-[14px] text-[#B83227]">{error}</div>
      )}

      {!loading && !error && (
        <div className="mt-8 grid grid-cols-12 gap-10 items-start">
          {/* Sticky editorial TOC */}
          <aside className="hidden lg:block col-span-3 sticky top-20 max-h-[calc(100vh-6rem)] overflow-y-auto pr-3 border-r border-[#E0DDD5]">
            <div className="text-[11px] tracking-[0.14em] uppercase text-[#656E7C] font-semibold mb-3">
              章节目录
            </div>
            <nav className="space-y-1.5 text-[12.5px]">
              {parsed.toc.map((item) => (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  className={`block leading-snug hover:text-[#163A70] transition-colors ${
                    item.level === 2
                      ? 'font-medium text-[#14181F] pt-1'
                      : 'pl-3 text-[#656E7C]'
                  }`}
                >
                  {item.text.replace(/[`*]/g, '')}
                </a>
              ))}
            </nav>
          </aside>

          {/* Main prose */}
          <article className="col-span-12 lg:col-span-9 max-w-[780px]">
            {parsed.blocks.map((block, i) => renderBlock(block, i))}
          </article>
        </div>
      )}
    </div>
  );
};
