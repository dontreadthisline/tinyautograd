#!/usr/bin/env python3
"""双语标题回填（post-render）。

Quarto 生成 book sidebar 与页脚 pagination 时从各章 h1 以 textContent 提取
标题（丢弃行内 span），导致目录与上一页/下一页链接里中英两种标题拼接、
无法用 CSS 区分。此脚本在每次 render 之后运行：

  1. 从每章输出页面的 h1 抓取双语 span（lang-zh-i / lang-en-i）；
  2. 将左侧 sidebar 各章 menu-text、页脚 pagination 的 nav-page-text、
     aria-label，以及右侧 margin TOC 的标题，回填为双语 span 版本。

幂等：重复运行产生相同结果；标题改动只需改 .qmd 的 h1，无需维护映射表。
"""
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "book"

TOC_TITLE = (
    '<h2 id="toc-title"><span class="lang-zh-i">目录</span>'
    '<span class="lang-en-i">Contents</span></h2>'
)


def main():
    pages = sorted(OUT.glob("*.html"))
    if not pages:
        return

    # 1. 每章 h1 的双语标题（跳过 title 块，取含 lang span 的正文 h1）
    titles = {}
    for p in pages:
        for m in re.finditer(r"<h1[^>]*>(.*?)</h1>", p.read_text(), re.S):
            inner = m.group(1)
            zh = re.search(r'<span class="lang-zh-i">(.*?)</span>\s*<span class="lang-en-i">(.*?)</span>', inner, re.S)
            if zh:
                titles[p.name] = (zh.group(1).strip(), zh.group(2).strip())
                break
    if not titles:
        return

    for p in pages:
        html = p.read_text()
        orig = html

        # 2. margin TOC 标题（Table of contents -> 目录/Contents）
        html = re.sub(
            r'<h2 id="toc-title">[^<]*</h2>', TOC_TITLE, html
        )

        # 2b. callout 外层 div 的 title 属性残留原始 markdown span 语法，清理为双语纯文本
        def clean_callout_title(m):
            plain = re.sub(r'\[([^\]]*)\]\{\.lang-(?:zh|en)-i\}', r'\1', m.group(1))
            return 'title="' + plain + '"'

        html = re.sub(
            r'title="(\[[^\"]*\]\{\.lang-zh-i\}\[[^\"]*\]\{\.lang-en-i\})"',
            clean_callout_title, html,
        )

        for fname, (zh, en) in titles.items():
            esc = re.escape(fname) if fname != 'index.html' else r'(?:index\.html|\./)'
            bi = (
                f'<span class="lang-zh-i">{zh}</span>'
                f'<span class="lang-en-i">{en}</span>'
            )

            # 3. sidebar 目录项：保留 chapter-number，替换 chapter-title/纯文本
            def repl_menu(m):
                attrs, inner = m.group(1), m.group(2)
                num = re.search(
                    r'(<span class="chapter-number">.*?</span>\s*(?:&nbsp;|\u00a0|\s)*)',
                    inner,
                )
                if num:
                    return (
                        f'<a{attrs}><span class="menu-text">'
                        f'{num.group(1)}<span class="chapter-title">{bi}</span>'
                        f'</span></a>'
                    )
                return f'<a{attrs}><span class="menu-text">{bi}</span></a>'

            html = re.sub(
                r'<a([^>]*href="[^"]*' + esc + r'"[^>]*)>\s*'
                r'<span class="menu-text">(.*?)</span>\s*</a>',
                repl_menu, html, flags=re.S,
            )

            # 4. 页脚 pagination（上一页/下一页）：整个链接重建，保留编号与 icon，幂等
            def repl_link(m):
                open_tag, inner = m.group(1), m.group(2)
                icons = re.findall(r'<i[^>]*></i>', inner)
                icon_before = re.search(r'<i[^>]*></i>\s*<span class="nav-page-text"', inner)
                num = re.search(r'<span class="chapter-number">(\d+)</span>', inner)
                numstr = f'<span class="chapter-number">{num.group(1)}</span>&nbsp; ' if num else ''
                parts = []
                if icon_before and icons:
                    parts.append(icons[0])
                parts.append(
                    f'<span class="nav-page-text">{numstr}'
                    f'<span class="chapter-title">{bi}</span></span>'
                )
                if not icon_before:
                    parts.extend(icons)
                aria = re.sub(
                    r'aria-label="[^"]*"', f'aria-label="{zh} / {en}"', open_tag
                )
                return f'{aria}{"".join(parts)}</a>'

            html = re.sub(
                r'(<a(?=[^>]*class="pagination-link")[^>]*href="[^"]*' + esc + r'"[^>]*>)(.*?)</a>',
                repl_link, html, flags=re.S,
            )

        if html != orig:
            p.write_text(html)

    print(f"bilingual sidebar fix: {len(titles)} chapters")


if __name__ == "__main__":
    main()
