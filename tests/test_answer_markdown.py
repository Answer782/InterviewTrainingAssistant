"""Finite Markdown stays text-safe and readable during partial updates."""

from html.parser import HTMLParser
from time import perf_counter

import pytest

from interview_assistant.answer.markdown import render_answer, render_answer_blocks


class Fragment(HTMLParser):
    def __init__(self, source: str):
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.data: list[str] = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        assert all(key not in {"href", "src", "onerror", "onclick"} for key, _ in attrs)

    def handle_data(self, data):
        self.data.append(data)


@pytest.mark.parametrize("complete", [False, True])
def test_html_links_images_unconfirmed_table_lines_and_formulas_remain_literal(complete):
    text = '<script>alert(1)</script>\n<img src=x onerror=bad>\n[x](https://x)\n![图](https://x/a)\n| A | B |\n$$x<y$$'
    rendered = render_answer(text, complete)
    fragment = Fragment(rendered)
    assert set(fragment.tags) <= {"p", "br"}
    assert "".join(fragment.data) == text.replace("\n", "")
    assert "&lt;script&gt;" in rendered


def test_chinese_emoji_and_each_blank_line_are_preserved():
    text = "中文👩‍💻\r\n\r\n\r\n第二行\n尾行"
    rendered = render_answer(text)
    assert rendered.count('<p style="margin:0" data-reading-spacer="true">&nbsp;</p>') == 2
    assert "中文👩‍💻" in rendered
    assert "第二行<br>尾行" in rendered
    assert "font-size" not in rendered


def test_bold_inline_code_and_flat_lists():
    text = "**重点** 和 `x<y`\n- 一\n- 二\n3. 三\n5. 五"
    rendered = render_answer(text, True)
    assert "<strong>重点</strong>" in rendered
    assert '<code style="white-space:pre-wrap">x&lt;y</code>' in rendered
    assert "<ul " in rendered and '<ol start="3" ' in rendered
    assert '<li value="5">五</li>' in rendered
    assert rendered.count("<li") == 4
    assert len(render_answer_blocks(text)) == 3


@pytest.mark.parametrize("text", ["**重点", "前缀 `x<y", "```python", "尾部 **", "`"])
@pytest.mark.parametrize("complete", [False, True])
def test_unfinished_inline_markers_and_fence_opener_keep_every_character(text, complete):
    assert "".join(Fragment(render_answer(text, complete)).data) == text


@pytest.mark.parametrize("closing", ["", "\n```"])
def test_open_and_closed_code_keep_indent_spaces_and_literal_markup(closing):
    source = "```python\n    if x < y:\n\tprint('**not bold**', '<img>')" + closing
    rendered = render_answer(source)
    assert "<pre " in rendered
    assert "<strong>" not in rendered and "<img>" not in rendered
    expected = "    if x < y:\n\tprint('**not bold**', '<img>')"
    assert "".join(Fragment(rendered).data) == expected + ("\n" if closing else "")


def test_shorter_fence_inside_code_does_not_close_it():
    rendered = render_answer("````\n```\n<raw>\n````", True)
    assert "".join(Fragment(rendered).data) == "```\n<raw>\n"


def test_inline_code_keeps_spaces_and_treats_stars_as_text():
    rendered = render_answer("`x  ** y < z`", True)
    assert 'style="white-space:pre-wrap"' in rendered
    assert "<strong>" not in rendered
    assert "".join(Fragment(rendered).data) == "x  ** y < z"


def test_code_inside_bold_does_not_close_the_bold_marker():
    rendered = render_answer("**使用 `**` 标记**", True)
    assert rendered.startswith('<p style="margin:0"><strong>')
    assert '<code style="white-space:pre-wrap">**</code>' in rendered
    assert rendered.endswith("</strong></p>")


def test_empty_and_plain_answer_have_no_invented_content():
    assert render_answer("") == ""
    text = "这是一段未经改写的答案。🔬"
    assert "".join(Fragment(render_answer(text)).data) == text
    assert render_answer(text) == render_answer(text, complete=True)


def test_long_literal_runs_and_inline_markers_keep_escaping_and_boundaries():
    literal = '中文 & <状态> "quoted" ' * 128
    code = '使用 `**` 标记'
    text = literal + rf"\*字面* **{code}** A_接口 A _异步_ ~~旧状态~~ `尾部"
    rendered = render_answer(text)
    assert rendered.startswith('<p style="margin:0">' + '中文 &amp; &lt;状态&gt; &quot;quoted&quot; ' * 128)
    assert rendered.endswith(
        '*字面* <strong>使用 <code style="white-space:pre-wrap">**</code> 标记</strong>'
        ' A_接口 A <em>异步</em> <del>旧状态</del> `尾部</p>'
    )


def test_heading_and_table_are_top_level_blocks_and_preserve_safe_inline_content():
    text = ("## 七、性能与改进 ##\n问题起点\n"
            "| 现象 | 排查 |\n| :--- | ---: |\n"
            "| 第一行\\|末行 | **边界**与 `x|y` |\n"
            "| <img> | 9 次读取 |\n"
            "## 八、边界声明\n#include <stdio.h>")
    blocks = render_answer_blocks(text)
    assert len(blocks) == 5
    assert blocks[0] == "<h2>七、性能与改进</h2>"
    assert blocks[2].startswith("<table ")
    assert '<th align="right">排查</th>' in blocks[2]
    assert '<td align="left">第一行|末行</td>' in blocks[2]
    assert "<strong>边界</strong>" in blocks[2] and "x|y</code>" in blocks[2]
    assert "<img>" not in blocks[2] and "&lt;img&gt;" in blocks[2]
    assert blocks[3] == "<h2>八、边界声明</h2>"
    assert "#include &lt;stdio.h&gt;" in blocks[4]


def test_table_recognized_once_delimiter_is_complete_and_code_is_preserved():
    heading = "## 排查\n"
    first = heading + "| A | B |\n| --- | --"
    assert "<table" not in render_answer(first)
    complete = first + "- |\n| 一 | 两 |"
    assert "<table" in render_answer(complete)
    literal = "```md\n" + complete + "\n```"
    assert "<table" not in render_answer(literal)
    assert "## 排查" in render_answer(literal)


def test_streamed_table_width_change_and_short_fence_preserve_literal_content():
    heading = "### 分隔与语法\r\n"
    header = "| 条件 | 结果 |\r\n| --- | ---:"
    partial = heading + header[:-2]
    assert [Fragment(block).tags[0] for block in render_answer_blocks(partial)] == ["h3", "p"]

    raw = (heading + header + " |\r\n| `a|b` | A\\|B |\r\n"
           "| 未确认列 | 保留 | <img> |\r\n"
           "````markdown\r\n```\r\n| <script> | raw |\r\n````")
    title, table, unmatched_row, code = map(Fragment, render_answer_blocks(raw))
    assert title.data == ["分隔与语法"]
    assert table.tags.count("td") == 2 and table.data[-2:] == ["a|b", "A|B"]
    assert unmatched_row.tags == ["p"] and unmatched_row.data == ["| 未确认列 | 保留 | <img> |"]
    assert code.tags == ["pre", "code"] and code.data == ["```\n| <script> | raw |\n"]


def test_quote_emphasis_strike_and_divider_are_shared_safe_display_blocks():
    source = "> 初始 *状态*\n> ~~废弃~~ <原文>\n---\n普通 _说明_ frame_ready\n\\*逐字保留*"
    quote, rule, prose = render_answer_blocks(source)
    assert quote == "<blockquote><p>初始 <em>状态</em><br><del>废弃</del> &lt;原文&gt;</p></blockquote>"
    assert rule == "<hr>"
    assert "普通 <em>说明</em> frame_ready" in prose
    assert "*逐字保留*" in prose
    Fragment(quote + rule + prose)


def test_strike_keeps_first_usable_closer_and_does_not_cross_lines():
    text = ("改 ~~x ~~ y~~ 和 ~~z<q~~，`~~代码~~`，\\~~字面，**~~粗体~~**\n"
            "跨行 ~~起点\n终点~~")
    rendered = render_answer(text, complete=True)
    assert "<del>x ~~ y</del>" in rendered
    assert "<del>z&lt;q</del>" in rendered
    assert '<code style="white-space:pre-wrap">~~代码~~</code>' in rendered
    assert "~~字面" in rendered and "<strong><del>粗体</del></strong>" in rendered
    assert "~~起点<br>终点~~" in rendered


def test_long_unpaired_strike_markers_render_within_an_interactive_budget():
    text = "~~fragment " * 6000
    started = perf_counter()
    rendered = render_answer(text, complete=True)
    assert perf_counter() - started < 2
    assert "<del>" not in rendered
    assert "".join(Fragment(rendered).data) == text


def test_long_internal_heading_whitespace_does_not_delay_the_closing_marker():
    title = "标题" + " \t" * 24_000 + "正文"
    started = perf_counter()
    blocks = render_answer_blocks("## " + title + " \t### \t", readable_only=True)
    assert perf_counter() - started < 2
    assert blocks == [f"<h2>{title}</h2>"]


def test_long_malformed_tilde_fence_leaves_later_prose_formatted():
    marker = "~" * 48_000
    started = perf_counter()
    rendered = render_answer(marker + "`\n**正文**", complete=True)
    assert perf_counter() - started < 2
    assert "<pre " not in rendered
    assert rendered.endswith("`<br><strong>正文</strong></p>")
    assert Fragment(render_answer(marker + "text\n**正文**\n" + marker)).data == ["**正文**\n"]


@pytest.mark.parametrize("complete", [False, True])
def test_quote_with_pipes_immediately_after_table_keeps_its_reading_block(complete):
    source = ("| 条件 | 结果 |\n| --- | ---: |\n"
              "| > 单元格 | **标记** |\n无外侧管道 | `x|y`\n"
              "   > 位或 x | y\n> ~~旧值~~ <原文>")
    table, quote = render_answer_blocks(source, readable_only=True)
    assert Fragment(table).tags.count("td") == 4
    assert "&gt; 单元格" in table and "x|y</code>" in table and "<strong>标记</strong>" in table
    assert quote == "<blockquote><p>位或 x | y<br><del>旧值</del> &lt;原文&gt;</p></blockquote>"
    assert render_answer(source, complete=complete) == table + quote


def test_tilde_fence_keeps_quote_heading_and_divider_literal():
    body = "> 引用\n## 标题\n---\n    frame_ready"
    rendered = render_answer("~~~text\n" + body + "\n~~~")
    assert "<blockquote>" not in rendered and "<hr>" not in rendered
    assert "".join(Fragment(rendered).data) == body + "\n"


def test_nested_lists_group_child_items_and_keep_overall_reading_blocks():
    raw = "1. 主步骤\n   - 子步骤\n     2. 校验 <边界>\n   + 下一个子步骤\n2. 下一步\n\n结论"
    nested_list, empty_line, conclusion = render_answer_blocks(raw)
    assert Fragment(nested_list).tags == ["ol", "li", "ul", "li", "ol", "li", "li", "li"]
    assert '<li value="2">校验 &lt;边界&gt;</li></ol></li>' in nested_list
    assert '下一个子步骤</li></ul></li><li value="2">下一步' in nested_list
    assert empty_line == '<p style="margin:0" data-reading-spacer="true">&nbsp;</p>'
    assert "结论" in conclusion
    assert render_answer_blocks(raw, readable_only=True) == [nested_list, conclusion]


def test_list_with_nonconsecutive_numbers_is_one_phone_reading_block():
    parts, conclusion = render_answer_blocks("3. 起点\n7. 下一步\n8. 最后\n结论")
    assert Fragment(parts).tags == ["div", "ol", "li", "ol", "li", "li"]
    assert '<ol start="3"' in parts and '<ol start="7"' in parts
    assert "结论" in conclusion


def test_tab_indented_list_and_rule_keep_distinct_blocks():
    items, rule = render_answer_blocks("- 上层\n\t* 下层\n- - -")
    assert Fragment(items).tags == ["ul", "li", "ul", "li"]
    assert rule == "<hr>"


def test_task_markers_are_static_and_unfinished_marker_stays_literal():
    partial = "- [x] 已完成\n  - [ ] 还在**处理**\n- [X"
    assert Fragment(render_answer(partial)).data == ["☑ 已完成", "☐ 还在", "处理", "[X"]
    finished = render_answer(partial + "] 复查 `value` <raw>")
    fragment = Fragment(finished)
    assert fragment.data == ["☑ 已完成", "☐ 还在", "处理", "☑ 复查 ", "value", " <raw>"]
    assert set(fragment.tags) == {"ul", "li", "strong", "code"}


def test_extreme_list_indentation_keeps_text_and_has_bounded_structure():
    raw = "\n".join(f"{' ' * (depth * 2)}- 项目{depth};" for depth in range(80))
    rendered = Fragment(render_answer(raw))
    assert rendered.tags.count("ul") == 6
    assert all(f"项目{depth};" in "".join(rendered.data) for depth in range(80))


def test_multi_tick_inline_code_inside_bold_and_tables_keeps_literal_contents():
    code = '<code style="white-space:pre-wrap"> `**` &lt;x|y&gt;</code>'
    assert f"<strong>用法 {code}</strong>" in render_answer("**用法 `` `**` <x|y>``**")
    raw = "| 例子 | 结果 |\n| --- | --- |\n| `` `**` <x|y>`` | 普通文字 |"
    rendered = render_answer(raw)
    assert f'<td align="left">{code}</td>' in rendered
    assert rendered.count("<td ") == 2


@pytest.mark.parametrize("complete", [False, True])
def test_unfinished_multi_tick_span_preserves_every_character(complete):
    raw = "一种输入 ``内容 ` 还未结束"
    assert "".join(Fragment(render_answer(raw, complete)).data) == raw
