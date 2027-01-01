"""serve/test_tool_leak_guard.py - 2026-12-29: leak_guard drops malformed/undeclared tool-call envelopes.

DeepSeek-V4.1-Flash (IQ2_XXS, AC922) sometimes writes a tool-call envelope with an empty or malformed function name
(`_unused_default`, `<function_unused_default`, `<function=bili_search? no>`) into the answer, or an answer followed by
a stray `</think>` and its own repeat.  OutputParser used to return those envelopes/tails as answer text.  With
leak_guard on the envelope is swallowed and only the answer before a stray `</think>` is kept.  A declared call, and
every parser without the guard, must stay as before.

    python -m unittest serve.test_tool_leak_guard -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser  # noqa: E402
from serve.dsml import DsmlOutputParser  # noqa: E402

TOOLS = [{"name": "bili_search", "parameters": {"properties": {"keyword": {"type": "string"}}}},
         {"name": "memu_private_remember", "parameters": {"properties": {"content": {"type": "string"}}}}]


def run(parser_cls, text, *, tools=TOOLS, leak_guard=True, width=3, thinking=False):
    p = parser_cls(thinking=thinking, tools=tools, stream_tools=False, recover=True,
                   declared_only=not tools, leak_guard=leak_guard)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    evs += p.finish("stop")
    return evs


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


class LeakGuard(unittest.TestCase):
    def test_empty_function_name_envelope_is_dropped(self):
        text = ("活着呢，刚睁开眼。\n\n<tool_call>\n<function=_unused_default>\n<parameter=parameter>\n[]\n"
                "</parameter>\n</function>\n</tool_call>")
        for width in (1, 3, 10000):
            with self.subTest(width=width):
                evs = run(OutputParser, text, width=width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "content").strip(), "活着呢，刚睁开眼。")
                self.assertNotIn("<tool_call>", joined(evs, "content"))
                self.assertNotIn("_unused_default", joined(evs, "content"))

    def test_malformed_function_names_are_dropped(self):
        for text in (
            "知道，少一块六变五，架子当然跟着大改。<tool_call>\n<function_unused_default\n"
            "</function_unused_default>\n<parameter>\n[] \n</parameter>\n</tool_call>",
            "下锅可以，熟前记得先夹出来，我还想活着。\n\n<tool_call>\n<function=bili_search? no>\n"
            "<parameter=param>\n[]\n</parameter>\n</function>\n</tool_call>",
        ):
            with self.subTest(text=text[:20]):
                evs = run(OutputParser, text, width=3)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "content").strip(), text.split("<tool_call>")[0].strip())

    def test_an_unclosed_envelope_is_dropped_at_the_end(self):
        text = "活着呢。\n<tool_call>\n<function=_unused_default>\n<parameter=parameter>\n[]"
        evs = run(OutputParser, text, width=3)
        self.assertEqual(calls(evs), [])
        self.assertEqual(joined(evs, "content").strip(), "活着呢。")

    def test_a_declared_call_still_works(self):
        text = ("前文\n<tool_call>\n<function=bili_search>\n<parameter=keyword>\n猫\n</parameter>\n</function>\n"
                "</tool_call>\n后文")
        evs = run(OutputParser, text, width=3)
        self.assertEqual(calls(evs), [("bili_search", {"keyword": "猫"})])
        self.assertIn("前文", joined(evs, "content"))
        self.assertIn("后文", joined(evs, "content"))

    def test_guard_off_keeps_the_old_text_behavior(self):
        text = "活着呢，刚睁开眼。\n\n<tool_call>\n<function=_unused_default>\n</function>\n</tool_call>"
        evs = run(OutputParser, text, leak_guard=False, width=3)
        self.assertEqual(calls(evs), [])
        self.assertIn("<tool_call>", joined(evs, "content"))

    def test_dsml_unknown_name_is_dropped(self):
        text = ("活着呢，刚睁开眼。\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"no_such_tool\">\n"
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>")
        evs = run(DsmlOutputParser, text, width=3)
        self.assertEqual(calls(evs), [])
        self.assertEqual(joined(evs, "content").strip(), "活着呢，刚睁开眼。")

    def test_dsml_declared_call_still_works(self):
        text = ("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bili_search\">\n"
                "<｜DSML｜ parameter name=\"keyword\" string=\"true\">猫</｜DSML｜ parameter>\n"
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>")
        evs = run(DsmlOutputParser, text, width=3)
        self.assertEqual(calls(evs), [("bili_search", {"keyword": "猫"})])

    def test_stray_think_and_repeated_answer_are_dropped(self):
        for text, want in (
            ("那是漏出来的工具壳，空的，手滑了。</think>[表情 无语] 那是漏出来的工具壳，空的，手滑了。",
             "那是漏出来的工具壳，空的，手滑了。"),
            ("发现那缺口没底，连你的糊都封不住。</think>发现那缺口没底，连你的糊都封不住。",
             "发现那缺口没底，连你的糊都封不住。"),
        ):
            for width in (1, 3, 10000):
                with self.subTest(width=width, text=text[:12]):
                    evs = run(OutputParser, text, width=width)
                    self.assertEqual(joined(evs, "content").strip(), want)
                    self.assertNotIn("</think>", joined(evs, "content"))

    def test_junk_envelope_then_stray_think_keeps_one_answer(self):
        text = ("知道，少一块六变五，架子当然跟着大改。<tool_call>\n<function_unused_default\n"
                "</function_unused_default>\n<parameter>\n[] \n</parameter>\n</tool_call>"
                "</think>知道，少一块六变五，架子当然跟着大改。")
        for width in (3, 10000):
            with self.subTest(width=width):
                evs = run(OutputParser, text, width=width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "content").strip(), "知道，少一块六变五，架子当然跟着大改。")


if __name__ == "__main__":
    unittest.main()
