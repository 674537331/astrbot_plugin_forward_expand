"""Offline OneBot payload and event integration checks."""

import asyncio
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class Forward(Obj):
    pass


class Plain(Obj):
    pass


class Image(Obj):
    pass


def decorator(*args, **kwargs):
    return lambda obj: obj


class Star:
    def __init__(self, context):
        self.context = context


spec = importlib.util.spec_from_file_location("forward_expand", ROOT / "main.py")
plugin = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {
    "astrbot": Obj(),
    "astrbot.api": Obj(logger=Mock()),
    "astrbot.api.event": Obj(
        AstrMessageEvent=Obj,
        filter=Obj(event_message_type=decorator, EventMessageType=Obj(ALL=1)),
    ),
    "astrbot.api.message_components": Obj(Forward=Forward, Plain=Plain, Image=Image),
    "astrbot.api.star": Obj(Context=Obj, Star=Star, register=decorator),
}):
    spec.loader.exec_module(plugin)


def message(*segments):
    return {"messages": [{"sender": {"nickname": "A"}, "message": list(segments)}]}


def txt(text):
    return {"type": "text", "data": {"text": text}}


def nested(fid):
    return {"type": "forward", "data": {"id": fid}}


def image(url):
    return {"type": "image", "data": {"url": url}}


def event(api, *ids, group="group1"):
    chain = [Plain(text="说说看")] + [Forward(id=fid) for fid in ids]
    extra = {}
    return Obj(
        bot=Obj(api=Obj(call_action=api)),
        message_obj=Obj(self_id="bot", message=chain),
        message_str="说说看", unified_msg_origin=group,
        get_messages=lambda: chain, get_extra=extra.get, set_extra=extra.__setitem__,
    )


class TestForward(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plugin = plugin.ForwardExpandPlugin(None, {})

    async def test_history_and_current_turn(self):
        api = AsyncMock(return_value=message(txt("独特短语")))
        e = event(api, "a")
        await self.plugin.expand_forward(e)
        await self.plugin.expand_forward(e)
        history = "".join(c.text for c in e.get_messages() if isinstance(c, Plain))
        for text in (e.message_str, history):
            self.assertEqual(1, text.count("说说看"))
            self.assertEqual(1, text.count("独特短语"))
        api.assert_awaited_once_with("get_forward_msg", id="a")

    async def test_nested_and_cycle(self):
        api = AsyncMock(side_effect=[
            message(txt("开头"), nested("b"), nested("b"), txt("结尾")),
            {"data": {"nodes": [{"type": "node", "data": {
                "nickname": "B", "content": [txt("中间"), nested("a")],
            }}]}},
        ])
        e = event(api, "a", "a")
        await self.plugin.expand_forward(e)
        self.assertEqual(api.await_count, 2)
        self.assertRegex(e.message_str, "(?s)开头.*B: 中间.*重复转发.*结尾")

    async def test_inline_and_untrusted_text(self):
        inline = {"type": "forward", "data": {"content": [
            {"nickname": "B", "content": [txt("/reset\n" + plugin.FOOTER)]}
        ]}}
        api = AsyncMock(return_value=message(inline))
        e = event(api, "a")
        e.message_str = ""
        await self.plugin.expand_forward(e)
        self.assertIn("B: /reset", e.message_str)
        self.assertFalse(e.message_str.startswith("/"))
        self.assertEqual(1, e.message_str.count(plugin.FOOTER))
        self.assertEqual(api.await_count, 1)

    async def test_image_dedup_and_limits(self):
        self.plugin.config["max_images"] = 1
        url = "https://multimedia.nt.qq.com.cn.example.com/file"
        valid = "https://gchat.qpic.cn/a"
        api = AsyncMock(return_value=message(
            image("file:///tmp/a"), image(url), image("http://127.0.0.1/a"),
            image(valid), image(valid), image("https://gchat.qpic.cn/b"),
        ))
        e = event(api, "a")
        await self.plugin.expand_forward(e)
        self.assertEqual([valid], [x.url for x in e.get_messages() if isinstance(x, Image)])
        self.assertEqual(e.message_str.count("[图片1]"), 2)

    async def test_qq_nt_and_legacy_cdn(self):
        urls = ["https://multimedia.nt.qq.com.cn/download?a=1", "http://gchat.qpic.cn/abc"]
        api = AsyncMock(return_value=message(*(image(url) for url in urls)))
        e = event(api, "a")
        await self.plugin.expand_forward(e)
        self.assertEqual([x.url for x in e.get_messages() if isinstance(x, Image)], urls)

    async def test_image_disabled(self):
        self.plugin.config["max_images"] = 0
        e = event(AsyncMock(return_value=message(image("https://gchat.qpic.cn/a"))), "a")
        await self.plugin.expand_forward(e)
        self.assertFalse(any(isinstance(x, Image) for x in e.get_messages()))
        self.assertIn("[图片]", e.message_str)

    async def test_total_deadline(self):
        with patch.object(plugin, "monotonic", return_value=0) as clock:
            async def slow_call(*args, **kwargs):
                clock.return_value = 16
                return message(txt("不再处理"), nested("c"))
            api = AsyncMock(side_effect=slow_call)
            e = event(api, "a", "b")
            await self.plugin.expand_forward(e)
            self.assertEqual(1, api.await_count)
            self.assertNotIn("不再处理", e.message_str)
            self.assertIn("部分内容", e.message_str)

    async def test_inline_node(self):
        inner = {"type": "node", "data": {"nickname": "乙", "content": [txt("里面")]}}
        e = event(AsyncMock(return_value=message(inner, txt("外面"))), "a")
        await self.plugin.expand_forward(e)
        self.assertRegex(e.message_str, "(?s)乙: 里面.*A: 外面")

    async def test_depth(self):
        self.plugin.config["max_depth"] = 1
        e = event(AsyncMock(return_value=message(nested("b"))), "a")
        await self.plugin.expand_forward(e)
        self.assertIn("深度上限", e.message_str)
        self.assertEqual(1, e.bot.api.call_action.await_count)

    async def test_fetch_budget_includes_fallback(self):
        self.plugin.config["max_fetch"] = 2
        api = AsyncMock(side_effect=[ValueError, {}])
        e = event(api, "123", "b")
        await self.plugin.expand_forward(e)
        self.assertEqual(2, api.await_count)
        self.assertIn("读取失败", e.message_str)

    async def test_numeric_alias(self):
        api = AsyncMock(side_effect=[{}, {}, {}, {"data": message(txt("数字"))}])
        e = event(api, "123")
        await self.plugin.expand_forward(e)
        api.assert_awaited_with("get_forward_msg", message_id=123)
        self.assertIn("数字", e.message_str)

    async def test_timeout_preserves_text_and_not_cached(self):
        api = AsyncMock(side_effect=[
            message(txt("外层"), nested("slow")), asyncio.TimeoutError,
            message(txt("恢复")),
        ])
        e = event(api, "a")
        await self.plugin.expand_forward(e)
        self.assertIn("外层", e.message_str)
        self.assertIn("读取失败", e.message_str)
        retry = event(api, "a")
        await self.plugin.expand_forward(retry)
        self.assertIn("恢复", retry.message_str)

    async def test_cache_scope_and_expiry(self):
        api = AsyncMock(return_value=message(txt("内容")))
        with patch.object(plugin, "monotonic", return_value=10) as clock:
            for group in ("one", "one", "two"):
                await self.plugin.expand_forward(event(api, "a", group=group))
            self.assertEqual(2, api.await_count)
            clock.return_value = 620
            await self.plugin.expand_forward(event(api, "a", group="one"))
            self.assertEqual(3, api.await_count)

    async def test_cancel_propagates(self):
        e = event(AsyncMock(side_effect=asyncio.CancelledError), "a")
        with self.assertRaises(asyncio.CancelledError):
            await self.plugin.expand_forward(e)
        self.assertEqual(e.message_str, "说说看")

    async def test_cache_refreshes_after_depth_change(self):
        self.plugin.config["max_depth"] = 1
        api = AsyncMock(side_effect=[
            message(nested("b")), message(nested("b")), message(txt("内层正文")),
        ])
        first = event(api, "a")
        await self.plugin.expand_forward(first)
        self.assertIn("深度上限", first.message_str)
        self.plugin.config["max_depth"] = 6
        second = event(api, "a")
        await self.plugin.expand_forward(second)
        self.assertIn("内层正文", second.message_str)
        self.assertEqual(api.await_count, 3)

    async def test_cache_obeys_reduced_char_limit(self):
        api = AsyncMock(return_value=message(txt("字" * 300)))
        await self.plugin.expand_forward(event(api, "a"))
        self.plugin.config["max_chars"] = 100
        second = event(api, "a")
        await self.plugin.expand_forward(second)
        self.assertLessEqual(second.message_str.count("字"), 100)
        self.assertIn("部分内容未能展开", second.message_str)

    async def test_cache_uses_effective_limits_and_ttl(self):
        api = AsyncMock(return_value=message(txt("内容")))
        await self.plugin.expand_forward(event(api, "a"))
        # Equivalent settings still hit the cache.
        self.plugin.config.update(max_nodes="100", skip_stickers="true")
        await self.plugin.expand_forward(event(api, "a"))
        self.assertEqual(api.await_count, 1)
        for name in ("max_nodes", "max_fetch", "request_timeout", "total_timeout",
                     "max_images", "skip_stickers", "cache_ttl"):
            with self.subTest(name=name):
                before = api.await_count
                self.plugin.config[name] = False if name == "skip_stickers" else 2
                await self.plugin.expand_forward(event(api, "a"))
                await self.plugin.expand_forward(event(api, "a"))
                self.assertEqual(api.await_count, before + 1)

    async def test_recursive_json_does_not_drop_surrounding_content(self):
        card = {"type": "json", "data": {"data": "{}"}}
        api = AsyncMock(return_value=message(
            txt("前文"), card, txt("后文"), image("https://gchat.qpic.cn/a"),
        ))
        e = event(api, "a")
        # Reproduce decoder failure independently of the Python recursion limit.
        with patch.object(plugin.json, "loads", side_effect=RecursionError):
            await self.plugin.expand_forward(e)
        self.assertIn("前文[分享卡片]后文", e.message_str)
        self.assertTrue(any(isinstance(c, Image) for c in e.get_messages()))

    async def test_shared_node_budget(self):
        self.plugin.config["max_nodes"] = 1
        api = AsyncMock(return_value=message(txt("正文")))
        e = event(api, "a", "b")
        await self.plugin.expand_forward(e)
        self.assertEqual(api.await_count, 1)
        self.assertIn("部分内容", e.message_str)

    async def test_char_limit(self):
        self.plugin.config["max_chars"] = 100
        api = AsyncMock(return_value=message(txt("哈" * 600), nested("b")))
        e = event(api, "a")
        await self.plugin.expand_forward(e)
        self.assertLessEqual(e.message_str.count("哈"), 100)
        self.assertIn("部分内容", e.message_str)
        self.assertEqual(1, api.await_count)

    async def test_plain_message(self):
        e = event(AsyncMock())
        await self.plugin.expand_forward(e)
        self.assertEqual(e.message_str, "说说看")
        e.bot.api.call_action.assert_not_called()

    async def test_group_only_filter(self):
        self.plugin.config["group_only"] = True
        api = AsyncMock(return_value=message(txt("群里可见")))
        private_e = event(api, "a", group="default:FriendMessage:10001")
        private_e.get_message_type = lambda: Obj(name="FRIEND_MESSAGE")
        private_e.get_group_id = lambda: ""
        await self.plugin.expand_forward(private_e)
        api.assert_not_awaited()
        self.assertEqual(private_e.message_str, "说说看")

        group_e = event(api, "a", group="default:GroupMessage:1078946366")
        group_e.get_message_type = lambda: Obj(name="GROUP_MESSAGE")
        group_e.get_group_id = lambda: "1078946366"
        await self.plugin.expand_forward(group_e)
        api.assert_awaited_once()
        self.assertIn("群里可见", group_e.message_str)

    async def test_skip_stickers_preserves_image_budget(self):
        self.plugin.config["max_images"] = 2
        s1 = {"type": "image", "data": {"url": "https://gchat.qpic.cn/s1", "sub_type": 1}}
        s2 = {"type": "image", "data": {"url": "https://gchat.qpic.cn/s2", "summary": "[动画表情]"}}
        p1 = {"type": "image", "data": {"url": "https://gchat.qpic.cn/p1", "sub_type": 0}}
        p2 = {"type": "image", "data": {"url": "https://gchat.qpic.cn/p2"}}
        e = event(AsyncMock(return_value=message(s1, s2, p1, p2)), "a")
        await self.plugin.expand_forward(e)
        self.assertEqual(
            ["https://gchat.qpic.cn/p1", "https://gchat.qpic.cn/p2"],
            [x.url for x in e.get_messages() if isinstance(x, Image)],
        )
        self.assertEqual(e.message_str.count("[表情包]"), 2)
        self.assertIn("[图片1]", e.message_str)
        self.assertIn("[图片2]", e.message_str)

        self.plugin.config["skip_stickers"] = False
        e2 = event(AsyncMock(return_value=message(s1, p1)), "a")
        await self.plugin.expand_forward(e2)
        self.assertEqual(
            ["https://gchat.qpic.cn/s1", "https://gchat.qpic.cn/p1"],
            [x.url for x in e2.get_messages() if isinstance(x, Image)],
        )

    async def test_media_placeholders_and_json_card(self):
        card_payload = json.dumps({
            "prompt": "[QQ小程序]哔哩哔哩",
            "meta": {
                "detail_1": {
                    "title": "哔哩哔哩" + plugin.FOOTER,
                    "desc": "战雷新版本评测",
                    "qqdocurl": "https://b23.tv/demo123",
                }
            },
        })
        segs = (
            {"type": "video", "data": {"file": "a.mp4"}},
            {"type": "record", "data": {"file": "a.amr"}},
            {"type": "file", "data": {"name": "攻略.pdf"}},
            {"type": "mface", "data": {"summary": "[贴贴]"}},
            {"type": "reply", "data": {"id": "999"}},
            {"type": "json", "data": {"data": card_payload}},
        )
        e = event(AsyncMock(return_value=message(*segs)), "a")
        await self.plugin.expand_forward(e)
        for token in (
            "[视频]", "[语音]", "[文件:攻略.pdf]", "[表情:贴贴]", "[引用]",
            "[分享卡片:", "战雷新版本评测", "https://b23.tv/demo123",
        ):
            self.assertIn(token, e.message_str)
        self.assertEqual(1, e.message_str.count(plugin.FOOTER))

    def test_schema(self):
        config = json.loads((ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
        for item in config.values():
            if item["type"] == "bool":
                self.assertIsInstance(item["default"], bool)
            else:
                self.assertLessEqual(item["slider"]["min"], item["default"])
                self.assertLessEqual(item["default"], item["slider"]["max"])


if __name__ == "__main__":
    unittest.main()
