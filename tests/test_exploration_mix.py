"""Offline checks for source diversity, evidence and the reader's own choices."""
import json
from unittest.mock import AsyncMock

import pytest
from test_subscriptions import NOW, READ, SITE, doc, run, find, diary as diary

BV = "BV1uA411472B"
VIDEO = f"https://www.bilibili.com/video/{BV}/"
OTHER = "https://archive.example/item"
REST = {"action": "rest", "minutes": 30}


def api(data, path="x/web-interface/view"):
    return doc(json.dumps({"code": 0, "data": data}), "https://api.bilibili.com/" + path, "application/json")


def metadata():
    return api({"bvid": BV, "title": "测试片", "desc": "一段公开简介", "cid": 42, "owner": {"mid": 99}})


async def test_recent_platform_rotates_across_domains_and_restarts(diary):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    search = AsyncMock(return_value=[{"url": VIDEO}])
    fetch = AsyncMock(side_effect=[metadata(), doc("一段有趣的记录", OTHER)])
    await run(diary, 0, [find("第一次"), READ, REST], search, fetch)
    search.return_value = [{"url": VIDEO + "?from=search"}, {"url": "https://t.bilibili.com/91"},
                           {"url": "https://space.bilibili.com/99"}, {"url": OTHER}]
    diary = Diary(diary.path.parent, diary.owner)
    views = await run(diary, 1, [find("另一个方向"), READ, REST], search, fetch)
    assert [r["url"] for r in views[1]["items"]] == [OTHER]
    assert fetch.await_args_list[-1].args == (OTHER,)
    assert "bilibili.com" in views[0]["recent_sites"]


async def test_no_carousel_of_only_one_site_including_failures(diary):
    search = AsyncMock(return_value=[{"url": VIDEO}])
    fetch = AsyncMock(side_effect=TimeoutError())
    for hour in (0, 1, 3, 6):
        await run(diary, hour, [find(f"测试{hour}"), READ, REST], search, fetch)
    assert fetch.await_count <= 2
    assert not (await diary.read()).notes


async def test_busy_feeds_cannot_starve_independent_sources_or_drop_cooling_entries(diary):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Source

    def seed(book):
        for idx in range(3):
            src = Source(url=f"https://{idx}.studio.example/rss")
            book.receive(src, [{"identity": str(n), "url": f"https://{idx}.studio.example/{n}"} for n in range(10)], NOW)
        book.receive(Source(url=OTHER), [{"identity": "rare", "url": OTHER}], NOW)
    await diary.edit(seed)
    views = await run(diary, 0, [READ, REST], AsyncMock(), AsyncMock(return_value=doc("一段来自网站的文字")))
    assert views[0]["items"][1]["url"] == OTHER
    remaining = len((await diary.read()).inbox)
    await run(diary, 1, [REST], AsyncMock(), AsyncMock())
    assert len((await diary.read()).inbox) == remaining > 0


@pytest.mark.parametrize("reverse", [False, True])
async def test_feed_switch_keeps_native_id_including_legacy_urls(reverse, monkeypatch):
    import httpx

    from nonebot_plugin_ai_groupmate.agent.subscriptions import Source, digest

    url = VIDEO.rstrip("/")
    xml = f"<rss><channel><item><link>{url}</link><guid>{url}</guid></item></channel></rss>"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=xml.encode()))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))
    fetch = AsyncMock(return_value=api({"list": {"vlist": [{"mid": 99, "bvid": BV}]}}))
    source = Source(kind="bili_video", url="https://space.bilibili.com/99", seen=[digest(url if reverse else BV)])
    assert not await source.poll(fetch, NOW, search=AsyncMock(), rsshub="" if reverse else "https://hub.example")
    assert digest(BV) in source.seen


async def test_impressions_outlive_recent_notes_without_mistaking_dislike_for_a_hobby(diary):
    search = AsyncMock(return_value=[{"url": SITE}])
    fetch = AsyncMock(return_value=doc("印刷机意外留下色斑"))
    save = {"action": "save", "detail": "意外留下色斑", "interest": "版画", "reaction": "颜色有点腻",
            "taste": "dislike", "next_idea": "我更想看看用单色能做什么", "share": False}
    await run(diary, 0, [find("版画"), READ, save, REST], search, fetch)
    views = await run(diary, 1, [REST], search, fetch)
    assert "版画" not in views[0]["tastes"]
    assert "颜色有点腻" in str(views[0]["impressions"])
    assert "用单色" in str(views[0]["leads"])
    assert not (await diary.read()).notes[0].share


INSPECT = {"action": "inspect", "item": 1}


def save(detail):
    return {"action": "save", "interest": "色彩", "detail": detail, "taste": "like",
            "reaction": "第一次注意到这个变化", "share": True, "angle": "变化只出现在边缘"}


async def test_subtitle_evidence_is_timed_and_never_mixed_with_video_or_private_urls(diary):
    track = "WEBVTT\n\n00:00:02.000 --> 00:00:04.000\n边缘换成了红色\n\n00:02:00.000 --> 00:02:02.000\n另一段内容"
    fetch = AsyncMock(side_effect=[doc('<track kind="captions" src="/asset.vtt"><p>只是简介</p>'),
                                   doc(track, SITE + "asset.vtt", "text/vtt")])
    vision = AsyncMock()
    views = await run(diary, 0, [find("色彩"), READ, INSPECT, save("只是简介"), save("边缘换成了红色"), REST],
                      AsyncMock(return_value=[{"url": SITE}]), fetch, perceive=vision)
    assert views[2]["page"]["media"][0]["kind"] == "字幕"
    assert "asset.vtt" not in str(views)
    assert "另一段内容" not in views[3]["page"]["text"]
    note, = (await diary.read()).notes
    assert "字幕" in note.basis
    assert "2" in note.basis
    assert note.detail == "边缘换成了红色"
    vision.assert_not_awaited()


async def test_public_preview_is_cropped_locally_only_once_not_claimed_as_whole_video(diary):
    import base64
    from io import BytesIO

    from PIL import Image

    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    buf = BytesIO()
    Image.new("RGB", (180, 90), "red").save(buf, format="JPEG")
    src = "https://i0.hdslb.com/sheet.jpg"
    shots = {"image": [src], "img_x_len": 2, "img_y_len": 1, "img_x_size": 90, "img_y_size": 90, "index": [0, 0, 8]}
    fetch = AsyncMock(side_effect=[metadata(), api(shots), Download(buf.getvalue(), src, "sheet", "image/jpeg")])
    vision = AsyncMock(return_value="两个画面边缘都是红色。")
    views = await run(diary, 0, [find("试片"), READ, INSPECT, INSPECT, save("边缘都是红色"), REST],
                      AsyncMock(return_value=[{"url": VIDEO}]), fetch, perceive=vision)
    vision.assert_awaited_once()
    assert vision.await_args is not None
    frames = vision.await_args.args[0]
    assert len(frames) == 2
    img = Image.open(BytesIO(base64.b64decode(frames[0]["image_url"]["url"].split(",")[1])))
    assert img.size == (90, 90)
    assert "data:image" not in str(views)
    note, = (await diary.read()).notes
    assert "预览帧" in note.basis
    assert "8" in note.basis
    assert note.url == VIDEO
    assert "未播放" in note.basis
    assert note.angle == "变化只出现在边缘"


async def test_failed_media_keeps_only_original_evidence_and_no_secret(diary):
    media = '<img alt="底图" src="http://127.0.0.1/a"><img src="/ok.png" alt="图">网页实际内容'
    fetch = AsyncMock(side_effect=[doc(media), ValueError("sensitive URL")])
    views = await run(diary, 0, [find("色彩"), READ, INSPECT, save("图片是红色"), save("网页实际内容"), REST],
                      AsyncMock(return_value=[{"url": SITE}]), fetch, perceive=AsyncMock())
    book = await diary.read()
    assert fetch.await_args is not None
    assert fetch.await_args.args == (SITE + "ok.png",)
    assert "sensitive" not in str(views) + book.model_dump_json()
    assert "media_failed" in [v.action for v in book.history]
    assert [n.basis for n in book.notes] == ["网页正文"]


async def test_only_matching_first_part_subtitles_from_fixed_hub(diary, monkeypatch):
    import httpx

    responses = []
    def respond(req):
        responses.append(str(req.url))
        def item(url, text):
            payload = f"data:text/plain;charset=utf-8,1%0A00:00:01,000%20--%3E%2000:00:03,000%0A{text}"
            return {"url": url, "attachments": [{"mime_type": "text/srt", "url": payload}]}
        return httpx.Response(200, json={"items": [item(OTHER, "不相关的字幕"), item(VIDEO, "实际字幕内容")]})
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    fetch = AsyncMock(side_effect=[metadata()])
    views = await run(diary, 0, [find("公开讲话"), READ, {"action": "inspect", "item": 2}, save("实际字幕内容"), REST],
                      AsyncMock(return_value=[{"url": VIDEO}]), fetch, rsshub="http://hub:1200", perceive=AsyncMock())
    assert responses == ["http://hub:1200/bilibili/user/video/99?format=json"]
    assert "不相关" not in str(views)
    assert "hub:1200" not in str(views)
    assert "字幕" in (await diary.read()).notes[0].basis


@pytest.mark.parametrize(("signal", "outcome"), [
    ("bad_time", "wait"), ("uninterested", "pass"), ("correction", "wait"), ("engaged", "open"),
])
async def test_real_response_controls_local_timing_not_the_private_hobby(diary, monkeypatch, signal, outcome):
    from datetime import datetime, timezone, timedelta

    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.feedback import Feedback
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note

    stamp = datetime.fromtimestamp(NOW, timezone.utc).replace(tzinfo=None)
    last = Feedback(stamp - timedelta(hours=25), "上次的发现", "quoted", "群内实际回应", "配色")
    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[last]))
    lines = [sharing.Line(i, str(i), "这个配色", datetime.fromtimestamp(NOW - 300), False, False) for i in (1, 2)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 2)))
    note = Note(at=NOW, url=SITE, title="纸张配色", detail="两层油墨", reaction="想试试", share=True,
                interest="配色", next_idea="未公开的计划")
    await diary.edit(lambda book: book.notes.append(note))
    async def candidate(group):
        return await sharing.match_room(diary, group, "OneBot", now=NOW + 650, book=await diary.read(), limit=2)
    match = await sharing.match_room(diary, "A", "OneBot", now=NOW, book=await diary.read(), limit=2)
    assert match is not None
    assert match.data["last_exchange"]["reply"] == "群内实际回应"
    assert "未公开的计划" not in str(match.data)
    decision = {"action": "open", "evidence": [1, 2], "feedback": signal}
    opening = await sharing.consider(match, AsyncMock(return_value=decision))
    result = await diary.read()
    assert result.reviews[-1].action == outcome
    assert result.reviews[-1].feedback == signal
    assert result.tastes(NOW) == {"配色": 1}
    assert "群内实际回应" not in result.model_dump_json()
    if outcome == "open":
        assert opening is not None
        assert "未公开的计划" not in opening.context()
    else:
        assert not opening
        assert not await candidate("A")
    assert await candidate("B")


async def test_judge_cannot_invent_negative_reaction_without_related_reply(diary, monkeypatch):
    from datetime import datetime

    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note

    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[]))
    lines = [sharing.Line(1, "person", "颜色配得好", datetime.fromtimestamp(NOW - 300), True, False)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 1)))
    note = Note(at=NOW, url=SITE, title="纸张", detail="两层油墨", reaction="好看", share=True, interest="配色")
    await diary.edit(lambda book: book.notes.append(note))
    match = await sharing.match_room(diary, "A", "OneBot", now=NOW, book=await diary.read(), limit=2)
    assert match is not None
    action = {"action": "open", "evidence": [1], "angle": "叠色", "feedback": "uninterested"}
    opening = await sharing.consider(match, AsyncMock(return_value=action))
    assert opening is not None
    assert "叠色" in opening.context()
    assert not (await diary.read()).reviews[-1].feedback


async def test_media_failure_preserves_daily_budget_but_success_uses_it(diary):
    from test_image_generation import png
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    third = "https://museum.example/item"
    search = AsyncMock(side_effect=[[{"url": SITE}], [{"url": OTHER}], [{"url": third}]])
    html = '<img src="/a.png" alt="局部">'
    picture = Download(png("red"), "https://archive.example/a.png", "a.png", "image/png")
    fetch = AsyncMock(side_effect=[doc(html), TimeoutError(), doc(html, OTHER), picture, doc(html, third)])
    vision = AsyncMock(return_value="红色的局部")
    for hour in (0, 1, 2):
        views = await run(diary, hour, [find(f"主题{hour}"), READ, INSPECT, REST], search, fetch,
                          perceive=vision, daily_media=1)
        assert bool(views[2]["page"]["media"]) == (hour < 2)
        assert (await diary.read()).media_attempts == min(hour, 1)
    vision.assert_awaited_once()
    assert fetch.await_count == 5


async def test_public_preview_uses_chatgpt_plan_before_optional_vision_model(monkeypatch):
    from langchain_core.messages import AIMessage

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.roaming import perceive
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import ChatGPTPlan

    block = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AQ=="}}
    seen = []

    async def recognize(self, messages):
        seen.append(messages[0].content[-1])
        return AIMessage(content="画面里只有一座桥")

    monkeypatch.setattr(ChatGPTPlan, "ainvoke", recognize)
    monkeypatch.setattr(agent, "get_chat_model", lambda: ChatGPTPlan("test"))
    monkeypatch.setattr(agent, "get_vision_model", lambda: pytest.fail("unexpected fallback"))
    assert await perceive([block]) == "画面里只有一座桥"
    assert seen == [block]


async def test_visual_model_fallback_only_gets_media_without_private_context(monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.roaming import perceive

    main = AsyncMock(side_effect=ValueError("unsupported"))
    backup = AsyncMock(return_value=SimpleNamespace(content="只有第一帧"))
    monkeypatch.setattr(agent, "get_chat_model", lambda: SimpleNamespace(ainvoke=main))
    monkeypatch.setattr(agent, "get_vision_model", lambda: SimpleNamespace(ainvoke=backup))
    block = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AQ=="}}
    assert await perceive([block]) == "只有第一帧"
    assert backup.await_args is not None
    assert len(backup.await_args.args[0]) == 1
    assert backup.await_args.args[0][0].content[-1] == block
    with pytest.raises(ValueError, match="media unavailable"):
        await perceive([{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}])
    backup.assert_awaited_once()


async def test_from_rss_excerpt_to_author_real_media_and_future_updates(diary):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Source

    source = Source(url=SITE + "feed")
    row = {"url": SITE + "work", "identity": "issue1", "title": "作品", "excerpt": "只是摘要", "basis": "订阅正文"}
    await diary.edit(lambda b: b.receive(source, [row], NOW))
    fetch = AsyncMock(return_value=doc('<a href="/artist" rel="author">作者</a>'
                                      '<a href="http://127.0.0.1/me" rel="author">伪造</a>'
                                      '<img alt="作品" src="/image.png">原文的内容', row["url"]))
    views = await run(diary, 0, [READ, {"action": "original"}, {"action": "follow", "item": 1}, REST],
                      AsyncMock(), fetch, perceive=AsyncMock())
    assert views[1]["page"]["original"]
    assert views[2]["page"]["authors"] == [SITE + "artist"]
    assert views[2]["page"]["media"][0]["kind"] == "图片"
    assert "伪造" not in str(views[2]["follows"])
    author, = (await diary.read()).sources
    assert author.url == SITE + "artist"
    assert author.needs_baseline
    fetch.assert_awaited_once_with(row["url"])


async def test_full_day_with_four_prolific_creators_and_three_low_volume_feeds(diary):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Source, site, explore

    start = NOW // 86400 * 86400
    sites = ["craft.example", "games.example", "field.example"]
    sources = [Source(kind="bili_dynamic", url=f"https://space.bilibili.com/{300 + i}", minutes=30) for i in range(4)]
    sources.extend(Source(url=f"https://{host}/rss", minutes=180) for host in sites)
    await diary.edit(lambda book: book.sources.extend(sources))
    async def choose(view):
        return READ if view["items"] and not view["page"] else {"action": "rest", "minutes": 180}

    async def fetch(url):
        if site(url) == "bilibili.com":
            uid = int(url.rsplit("=", 1)[1])
            return api({"items": [{"id_str": str(uid * 100000 + minute + i), "modules": {
                "module_author": {"mid": uid}, "module_dynamic": {"desc": {"text": "新投稿片段"}}}} for i in range(10)]})
        return doc(f"<rss><channel><item><link>{url}/{minute}</link><description>新消息</description></item></channel></rss>", url)

    for minute in range(0, 1440, 5):
        now = start + minute * 60
        if (await diary.read()).ready(now, 4):
            await explore(diary, now=now, choose=choose, fetch=fetch, search=AsyncMock(), daily=4)
    book = await diary.read()
    visits = [v for v in book.history if v.action == "read"]
    assert len(visits) == 4
    assert {site(v.url) for v in visits} == {"bilibili.com", *sites}
    assert visits[-1].at - visits[0].at >= 12 * 3600
    polls = [(site(v.url), v.at) for v in book.history if v.action == "poll"]
    assert len(polls) == len(set(polls))


def test_search_diversifies_before_trimming_and_removes_bv_aliases():
    from nonebot_plugin_ai_groupmate.agent.subscriptions import results

    rows = [{"url": f"https://t.bilibili.com/{i}"} for i in range(8)]
    rows += [{"url": OTHER}, {"url": SITE}]
    assert [r["url"] for r in results(rows)][:3] == [rows[0]["url"], OTHER, SITE]
    assert len(results([{"url": VIDEO}, {"url": VIDEO.rstrip("/") + "?from=search"}])) == 1


def test_short_local_clip_is_decoded_in_memory_with_bounded_picture_and_audio():
    import wave
    import base64
    import shutil
    import subprocess
    from io import BytesIO

    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download
    from nonebot_plugin_ai_groupmate.agent.reading_media import _clip

    binary = shutil.which("ffmpeg")
    if not binary:
        pytest.skip("FFmpeg is optional")
    raw = subprocess.check_output([binary, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=3",
                                   "-f", "lavfi", "-i", "anoisesrc=sample_rate=16000", "-t", "17", "-threads", "1",
                                   "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-f", "matroska", "pipe:1"], timeout=15)
    media = Download(raw, SITE, "sample.mkv", "video/webm")
    frames, _ = _clip(media, False)
    assert len({f["image_url"]["url"] for f in frames}) == 4
    voice, _ = _clip(media, True)
    with wave.open(BytesIO(base64.b64decode(voice[0]["input_audio"]["data"])), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnframes() == 256000
