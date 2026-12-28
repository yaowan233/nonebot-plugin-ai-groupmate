# Miyuki 能从哪些项目学会逛 B 站、挑内容和在群里开口

最接近这个目标的两个项目是 **BigFatFish** 和 **MumuBot**。前者能回答「我究竟看到了什么」，后者让模型先想清楚「这个细节会让谁感兴趣」。这两件事都可以在没有推送任务的情况下发生。

这次逐项核对了下方链接所指版本的源码和提示词。只在本地回放了 Miyuki 的订阅逻辑，未运行这些第三方项目，也没有向真实群聊投递。下文的借鉴建议不代表这些项目已验证过群友的接话率。

## 最值得看的是这两个 QQ 项目

### BigFatFish 如何留下真实见闻

[后台活动和聊天分别触发](https://github.com/StillWolf/BigFatFish/blob/f9074efd78db6684e75f361985b34b2554f2758a/scripts/proactive-daemon.py#L242-L263)。浏览任务给模型的建议是按自己的兴趣找没看过的视频，挑一段看 30 到 45 秒，记下有趣的地方。到聊天时才看群里最近在说什么。这个时长来自提示词。

[播放器实际记录了什么](https://github.com/StillWolf/BigFatFish/blob/f9074efd78db6684e75f361985b34b2554f2758a/scripts/bilibili-browser.py#L550-L597)更有用。它累计播放进度，前进不足 3 秒会判定失败。它最多抽 4 帧，先取片段对应的字幕，缺字幕时才尝试语音识别。结果里有起止时间、实际播放秒数、是否完整播放、字幕或语音来源和局限。拿不到可用摘要时会明确记录这一点。

**给 Miyuki 的启发**是让每条发现都带着证据。只读过简介，可以聊作者提出的想法。读到带时间的字幕，可以聊具体说法。要评价画面里的动作或剪辑，先核对对应片段。浏览失败就停下，不用编一段人类日常补空白。

### MumuBot 如何从想起一件事走到想跟人说

[生活调度的背景选择](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/memory/life_cues.go#L14-L67)每次最多给一个线索。四分之一留白，四分之一尝试回想 7 到 60 天前的日记，其余尝试自己的兴趣。有其他消息或约定要处理会让路，选不到也不强行补位。兴趣优先选从未提示过的，其次按最久没提示的轮换。提示本身不会刷新兴趣的遗忘时间。这里的比例只决定内部想起什么，不能当成发言概率。

[主动分享提示词](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/config/persona_builtin_life.md#L91-L95)要求想到具体对象和对方在意的理由，先看看对方现在聊什么，再把发现和出处交给一个聊天窗口，窗口自己决定开不开口。这是模型指引，不能保证每次都判断正确。

**给 Miyuki 的启发**是保留两个独立的决定。「我自己想再看」足以让它继续追一个方向。「这个细节在本群有人会接」才需要考虑开场。可以用本群的实际讨论来判断，开口时不必点名、引用旧消息或复述谁说过什么。不要把甲群的聊天带去乙群。

## 其他项目各解决了哪一段

| 项目 | 在源码里能确认的行为 | 可以借给 Miyuki 的部分 |
| --- | --- | --- |
| bilibili-ai-bot | [特别关心的 UP、已关注账号和分区热门共同提供候选，按 BV 号排除已看和重复稿件](https://github.com/chenluQwQ/bilibili-ai-bot/blob/ca6bdbbe622e8743c6e21750c483eb516b6caeb3/Proactive.py#L684-L757)。[评价](https://github.com/chenluQwQ/bilibili-ai-bot/blob/ca6bdbbe622e8743c6e21750c483eb516b6caeb3/Proactive.py#L501-L531)和[推荐给主人、关注 UP、保留最近 200 条观看记录](https://github.com/chenluQwQ/bilibili-ai-bot/blob/ca6bdbbe622e8743c6e21750c483eb516b6caeb3/Proactive.py#L872-L950)有各自的处理。 | 让熟悉的作者和陌生来源都能入选，分开记录「我喜欢」「想追这个作者」「想告诉别人」。本地关注足够，不用操作 B 站账号。 |
| openclaw-soul | [反馈分类](https://github.com/tommyguolin/openclaw-soul/blob/5e623576fda54add0e8a7496bf23fc80fb39fb4f/src/expression/feedback.ts#L107-L163)区分了参与、纠正、已经知道、时机不好等结果。无人回复记为低置信度的未知。 | 分开调整内容、时机和表达。一次没人理可以让同群暂时少聊这个话题，保留自己的爱好。 |
| Bitterbot | [从已有信息的矛盾和新鲜细节中找出值得追问的方向](https://github.com/Bitterbot-AI/bitterbot-desktop/blob/1bb2d7a930caf003c3c5d24df6904cdda2eb4d7f/src/memory/curiosity-engine.ts#L1416-L1527)。[待探索问题有数量上限和有效期，并按文本和语义相似度去重](https://github.com/Bitterbot-AI/bitterbot-desktop/blob/1bb2d7a930caf003c3c5d24df6904cdda2eb4d7f/src/memory/curiosity-gaps.ts#L103-L158)。 | 作者这次的说法和上回哪里不同，可以成为下次逛的理由。没有新发现时允许自然搁置。 |
| Newsletter-Agent | [区分搜索结果里的文章和目录页，再从目录提取文章、合并去重](https://github.com/deev-pal08/Newsletter-Agent/blob/f8f3840b2d211133edcc421d51b2470a7d740e91/src/newsletter_agent/pipeline.py#L119-L207)。 | 发现合集或专栏时先试读作品，觉得值得再追，避免直接把目录标题当作见闻。 |
| SmartReader | [按通用和分类关键词分别打分](https://github.com/KonH/SmartReader/blob/37af5d56beab017a6f73060c19232a725d54b3c6/src/smartreader/scoring/keyword.py#L111-L132)，也可以[把近期明确的赞踩和既有偏好交给模型更新](https://github.com/KonH/SmartReader/blob/37af5d56beab017a6f73060c19232a725d54b3c6/src/smartreader/scoring/openai_scorer.py#L144-L165)。 | 可解释的筛选能省下逐条读全文的成本。群聊很少有明确赞踩，不能把沉默直接套成负分。 |

## B 站与跨平台订阅

- **HarukaBot 按 UP 轮询。** 多个群订阅同一个 UP 时，先[按 UID 去重并轮转](https://github.com/SK-415/HarukaBot/blob/dfcddb9cd42d8b26da45da953ecc4ede8554e234/haruka_bot/database/db.py#L272-L303)，再[抓一次动态列表](https://github.com/SK-415/HarukaBot/blob/dfcddb9cd42d8b26da45da953ecc4ede8554e234/haruka_bot/plugins/pusher/dynamic_pusher.py#L24-L76)。超时留到下轮，首次有多条时取前两条 ID 的最大值作为起点，避免把旧置顶当作最新动态。之后按 ID 从小到大处理，[遍历订阅目标后更新 UID 进度](https://github.com/SK-415/HarukaBot/blob/dfcddb9cd42d8b26da45da953ecc4ede8554e234/haruka_bot/plugins/pusher/dynamic_pusher.py#L109-L119)。
- **BiliChat 分开处理拉取和各群的推送偏好。** 它[先检查 Bot 能否向目标发送，再按 UID 合并订阅](https://github.com/Well2333/nonebot-plugin-bilichat/blob/305b873790b94d2eb33bb03d6a1ed671498d975b/nonebot_plugin_bilichat/subscribe/status.py#L44-L87)，拉取失败就继续处理下一个 UP。各目标可按动态类型忽略或提醒全体。需要注意，[进度在取详情和发送前就已更新，发送异常时记录错误，未回滚进度](https://github.com/Well2333/nonebot-plugin-bilichat/blob/305b873790b94d2eb33bb03d6a1ed671498d975b/nonebot_plugin_bilichat/subscribe/fetch_and_push.py#L20-L82)，因此某个群发送失败时，下一轮可能漏掉这条。
- **RSSHub 的投稿和动态走不同的恢复流程。** [动态接口遇到业务码 `-352` 会重试一次，再遇同码便报错](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/routes/bilibili/dynamic.ts#L287-L300)。[投稿列表失败后依次尝试动态、投稿搜索、浏览器，全部失败时汇总各路错误](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/routes/bilibili/video.ts#L349-L381)，避免最末的浏览器错误掩盖前面的 HTTP 412。动态方案[只取首页非置顶的视频投稿](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/routes/bilibili/video.ts#L228-L274)，可能少于完整投稿列表。跨平台共用的[路由缓存](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/middleware/cache.ts#L18-L91)在后端支持原子操作时允许同一路由的并发请求等待并复用结果，拉取失败也会释放占用。

### 有些投稿可以先读字幕

RSSHub 的[投稿路由](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/routes/bilibili/video.ts#L384-L431)在请求 JSON Feed、配置没有排除字幕且有 BV 号时，尝试把字幕作为附件。其[取字幕的实现](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/routes/bilibili/cache.ts#L331-L389)在 Workers 环境直接跳过，取第一分 P 的 CID，依赖上游实际返回字幕。成功时是带时间码的 SRT 文本。多分 P 的其他部分和无字幕视频都不能据此推断。

Miyuki 的[普通订阅入口](../src/nonebot_plugin_ai_groupmate/agent/subscriptions.py#L155-L193)按 XML 处理。[直接打开 BV 链接](../src/nonebot_plugin_ai_groupmate/agent/subscriptions.py#L82-L98)取标题和简介。[新增的媒体查看](../src/nonebot_plugin_ai_groupmate/agent/reading_media.py)可以按需读取公开预览帧和字幕。自建 RSSHub 的字幕通过指定 UP 的 JSON Feed 读取，响应仍有大小上限，未匹配到同一 BV 时跳过。

## 在 Miyuki 上复现的换源问题

[投稿路由的条目](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/routes/bilibili/video.ts#L411-L432)设置视频链接，没有单独填 GUID。[RSS 模板](https://github.com/DIYgod/RSSHub/blob/03b9a23821851f7f128c4cada55fb8e42b295af1/lib/views/rss.tsx#L48-L54)优先使用 GUID，其次使用链接。Miyuki [直连用 BV 号](../src/nonebot_plugin_ai_groupmate/agent/subscriptions.py#L100-L112)，[RSS 解析取 GUID、条目 ID 或链接](../src/nonebot_plugin_ai_groupmate/agent/reading.py#L225-L243)。同一稿件可能生成两个不同标识。

离线用模拟 HTTP 响应调用实际的 [Source.poll](../src/nonebot_plugin_ai_groupmate/agent/subscriptions.py#L247-L275)。同一个 UP、同一条 BV 投稿，四轮之间不增加新稿。每行从空记录开始，表格是修复前每轮新增的候选数。

| RSS 条目标识 | 直连建基线 | 直连复查 | 改用 RSSHub | RSSHub 复查 |
| --- | ---: | ---: | ---: | ---: |
| 无 GUID，用视频链接 | 0 | 0 | 1 | 0 |
| GUID 为视频链接，模拟上述模板 | 0 | 0 | 1 | 0 |
| GUID 为纯 BV 号，对照组 | 0 | 0 | 0 | 0 |

复现的是重复候选。后面还要经过[按群匹配和时机判断](../src/nonebot_plugin_ai_groupmate/agent/sharing.py#L153-L259)，[发送前也会检查最近 30 天的相同网址](../src/nonebot_plugin_ai_groupmate/agent/curiosity.py#L268-L292)。这次实验无法证明线上重复发过消息。

**修复后**，[按原生标识比对](../src/nonebot_plugin_ai_groupmate/agent/subscriptions.py#L38-L50)并兼容旧链接的摘要。原样回放三组数据，四轮新增数均为 0，均只保留一个标识。[测试](../tests/test_exploration_mix.py)也覆盖从旧 RSS 链接切回直连。

## 调研时的建议

1. **先处理换源重复。** 对验证过的 B 站投稿链接提取 BV 号，保留原始来源和链接。投稿与对应的纯视频动态可以合并。有独立文字的转发保留作者的新观点。回归应覆盖换源、旧记录升级、网络失败后恢复，以及同一 UP 被多个账号读取。只有权限相同的公开结果适合共享，群聊记录和判断各自隔离。切换 RSSHub 不能保证解决 HTTP 412 或业务码 `-352`。
2. **让它能具体说出哪里有意思。** 沿用[手记保留原文细节、来源和感想的机制](../src/nonebot_plugin_ai_groupmate/agent/curiosity.py#L470-L476)，先保存能核对的字幕片段，遇到依赖画面的内容再取对应帧。记录读到哪一段、依据是什么。先抽查手记里有多少条能回到原内容核实。
3. **试着解释为什么本群有人会接。** Miyuki 已经[按不同发言人计算关联，也会在没人接话后暂缓同群同题](../src/nonebot_plugin_ai_groupmate/agent/sharing.py#L166-L196)。可以在本群判断时再问一句，具体哪个细节可能引出不同看法或共同体验。没有理由就留在手记里。用同一批去标识化的群聊做盲评，分别看开场能否独立读懂、是否打断聊天、有无捏造。真实接话要等实际发送后再观察，模拟不能替代群友反馈。
