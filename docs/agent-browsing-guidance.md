# 群友聊过的事，怎样变成 Miyuki 自己想看的东西

**让群聊影响第一步，让实际读到的细节影响下一步。** Miyuki 在和群友聊天时选择自己还想看的细节。等真有了发现，再单独判断哪个群有人在意、现在聊合不合适。

下面按选题、搜索、追问和分享核对四个项目的源码。仅做静态阅读，未运行第三方项目，也没有群友接话率方面的实测。订阅和视频取证见[上一篇调研](agent-subscription-research.md)。

## 灵雀（lingque）在决定不插话后，还会听一遍

- **群聊旁听。** [判断无需介入且理由超过 10 个字符时](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/router/group.py#L332-L345)，程序[检查最后 5 条消息](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/router/private.py#L450-L467)。一条消息至少 15 个字符，含「怎么做」「如何」等五种问法之一，就截取前 60 个字符记下，每轮最多一条。注释提到还要检查对象词，实际没有这一步，也没用判断理由的内容。两个人争论一部作品却没人提问，很容易漏掉。
- **私聊反思。** [另一条路径只给模型看自己的回复前 500 个字符](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/router/private.py#L328-L342)。[提示词](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/prompts/reflection.py#L38-L54)让它找出自己拿不准、又能查资料弄懂的问题。只有问当事人才知道的就留空。这条筛选标准很适合借给群聊。
- **有空再选。** [读取当天最近 20 条线索和好奇心日志](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/gateway.py#L776-L796)，[有近期会话索引时，加上延续原话题的提醒](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/gateway.py#L823-L841)。[这些材料一起交给模型选下一步](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/gateway.py#L885-L907)。[模型可以选联网探索](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/prompts/reflection.py#L83-L90)，[返回「无」也会结束](https://github.com/CodePothunter/lingque/blob/3fd676be547559e91b70b94b29657110a7e9e78a/src/lq/gateway.py#L929-L938)。记下一句话不会立即触发搜索。

## MumuBot 怎样判断自己真的喜欢

[空闲提示](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/config/persona_builtin_life.md#L19-L35)给了三个可选方向，朋友提过的作品、自己的旧爱好、没接触过的东西。它举的例子很具体，给下次的自己留下歌名和想比较的那段前奏。[交给助手查资料时](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/config/persona_builtin_life.md#L43-L47)，用公开作品名加具体疑问，朋友的私事留在聊天里。

[记忆提示](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/config/persona_builtin_rules.md#L57-L64)要求只有自己闲下来还想继续玩的，才记作兴趣。朋友喜欢、替人查过都不够。[写入代码](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/memory/memory_v2.go#L386-L407)能[校验兴趣只能记在自己名下](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/memory/memory_types.go#L14-L49)，喜欢与否仍由模型判断。[分享提示](https://github.com/SugarMGP/MumuBot/blob/97c6b6b9537fb724824fb4e8fe8e7d8288e17b72/internal/config/persona_builtin_life.md#L91-L95)又问了一次，谁会在意，为什么，现在聊到哪儿了。想到合适的人，也可以先留给自己。

## Silvie 怎样从聊天走到一次实际的视频搜索

当 [YouTube 功能可用](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L12138-L12147)，且 Silvie 选了推荐视频，它会把[最近 8 条对话记录](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L12309-L12314)、心情、近期主题和长期记忆交给模型。[模型只需给出一个自己好奇或对方可能喜欢的短搜索词](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L13992-L14025)，代码用它[调用视频搜索接口](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L7912-L7939)，取第一条，尝试获取字幕，再拟推荐语。[摘要依据只有标题、简介和至多 1,500 个字符的字幕](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L8031-L8053)。可以借它单独生成检索词的做法。群聊里，搜索排第一还不足以决定值得推荐。

还有个容易忽视的细节。选行动时，[提示词允许回答 `None`](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L12477-L12478)，[程序却会在主动聊天可用时改选聊天](https://github.com/teign07/Silvie/blob/a5115be3125b17dc3abf6738de29ef637e6e5c47/silvie193.py#L12512-L12540)。Miyuki 选择休息后就该结束本轮。

## deep-research 怎样让下一次搜索长出新方向

这是研究工具，值得借的是读完以后如何追问。它[把检索词和想弄清的目标分开](https://github.com/dzhng/deep-research/blob/97fbcdb638f993b12507087dc424116fa82fe024/src/deep-research.ts#L51-L79)，再[从搜到的网页正文里提炼发现和后续问题](https://github.com/dzhng/deep-research/blob/97fbcdb638f993b12507087dc424116fa82fe024/src/deep-research.ts#L92-L116)。[还有探索深度时](https://github.com/dzhng/deep-research/blob/97fbcdb638f993b12507087dc424116fa82fe024/src/deep-research.ts#L222-L263)，把上一轮目标、新问题和已知发现一起交给下一轮，每个分支可生成的检索词上限减半向上取整。Miyuki 可以只挑最想追的一个，没新意就停。

## 给 Miyuki 的一次试跑设想

以下是虚构例子，用来检查选题有没有真正影响浏览。

1. **聊出兴趣。** 群友问 Miyuki 老游戏的像素画放大后为何变丑。它聊到老电视的显示效果，顺手记下「像素画」「放大显示」。群名、人物和原话留在群内。
2. **自己选角度。** 它想知道画师当年是否考虑了老电视的效果，先搜「像素画 CRT 显示 对比」。如果从画师访谈里读到用交错色块表现半透明，就可以转去找水面效果的制作演示。第二次搜索不必再出现「放大」。
3. **回群前重新判断。** 群里若还在比较画面，找到同一场景两种显示效果的可靠对照图，就有了具体谈资。如果只找到泛泛的怀旧文章，或大家已经转去聊别的，留在手记里就好。

## Miyuki 的离线对照

固定四个候选查询和空白手记，只改变传给[阅读器](../src/nonebot_plugin_ai_groupmate/agent/curiosity.py)的公开起点，记录模拟搜索接口收到的第一条查询。

| 公开对象 | 关心的侧面 | 首次检索 |
| --- | --- | --- |
| 像素画 | 放大显示 | 像素画 CRT 显示 对比 |
| 角色动画 | 动作流畅度 | 角色动画 帧间距 慢放 |

这个对照只验证起点能改变实际发给搜索接口的词。候选是事先指定的，不能据此预测模型自然选题的频率。[回归测试](../tests/test_exploration_topics.py)还覆盖了从[当前对话](../src/nonebot_plugin_ai_groupmate/agent/exploration_topics.py)出发、空结果后重新检索、读到具体材料后另找方向和[分享前复核原消息](../src/nonebot_plugin_ai_groupmate/agent/sharing.py)。
