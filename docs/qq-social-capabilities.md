# QQ 群友联系与互动能力核查

> 下文保留改动前的核查记录。当前工作区已接入邀约续办和未邀约申请的自主决策，详见[实现说明](agent-autonomy-plan.md)。LLBot 主动向对方发送新申请的接口限制仍然存在。

2026-12-16，核对本地工作区、OneBot 11 规范和 LuckyLilliaBot（LLBot）v8.2.1 源码。以下是接口和代码路径核查，未发出真实申请或私信。

**Bot 目前无法通过 LLBot 的 OneBot 接口先向群友发出 QQ 好友申请。** 现有接口支持另一条路径。Bot 可以在群里主动邀请对方加自己，收到申请后处理，确认好友关系再接着办事。要走通这条路径，插件还需把好友事件接回原任务。

## 为什么开了主动申请，群友仍收不到

- [配置](../src/nonebot_plugin_ai_groupmate/config.py#L42-L43)默认开启主动申请和私聊。[工具注册](../src/nonebot_plugin_ai_groupmate/agent/__init__.py#L1889-L1897)依赖任务工具、Bot 和成员查询接口。[主动观察轮次](../src/nonebot_plugin_ai_groupmate/agent/__init__.py#L2010-L2016)只保留回复和沉默，拿不到好友或私聊工具。
- [申请工具](../src/nonebot_plugin_ai_groupmate/agent/contact_tools.py#L198-L236)检查共同群，按适配器名称决定是否开放 `request_friend`，随后调用 `add_friend(group_id, user_id, comment)`。同名参数可见于[旧 node-onebot 的扩展](https://github.com/takayama-lily/node-onebot/blob/6a7db6ba8397d946b40e15a074bcc430c0e58d7c/README.md#L90-L104)。[OneBot 11 公共 API](https://github.com/botuniverse/onebot-11/blob/master/api/public.md)与 [LLBot v8.2.1 动作表](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/action/types.ts)均未定义它。
- 未注册的动作会触发 [WebSocket 1404](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/connect/ws.ts#L401-L404) 或 [HTTP 404](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/connect/http.ts#L189-L198)。这反映协议端缺少接口，无法推断对方态度。[本地测试](../tests/test_contact_tools.py#L65-L77)模拟了调用成功和接口不可用，未验证真实协议支持。

## 按事件推进联系

| 阶段 | 能取得的证据 | 建议行为 |
| --- | --- | --- |
| 想单独聊 | [私聊路由](../src/nonebot_plugin_ai_groupmate/agent/private_routing.py#L17-L88)按账号查好友关系，确认可选账号都未加好友时返回 `friend_required` 和应添加的账号 | 已是好友时沿用原账号。对方愿意私聊时可在群里邀请一次，保存本次邀约、群、双方账号、目的和到期时间。关系未知时先等核验 |
| 收到对方申请 | [OneBot 好友请求](https://github.com/botuniverse/onebot-11/blob/master/event/request.md)和 [NoneBot 的 FriendRequestEvent](https://github.com/nonebot/adapter-onebot/blob/v2.4.6/nonebot/adapters/onebot/v11/event.py#L483-L505)支持用事件中的 `flag` [审批](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/action/user/SetFriendAddRequest.ts) | 只处理与有效邀约匹配的本人申请。LLBot [将申请人的 UID 用作 flag](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/adapter.ts#L435-L448)，同一人再次申请可能复用它。按账号、对象和当次邀约去重 |
| 确认关系 | [好友添加通知](https://github.com/botuniverse/onebot-11/blob/master/event/notice.md)与同一账号的 [get_friend_list](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/action/user/GetFriendList.ts) | 收到 `friend_add` 后核验关系和任务有效性，再沿用[投递记录](../src/nonebot_plugin_ai_groupmate/agent/task_delivery.py)续办一次。漏事件时限次查好友列表。拒绝、撤销或过期后停止 |
| 临时私聊 | [LLBot 区分非好友](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/utils.ts#L24-L35)，[实际发送依赖临时会话缓存](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/ntqqapi/api/msg.ts#L84-L96)，缺失时退回普通私聊 | 传共同群号无法保证首次私聊送达。当前[主动私聊工具](../src/nonebot_plugin_ai_groupmate/agent/private_tools.py#L218-L237)先检查好友关系。可单独验证对方先发起的临时会话回复 |

本次部署还有一层限制。运行日志确认加载了 `not_friend_no_reply`，该插件的 `run_preprocessor` 会忽略 `message_type=private` 且 `sub_type` 不为 `friend` 的消息。即使协议能建立临时会话，非好友发来的回复也会在这里被拦下。好友申请属于请求事件，添加完成属于通知事件，两者都不属于这种私聊消息。

实现时先确认有无其他插件负责审批，避免重复处理。建议按账号和协议版本开放能力。把不支持、已邀请、已收申请、已确认好友、已投递分别记录。未来若接入可发申请的协议端，提交成功也只记为待确认。

例如群友说“你昨天提的那首歌，私我个链接”。Bot 找到原曲，发现双方还没加好友，可以说“翻到了，加我一下，顺便把我更喜欢的现场版也丢你”。等对方加好，就把核实过的链接发过去，不用群友再提醒。验收时要覆盖申请加错账号、同一通知重复到达、任务已取消、邀约已过期和发送回执不明，避免串号和重复打扰。

## 还可以让它读懂群里的反应

插件已能[给消息贴表情](../src/nonebot_plugin_ai_groupmate/agent/reaction.py)，[通知入口](../src/nonebot_plugin_ai_groupmate/__init__.py#L1026-L1035)目前只处理文件。LLBot 会[上报群戳一戳和表情回应](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/adapter.ts#L288-L345)。

- 先接收贴在 Bot 自己消息上的表情。用[事件中的消息 ID 和增减标记](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/event/notice/OB11MsgEmojiLikeEvent.ts)更新当次话题反馈。一个笑脸足够收尾，不必补一句。操作人缺失时不归因给个人，撤回表情也不直接算反感。
- 只在被戳时考虑[回戳](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/onebot11/action/llbot/group/GroupPoke.ts)、接上次的梗或沉默。按人和群冷却，忽略己方账号，防止两个 Bot 互戳。把“别戳了”作为明确边界。

## 升级能否解决主动加好友

[LLBot v8.3.2](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.3.2/src/onebot11/action/types.ts)、[v9.0.13 动作清单](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v9.0.13/src/ntqq/onebot-actions.json)以及[官方市场](https://github.com/LuckyLilliaDev/LuckyLillia.Market/blob/b63d5bb1e23fb9df2a49888824fe36071dab6bdc/plugins.json#L89-L120)所列的 [OneBot 11 v1.3.0](https://github.com/linyuchen/lucky-lillia-plugin-onebot11/blob/40f8e1562944d0a1119202ef0229e82a09ef084c/src/protocol/action/types.ts) 与 [NTQQ v1.1.9](https://github.com/linyuchen/lucky-lillia-plugin-ntqq-protocol/blob/067d1655c642bddc8227212e516668dad2a16412/src/ntqqapi/api/friend.ts)均未发现主动发好友申请接口。v8.2.1 的 [Milky 好友 API](https://github.com/LuckyLilliaDev/LuckyLilliaBot/blob/v8.2.1/src/milky/api/friend.ts#L147-L154)也只提供申请查询和处理。暂无为此升级或换协议的依据。[NapCatQQ 公开仓库](https://github.com/NapNeko/NapCatQQ)核查时仅余结束说明，未据此判断其历史版本。
