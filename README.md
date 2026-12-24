<div align="center">

<a href="https://v2.nonebot.dev/store"><img src="https://raw.githubusercontent.com/fllesser/nonebot-plugin-template/refs/heads/resource/.docs/NoneBotPlugin.svg" width="280" alt="NoneBot Plugin"></a>

# ✨ nonebot-plugin-ai-groupmate ✨

[![License](https://img.shields.io/github/license/yaowan233/nonebot-plugin-ai-groupmate.svg)](./LICENSE)
[![PyPI](https://img.shields.io/pypi/v/nonebot-plugin-ai-groupmate.svg)](https://pypi.org/project/nonebot-plugin-ai-groupmate/)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](https://www.python.org/)
<br>
[![CI](https://github.com/yaowan233/nonebot-plugin-ai-groupmate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yaowan233/nonebot-plugin-ai-groupmate/actions/workflows/ci.yml)
[![uv](https://img.shields.io/badge/deps-uv-black?logo=uv)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/badge/lint-Ruff-black?logo=ruff)](https://github.com/astral-sh/ruff)

**会接梗、会斗图，也有自己爱好的 AI 群友。**

[💬 聊天实录](#聊天实录) · [💿 安装](#快速开始) · [⚙️ 配置](#常用配置) · [🎮 指令](./docs/usage.md#指令速查)

</div>

## 聊天实录

叫它一声「小可爱」，好感度涨了。让它请客，倒是先收到了群里那张猫猫图。

<p align="center">
  <a href="https://github.com/user-attachments/assets/68b8d563-7ad5-4d83-be4b-0a05f16df09a"><img src="https://github.com/user-attachments/assets/68b8d563-7ad5-4d83-be4b-0a05f16df09a" width="46%" alt="群友夸 Bot 小可爱，Bot 害羞地回应，亲密度上升"></a>
  &nbsp;
  <a href="https://github.com/user-attachments/assets/cbf95194-ac33-45e0-a83d-cb6639c204fb"><img src="https://github.com/user-attachments/assets/cbf95194-ac33-45e0-a83d-cb6639c204fb" width="31.5%" alt="群友让 Bot 请吃饭，它回了一张猫猫表情包"></a>
</p>

<details>
<summary>🐾 再看两段对话 · 连发表情包和回顾群聊</summary>

<p align="center">
  <a href="https://github.com/user-attachments/assets/6fbd036f-e7ec-4ced-9cd7-557976306553"><img src="https://github.com/user-attachments/assets/6fbd036f-e7ec-4ced-9cd7-557976306553" width="34%" alt="群友要几张哈气表情包，Bot 连发三张"></a>
  &nbsp;
  <a href="https://github.com/user-attachments/assets/b7e96bd0-8245-4da5-b28b-33e8aad5fc63"><img src="https://github.com/user-attachments/assets/b7e96bd0-8245-4da5-b28b-33e8aad5fc63" width="34%" alt="Bot 回顾群里之前聊过的话题"></a>
</p>

</details>

这些是早期版本的聊天截图，点击可看原图。按日期、成员或关键词找原话可以查本地记录，按意思检索旧话题和匹配表情包需要[配置 Qdrant](./docs/configuration.md#历史检索和表情包)。

## 🎉 在群里能玩什么

它会从群里常聊的话题里挑自己感兴趣的事，慢慢做成小作品。发现几位群友也有兴趣，就等个空档拿出来一起玩。大家怎么接话、有没有动手试，都会影响它下次怎么分享。暂时没人搭理，它也能自己接着捣鼓。

| 试试看 | 在群里这样说 |
| --- | --- |
| 🧠 记住称呼 | 「以后叫我小陈。」过几天再问「你还记得怎么叫我吗？」 |
| 🖼️ 看图和改图 | 引用一张照片问「招牌上写了什么？」开启绘图后再试「只把招牌底色换成蓝色。」 |
| 🤝 一起改文件 | 小陈上传报名表说「按小组排好」，小林接着说「每组再加一行小计，发我 Excel。」 |
| ⏰ 定时提醒 | 「20 分钟后提醒我去拿快递。」临时有事可以说「把刚才的提醒推迟半小时。」 |
| 📊 看群里的热词 | 发 `/词频 7` 看个人词云，或用 `/群词频 7` 看全群近七天都在聊什么。 |

更多玩法见[主动聊天与记忆](./docs/usage.md#主动聊天与记忆)、[定时任务](./docs/usage.md#定时任务)和[好友与跨群协作](./docs/usage.md#好友与跨群协作)。

## 快速开始

准备 **Python 3.10–3.13** 和一个已接入聊天平台的 NoneBot2 项目。在 Bot 项目根目录执行以下命令。

### 1. 安装插件

```bash
nb plugin install nonebot-plugin-ai-groupmate
```

<details>
<summary>用 uv 或 pip 安装</summary>

- uv 用户运行 `uv add nonebot-plugin-ai-groupmate`。
- pip 用户运行 `python -m pip install nonebot-plugin-ai-groupmate`。

在 `pyproject.toml` 现有的插件列表里追加模块名，保留其他插件。

```toml
[tool.nonebot]
plugins = ["nonebot_plugin_ai_groupmate"]
```

本文对应 `main` 分支。要试用尚未发布的功能，见[从源码安装与升级](./docs/configuration.md#安装与升级)。

</details>

已有 ORM 数据库可以沿用。新项目如需 SQLite，在 Bot 的 Python 环境中运行 `python -m pip install "nonebot-plugin-orm[sqlite]"`。

### 2. 起个名字，写一段人设

默认使用阿里云百炼。在 Bot 的 `.env` 中填入自己的 API Key，名字和性格可以自由改。

```dotenv
AI_GROUPMATE__LLM_API_KEY=替换为你的百炼密钥
AI_GROUPMATE__BOT_NAME=小雪
AI_GROUPMATE__PERSONALITY_SETTING="说话简短，喜欢摄影和猜谜，聊到感兴趣的事会接话。"
```

也可以[换用其他模型服务](./docs/configuration.md#模型与密钥)。聊天、记住称呼和定时提醒都无需 Qdrant。

### 3. 初始化数据库并启动

```bash
nb orm upgrade
nb run
```

在群里 **@ Bot** 说「你好」，或直接发私聊。升级插件后也要先执行 `nb orm upgrade`。

## 常用配置

在 `.env` 里给下表的配置名加上 `AI_GROUPMATE__` 前缀，修改后重启 Bot。例如，只想把随机接话的概率降到 1%，可以这样写。

```dotenv
AI_GROUPMATE__REPLY_PROBABILITY=0.01
```

| 功能 | 默认行为与调整方式 |
| --- | --- |
| 随机接话 | `reply_probability` 默认为 `0.03`。普通消息有 3% 的机会进入接话判断。设为 `0` 同时暂停该群的主动查看。 |
| 定时看群 | `proactive_observation_enabled` 默认开启。设为 `false` 关闭定时查看，保留随机接话。 |
| 自主选题 | `initiative_discovery_enabled` 默认开启。设为 `false` 暂停选题，保留已有想法。 |
| 自主联网 | `initiative_discovery_web_enabled` 默认关闭。开启前先[配置搜索服务](./docs/configuration.md#联网搜索和绘图)，后台探索会产生请求。 |
| 绘图改图 | `image_generation_enabled` 默认关闭。需要[绘图服务](./docs/configuration.md#联网搜索和绘图)和能看图的模型。 |

<details>
<summary>📈 模型额度、用量页和配置中心</summary>

公共主模型默认每群每天 50 次，私聊每人每天 10 次。群管理员可用 `/配置群API`，个人可在私聊用 `/配置个人API`，单独设置主模型。详见[独立模型和用量](./docs/configuration.md#独立模型和用量)。

要使用 `/ai-groupmate/usage/settings` 配置中心，先在启动环境设置 `AI_GROUPMATE__USAGE_WEBUI_TOKEN`。页面保存的配置优先于 `.env`。

</details>

> [!NOTE]
> 使用 FastAPI 时，`/ai-groupmate/usage` 统计页默认无需登录，请限制访问范围。
>
> 插件会记录聊天历史。同群共享工作区，文件最长保留 24 小时。空间不足时会提前清理最久没用的文件，包括群友上传的原件副本。重要文件请另存。[查看文件权限与使用方式](./docs/usage.md#图片和文件)

## 📚 详细文档

| 我想… | 从这里开始 |
| --- | --- |
| 管理和升级 Bot | [配置与升级](./docs/configuration.md) · [群聊行为](./docs/configuration.md#群聊行为) · [故障排查](./docs/configuration.md#故障排查) |
| 在群里使用 | [使用指南](./docs/usage.md) · [指令与权限](./docs/usage.md#指令速查) · [历史检索与表情包](./docs/configuration.md#历史检索和表情包) |
| 扩展功能 | [自定义工具](./docs/custom-agent-tools.md) · [网页、文件和代码执行](./docs/agent-web-files.md) · [自主行为的实现](./docs/agent-autonomy-plan.md) |
| 自己模拟聊天 | [使用 ChatGPT 订阅进行个人模拟](./docs/chatgpt-simulation.md) |
