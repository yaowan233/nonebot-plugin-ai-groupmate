# nonebot-plugin-ai-groupmate

[![CI](https://github.com/yaowan233/nonebot-plugin-ai-groupmate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yaowan233/nonebot-plugin-ai-groupmate/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/nonebot-plugin-ai-groupmate.svg)](https://pypi.org/project/nonebot-plugin-ai-groupmate/)
[![Python](https://img.shields.io/pypi/pyversions/nonebot-plugin-ai-groupmate.svg)](https://pypi.org/project/nonebot-plugin-ai-groupmate/)
[MIT](./LICENSE)

给 NoneBot2 加一位 AI 群友。它能接着群里的话题聊、看懂引用的图片、记住约定，也会挑合适的空档分享自己最近做的小作品。

## 快速开始

需要 **Python 3.10–3.13** 和一个已接入聊天平台的 NoneBot2 项目。以下命令在 Bot 项目根目录执行。

### 1. 安装插件

```bash
nb plugin install nonebot-plugin-ai-groupmate
```

已有 ORM 数据库可以沿用。新项目如需 SQLite，请在 Bot 的 Python 环境里安装驱动。使用 uv 或从源码安装见[其他安装方式](./docs/configuration.md#安装与升级)。

```bash
python -m pip install "nonebot-plugin-orm[sqlite]"
```

### 2. 配置模型

默认使用阿里云百炼。在 Bot 的 `.env` 中填入自己的 API Key。名称和人设可自行修改。

```dotenv
AI_GROUPMATE__LLM_API_KEY=替换为你的百炼密钥
AI_GROUPMATE__BOT_NAME=小雪
AI_GROUPMATE__PERSONALITY_SETTING="说话简短，喜欢摄影和猜谜，聊到感兴趣的事会接话。"
```

使用其他服务时，请先看[如何切换模型](./docs/configuration.md#模型与密钥)。聊天、记住称呼和定时提醒都无需 Qdrant。

### 3. 初始化数据库并启动

```bash
nb orm upgrade
nb run
```

在群里 **@ Bot** 说「你好」，或直接发私聊。升级插件后也要先执行 `nb orm upgrade`。

## 可以这样用

| 想做什么 | 用法示例 |
| --- | --- |
| 记住称呼 | 以后叫我小陈。 |
| 安排提醒 | 20 分钟后提醒我去拿快递。 |
| 看图 | 引用一张图片，问「这张图里的字是什么意思？」 |
| 一起改文件 | 上传表格后说「按部门汇总金额，发我 Excel」。同群其他人可以接着改。 |
| 生成词云 | `/词频 7` 看个人词云，`/群词频 7` 看全群词云。 |

## 上线前看这三项

- **主动聊天**　普通群消息默认有 3% 的概率进入接话判断。设置 `AI_GROUPMATE__REPLY_PROBABILITY=0` 可关闭随机接话和主动巡群。自主联网探索、绘图和代码执行默认关闭。
- **模型用量**　公共主模型默认每群每天 50 次、私聊每人每天 10 次。使用 FastAPI 时可在 `/ai-groupmate/usage` 查看用量。统计页默认无需登录，请限制访问范围。
- **数据保存**　插件会记录聊天历史。群内工作区共享，文件最长保留 24 小时，空间不足时会提前回收最久没用的文件，包括上传原件。重要文件请另存。

## 详细文档

| 需要了解 | 入口 |
| --- | --- |
| 管理 Bot | [配置、用量与升级](./docs/configuration.md) · [常用指令和权限](./docs/usage.md#指令速查) |
| 调整群聊体验 | [主动参与和记忆](./docs/usage.md#主动聊天与记忆) · [定时任务](./docs/usage.md#定时任务) · [好友与跨群协作](./docs/usage.md#好友与跨群协作) |
| 开启可选功能 | [联网搜索和绘图](./docs/configuration.md#联网搜索和绘图) · [历史检索和表情包](./docs/configuration.md#历史检索和表情包) · [网页、文件和代码执行](./docs/agent-web-files.md) |
| 扩展与测试 | [自定义工具](./docs/custom-agent-tools.md) · [个人模拟](./docs/chatgpt-simulation.md) · [自主行为的实现](./docs/agent-autonomy-plan.md) |
