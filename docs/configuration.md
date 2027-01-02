# 配置与升级

[快速开始](../README.md#快速开始) · [模型与密钥](#模型与密钥) · [用量](#独立模型和用量) · [群聊行为](#群聊行为) · [搜索与绘图](#联网搜索和绘图) · [向量检索](#历史检索和表情包) · [故障排查](#故障排查)

## 安装与升级

从下列方式中选一种，在 NoneBot2 项目根目录操作。本文对应仓库 `main` 分支，已发布版本的功能以对应的[版本标签](https://github.com/yaowan233/nonebot-plugin-ai-groupmate/tags)为准。

| 方式 | 安装命令 |
| --- | --- |
| nb-cli | `nb plugin install nonebot-plugin-ai-groupmate` |
| uv | `uv add nonebot-plugin-ai-groupmate` |
| uv 直接安装开发版 | `uv add "git+https://github.com/yaowan233/nonebot-plugin-ai-groupmate@main"` |
| pip | `python -m pip install nonebot-plugin-ai-groupmate` |

用包管理器手动安装时，将 **模块名** `nonebot_plugin_ai_groupmate` 追加到 `pyproject.toml` 现有的插件列表中，保留其他插件。

```toml
[tool.nonebot]
plugins = ["nonebot_plugin_ai_groupmate"]
```

插件依赖 NoneBot ORM。已有数据库沿用项目配置。没有默认数据库时，可以安装 `nonebot-plugin-orm[sqlite]`，例如 `uv add "nonebot-plugin-orm[sqlite]"`。使用 PostgreSQL 时请安装对应的异步驱动，配置项目的 `SQLALCHEMY_DATABASE_URL`。

首次启动前运行 `nb orm upgrade`。升级时先备份数据库和插件数据目录，更新依赖后再次执行迁移，再启动 Bot。uv 项目可用 `uv run nb orm upgrade` 和 `uv run nb run`。仍在用旧版向量集合的实例请先看[旧版向量数据](#旧版向量数据)。

## 模型与密钥

每个配置名加上 `AI_GROUPMATE__` 前缀写进 Bot 的 `.env`，中间是两个下划线。例如 `chat_model` 对应 `AI_GROUPMATE__CHAT_MODEL`。修改文件后重启 Bot。请把密钥留在运行环境中。

### 默认模型

使用百炼时，先配置 `AI_GROUPMATE__LLM_API_KEY`。主模型需要支持工具调用。以下是插件预设值，实际可用的模型名称取决于服务账号。

| 用途 | 配置名 | 预设值 |
| --- | --- | --- |
| 聊天、工具调用 | `chat_model` | `qwen3.7-plus` |
| 快速判断是否接话 | `flash_model` | `deepseek-flash` |
| 更新群档案 | `summary_model` | `qwen-flash` |
| 标注图片和表情包 | `tagging_model` | `qwen3-vl-plus` |
| 备用看图与绘图审核 | `vision_model` | 留空，优先用支持看图的主模型 |

### 更换服务

**群聊接话**默认使用 `gatekeeper_provider=flash`。给 DeepSeek 设置独立的 `AI_GROUPMATE__FLASH_API_KEY` 即可使用官方接口。也可以显式设置 `AI_GROUPMATE__FLASH_BASE_URL=https://api.deepseek.com`。如果通用接口已经是 DeepSeek，可沿用该接口的通用密钥。只有百炼通用密钥的旧配置继续使用百炼的 `qwen-flash`，不会将百炼密钥转给 DeepSeek。

指定其他 Flash 服务时请同时设置 `flash_model`、`flash_base_url` 和 `flash_api_key`。已显式选择 `decisions` 的实例继续走 GPT-6 Luna，切换时在设置页把「接话判断接口」改为 `flash`。

Flash 接话判断默认最多等 4 秒，超时后释放群聊的处理名额，迟到的结果不会触发回复。可以在配置中心调节「Flash 接话判断超时（秒）」，或设置 `AI_GROUPMATE__GATEKEEPER_TIMEOUT_SECONDS`，取值大于 0 且不超过 30。这个时限只用于接话判断及其连接测试，其他 Flash 任务和主模型沿用各自的时限。

接话判断不自动重试。连续两次超时、限流或临时服务故障后，所有使用该判断接口的群暂停请求 15 秒。随后只用一条新消息试探，成功便恢复。故障期间，明确点名并带内容的消息仍按原流程处理。只有未被其他群友打断、且没有转向别人的一对一追问可以继续交给主模型。单独 @、戳一戳或单独引用不会因故障自动得到回复。

**只换聊天模型**时，保留其他角色的通用配置，在下面填入同一家服务的地址、密钥和模型名。纯文本模型请把 `CHAT_MULTIMODAL` 改为 `false`。

```dotenv
AI_GROUPMATE__CHAT_API_FORMAT=openai
AI_GROUPMATE__CHAT_BASE_URL=https://example.com/v1
AI_GROUPMATE__CHAT_API_KEY=替换为该服务的密钥
AI_GROUPMATE__CHAT_MODEL=替换为支持工具调用的模型名
AI_GROUPMATE__CHAT_MULTIMODAL=true
```

**所有角色共用一个兼容服务**时，设置 `llm_base_url` 和 `llm_api_key`，并逐项核对上表中的模型名。每个角色可单独配置 `<角色>_api_key` 和 `<角色>_base_url`。留空时分别沿用通用密钥和地址。切换服务时请一起核对这两项，防止把密钥发给其他服务。

- **DeepSeek**　主模型使用 `openai` 格式和 `https://api.deepseek.com/v1`。思考强度用 `chat_reasoning_effort`，单次输出上限用 `chat_max_tokens`。按服务实际支持的参数填写。
- **Anthropic 和 Vertex AI**　将对应的 `chat_api_format`、`vision_api_format` 或 `tagging_api_format` 设为 `anthropic` 或 `vertex`。Vertex 按 `vertex_credentials_path`、`vertex_api_key`、应用默认凭据的顺序选择认证，可另设 `vertex_project` 和 `vertex_location`。
- **百炼内置工具**　`chat_responses_builtin_tools` 默认留空。使用支持的百炼地址时可设置 JSON 数组，例如 `["web_search","web_extractor"]`。可用工具和费用由服务商决定。
- **ChatGPT 订阅**　仅用于全部消息由自己生成的个人模拟实例。登录、验证、退出见[个人模拟指南](./chatgpt-simulation.md)。

## 独立模型和用量

FastAPI 驱动下默认注册以下页面。修改 `usage_webui_path` 可替换路径前缀，设置 `usage_webui_enabled=false` 可关闭整个页面和对应接口。

| 默认路径 | 访问方式 |
| --- | --- |
| `/ai-groupmate/usage`、`/ai-groupmate/usage/api` | 用量页和 JSON 接口默认不需要登录。请在反向代理或网络层限制访问。 |
| `/ai-groupmate/usage/settings` | 配置中心。先在启动环境设置非空的 `AI_GROUPMATE__USAGE_WEBUI_TOKEN`，重启后登录。 |

配置中心保存的值写入数据库，优先级高于环境变量。要恢复文件里的值，先在页面撤销对应覆盖项。网页保存的大部分设置立即生效，向量检索相关项按页面提示重启。WebUI、中转和跨群联动设置由启动环境提供。

公共主模型每天按 Bot 本地时间零点重置额度。`global_model_daily_group_limit` 默认每群 50 次，`global_model_daily_private_user_limit` 默认每人私聊 10 次。数值设为 `0` 表示不限额。对应的 `_enabled` 开关关闭后不再统计该额度。后台探索和工具服务也可能产生费用，回复次数不能代表账单总额。

群主、管理员或超级用户可用 `/配置群API`，个人可在私聊用 `/配置个人API`。配置成功后，该群或私聊使用独立主模型，不再占用相应的公共主模型额度。辅助模型仍可使用全局配置。详见[指令与权限](./usage.md#指令速查)。

自助配置默认使用 `https://mayumi.xyz` 中转。可用 `group_api_relay_url` 更换服务，用 `group_api_allowed_provider_hosts` 限制可选模型域名。自建服务按需填写 `group_api_relay_registration_token`。本地加密密钥未指定时在插件数据目录自动生成，迁移实例时请一并备份。[中转流程和部署参数](./group-model-api-relay.md)

## 群聊行为

| 目标 | 设置 |
| --- | --- |
| 调整称呼和性格 | `bot_name` 设置名字，`personality_setting` 设置表达习惯和兴趣。群聊、私聊共用，不要填入秘密。 |
| 降低插话频率 | `reply_probability` 默认 `0.03`。有效值为 `0` 时也会暂停该群的自主查看。群级配置可覆盖全局概率。 |
| 关闭定时巡群 | `proactive_observation_enabled=false` |
| 停用群聊便签和插话反馈 | `initiative_enabled=false`。便签本身不会触发后台任务。 |
| 排除其他自动账号 | `initiative_bot_ids` 写为字符串数组，例如 `["10001","10002"]`。这些账号不计入接话反馈。 |
| 全群连续对话 | `continuous_conversation_minutes` 默认 `5` 分钟。有人明确呼叫 Bot 后，同群其他人也能直接接话。判断模型结合群聊上下文决定是否回复，跳过的闲聊不会续期。活跃群的判断调用量可能增加。设为 `0` 同时关闭个人问答跟进。 |
| 个人问答跟进 | `conversation_thread_minutes` 默认 `30` 分钟。Bot 确认发出文字后，参与问答的群友在全群窗口结束后仍能继续追问。设为 `0` 只保留全群窗口。 |
| 合并连续短消息 | `group_message_debounce_seconds` 调整等待时间，`group_message_debounce_max_seconds` 限制最长等待。 |
| 调整表达学习 | `group_style_learning_enabled` 和 `group_jargon_learning_enabled` 分别控制群表达和黑话学习。 |
| 限制自动联系或设置联动群 | 见[好友与跨群协作](./usage.md#好友与跨群协作)。 |

**接话判断**　跟进期间，Flash 可以选择接话、记下补充、静默准备或跳过。仅记下补充时不调用主模型。静默准备只允许更新双方约定的下一步，不能发消息或调用其他工具。单独 @ 或仅引用时会检查当前参与者、约定和未完成的请求。真正发出预备内容前还会核对账号、群、成员和本轮状态。

进程内保留最近四轮问答的短摘录。每个账号、群和参与者最多暂存六条补充消息的记录编号，最长 30 分钟。再次使用时从当前群的消息历史读取。判断请求从最近 12 条以内开始追加，最多 32 条，过长时分段缩短。Flash 把处理状态、约定和当前发言者等变化信息放在历史之后。模型服务返回缓存用量时，可在 `Gatekeeper Token` 日志中查看。

## 联网搜索和绘图

**网页搜索**　群聊查资料默认使用 OpenAI [Responses API 的网页搜索](https://developers.openai.com/api/docs/guides/tools-web-search)，工具为 `web_search`，模型为 `gpt-6.3-astra`。只向官方接口传入查询及筛选条件，从网页引用中提取最多三条带来源的摘要。日期范围由搜索模型参考，域名还会在本地复核。

```dotenv
AI_GROUPMATE__WEB_SEARCH_PROVIDER=openai
AI_GROUPMATE__OPENAI_SEARCH_MODEL=gpt-6.3-astra
AI_GROUPMATE__OPENAI_SEARCH_API_KEY=替换为有该模型权限的OpenAI密钥
```

网页搜索使用单独的 API 密钥，会产生 API 费用。Sound 和 ChatGPT 登录状态不用于搜索。已有实例显式指定的服务继续生效。若此前只填了 Tavily 密钥，升级后要继续用它，请明确设置 `web_search_provider=tavily`。也可选择 `deepseek` 并配置 `deepseek_search_api_key`。

**找现成图片**　图片检索独立于 `web_search_provider`。配置了 `openai_search_api_key` 就优先使用同一搜索模型的 [图片结果](https://developers.openai.com/api/docs/guides/tools-web-search#image-search-results)。另配 `tavily_api_key` 可在 GPT 未配置、服务不可用或没有可用图片时按关键词继续查找。

| 想做的事 | Bot 怎么找 |
| --- | --- |
| 描述一张想看的图 | 一次最多取 5 个候选，每次预览 1～2 张。下载或解码失败时自动从同批补图，按实际预览的编号和来源发送。 |
| 拿指定图片找风格、主体或构图相近的图 | 将本会话选中的单张参考图和公开检索词传给 OpenAI。可指定当前消息、引用或历史消息里的第几张。Tavily 只收到关键词。 |
| 找原图、画师或出处 | 优先使用配置好的 SerpApi Google Lens，未配置时可使用 Google Web Detection。再按需查网页核实。候选图所在页面和相似画面都不能证明首发出处。 |

**自主浏览与分享**　默认关闭。配置中心 → 基础行为可热切换。使用已配置的 Flash 判断模型和网页搜索服务，可能产生额外费用。首次可用以下配置只观察结果。

```dotenv
AI_GROUPMATE__EXPLORATION_MODE=preview
AI_GROUPMATE__EXPLORATION_DAILY_SESSIONS=4
AI_GROUPMATE__EXPLORATION_DAILY_MEDIA=2
AI_GROUPMATE__EXPLORATION_MAX_SOURCES=12
AI_GROUPMATE__EXPLORATION_DAILY_SHARES=2
```

| 配置 | 行为 |
| --- | --- |
| `exploration_mode` | `off` 关闭，`preview` 浏览并预演时机，`share` 允许在合适的群里开场。 |
| `exploration_daily_sessions` | 每账号每天最多浏览轮数，1 到 24，默认 4。 |
| `exploration_daily_media` | 每账号每天成功查看媒体的次数上限，0 到 24，默认 2。每轮最多查看一次，失败不扣每日额度。设为 0 时只读文字。 |
| `exploration_max_sources` | 每账号的关注上限，1 到 48，默认 12。调低后保留原有关注，满额后暂停新增。 |
| `exploration_daily_shares` | 每账号每天最多主动分享次数，1 到 8，默认 2。额度按 UTC 日重置。 |
| `exploration_profile` | 可选，最多 500 字。只填可用于公开搜索的兴趣偏好，勿填群聊原文或隐私。 |

浏览需开启 `initiative_enabled`。评估和开场还需要 `proactive_observation_enabled`、本群结构化消息及正数回复概率。管理员登录配置中心后，点击「浏览手记」查看活动。旧版定时研究和作品推送保持移除，旧项目和公开笔记无需迁移。详见[自主行为说明](./agent-autonomy-plan.md)。

`preview` 和 `share` 都允许主模型在与群友聊天时记下自己想看的东西。回复确认送达后才保存，选题复用本轮聊天调用。后台不再按时回看群聊找题，只接收核对过的公开对象和具体侧面。没有待看兴趣或订阅更新时等待。可在「浏览手记 → 聊天时想看的东西」查看待看条目。将某群回复概率设为 0，暂停该群的兴趣记录和取用。

自主搜图只用公开关键词，不取群聊里的参考图。搜图与网页搜索共用每轮两次的预算。Bot 可以按喜好给备选图排序，每轮最多下载 5 张候选，只把优先级最高的可用图交给模型辨认。手记记录实际打开的来源，区分检索图片、网页配图和网页正文。设为 `exploration_daily_media=0` 会一起关闭自主搜图和媒体查看。

聊天搜图和自主搜图都最多并行加载两张。连接超时为 4 秒，连续 7 秒没有读到数据会尝试换图，整批下载和解码最多等待 23 秒。日志中的 `[ImageDownload]` 记录域名、候选顺序、阶段、HTTP 状态和耗时，省略完整链接、查询参数和图片内容。

查看配图、视频抽帧或语音片段会把选中的素材发送给配置的主模型，图片和抽帧还可使用备用视觉模型。预演模式也可能产生费用。字幕无需额外的多模态模型。普通网页视频和语音需要运行环境提供 `ffmpeg` 和相应的模型能力。缺少时仍可读文字、字幕、配图和公开预览帧。

**可选的自建 RSSHub**　默认直连读取公开信息。B 站或微博有时会限制访问。已有可信 RSSHub 服务时，可在 Bot 环境变量里指定服务根地址并重启。例如，同一 Docker 网络中的服务名为 `rsshub`、端口为 `1200` 时，可以填写

```dotenv
AI_GROUPMATE__EXPLORATION_RSSHUB_URL=http://rsshub:1200
```

此项只从运行环境读取。配置后，B 站[投稿](https://github.com/DIYgod/RSSHub/blob/master/lib/routes/bilibili/video.ts)、[动态](https://github.com/DIYgod/RSSHub/blob/master/lib/routes/bilibili/dynamic.ts)及[微博用户](https://github.com/DIYgod/RSSHub/blob/master/lib/routes/weibo/user.ts)三个列表使用 RSSHub。只接受 HTTP(S) 根地址，不带凭据、路径或查询参数。请求路径由程序根据固定路由和数字账号组成，禁止重定向。视频详情仍通过 B 站读取。插件不会安装 RSSHub、向它转交用户 Cookie 或自动切换公共实例。各路由能否返回内容取决于实例和上游服务。

**绘图与改图**　需要开启文件工具和支持 Images API 的服务。使用独立服务时填写以下配置，地址应使用 HTTPS。

```dotenv
AI_GROUPMATE__AGENT_FILE_TOOLS_ENABLED=true
AI_GROUPMATE__IMAGE_GENERATION_ENABLED=true
AI_GROUPMATE__IMAGE_GENERATION_BASE_URL=https://example.com/v1
AI_GROUPMATE__IMAGE_GENERATION_API_KEY=替换为绘图密钥
AI_GROUPMATE__IMAGE_GENERATION_MODEL=替换为服务支持的绘图模型名
```

绘图前后都会检查画面。优先用能看图的会话主模型，纯文本主模型需配置 `vision_model` 和相应凭据。未通过审核或检查不可用时停止。绘图服务已生成的结果可能已计费，保存失败不会自动重画。

**其他工具**　反向搜图可配置 `serpapi_api_key` 或启用 `google_web_detection_enabled` 并提供 Google 凭据。语音回复使用 `deepseek_tts_enabled` 和 `deepseek_tts_api_key`。代码执行默认关闭，配置前请阅读[执行方式和隔离范围](./agent-web-files.md#可选的通用执行环境)。

## 历史检索和表情包

只有需要向量检索或表情包向量库时才配置 Qdrant。使用支持集合元数据的 Qdrant 版本，填写可访问的服务地址。插件会将相关材料交给所配置的向量化服务，首次启用时可能后台处理历史记录。

```dotenv
AI_GROUPMATE__QDRANT_URI=http://127.0.0.1:6333
AI_GROUPMATE__EMBEDDING_BASE_URL=https://example.com/v1
AI_GROUPMATE__EMBEDDING_API_KEY=替换为向量服务密钥
AI_GROUPMATE__EMBEDDING_MODEL=BAAI/bge-m3
AI_GROUPMATE__MEME_EMBEDDING_MODE=text
```

Qdrant 需要认证时再填 `qdrant_api_key`。`embedding_dimension` 留空时按模型默认维度请求。重排可另配 `rerank_api_url` 和 `rerank_api_key`。改变模型或向量维度前要准备重建相关集合，插件会校验配置，避免混用不兼容的向量。

- `text` 根据表情包文字描述检索。`multimodal` 同时索引原图和描述，需要 `qwen_token`。未设置时自动退回 `text`。
- `media_vectorize_min_references`、`media_vectorize_batch_size` 和 `media_vectorize_concurrency` 分别调整入库门槛、批量和并发。

### 旧版向量数据

若旧实例使用多模态的 `media_collection`，升级前要保留集合和原图。仍需重建时，可在备份副本上用 [v2.1.9](https://github.com/yaowan233/nonebot-plugin-ai-groupmate/tree/v2.1.9) 的旧表情包重建流程，确认日志中“待重建旧表情包”为 0、`media_collection_v3` 有数据且检索正常后再升级。缺失的原图无法从旧向量还原。始终使用 `text` 的实例继续使用 `media_collection_text`。

聊天向量使用 `chat_collection_v2`。升级后插件会从 SQL 历史记录后台重建索引。确认回填完成并验证检索之前，请保留旧集合和原始数据。

## 故障排查

| 现象 | 先检查 |
| --- | --- |
| `nb orm upgrade` 找不到默认数据库 | 当前 Python 环境是否安装了对应驱动，命令是否在 Bot 项目目录执行。 |
| 能加载插件，聊天却报模型不存在 | 核对报错角色的模型名、服务地址和密钥。只换主模型不会改变快速判断、摘要和标注模型。 |
| 改了 `.env` 仍用旧值 | 查看配置中心的覆盖项，再检查是否启用了群级或私聊独立模型。 |
| 绘图提示工作区已满 | 近期使用和排队任务的文件受保护。查看可清理文件，或调整 `agent_workspace_group_files`、`agent_workspace_group_mib` 和 `agent_workspace_total_mib`。 |
| 响应慢或经常超时 | 先在用量页看模型和工具耗时，再检查 `agent_timeout_seconds`、`agent_llm_timeout_seconds`、`agent_tool_timeout_seconds` 和 `agent_max_concurrency`。 |

完整字段、类型和默认值见 [ScopedConfig](../src/nonebot_plugin_ai_groupmate/config.py)，配置中心的分组和说明见 [settings_ui.py](../src/nonebot_plugin_ai_groupmate/settings_ui.py)。
