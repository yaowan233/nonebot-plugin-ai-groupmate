# 用 ChatGPT 订阅运行个人模拟

仅用于你独自控制、输入全部由你自己生成的实例。开关作用于整个进程，所有模拟的群号和用户 ID 都会触发同一份订阅。接入真实群友前，先关闭此模式并重启。根据 [Sign in with ChatGPT 条款第 3.1 节](https://openai.com/policies/sign-in-with-chatgpt-terms/)，其他用户的活动不能触发你个人订阅的请求。

## 在运行 Bot 的本机登录

在仓库根目录以 Bot 的系统用户运行以下命令。已有虚拟环境也可以用它的 Python 代替 `uv run python`。

```powershell
uv run python src/nonebot_plugin_ai_groupmate/chatgpt_auth.py login
uv run python src/nonebot_plugin_ai_groupmate/chatgpt_auth.py models
```

在浏览器中选择账号和工作区，确认允许 AI Groupmate 使用套餐额度。登录回调仅监听本机 `127.0.0.1:1455`，四分钟后超时。端口冲突时可以加 `--port 0` 自动选择。没有桌面时可用 `login --manual`，在你自己控制的终端查看临时链接，确保浏览器的回环地址能到达同一监听器。不要把链接、回调地址或凭据发到聊天中。

授权保存在运行用户的 `~/.config/ai-groupmate/chatgpt`，其中包含续期凭据。可在登录前用进程环境变量 `GROUPMATE_CHATGPT_HOME` 指定独立、私有、持久化目录。登录工具和 Bot 必须使用相同目录。Linux 目录权限为 `0700`，Windows 上仅给运行用户访问权限。不要把凭据目录放进仓库、共享盘、文件工具目录或日志备份。命令 `status` 仅检查本机授权文件是否存在，`models` 会用授权请求模型列表。

## 先回放一条消息

将下面的模型名换成 `models` 列表中当前账号可用的标识。去掉 `--dry-run` 才会实际消耗套餐额度。工具由测试数据模拟，不会给 QQ 发送消息。

```powershell
$model = 'gpt-6.3-astra'
uv run python -m evals.runner --api-format chatgpt --model $model --reasoning-effort low --case conversation_001 --dry-run
uv run python -m evals.runner --api-format chatgpt --model $model --reasoning-effort low --case conversation_001
```

## 开启和关闭

在个人模拟实例的 NoneBot `.env` 文件中加入以下两行，再按原方式重启 Bot。独立回放无需此开关。

```dotenv
GROUPMATE_CHATGPT_SIMULATION_MODEL=gpt-6.3-astra
GROUPMATE_CHATGPT_REASONING_EFFORT=low
```

也可以只为启动 Bot 的终端设置环境变量。进程环境变量优先于 `.env`。不要把它们设成系统全局变量。

```powershell
$env:GROUPMATE_CHATGPT_SIMULATION_MODEL = $model
$env:GROUPMATE_CHATGPT_REASONING_EFFORT = 'low'
```

开启后，群聊和私聊的主回复优先使用 ChatGPT，覆盖原有的公共、群和私聊主模型选择，不消耗插件的公共模型每日次数。保留历史、记忆和本地工具。发言判断、独立视觉模型、图片生成和向量检索仍按原配置运行，可能产生独立费用。授权失败、超时或额度不足时主回复不会切到其他付费模型。订阅用量以 ChatGPT 用量页面为准。

定时任务和后台主动观察默认沿用原配置。如需让个人模拟实例的全局主模型也使用同一份订阅，在上述设置的基础上将 `ai_groupmate__chat_api_format` 设为 `chatgpt`。若已在管理页覆盖接口格式，请同步修改管理页配置。此设置会影响群内用语的提取与复核、跨群任务协调，以及没有独立模型配置的会话的定时任务和后台主动观察。这些任务也会消耗订阅额度。若生图原本复用主模型的 API 密钥，请先为生图单独配置地址和密钥。

定时任务和后台主动观察优先使用该群或私聊的独立配置。本机设置的 `api_format=chatgpt` 会使用订阅，其他独立配置仍使用各自的 API。群内自助配置不能选择本机订阅。订阅的模型和推理强度取自上述环境变量，无需在模型配置里填写授权凭据。关闭模拟模式前，请先将使用订阅的全局和独立配置恢复为常规 API，或停用相关独立配置，否则相关任务将无法调用主模型。

关闭时从 `.env` 和启动环境中移除这两个变量并重启 Bot，原有模型配置会重新生效。若要断开账号，停止模拟实例后再退出。

```powershell
Remove-Item Env:GROUPMATE_CHATGPT_SIMULATION_MODEL -ErrorAction SilentlyContinue
Remove-Item Env:GROUPMATE_CHATGPT_REASONING_EFFORT -ErrorAction SilentlyContinue
uv run python src/nonebot_plugin_ai_groupmate/chatgpt_auth.py logout
```

如果无法确认远程撤销，请在 ChatGPT 设置中断开连接。详见 [官方授权流程](https://developers.openai.com/siwc/token-sharing-open-source/sign-in) 和 [Responses API 限制](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)。

## 独立模拟聊天

选择 `gpt-6.3-astra` 时，此插件默认使用 `low`。指定其他模型且未设置推理强度时使用模型自身的默认值。

在设置了上述环境变量的个人模拟环境运行 `uv run python -m evals.personal_chat`。直接输入一行文字，或每行传一个 JSON 对象切换模拟角色。

```jsonl
{"scene":"group","session":"demo","sender":"阿杰","text":"本轮的数字是 27"}
{"scene":"group","session":"demo","sender":"小雨","text":"刚才的数字加 15 是多少？"}
{"scene":"private","session":"demo","sender":"小雨","text":"你好"}
```

独立入口使用 Bot 的聊天图、角色提示、回复和计算器工具，不连接 QQ。群聊按会话共享上下文，私聊另外按发送者隔离。每个会话仅在当前进程内保留最近 40 条消息。结束进程即清空。
