import json
from html import escape
from typing import Any

from .config import ScopedConfig
from .runtime_config import (
    SECRET_FIELDS,
    CONFIGURABLE_FIELDS,
    RESTART_REQUIRED_FIELDS,
)

SETTING_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "基础行为",
        "Bot 名称、回复策略和人格设定，保存后立即生效。",
        (
            "bot_name",
            "reply_probability",
            "proactive_observation_enabled",
            "initiative_enabled",
            "exploration_mode",
            "exploration_daily_sessions",
            "exploration_daily_media",
            "exploration_max_sources",
            "exploration_daily_shares",
            "exploration_profile",
            "initiative_bot_ids",
            "agent_event_decisions_enabled",
            "cross_group_proactive_enabled",
            "global_model_daily_group_limit_enabled",
            "global_model_daily_group_limit",
            "global_model_daily_private_user_limit_enabled",
            "global_model_daily_private_user_limit",
            "repeat_probability",
            "proactive_reaction_probability",
            "proactive_meme_probability",
            "proactive_private_message",
            "cross_group_message",
            "proactive_friend_request",
            "native_friend_request_enabled",
            "continuous_conversation_minutes",
            "conversation_thread_minutes",
            "group_style_learning_enabled",
            "group_jargon_learning_enabled",
            "meme_visual_selection_enabled",
            "group_message_debounce_seconds",
            "group_message_debounce_max_seconds",
            "personality_setting",
        ),
    ),
    (
        "Agent 运行",
        "控制单轮运行时间、调用次数和工具结果大小，保存后立即生效。",
        (
            "agent_timeout_seconds",
            "agent_llm_timeout_seconds",
            "agent_tool_timeout_seconds",
            "agent_max_concurrency",
            "agent_max_concurrency_per_group",
            "agent_max_parallel_tools",
            "background_image_max_concurrency",
            "background_image_max_pending",
            "maintenance_max_concurrency",
            "group_memory_update_timeout_seconds",
            "agent_max_llm_calls",
            "agent_max_total_tokens",
            "agent_tool_result_max_chars",
            "agent_file_tools_enabled",
            "agent_workspace_group_files",
            "agent_workspace_group_mib",
            "agent_workspace_total_mib",
            "agent_execution_backend",
            "agent_execution_sandbox_windows_runner",
            "agent_execution_image",
            "agent_execution_url",
            "agent_execution_token",
            "agent_execution_timeout_seconds",
            "chat_explicit_prompt_cache",
        ),
    ),
    (
        "通用模型",
        "各模型未填写专用地址或密钥时，会回退使用这里的配置。",
        ("llm_api_key", "llm_base_url"),
    ),
    (
        "主聊天模型",
        "负责 Agent 推理、工具调用和最终回复。千问官方工具只支持百炼 OpenAI 兼容地址，并会自动切换到 Responses API。",
        (
            "chat_model",
            "chat_api_key",
            "chat_base_url",
            "chat_temperature",
            "chat_reasoning_effort",
            "chat_max_tokens",
            "chat_api_format",
            "chat_multimodal",
            "chat_responses_builtin_tools",
            "chat_responses_enable_thinking",
        ),
    ),
    (
        "DeepSeek 语音",
        "按需合成语音；密钥留空时复用 DeepSeek 配置。",
        ("deepseek_tts_enabled", "deepseek_tts_api_key", "deepseek_tts_voice"),
    ),
    (
        "GPT 绘图",
        "创作或修改图片，生成后通过文件工具发图。专用密钥留空时复用全局 OpenAI 兼容主模型配置；填写专用密钥但未填地址时使用 OpenAI 官方地址。",
        (
            "image_generation_enabled",
            "image_generation_model",
            "image_generation_api_key",
            "image_generation_base_url",
            "image_generation_quality",
            "image_generation_timeout_seconds",
            "image_generation_background_groups",
            "image_generation_background_private",
            "message_refactor_pilot_groups",
            "message_refactor_pilot_private",
        ),
    ),
    (
        "Google Vertex AI",
        "chat/tagging/vision 选择 Vertex 时共用；API Key 使用无需项目 ID 的 Express Mode，服务账号或 ADC 使用标准模式。",
        (
            "vertex_project",
            "vertex_location",
            "vertex_api_key",
            "vertex_credentials_path",
        ),
    ),
    (
        "SerpApi 以图搜图",
        "配置密钥后优先使用 Google Lens 查找角色和图源线索；原图会压缩后上传，缓存命中不联网。月限额是本地请求次数上限，并非账户剩余额度。",
        (
            "serpapi_api_key",
            "serpapi_monthly_limit",
            "serpapi_cache_days",
            "serpapi_timeout_seconds",
            "serpapi_max_results",
        ),
    ),
    (
        "Google 反向搜图",
        "未配置 SerpApi 时使用此服务查找图片来源线索；泛化标签不代表角色身份，缓存命中不消耗月额度。",
        (
            "google_web_detection_enabled",
            "google_web_detection_credentials_path",
            "google_web_detection_project_id",
            "google_web_detection_monthly_limit",
            "google_web_detection_cache_days",
            "google_web_detection_timeout_seconds",
            "google_web_detection_max_results",
        ),
    ),
    (
        "快速决策模型",
        "用于 Gatekeeper 判断消息是否值得回复。",
        (
            "gatekeeper_provider",
            "gatekeeper_timeout_seconds",
            "decisions_api_key",
            "flash_model",
            "flash_api_key",
            "flash_base_url",
            "flash_temperature",
            "flash_max_tokens",
        ),
    ),
    (
        "群摘要模型",
        "用于更新群体认知档案。",
        (
            "summary_model",
            "summary_api_key",
            "summary_base_url",
            "summary_temperature",
            "summary_max_tokens",
        ),
    ),
    (
        "图片标注模型",
        "负责识别和描述收到的图片、表情包。",
        (
            "tagging_model",
            "tagging_api_key",
            "tagging_base_url",
            "tagging_temperature",
            "tagging_api_format",
        ),
    ),
    (
        "图片回读模型",
        "主聊天模型不支持图片时，用于把图片转换为文本摘要。",
        (
            "vision_model",
            "vision_api_key",
            "vision_base_url",
            "vision_temperature",
            "vision_api_format",
            "vision_input_cost_per_million",
            "vision_output_cost_per_million",
        ),
    ),
    (
        "搜索与向量库",
        "联网搜索立即生效；Qdrant 服务端须为 1.16 或更高版本；Qdrant、Embedding 与 Rerank 连接配置重启后生效；注意：修改 Embedding 模型或者维度后需要人工重建向量。",
        (
            "tavily_api_key",
            "web_search_provider",
            "deepseek_search_api_key",
            "openai_search_api_key",
            "openai_search_model",
            "qdrant_uri",
            "qdrant_api_key",
            "embedding_api_key",
            "embedding_base_url",
            "embedding_model",
            "embedding_dimension",
            "meme_embedding_mode",
            "rerank_api_url",
            "rerank_api_key",
            "media_vectorize_min_references",
            "media_vectorize_batch_size",
            "media_vectorize_concurrency",
        ),
    ),
    (
        "费用统计",
        "每百万 Token 的价格，仅影响 WebUI 费用估算。",
        (
            "chat_input_cost_per_million",
            "chat_output_cost_per_million",
            "chat_cached_input_cost_per_million",
            "chat_explicit_cached_input_cost_per_million",
            "chat_cache_creation_input_cost_per_million",
            "chat_long_context_threshold_tokens",
            "chat_long_input_cost_per_million",
            "chat_long_output_cost_per_million",
            "chat_long_cached_input_cost_per_million",
            "chat_long_explicit_cached_input_cost_per_million",
            "chat_long_cache_creation_input_cost_per_million",
        ),
    ),
    (
        "兼容旧配置",
        "仅为旧版配置保留；新部署优先使用通用模型配置。",
        ("base_model", "qwen_token"),
    ),
)

_DIRECT_LABELS = {
    "gatekeeper_provider": "接话判断接口",
    "gatekeeper_timeout_seconds": "Flash 接话判断超时（秒）",
    "decisions_api_key": "Decisions API Key",
    "bot_name": "Bot 名称",
    "reply_probability": "主动接话抽样概率（0 关闭）",
    "proactive_observation_enabled": "偶尔主动查看群聊",
    "initiative_enabled": "聊天时参考本群便签和接话反馈",
    "exploration_mode": "自主浏览与分享",
    "exploration_daily_sessions": "每账号每天最多浏览轮数",
    "exploration_daily_media": "每天最多深入查看媒体次数",
    "exploration_max_sources": "每账号最多关注的来源数",
    "exploration_daily_shares": "每账号每天最多主动分享次数",
    "exploration_profile": "可公开的个人偏好（选填）",
    "initiative_bot_ids": "不计入接话反馈的自动账号",
    "agent_event_decisions_enabled": "允许 Agent 自主处理外部事件（含未邀约的好友申请）",
    "cross_group_proactive_enabled": "旧版跨群话题主动推送（已停用）",
    "global_model_daily_group_limit_enabled": "启用每群每日公共模型额度",
    "global_model_daily_group_limit": "每群每日公共模型额度（0 为不限）",
    "global_model_daily_private_user_limit_enabled": "启用每人每日私聊公共模型额度",
    "global_model_daily_private_user_limit": "每人每日私聊公共模型额度（0 为不限）",
    "repeat_probability": "加入复读概率",
    "proactive_reaction_probability": "主动消息表情回应概率",
    "proactive_meme_probability": "主动表情包采样概率",
    "cross_group_message": "允许私聊向共同群回传",
    "proactive_friend_request": "允许好友邀约和好友申请处理",
    "native_friend_request_enabled": "协议已支持主动发送好友申请（add_friend）",
    "proactive_private_message": "允许主动私聊",
    "continuous_conversation_minutes": "全群连续对话窗口（分钟）",
    "conversation_thread_minutes": "个人问答跟进窗口（分钟）",
    "group_style_learning_enabled": "学习并按语境选择群表达",
    "group_jargon_learning_enabled": "学习并理解本群黑话",
    "meme_visual_selection_enabled": "根据候选原图选择表情包",
    "group_message_debounce_seconds": "连续消息收集等待（秒，0 关闭）",
    "group_message_debounce_max_seconds": "连续消息最长收集等待（秒）",
    "personality_setting": "人格设定",
    "agent_timeout_seconds": "Agent 总超时（秒）",
    "agent_llm_timeout_seconds": "模型首包/流式空闲超时（秒）",
    "agent_tool_timeout_seconds": "单次工具超时（秒）",
    "agent_max_concurrency": "Agent 全局并发上限",
    "agent_max_concurrency_per_group": "单群定向提问并发上限",
    "agent_max_parallel_tools": "单轮安全工具并发上限",
    "background_image_max_concurrency": "后台图片并发上限",
    "background_image_max_pending": "后台图片最大积压数",
    "maintenance_max_concurrency": "维护任务并发上限",
    "media_vectorize_min_references": "表情包入库最低引用次数",
    "media_vectorize_batch_size": "表情包向量化每轮数量",
    "media_vectorize_concurrency": "表情包向量化并发数",
    "group_memory_update_timeout_seconds": "群档案更新超时（秒）",
    "agent_max_llm_calls": "最多模型调用次数",
    "agent_max_total_tokens": "最大 Token 预算",
    "agent_tool_result_max_chars": "工具结果最大字符数",
    "agent_file_tools_enabled": "网页抓取与文件处理工具",
    "agent_workspace_group_files": "每群共享工作区文件数上限",
    "agent_workspace_group_mib": "每群共享工作区容量（MiB）",
    "agent_workspace_total_mib": "群聊和私聊工作区总容量（MiB）",
    "agent_execution_backend": "代码执行后端（disabled/local/sandbox/docker/remote）",
    "agent_execution_sandbox_windows_runner": "Windows 沙箱运行器绝对路径（留空自动查找）",
    "agent_execution_image": "Docker 执行镜像",
    "agent_execution_url": "远程执行服务地址",
    "agent_execution_token": "远程执行服务令牌",
    "agent_execution_timeout_seconds": "单次代码执行时限（秒）",
    "chat_explicit_prompt_cache": "启用显式 Prompt 缓存",
    "chat_multimodal": "主模型支持图片",
    "chat_responses_builtin_tools": "千问官方工具",
    "chat_responses_enable_thinking": "Responses API 启用思考",
    "chat_reasoning_effort": "主模型思考强度",
    "chat_max_tokens": "主模型单次输出上限",
    "vertex_project": "Google Cloud 项目 ID",
    "vertex_location": "Vertex 区域",
    "vertex_api_key": "Vertex API Key",
    "vertex_credentials_path": "服务账号 JSON 路径",
    "serpapi_api_key": "SerpApi API Key",
    "image_generation_enabled": "启用 GPT 绘图（需要文件工具，优先由支持看图的主模型审核，辅助视觉模型可选）",
    "vision_model": "辅助视觉模型（图片回读、绘图审核备用，可留空）",
    "image_generation_model": "绘图模型",
    "image_generation_api_key": "绘图 API Key",
    "image_generation_base_url": "绘图 API 地址",
    "image_generation_quality": "绘图质量",
    "image_generation_timeout_seconds": "绘图等待上限（秒）",
    "image_generation_background_groups": "独立绘图群号（* 为全部群）",
    "image_generation_background_private": "私聊启用独立绘图任务",
    "message_refactor_pilot_groups": "结构化消息群号（* 为全部群）",
    "message_refactor_pilot_private": "私聊启用结构化消息",
    "serpapi_monthly_limit": "每月本地请求上限",
    "serpapi_cache_days": "结果缓存天数",
    "serpapi_timeout_seconds": "上传和搜索总超时（秒）",
    "serpapi_max_results": "每类最大结果数",
    "google_web_detection_enabled": "启用 Google 反向搜图",
    "google_web_detection_credentials_path": "反向搜图服务账号 JSON 路径",
    "google_web_detection_project_id": "反向搜图计费项目 ID",
    "google_web_detection_monthly_limit": "每月本地硬限额",
    "google_web_detection_cache_days": "结果缓存天数",
    "google_web_detection_timeout_seconds": "反向搜图超时（秒）",
    "google_web_detection_max_results": "每类最大结果数",
    "tavily_api_key": "Tavily API Key",
    "web_search_provider": "网页搜索服务（Tavily / DeepSeek / OpenAI）",
    "openai_search_api_key": "OpenAI 网页与图片搜索 API Key",
    "openai_search_model": "OpenAI 搜索模型（需支持 Responses web_search）",
    "deepseek_search_api_key": "DeepSeek 搜索 API Key",
    "deepseek_tts_enabled": "启用 DeepSeek 语音合成",
    "deepseek_tts_api_key": "DeepSeek 语音 API Key",
    "deepseek_tts_voice": "默认语音音色",
    "qdrant_uri": "Qdrant 地址",
    "qdrant_api_key": "Qdrant API Key",
    "embedding_api_key": "Embedding API Key",
    "embedding_base_url": "Embedding Base URL",
    "embedding_model": "Embedding 模型名称",
    "embedding_dimension": "Embedding 向量维度",
    "meme_embedding_mode": "表情包向量化模式 (multimodal/text)",
    "rerank_api_url": "Rerank API URL",
    "rerank_api_key": "Rerank API Key",
    "base_model": "旧版默认模型",
    "qwen_token": "旧版 Qwen Token",
}
_FIELD_HINTS = {
    "exploration_mode": "off 关闭。preview 只浏览和预演。share 还允许在适合的群开启话题。Bot 在与群友聊天时自己选题，回复确认送达后记下想看的细节。空闲时再浏览，没想看的内容就等新对话或订阅更新。模型和搜索可能计费。",
    "exploration_daily_media": "每账号每天默认 2 次，每轮最多查看一次，成功才计数。自主搜图下载失败可换同批候选，每轮最多尝试 5 张。0 关闭自主搜图和媒体查看。图片、抽帧或语音可能调用主模型，图片和抽帧可回退到视觉模型。",
    "exploration_max_sources": "1 到 48，默认 12。包括话题、网页和订阅源。调低后保留已有关注，超额时暂停新增。话题复查计入每日浏览轮数。",
    "exploration_profile": "只填写可公开的兴趣或偏好，可能用于联网搜索。不要填个人信息、密码或群聊原文。",
    "gatekeeper_provider": "默认使用 Flash 判断接话时机。配置独立密钥后使用 deepseek-flash，也可选择 Decisions 使用 gpt-6-luna。",
    "gatekeeper_timeout_seconds": "单次接话判断最多等待的秒数，默认 4 秒，最长 30 秒。连续两次超时或服务暂不可用时暂停 15 秒。其他 Flash 用途和主模型不受影响。",
    "flash_base_url": "deepseek-flash 使用独立密钥时可留空，自动连接 DeepSeek 官方接口。其他兼容服务请填写对应地址。",
    "decisions_api_key": "留空时复用 OpenAI 官方主模型密钥；主聊天使用其他供应商时需单独配置。",
    "chat_reasoning_effort": "用于 OpenAI 兼容接口，留空保持供应商默认（DeepSeek 默认 low）；须选择当前模型支持的档位。",
    "chat_max_tokens": "主模型输出 Token 上限，留空使用供应商默认（DeepSeek 默认 8192）；推理是否计入由供应商决定。",
    "openai_search_api_key": "配置后搜图优先用 GPT，独立于网页搜索服务选择。找相似图时会把指定的参考图发给 OpenAI。自主浏览只用公开检索词。",
    "tavily_api_key": "也可作为搜图备用。GPT 搜图不可用或没有可用结果时，Tavily 只接收关键词。",
    "google_web_detection_enabled": "用于查原图和出处。已配置 SerpApi 时优先使用 Google Lens。相似图由 GPT 搜索。",
    "google_web_detection_credentials_path": (
        "留空时先复用 Vertex 服务账号路径，再使用 Application Default Credentials。"
    ),
    "google_web_detection_project_id": (
        "留空时先复用 Vertex 项目 ID，再使用凭据自带的项目；用于 x-goog-user-project 计费。"
    ),
    "google_web_detection_monthly_limit": (
        "按 Bot 本地时间自然月统计，范围 1～1000；默认 900，为 Google 每月免费额度保留余量。"
    ),
    "chat_responses_builtin_tools": (
        "可按需勾选，全部不选表示关闭。web_extractor 会自动同时启用收费的 web_search；"
        "工具在百炼服务器执行，可能产生额外工具费和 Token 费。"
    ),
    "chat_responses_enable_thinking": (
        "开启后使用官方推荐的 medium 推理强度；仅在至少启用一个千问官方工具时生效。"
        "code_interpreter 按官方要求会自动开启。"
    ),
}
_ROLE_LABELS = {
    "llm": "通用模型",
    "chat": "主聊天模型",
    "flash": "快速模型",
    "summary": "群摘要模型",
    "tagging": "图片标注模型",
    "vision": "图片回读模型",
}
_SUFFIX_LABELS = {
    "model": "模型名称",
    "api_key": "API Key",
    "base_url": "Base URL",
    "temperature": "温度",
    "api_format": "接口格式",
    "max_tokens": "最大输出 Tokens",
    "input_cost_per_million": "输入价格 / 百万 Tokens",
    "output_cost_per_million": "输出价格 / 百万 Tokens",
}
_TEST_ROLES = {
    "主聊天模型": "chat",
    "快速决策模型": "flash",
    "群摘要模型": "summary",
    "图片标注模型": "tagging",
    "图片回读模型": "vision",
}


def _field_label(field_name: str) -> str:
    if field_name in _DIRECT_LABELS:
        return _DIRECT_LABELS[field_name]
    for role, role_label in _ROLE_LABELS.items():
        prefix = f"{role}_"
        if not field_name.startswith(prefix):
            continue
        suffix = field_name[len(prefix):]
        if suffix in _SUFFIX_LABELS:
            return f"{role_label} · {_SUFFIX_LABELS[suffix]}"
    return field_name


def _safe_script_value(value: str) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def _display_environment_value(field_name: str, value: Any) -> str:
    if field_name in SECRET_FIELDS:
        return "环境变量中已配置" if value else "环境变量中未配置"
    if isinstance(value, bool):
        return "开启" if value else "关闭"
    if value is None:
        return "未配置"
    if value == "":
        return "空"
    if isinstance(value, list):
        return "、".join(str(item) for item in value) if value else "未启用"
    return str(value)


def _render_field(
    field_name: str,
    config: ScopedConfig,
    environment_config: ScopedConfig,
    overridden_fields: set[str],
    pending_restart_fields: set[str],
) -> str:
    value = getattr(config, field_name)
    environment_value = getattr(environment_config, field_name)
    label = escape(_field_label(field_name))
    key = escape(field_name)
    badges: list[str] = []
    if field_name in overridden_fields:
        badges.append('<span class="badge override">网页覆盖</span>')
    if field_name in RESTART_REQUIRED_FIELDS:
        badges.append('<span class="badge restart">重启生效</span>')
    if field_name in pending_restart_fields:
        badges.append('<span class="badge pending">等待重启</span>')
    badge_html = "".join(badges)
    environment_hint = escape(
        _display_environment_value(field_name, environment_value)
    )

    if field_name in SECRET_FIELDS:
        configured = bool(value)
        control = (
            f'<input type="password" data-setting="{key}" data-secret="true" '
            f'autocomplete="new-password" placeholder="'
            f'{"已配置，留空保持不变" if configured else "尚未配置"}" />'
            f'<label class="clear-secret"><input type="checkbox" '
            f'data-clear-secret="{key}" /> 清除此密钥</label>'
        )
    elif field_name == "exploration_mode":
        choices = (("off", "关闭"), ("preview", "只浏览和预演"), ("share", "允许自主分享"))
        options = "".join(f'<option value="{k}" {"selected" if value == k else ""}>{v}</option>' for k, v in choices)
        control = f'<select data-setting="{key}">{options}</select>'
    elif isinstance(value, bool):
        control = (
            f'<label class="switch"><input type="checkbox" data-setting="{key}" '
            f'{"checked" if value else ""} /><span>开启</span></label>'
        )
    elif field_name.endswith("_api_format"):
        control = (
            f'<select data-setting="{key}">'
            f'<option value="openai" {"selected" if value == "openai" else ""}>OpenAI 兼容</option>'
            f'<option value="anthropic" {"selected" if value == "anthropic" else ""}>Anthropic</option>'
            f'<option value="vertex" {"selected" if value == "vertex" else ""}>Google Vertex AI</option>'
            "</select>"
        )
    elif field_name == "personality_setting":
        control = (
            f'<textarea data-setting="{key}" rows="5">'
            f'{escape(str(value))}</textarea>'
        )
    elif field_name in {"image_generation_background_groups", "message_refactor_pilot_groups", "initiative_bot_ids"}:
        hint = "账号" if field_name == "initiative_bot_ids" else "群号"
        control = (f'<input type="text" data-setting="{key}" '
                   f'value="{escape(",".join(value))}" placeholder="{hint}，多个用逗号分隔" />')
    elif field_name == "chat_responses_builtin_tools":
        tool_options = (
            ("code_interpreter", "代码解释器（限时免工具费）"),
            ("web_search", "联网搜索（北京 ¥4/千次）"),
            ("web_extractor", "网页抓取（限免，依赖联网搜索）"),
            ("web_search_image", "文搜图（北京 ¥24/千次）"),
            ("image_search", "图搜图（北京 ¥48/千次）"),
        )
        control = (
            f'<div class="tool-options" data-tool-list="{key}">'
            + "".join(
                f'<label><input type="checkbox" value="{escape(tool_type)}" '
                f'{"checked" if tool_type in value else ""} /> '
                f'{escape(option_label)}</label>'
                for tool_type, option_label in tool_options
            )
            + f'<input type="hidden" data-setting="{key}" '
            f'value="{escape(",".join(value))}" /></div>'
        )
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        step = "1" if isinstance(value, int) else "any"
        control = (
            f'<input type="number" step="{step}" data-setting="{key}" '
            f'value="{escape(str(value))}" />'
        )
    elif value is None and (field_name.endswith("_dimension") or field_name == "chat_max_tokens"):
        # 可空数值字段（如 embedding_dimension）值为 None 时渲染为空白，
        # 避免显示字面量 "None" 导致保存时解析失败。
        control = (
            f'<input type="number" step="1" data-setting="{key}" />'
        )
    else:
        control = (
            f'<input type="text" data-setting="{key}" '
            f'value="{escape(str(value)) if value is not None else ""}" />'
        )

    field_hint = _FIELD_HINTS.get(field_name)
    hint_html = f"<small>{escape(field_hint)}</small>" if field_hint else ""
    return f"""
      <div class="setting-field">
        <div class="setting-title"><span>{label}</span>{badge_html}</div>
        <code>{key}</code>
        {control}
        <small>环境变量：{environment_hint}</small>
        {hint_html}
      </div>"""


def render_settings_page(
    config: ScopedConfig,
    environment_config: ScopedConfig,
    *,
    overridden_fields: set[str],
    pending_restart_fields: set[str],
    dashboard_path: str,
    settings_path: str,
    group_models_path: str | None = None,
) -> str:
    group_models_path = group_models_path or f"{settings_path}/groups"
    configured_fields = {
        field_name
        for _, _, fields in SETTING_GROUPS
        for field_name in fields
    }
    missing_fields = sorted(CONFIGURABLE_FIELDS - configured_fields)
    groups = list(SETTING_GROUPS)
    if missing_fields:
        groups.append(("其他", "尚未分类的配置项。", tuple(missing_fields)))

    group_html = "".join(
        f"""
        <section class="settings-section">
          <div class="section-head">
            <div><h2>{escape(title)}</h2><p>{escape(description)}</p></div>
            <div class="section-actions">
              <span>{len(fields)} 项</span>
              {f'<button class="test-connection" type="button" data-test-role="{_TEST_ROLES[title]}" title="使用已保存配置测试">测试连接</button>' if title in _TEST_ROLES else ''}
            </div>
          </div>
          <div class="settings-grid">
            {''.join(_render_field(field_name, config, environment_config, overridden_fields, pending_restart_fields) for field_name in fields)}
          </div>
        </section>"""
        for title, description, fields in groups
    )
    restart_banner = (
        '<div class="notice warning">部分连接配置已保存，重启 Bot 后生效：'
        + escape("、".join(sorted(pending_restart_fields)))
        + "</div>"
        if pending_restart_fields
        else ""
    )
    api_path = f"{settings_path}/api"
    reset_path = f"{settings_path}/reset"
    logout_path = f"{settings_path}/logout"
    test_path = f"{settings_path}/test"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI Groupmate · 配置中心</title>
  <style>
    :root {{ --bg:#f5f7fb; --panel:#fff; --text:#152238; --muted:#64748b; --line:#dce3ee; --accent:#0f766e; --warn:#b45309; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Inter,"Segoe UI",Arial,sans-serif; background:var(--bg); color:var(--text); }}
    header {{ position:sticky; top:0; z-index:5; border-bottom:1px solid var(--line); background:rgba(255,255,255,.96); backdrop-filter:blur(8px); }}
    .header-inner, main {{ max-width:1380px; margin:auto; padding-left:24px; padding-right:24px; }}
    .header-inner {{ min-height:72px; display:flex; align-items:center; gap:18px; }}
    h1 {{ margin:0; font-size:23px; }}
    .subtitle {{ color:var(--muted); font-size:13px; }}
    nav {{ margin-left:auto; display:flex; gap:10px; }}
    a, button {{ border-radius:8px; font-weight:700; text-decoration:none; cursor:pointer; }}
    nav a, nav button {{ padding:9px 13px; border:1px solid var(--line); background:#fff; color:var(--text); }}
    main {{ padding-top:22px; padding-bottom:110px; }}
    .notice {{ margin-bottom:16px; padding:13px 15px; border:1px solid #bae6fd; border-radius:10px; background:#f0f9ff; color:#075985; font-size:13px; }}
    .notice.warning {{ border-color:#fed7aa; background:#fff7ed; color:#9a3412; }}
    .settings-section {{ margin-bottom:16px; border:1px solid var(--line); border-radius:13px; background:var(--panel); overflow:hidden; }}
    .section-head {{ display:flex; justify-content:space-between; gap:16px; padding:18px 19px; border-bottom:1px solid var(--line); }}
    .section-head h2 {{ margin:0; font-size:17px; }}
    .section-head p {{ margin:6px 0 0; color:var(--muted); font-size:13px; }}
    .section-actions {{ display:flex; align-items:center; gap:9px; color:var(--muted); font-size:12px; white-space:nowrap; }}
    .test-connection {{ min-height:31px; padding:0 10px; border:1px solid var(--line); border-radius:7px; background:#fff; color:var(--accent); font-weight:700; cursor:pointer; }}
    .settings-grid {{ display:grid; grid-template-columns:repeat(3,minmax(240px,1fr)); }}
    .setting-field {{ min-width:0; padding:16px 18px; border-right:1px solid #edf1f6; border-bottom:1px solid #edf1f6; }}
    .setting-title {{ min-height:24px; display:flex; flex-wrap:wrap; align-items:center; gap:6px; font-size:14px; font-weight:750; }}
    code {{ display:block; margin:3px 0 10px; color:#0f766e; font-size:11px; overflow-wrap:anywhere; }}
    input[type=text],input[type=password],input[type=number],select,textarea {{ width:100%; border:1px solid var(--line); border-radius:8px; padding:9px 10px; background:#fff; color:var(--text); font:inherit; }}
    textarea {{ resize:vertical; }}
    small {{ display:block; margin-top:7px; color:var(--muted); font-size:11px; overflow-wrap:anywhere; }}
    .switch,.clear-secret {{ display:flex; align-items:center; gap:7px; color:var(--muted); font-size:12px; }}
    .tool-options {{ display:grid; gap:7px; }}
    .tool-options label {{ display:flex; align-items:flex-start; gap:7px; color:var(--text); font-size:12px; line-height:1.35; }}
    .clear-secret {{ margin-top:8px; }}
    .badge {{ padding:3px 6px; border-radius:999px; font-size:10px; font-weight:750; }}
    .badge.override {{ background:#ecfdf5; color:#047857; }} .badge.restart {{ background:#f1f5f9; color:#475569; }} .badge.pending {{ background:#fff7ed; color:#b45309; }}
    .actions {{ position:fixed; left:0; right:0; bottom:0; z-index:6; border-top:1px solid var(--line); background:rgba(255,255,255,.96); box-shadow:0 -8px 30px rgba(15,23,42,.07); }}
    .actions-inner {{ max-width:1380px; min-height:76px; margin:auto; padding:12px 24px; display:flex; align-items:center; gap:10px; }}
    .actions button {{ min-height:40px; padding:0 16px; border:1px solid var(--accent); background:var(--accent); color:#fff; }}
    .actions .secondary {{ border-color:var(--line); background:#fff; color:var(--text); }}
    #save-status {{ margin-left:auto; color:var(--muted); font-size:13px; }}
    @media(max-width:960px) {{ .settings-grid {{ grid-template-columns:repeat(2,minmax(220px,1fr)); }} }}
    @media(max-width:640px) {{
      .header-inner,main {{ padding-left:13px; padding-right:13px; }}
      .header-inner {{ align-items:flex-start; padding-top:14px; padding-bottom:14px; }}
      .subtitle {{ display:none; }}
      nav {{ display:grid; margin-left:auto; }}
      .settings-grid {{ grid-template-columns:1fr; }}
      .actions-inner {{ padding-left:13px; padding-right:13px; }}
      #save-status {{ display:none; }}
    }}
  </style>
</head>
<body>
  <header><div class="header-inner">
    <div><h1>配置中心</h1><div class="subtitle">环境变量作为默认值，网页保存值作为覆盖项。</div></div>
    <nav><a href="{escape(settings_path)}/exploration">浏览手记</a><a href="{escape(group_models_path)}">群聊 API</a><a href="{escape(dashboard_path)}">运行概览</a><button id="logout" type="button">退出</button></nav>
  </div></header>
  <main>
    <div class="notice">密钥字段不会回显；留空表示保持原值。WebUI 地址、开关和管理密码仍由环境变量控制。</div>
    {restart_banner}
    <form id="settings-form">{group_html}</form>
  </main>
  <div class="actions"><div class="actions-inner"><button id="save" type="button">保存配置</button><button id="reset" class="secondary" type="button">恢复环境变量</button><span id="save-status">{len(overridden_fields)} 项网页覆盖</span></div></div>
  <script>
    (() => {{
      const apiPath = {_safe_script_value(api_path)};
      const resetPath = {_safe_script_value(reset_path)};
      const logoutPath = {_safe_script_value(logout_path)};
      const testPath = {_safe_script_value(test_path)};
      const status = document.getElementById("save-status");
      const setStatus = (text, error=false) => {{ status.textContent=text; status.style.color=error?"#b91c1c":"#64748b"; }};
      document.getElementById("save").addEventListener("click", async () => {{
        const updates = {{}};
        document.querySelectorAll("[data-tool-list]").forEach((container) => {{
          const selected = [...container.querySelectorAll('input[type="checkbox"]:checked')].map((input) => input.value);
          container.querySelector('input[type="hidden"]').value = selected.join(",");
        }});
        document.querySelectorAll("[data-setting]").forEach((input) => {{
          if (input.dataset.secret === "true" && !input.value) return;
          updates[input.dataset.setting] = input.type === "checkbox" ? input.checked : input.value;
        }});
        const clearSecrets = [...document.querySelectorAll("[data-clear-secret]:checked")].map((input) => input.dataset.clearSecret);
        setStatus("正在保存…");
        try {{
          const response = await fetch(apiPath, {{method:"POST", headers:{{"Content-Type":"application/json"}}, body:JSON.stringify({{updates, clear_secrets:clearSecrets}})}});
          const data = await response.json();
          if (!response.ok) throw new Error(data.detail || "保存失败");
          setStatus(data.restart_required ? "已保存，部分配置等待重启" : "已保存并生效");
          setTimeout(() => location.reload(), 700);
        }} catch (error) {{ setStatus(error.message || "保存失败", true); }}
      }});
      document.getElementById("reset").addEventListener("click", async () => {{
        if (!confirm("确定删除全部网页覆盖项并恢复环境变量配置吗？")) return;
        setStatus("正在恢复…");
        try {{
          const response = await fetch(resetPath, {{method:"POST"}});
          const data = await response.json();
          if (!response.ok) throw new Error(data.detail || "恢复失败");
          location.reload();
        }} catch (error) {{ setStatus(error.message || "恢复失败", true); }}
      }});
      document.querySelectorAll("[data-test-role]").forEach((button) => {{
        button.addEventListener("click", async () => {{
          const original = button.textContent;
          button.disabled = true;
          button.textContent = "测试中…";
          try {{
            const response = await fetch(testPath, {{method:"POST", headers:{{"Content-Type":"application/json"}}, body:JSON.stringify({{role:button.dataset.testRole}})}});
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || "连接失败");
            button.textContent = "连接正常";
            setTimeout(() => {{ button.textContent = original; button.disabled = false; }}, 1600);
          }} catch (error) {{
            button.textContent = "连接失败";
            setStatus(error.message || "连接失败", true);
            setTimeout(() => {{ button.textContent = original; button.disabled = false; }}, 2200);
          }}
        }});
      }});
      document.getElementById("logout").addEventListener("click", async () => {{ await fetch(logoutPath, {{method:"POST"}}); location.reload(); }});
    }})();
  </script>
</body>
</html>"""


def render_settings_login(settings_path: str, *, auth_configured: bool) -> str:
    login_path = f"{settings_path}/login"
    if not auth_configured:
        return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>配置中心未启用</title>
  <style>
    body { font-family:Segoe UI,Arial; background:#f5f7fb; color:#152238; display:grid; place-items:center; min-height:100vh; margin:0; }
    .card { max-width:540px; padding:28px; border:1px solid #dce3ee; border-radius:14px; background:#fff; }
    code { color:#0f766e; }
  </style>
</head>
<body><div class="card"><h1>配置中心未启用</h1><p>配置中心会管理 API Key，必须先在环境变量中设置非空的 <code>ai_groupmate__usage_webui_token</code>，重启后再访问。</p></div></body>
</html>"""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>登录配置中心</title>
  <style>
    body {{ font-family:Segoe UI,Arial; background:#f5f7fb; color:#152238; display:grid; place-items:center; min-height:100vh; margin:0; }}
    .card {{ width:min(92vw,420px); padding:28px; border:1px solid #dce3ee; border-radius:14px; background:#fff; }}
    input,button {{ width:100%; height:42px; margin-top:10px; border-radius:8px; border:1px solid #dce3ee; padding:0 11px; }}
    button {{ border-color:#0f766e; background:#0f766e; color:#fff; font-weight:700; cursor:pointer; }}
    #error {{ min-height:20px; color:#b91c1c; font-size:13px; }}
  </style>
</head>
<body>
  <div class="card"><h1>配置中心</h1><p>请输入 WebUI 管理密码。</p><input id="token" type="password" autocomplete="current-password" autofocus><button id="login">登录</button><p id="error"></p></div>
  <script>
    (() => {{
      const path = {_safe_script_value(login_path)};
      const input = document.getElementById("token");
      const error = document.getElementById("error");
      async function login() {{
        error.textContent = "";
        const response = await fetch(path, {{
          method: "POST",
          headers: {{"Content-Type": "application/json"}},
          body: JSON.stringify({{token: input.value}}),
        }});
        if (response.ok) location.reload();
        else error.textContent = "管理密码错误";
      }}
      document.getElementById("login").onclick = login;
      input.addEventListener("keydown", event => {{ if (event.key === "Enter") login(); }});
    }})();
  </script>
</body>
</html>"""
