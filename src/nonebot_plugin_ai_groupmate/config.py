import json
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, BaseModel, SecretStr, field_validator
from langchain_openai import ChatOpenAI

from .deepseek import DeepSeekChatOpenAI, is_deepseek_endpoint

OPENAI_SEARCH_MODEL = "gpt-6.3-astra"
DEEPSEEK_FLASH = "deepseek-flash"


def agent_run_timeout_seconds(config: "ScopedConfig") -> float:
    """Reserve time for the image call and subsequent artifact delivery."""
    if config.image_generation_enabled and config.agent_file_tools_enabled:
        return max(config.agent_timeout_seconds, config.image_generation_timeout_seconds + 90)
    return config.agent_timeout_seconds


class ScopedConfig(BaseModel):
    bot_name: str = "bot"
    reply_probability: float = 0.03
    proactive_observation_enabled: bool = True
    initiative_enabled: bool = True
    exploration_mode: Literal["off", "preview", "share"] = "off"
    exploration_daily_sessions: int = Field(default=4, ge=1, le=24)
    exploration_daily_media: int = Field(default=2, ge=0, le=24)
    exploration_max_sources: int = Field(default=12, ge=1, le=48)
    exploration_daily_shares: int = Field(default=2, ge=1, le=8)
    exploration_profile: str = Field(default="", max_length=500)
    exploration_rsshub_url: str = ""
    initiative_bot_ids: list[str] = Field(default_factory=list, description="不计入群友反馈的已知自动账号")
    agent_event_decisions_enabled: bool = True
    # Explicit group lists define which groups may share observation summaries.
    cross_group_spaces: dict[str, list[str]] = Field(default_factory=dict)
    cross_group_proactive_enabled: bool = False
    cross_group_scene_names: dict[str, str] = Field(default_factory=dict)
    global_model_daily_group_limit_enabled: bool = True
    global_model_daily_group_limit: int = Field(
        default=50,
        ge=0,
        description="每个群每天可使用公共主模型的回复次数，0 表示不限制",
    )
    global_model_daily_private_user_limit_enabled: bool = True
    global_model_daily_private_user_limit: int = Field(
        default=10,
        ge=0,
        description="每位用户每天私聊可使用公共主模型的回复次数，0 表示不限制",
    )
    repeat_probability: float = Field(default=0.15, ge=0.0, le=1.0)
    proactive_reaction_probability: float = Field(default=0.05, ge=0.0, le=1.0)
    proactive_meme_probability: float = Field(default=0.02, ge=0.0, le=1.0)
    cross_group_message: bool = True
    proactive_friend_request: bool = True
    native_friend_request_enabled: bool = False
    proactive_private_message: bool = True
    continuous_conversation_minutes: float = Field(default=5.0, description="有人明确呼叫 Bot 后，全群都可以直接接话。模型按上下文判断是否回复。设为 0 同时关闭个人问答跟进。")
    conversation_thread_minutes: float = Field(default=30, ge=0, le=180, description="同一群友和 Bot 实际交流后，按上下文判断后续消息的空闲时长。连续对话关闭时无效。")
    group_style_learning_enabled: bool = True
    group_jargon_learning_enabled: bool = True
    meme_visual_selection_enabled: bool = True
    group_message_debounce_seconds: float = Field(default=1.2, ge=0, le=5)
    group_message_debounce_max_seconds: float = Field(default=4.0, ge=0, le=10)
    usage_webui_enabled: bool = True
    usage_webui_path: str = "/ai-groupmate/usage"
    usage_webui_token: str = Field(default="", repr=False)
    # === 分群模型 API 中转（启动配置） ===
    group_api_relay_url: str = "https://mayumi.xyz"
    group_api_relay_registration_token: str = Field(default="", repr=False)
    group_api_local_encryption_key: str = Field(default="", repr=False)
    group_api_relay_timeout_seconds: float = Field(default=15.0, gt=0)
    group_api_ticket_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    group_api_allowed_provider_hosts: list[str] = Field(default_factory=list)
    chat_input_cost_per_million: float = 2.0
    chat_output_cost_per_million: float = 8.0
    chat_cached_input_cost_per_million: float = 0.4
    chat_explicit_cached_input_cost_per_million: float = 0.2
    chat_cache_creation_input_cost_per_million: float = 2.5
    chat_explicit_prompt_cache: bool = True
    agent_timeout_seconds: float = Field(default=180.0, gt=0)
    agent_llm_timeout_seconds: float = Field(default=60.0, gt=0)
    agent_tool_timeout_seconds: float = Field(default=30.0, gt=0)
    agent_max_concurrency: int = Field(default=4, ge=1)
    agent_max_concurrency_per_group: int = Field(default=2, ge=1, le=3)
    agent_max_parallel_tools: int = Field(default=4, ge=1, le=16)
    background_image_max_concurrency: int = Field(default=2, ge=1)
    background_image_max_pending: int = Field(default=100, ge=1)
    maintenance_max_concurrency: int = Field(default=1, ge=1)
    media_vectorize_min_references: int = Field(default=3, ge=1)
    media_vectorize_batch_size: int = Field(default=1000, ge=1, le=10000)
    media_vectorize_concurrency: int = Field(default=8, ge=1, le=32)
    group_memory_update_timeout_seconds: float = Field(default=120.0, gt=0)
    agent_max_llm_calls: int = Field(default=16, ge=1)
    agent_max_total_tokens: int = Field(default=2000000, ge=1)
    agent_tool_result_max_chars: int = Field(default=6000, ge=256)
    agent_file_tools_enabled: bool = True
    agent_workspace_group_files: int = Field(default=100, ge=1, le=10000)
    agent_workspace_group_mib: int = Field(default=128, ge=1, le=1048576)
    agent_workspace_total_mib: int = Field(default=512, ge=1, le=1048576)
    agent_execution_backend: Literal["disabled", "local", "sandbox", "docker", "remote"] = "disabled"
    agent_execution_image: str = "ai-groupmate-executor:local"
    agent_execution_url: str = ""
    agent_execution_token: str = Field(default="", repr=False)
    agent_execution_sandbox_windows_runner: str = ""
    agent_execution_timeout_seconds: float = Field(default=20.0, ge=1, le=120)
    chat_long_context_threshold_tokens: int = 256000
    chat_long_input_cost_per_million: float = 6.0
    chat_long_output_cost_per_million: float = 24.0
    chat_long_cached_input_cost_per_million: float = 1.2
    chat_long_explicit_cached_input_cost_per_million: float = 0.6
    chat_long_cache_creation_input_cost_per_million: float = 7.5
    personality_setting: str = ""
    tavily_api_key: str = Field(default="", repr=False)
    web_search_provider: Literal["tavily", "deepseek", "openai"] = "openai"
    openai_search_api_key: str = Field(default="", repr=False)
    openai_search_model: str = Field(default=OPENAI_SEARCH_MODEL, min_length=1, max_length=120)
    deepseek_search_api_key: str = Field(default="", repr=False)
    deepseek_tts_enabled: bool = True
    deepseek_tts_api_key: str = Field(default="", repr=False)
    deepseek_tts_voice: Literal["stella", "tide"] = "stella"

    # === LLM 通用配置（作为各角色的默认值） ===
    llm_api_key: str = Field(default="", repr=False)
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # === 聊天主模型（对话、工具调用） ===
    chat_model: str = "qwen3.7-plus"
    chat_api_key: str = Field(default="", repr=False)
    chat_base_url: str = ""
    chat_temperature: float = 0.7
    chat_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None, description="OpenAI 兼容主模型思考强度；留空使用供应商默认，取值须受模型支持",
    )
    chat_max_tokens: int | None = Field(
        default=32768, ge=1, description="主模型单次输出上限；留空使用供应商默认，推理是否计入由供应商决定",
    )
    chat_api_format: Literal["openai", "anthropic", "vertex", "chatgpt"] = "openai"
    chat_multimodal: bool = True  # 主聊天模型是否支持图片输入
    chat_responses_builtin_tools: list[
        Literal[
            "code_interpreter",
            "web_search",
            "web_extractor",
            "web_search_image",
            "image_search",
        ]
    ] = Field(
        default_factory=list,
        description="千问 Responses API 官方工具；留空表示不启用",
    )
    chat_responses_enable_thinking: bool = Field(
        default=False,
        description="调用千问 Responses API 时启用 medium 强度思考",
    )

    # === GPT 绘图（独立 Images API，默认关闭） ===
    image_generation_enabled: bool = False
    image_generation_model: str = "gpt-image-2.5-sunburst"
    image_generation_api_key: str = Field(default="", repr=False)
    image_generation_base_url: str = ""
    image_generation_quality: Literal["low", "medium", "high", "xhigh", "max", "auto"] = "medium"
    image_generation_timeout_seconds: float = Field(default=120.0, ge=10, le=600)
    image_generation_background_groups: list[str] = Field(default_factory=lambda: ["*"], description="独立绘图群号；* 表示全部群")
    image_generation_background_private: bool = Field(default=True, description="私聊是否使用独立绘图任务")
    message_refactor_pilot_groups: list[str] = Field(default_factory=lambda: ["*"], description="结构化消息群号；* 表示全部群")
    message_refactor_pilot_private: bool = Field(default=True, description="私聊是否启用结构化消息")

    # === Google Vertex AI（chat/tagging/vision 共用） ===
    # 凭据优先级：vertex_credentials_path > vertex_api_key > ADC。
    # ADC 可通过 GOOGLE_APPLICATION_CREDENTIALS、Workload Identity 或
    # `gcloud auth application-default login` 提供。
    vertex_project: str = ""
    vertex_location: str = "global"
    vertex_api_key: str = Field(default="", repr=False)
    vertex_credentials_path: str = ""

    # === SerpApi Google Lens（配置密钥后优先用于以图搜图） ===
    serpapi_api_key: str = Field(default="", repr=False)
    serpapi_monthly_limit: int = Field(default=100, ge=1, le=100000)
    serpapi_cache_days: int = Field(default=30, ge=1, le=365)
    serpapi_timeout_seconds: float = Field(default=30.0, gt=0, le=60)
    serpapi_max_results: int = Field(default=5, ge=1, le=10)

    # === Google Cloud Vision Web Detection（反向搜图） ===
    # 凭据留空时回退复用 Vertex 凭据，再回退 ADC。默认关闭，且把本地
    # 月用量硬限制在免费额度以内，避免 Agent 误调用产生意外费用。
    google_web_detection_enabled: bool = False
    google_web_detection_credentials_path: str = ""
    google_web_detection_project_id: str = ""
    google_web_detection_monthly_limit: int = Field(default=900, ge=1, le=1000)
    google_web_detection_cache_days: int = Field(default=30, ge=1, le=365)
    google_web_detection_timeout_seconds: float = Field(default=20.0, gt=0, le=60)
    google_web_detection_max_results: int = Field(default=5, ge=1, le=10)

    # === 快速决策模型（Gatekeeper） ===
    gatekeeper_provider: Literal["flash", "decisions"] = "flash"
    gatekeeper_timeout_seconds: float = Field(default=4.0, gt=0, le=30)
    decisions_api_key: str = Field(default="", repr=False)
    flash_model: str = DEEPSEEK_FLASH
    flash_api_key: str = Field(default="", repr=False)
    flash_base_url: str = ""
    flash_temperature: float = 0.0
    flash_max_tokens: int = 10

    # === 群摘要模型（更新群体认知档案） ===
    summary_model: str = "qwen-flash"
    summary_api_key: str = Field(default="", repr=False)
    summary_base_url: str = ""
    summary_temperature: float = 0.3
    summary_max_tokens: int = 800

    # === 图片标注模型（表情包识别与描述） ===
    tagging_model: str = "qwen3-vl-plus"
    tagging_api_key: str = Field(default="", repr=False)
    tagging_base_url: str = ""
    tagging_temperature: float = 0.01
    tagging_api_format: Literal["openai", "anthropic", "vertex"] = "openai"

    # === 图片回读辅助模型（主模型不支持图片时，用它对工具返回的图片做内容总结） ===
    vision_model: str = ""
    vision_api_key: str = Field(default="", repr=False)
    vision_base_url: str = ""
    vision_temperature: float = 0.01
    vision_api_format: Literal["openai", "anthropic", "vertex"] = "openai"
    vision_input_cost_per_million: float = 0.0
    vision_output_cost_per_million: float = 0.0

    # === 兼容旧配置 ===
    base_model: str = ""
    qwen_token: str = Field(default="", repr=False)

    # === 向量数据库 & 其他 ===
    qdrant_uri: str = ""
    qdrant_api_key: str = Field(default="", repr=False)
    embedding_api_key: str = Field(default="", repr=False)
    embedding_base_url: str = ""
    embedding_model: str = "BAAI/bge-m3"
    # 请求是否携带 dimensions 参数及文本向量维度。
    # 不填（None）：请求不带 dimensions，使用模型默认输出维度，兼容
    #   不支持 dimensions 参数的 provider（如硅基流动的 BAAI/bge-m3）。
    # 填写：请求携带 dimensions=<该值>，要求模型/provider 支持该参数
    #   （如硅基流动的 Qwen/Qwen3-Embedding-8B，可指定 1024 等维度）。
    #   若模型不支持 dimensions 参数，启动探测会报配置错误。
    embedding_dimension: int | None = Field(default=None, ge=1)

    @field_validator("exploration_rsshub_url")
    @classmethod
    def _feed_origin(cls, value: str) -> str:
        origin = value.strip().rstrip("/")
        if not origin:
            return ""
        parsed = urlparse(origin)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
                or parsed.port == 0 or parsed.path or parsed.query or parsed.fragment or parsed.params
                or any(c.isspace() or c in "\\?#%" for c in origin)):
            raise ValueError("RSSHub 仅支持 HTTP(S) 服务根地址，不包含凭据、路径或参数")
        return origin

    @field_validator("embedding_dimension", "chat_reasoning_effort", "chat_max_tokens", mode="before")
    @classmethod
    def _blank_optional_setting_to_none(cls, value: Any) -> Any:
        # WebUI 提交空白输入时值为 ""，转换为 None 以保持"未配置"语义。
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("chat_responses_builtin_tools", "image_generation_background_groups", "message_refactor_pilot_groups",
                     "initiative_bot_ids", mode="before")
    @classmethod
    def _parse_chat_responses_builtin_tools(cls, value: Any) -> Any:
        """Accept JSON arrays from env vars and comma-separated WebUI input."""
        if not isinstance(value, str):
            return value
        normalized = value.strip()
        if not normalized:
            return []
        if normalized.startswith("["):
            return json.loads(normalized)
        return [
            item.strip()
            for item in normalized.replace("，", ",").split(",")
            if item.strip()
        ]

    @field_validator("chat_responses_builtin_tools", "image_generation_background_groups", "message_refactor_pilot_groups",
                     "initiative_bot_ids")
    @classmethod
    def _deduplicate_chat_responses_builtin_tools(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in value if item.strip()))

    rerank_api_url: str = ""
    rerank_api_key: str = Field(default="", repr=False)

    # 表情包向量化模式:
    #   "multimodal": 使用 qwen3-vl-embedding 生成描述文本 + 原图双向量，
    #                  需要配置 qwen_token (DashScope)，图找图可用。
    #                  若未配置 qwen_token，会自动降级为 "text"。
    #   "text":       仅用 embedding_api_key 的文本向量化描述，无需 qwen_token，
    #                  运维最轻；图找图 (search_similar_meme_by_id) 不可用。
    meme_embedding_mode: Literal["multimodal", "text"] = "multimodal"


class Config(BaseModel):
    ai_groupmate: ScopedConfig = Field(default_factory=ScopedConfig)


_DASHSCOPE_RESPONSES_HOSTS = frozenset(
    {
        "dashscope.aliyuncs.com",
        "dashscope-intl.aliyuncs.com",
        "dashscope-us.aliyuncs.com",
    }
)


def resolve_chat_responses_builtin_tools(cfg: ScopedConfig) -> list[dict[str, str]]:
    """Return server-side tools only for the official DashScope OpenAI endpoint."""
    if cfg.chat_api_format != "openai" or not cfg.chat_responses_builtin_tools:
        return []
    base_url = cfg.chat_base_url or cfg.llm_base_url
    hostname = (urlparse(base_url).hostname or "").lower()
    if (
        hostname not in _DASHSCOPE_RESPONSES_HOSTS
        and not hostname.endswith(".maas.aliyuncs.com")
    ):
        return []
    tool_types = list(cfg.chat_responses_builtin_tools)
    if "web_extractor" in tool_types and "web_search" not in tool_types:
        # DashScope requires web_extractor to be offered together with web_search.
        tool_types.insert(0, "web_search")
    return [{"type": tool_type} for tool_type in tool_types]


def create_chat_openai(
    cfg: ScopedConfig,
    role: str = "chat",
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_retries: int | None = None,
    request_timeout: float | None = None,
) -> ChatOpenAI:
    model = getattr(cfg, f"{role}_model") or cfg.base_model
    api_key = getattr(cfg, f"{role}_api_key") or cfg.llm_api_key or cfg.qwen_token
    base_url = getattr(cfg, f"{role}_base_url") or cfg.llm_base_url

    if role == "flash":
        if model == DEEPSEEK_FLASH and not cfg.flash_base_url:
            if cfg.flash_api_key and not is_deepseek_endpoint(cfg.llm_base_url):
                base_url = "https://api.deepseek.com"
            elif not cfg.flash_api_key and urlparse(cfg.llm_base_url).hostname in _DASHSCOPE_RESPONSES_HOSTS:
                # Existing single-key DashScope installations have no DeepSeek credentials.
                model = "qwen-flash"
        if is_deepseek_endpoint(base_url) and not cfg.flash_api_key:
            if not is_deepseek_endpoint(cfg.llm_base_url) or not cfg.llm_api_key:
                raise ValueError("请为 DeepSeek 配置独立的 flash_api_key")
            api_key = cfg.llm_api_key

    if temperature is None:
        temperature = getattr(cfg, f"{role}_temperature", 0.7)
    if max_tokens is None:
        max_tokens = getattr(cfg, f"{role}_max_tokens", None)

    kwargs: dict = {
        "model": model,
        "api_key": SecretStr(api_key),
        "base_url": base_url,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    if request_timeout is not None:
        kwargs["timeout"] = request_timeout
    effort = cfg.chat_reasoning_effort if role == "chat" else None
    if effort is not None:
        kwargs["reasoning_effort"] = effort
        if effort != "none":
            kwargs.pop("temperature", None)
    if is_deepseek_endpoint(base_url):
        effort = (effort or "low") if role == "chat" else "none"
        kwargs["reasoning_effort"] = effort
        kwargs["extra_body"] = {"thinking": {"type": "disabled" if effort == "none" else "enabled"}}
        if effort != "none":
            kwargs.pop("temperature", None)
        return DeepSeekChatOpenAI(**kwargs)
    if role == "chat" and resolve_chat_responses_builtin_tools(cfg):
        kwargs["use_responses_api"] = True
        kwargs["output_version"] = "responses/v1"
        if (
            cfg.chat_responses_enable_thinking
            or "code_interpreter" in cfg.chat_responses_builtin_tools
        ):
            # DashScope recommends the Responses reasoning parameter for new code;
            # the older extra_body.enable_thinking form is being phased out.
            kwargs["reasoning"] = {"effort": effort or "medium"}
            kwargs.pop("reasoning_effort", None)
    return ChatOpenAI(**kwargs)


def _vertex_model_name(model: str) -> str:
    """Accept an OpenRouter Gemini name when migrating to direct Vertex AI."""
    normalized = model.strip()
    if normalized.lower().startswith("google/"):
        return normalized.split("/", 1)[1]
    return normalized


def create_vertex_llm(
    cfg: ScopedConfig,
    role: str = "chat",
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_retries: int | None = None,
    request_timeout: float | None = None,
) -> Any:
    """Create a Gemini chat model backed by Vertex AI with renewable auth."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = getattr(cfg, f"{role}_model") or cfg.base_model
    if not model:
        raise ValueError(f"{role}_model 未配置")
    if temperature is None:
        temperature = getattr(cfg, f"{role}_temperature", 0.7)
    if max_tokens is None:
        max_tokens = getattr(cfg, f"{role}_max_tokens", None)

    kwargs: dict[str, Any] = {
        "model": _vertex_model_name(model),
        "vertexai": True,
        "temperature": temperature,
    }

    if cfg.vertex_credentials_path:
        from google.oauth2 import service_account

        credentials = service_account.Credentials.from_service_account_file(
            cfg.vertex_credentials_path,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        kwargs["credentials"] = credentials
        project = cfg.vertex_project or credentials.project_id
        if project:
            kwargs["project"] = project
        kwargs["location"] = cfg.vertex_location or "global"
    else:
        api_key = cfg.vertex_api_key
        if api_key:
            # Vertex AI Express Mode 的 API key 已绑定 Express 项目。这里不能
            # 同时传 project/location，否则 google-genai 会切换到标准 Vertex
            # 认证流程并尝试加载 ADC。
            kwargs["api_key"] = SecretStr(api_key)
        else:
            if cfg.vertex_project:
                kwargs["project"] = cfg.vertex_project
            kwargs["location"] = cfg.vertex_location or "global"

    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    if request_timeout is not None:
        kwargs["request_timeout"] = request_timeout
    return ChatGoogleGenerativeAI(**kwargs)


def create_chat_llm(cfg: ScopedConfig, *, max_retries: int | None = None, request_timeout: float | None = None) -> Any:
    if cfg.chat_api_format == "chatgpt":
        from .chatgpt_auth import PlanError
        from .agent.chatgpt_plan import simulation_plan

        plan = simulation_plan()
        if plan is None:
            raise PlanError("全局模型已选择 ChatGPT 订阅，请启用个人模拟模式或重新配置 API。")
        return plan
    client_options: dict[str, Any] = {}
    if max_retries is not None:
        client_options["max_retries"] = max_retries
    if request_timeout is not None:
        client_options["request_timeout"] = request_timeout
    if cfg.chat_api_format == "vertex":
        return create_vertex_llm(cfg, "chat", **client_options)
    if cfg.chat_api_format == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = cfg.chat_api_key or cfg.llm_api_key or cfg.qwen_token
        base_url = cfg.chat_base_url or cfg.llm_base_url
        anthropic_options: dict[str, Any] = {}
        if max_retries is not None:
            anthropic_options["max_retries"] = max_retries

        return ChatAnthropic(
            model_name=cfg.chat_model or cfg.base_model,
            api_key=SecretStr(api_key),
            base_url=base_url,
            temperature=cfg.chat_temperature,
            max_tokens_to_sample=cfg.chat_max_tokens or 4096,
            timeout=request_timeout,
            **anthropic_options,
            stop=None,
        )
    return create_chat_openai(cfg, "chat", **client_options)


def create_tagging_llm(cfg: ScopedConfig) -> Any:
    if cfg.tagging_api_format == "vertex":
        return create_vertex_llm(cfg, "tagging", max_tokens=1024)
    if cfg.tagging_api_format == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = cfg.tagging_api_key or cfg.llm_api_key or cfg.qwen_token
        base_url = cfg.tagging_base_url or cfg.llm_base_url

        return ChatAnthropic(
            model_name=cfg.tagging_model,
            api_key=SecretStr(api_key),
            base_url=base_url,
            temperature=cfg.tagging_temperature,
            max_tokens_to_sample=1024,
            timeout=None,
            stop=None,
        )
    return create_chat_openai(cfg, "tagging")


def create_vision_llm(cfg: ScopedConfig) -> Any:
    if cfg.vision_api_format == "vertex":
        return create_vertex_llm(cfg, "vision", max_tokens=1024)
    if cfg.vision_api_format == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = cfg.vision_api_key or cfg.llm_api_key or cfg.qwen_token
        base_url = cfg.vision_base_url or cfg.llm_base_url

        return ChatAnthropic(
            model_name=cfg.vision_model,
            api_key=SecretStr(api_key),
            base_url=base_url,
            temperature=cfg.vision_temperature,
            max_tokens_to_sample=1024,
            timeout=None,
            stop=None,
        )
    return create_chat_openai(cfg, "vision")
