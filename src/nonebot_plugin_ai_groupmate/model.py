from datetime import date, datetime

from pydantic import BaseModel
from sqlalchemy import JSON, Text, Float, Index, String, Boolean, Integer, ForeignKey, UniqueConstraint, case, select
from sqlalchemy.orm import Mapped, validates, mapped_column, column_property

from .db_types import NulSafeModel


class GroupReplyJob(NulSafeModel):
    """Persist an addressed group request before batching and execution."""

    job_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    platform: Mapped[str] = mapped_column(String(64))
    bot_id: Mapped[str] = mapped_column(String(255))
    scene_id: Mapped[str] = mapped_column(String(255))
    user_id: Mapped[str] = mapped_column(String(255))
    message_id: Mapped[str] = mapped_column(String(255))
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(32), index=True)
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()

    __table_args__ = (UniqueConstraint("platform", "bot_id", "scene_id", "message_id", name="uq_group_reply_job_message"),)


class BrainTask(NulSafeModel):
    """Durable cross-group coordination; platform objects never enter this record."""

    task_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    brain_id: Mapped[str] = mapped_column(String(255))
    bot_id: Mapped[str] = mapped_column(String(255))
    platform: Mapped[str] = mapped_column(String(64))
    source_scene: Mapped[str] = mapped_column(String(255))
    source_message: Mapped[str] = mapped_column(String(255))
    source_user: Mapped[str] = mapped_column(String(255))
    submission_key: Mapped[str] = mapped_column(String(255), default=lambda ctx: ctx.get_current_parameters()["source_message"])
    requested_target: Mapped[str | None] = mapped_column(String(255))
    record_name: Mapped[str | None] = mapped_column(String(80))
    request: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), index=True)
    failure_reason: Mapped[str | None] = mapped_column(String(64))
    revision: Mapped[int] = mapped_column(Integer, default=0)
    claim_token: Mapped[str | None] = mapped_column(String(32))
    lease_until: Mapped[datetime | None] = mapped_column()
    deadline: Mapped[datetime] = mapped_column()
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()

    __table_args__ = (UniqueConstraint("brain_id", "platform", "source_scene", "submission_key", name="uq_brain_task_source"),)


class BrainWait(NulSafeModel):
    task_id: Mapped[str] = mapped_column(String(32), ForeignKey("nonebot_plugin_ai_groupmate_braintask.task_id"), primary_key=True)
    platform: Mapped[str] = mapped_column(String(64))
    target_scene: Mapped[str] = mapped_column(String(255))
    question_message: Mapped[str] = mapped_column(String(255))
    unquoted_from: Mapped[datetime] = mapped_column()
    unquoted_until: Mapped[datetime] = mapped_column()
    answer_message: Mapped[str | None] = mapped_column(String(255))
    answer_user: Mapped[str | None] = mapped_column(String(255))
    answer_text: Mapped[str | None] = mapped_column(Text)
    deadline: Mapped[datetime] = mapped_column()
    status: Mapped[str] = mapped_column(String(32))

    __table_args__ = (Index("ix_brain_wait_lookup", "platform", "target_scene", "question_message", "status"),)


class BrainAction(NulSafeModel):
    """Persist one logical platform side effect before it is attempted."""

    action_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(32), ForeignKey("nonebot_plugin_ai_groupmate_braintask.task_id"))
    logical_step: Mapped[str] = mapped_column(String(128))
    effect_slot: Mapped[str] = mapped_column(String(128))
    platform: Mapped[str] = mapped_column(String(64))
    target_scene: Mapped[str] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), index=True)
    claim_token: Mapped[str | None] = mapped_column(String(32))
    lease_until: Mapped[datetime | None] = mapped_column()
    receipt_message_id: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()

    __table_args__ = (UniqueConstraint("task_id", "logical_step", "effect_slot", "platform", "target_scene", name="uq_brain_action_effect"),)


class AgentTaskRecord(NulSafeModel):
    """Private working notes for one task in its originating conversation."""

    bot_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    is_private: Mapped[bool] = mapped_column(Boolean, primary_key=True)
    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    notes: Mapped[str] = mapped_column(Text)
    round_state: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    version: Mapped[int] = mapped_column(Integer)
    completed: Mapped[bool] = mapped_column(Boolean)
    updated_at: Mapped[datetime]

    __table_args__ = (
        Index("ix_agent_task_record_list", "bot_id", "session_id", "is_private", "completed", "updated_at"),
    )


class TaskPrivateItem(NulSafeModel):
    """Recipient, internal verification and disclosure rules for one protected task value."""

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    bot_id: Mapped[str] = mapped_column(String(255))
    origin: Mapped[str] = mapped_column(String(255))
    private_origin: Mapped[bool]
    task_name: Mapped[str] = mapped_column(String(80))
    recipient: Mapped[str] = mapped_column(String(255))
    value: Mapped[str] = mapped_column(Text)
    literal: Mapped[str] = mapped_column(Text)
    verify_at_end: Mapped[bool] = mapped_column(Boolean, default=False)
    reveal_at_end: Mapped[bool]
    released: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (
        Index("ix_task_private_origin", "bot_id", "origin", "private_origin"),
        Index("ix_task_private_recipient", "bot_id", "recipient"),
    )


class TaskDelivery(NulSafeModel):
    id: Mapped[str] = mapped_column(String(32), ForeignKey("nonebot_plugin_ai_groupmate_brainaction.action_id", name="fk_task_delivery_action"), primary_key=True)
    operation_key: Mapped[str] = mapped_column(String(64), unique=True)
    bot_id: Mapped[str] = mapped_column(String(255))
    sender_bot_id: Mapped[str] = mapped_column(String(255), default=lambda ctx: ctx.get_current_parameters()["bot_id"])
    origin: Mapped[str] = mapped_column(String(255))
    private_origin: Mapped[bool]
    task_name: Mapped[str] = mapped_column(String(80))
    recipient: Mapped[str] = mapped_column(String(255))
    topic: Mapped[str] = mapped_column(String(80))
    destination_kind: Mapped[str] = mapped_column(String(12), default="private")
    relay_id: Mapped[str | None] = mapped_column(String(32), ForeignKey("nonebot_plugin_ai_groupmate_brainaction.action_id", name="fk_task_reply_action"))
    message_id = column_property(select(BrainAction.receipt_message_id).where(BrainAction.action_id == id).scalar_subquery())
    state = column_property(select(case(
        (BrainAction.status == "confirmed", "sent"),
        (BrainAction.status == "rejected", "rejected"),
        else_="unknown",
    )).where(BrainAction.action_id == id).scalar_subquery())
    reply_state: Mapped[str] = mapped_column(String(12))
    reply_event: Mapped[str | None] = mapped_column(String(255))
    feedback: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    __table_args__ = (
        Index("ix_task_delivery_inbox", "sender_bot_id", "recipient", "reply_state"),
        Index("ix_task_delivery_origin", "bot_id", "origin", "private_origin", "task_name"),
        UniqueConstraint("sender_bot_id", "recipient", "reply_event", name="uq_task_delivery_reply_event"),
    )


class BrainInteraction(NulSafeModel):
    """Confirmed human-to-Bot turn used to determine observation eligibility."""

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(64))
    bot_id: Mapped[str] = mapped_column(String(255))
    scene_id: Mapped[str] = mapped_column(String(255))
    turn_id: Mapped[str] = mapped_column(String(255))
    explicitly_addressed: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column()

    __table_args__ = (
        UniqueConstraint("platform", "bot_id", "scene_id", "turn_id", name="uq_brain_interaction_turn"),
        Index("ix_brain_interaction_scene_time", "platform", "bot_id", "scene_id", "created_at"),
    )


class BrainObservationMessage(NulSafeModel):
    """Scoped inbound text eligible for selective observation."""

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(64))
    bot_id: Mapped[str] = mapped_column(String(255))
    scene_id: Mapped[str] = mapped_column(String(255))
    message_id: Mapped[str] = mapped_column(String(255))
    reply_to: Mapped[str | None] = mapped_column(String(255))
    addressed_other: Mapped[bool] = mapped_column(Boolean, default=False)
    user_id: Mapped[str] = mapped_column(String(255))
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column()

    __table_args__ = (
        UniqueConstraint("platform", "bot_id", "scene_id", "message_id", name="uq_brain_observation_message"),
        Index("ix_brain_observation_scene_time", "platform", "bot_id", "scene_id", "created_at"),
    )


class BrainSceneObservation(NulSafeModel):
    platform: Mapped[str] = mapped_column(String(64), primary_key=True)
    bot_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    scene_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    last_message_id: Mapped[int] = mapped_column(Integer, default=0)
    next_due: Mapped[datetime] = mapped_column()
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    digest: Mapped[str] = mapped_column(Text, default="")
    source_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column()


class BrainCandidateDecision(NulSafeModel):
    task_id: Mapped[str] = mapped_column(String(32), ForeignKey("nonebot_plugin_ai_groupmate_braintask.task_id"), primary_key=True)
    observation_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    decision: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column()


class BrainObservationRun(NulSafeModel):
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(64))
    bot_id: Mapped[str] = mapped_column(String(255))
    scene_id: Mapped[str] = mapped_column(String(255))
    started_at: Mapped[datetime] = mapped_column(index=True)
    status: Mapped[str] = mapped_column(String(32))


class BrainProactive(NulSafeModel):
    """Journal one autonomous fact-to-group decision and any resulting send."""

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    platform: Mapped[str] = mapped_column(String(64))
    bot_id: Mapped[str] = mapped_column(String(255))
    source_scene: Mapped[str] = mapped_column(String(255))
    target_scene: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(32), index=True)
    content: Mapped[str | None] = mapped_column(Text)
    receipt_message_id: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()


class MediaStorage(NulSafeModel):
    """媒体资源中心化存储"""

    media_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    file_hash: Mapped[str] = mapped_column(String(64), unique=True)  # SHA-256哈希
    file_path: Mapped[str]  # 实际存储路径或URL
    created_at: Mapped[datetime] = mapped_column(default=datetime.now, index=True)
    references: Mapped[int] = mapped_column(default=1, index=True)  # 引用计数
    description: Mapped[str]
    vectorized: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    embedding_version: Mapped[int] = mapped_column(default=0, index=True)
    animation_version: Mapped[int] = mapped_column(default=0, server_default="0", index=True)
    animation_attempted_at: Mapped[datetime | None] = mapped_column(default=None)


class MediaStorageSchema(BaseModel):
    media_id: int
    file_hash: str
    file_path: str
    created_at: datetime
    references: int
    description: str
    vectorized: bool
    embedding_version: int = 0
    animation_version: int = 0
    animation_attempted_at: datetime | None = None


class StructuredMessage(NulSafeModel):
    """A complete transport message; legacy history remains a compatibility view."""

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(64))
    scope: Mapped[str] = mapped_column(String(16))
    session_id: Mapped[str] = mapped_column(String(255))
    platform_id: Mapped[str] = mapped_column(String(255))
    sender_id: Mapped[str] = mapped_column(String(255))
    sender_name: Mapped[str] = mapped_column(Text)
    sender_kind: Mapped[str] = mapped_column(String(16))
    bot_id: Mapped[str] = mapped_column(String(255))
    reply_to_id: Mapped[str | None] = mapped_column(String(255))
    parts: Mapped[list[dict]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)

    __table_args__ = (
        UniqueConstraint("platform", "scope", "session_id", "platform_id", name="uq_structured_message_scope_platform"),
        Index("ix_structured_message_session_time", "platform", "scope", "session_id", "created_at"),
    )


class DrawingJob(NulSafeModel):
    """Durable image-generation work; credentials and image bytes are never stored here."""

    job_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    platform: Mapped[str] = mapped_column(String(64))
    session_id: Mapped[str] = mapped_column(String(255))
    is_private: Mapped[bool] = mapped_column(Boolean)
    bot_id: Mapped[str] = mapped_column(String(255))
    bot_name: Mapped[str] = mapped_column(String(255))
    user_id: Mapped[str] = mapped_column(String(255))
    request_id: Mapped[str] = mapped_column(String(255))
    reply_to_id: Mapped[str | None] = mapped_column(String(255))
    fingerprint: Mapped[str] = mapped_column(String(64))
    batch_id: Mapped[str | None] = mapped_column(String(32), index=True)
    prompt: Mapped[str] = mapped_column(Text)
    reference_file_ids: Mapped[list[str]] = mapped_column(JSON)
    size: Mapped[str] = mapped_column(String(32))
    transparent_background: Mapped[bool] = mapped_column(Boolean)
    model: Mapped[str] = mapped_column(String(255))
    quality: Mapped[str] = mapped_column(String(16))
    image_options: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    endpoint_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    claim_token: Mapped[str | None] = mapped_column(String(32))
    lease_until: Mapped[datetime | None] = mapped_column()
    result_file_id: Mapped[str | None] = mapped_column(String(32))
    result_message_id: Mapped[str | None] = mapped_column(String(255))
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()
    finished_at: Mapped[datetime | None] = mapped_column()

    @validates("prompt", "bot_name")
    def _strip_nul(self, _key: str, value: str) -> str:
        return value.replace("\x00", "")

    __table_args__ = (
        UniqueConstraint("platform", "session_id", "is_private", "user_id", "request_id", "fingerprint", name="uq_drawing_job_request"),
        Index("ix_drawing_job_status_created", "status", "created_at"),
        Index("ix_drawing_job_status_lease", "status", "lease_until"),
        Index("ix_drawing_job_scope", "platform", "session_id", "is_private", "user_id", "created_at"),
    )


class OrderedDeliveryJob(NulSafeModel):
    """A durable ordered reply waiting for one or more drawing artifacts."""

    job_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    platform: Mapped[str] = mapped_column(String(64))
    session_id: Mapped[str] = mapped_column(String(255))
    is_private: Mapped[bool] = mapped_column(Boolean)
    bot_id: Mapped[str] = mapped_column(String(255))
    bot_name: Mapped[str] = mapped_column(String(255))
    user_id: Mapped[str] = mapped_column(String(255))
    request_id: Mapped[str] = mapped_column(String(255))
    reply_to_id: Mapped[str | None] = mapped_column(String(255))
    fingerprint: Mapped[str] = mapped_column(String(64))
    parts: Mapped[list[dict]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(32))
    claim_token: Mapped[str | None] = mapped_column(String(32))
    result_message_id: Mapped[str | None] = mapped_column(String(255))
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column()
    finished_at: Mapped[datetime | None] = mapped_column()

    __table_args__ = (
        UniqueConstraint("platform", "session_id", "is_private", "user_id", "request_id", "fingerprint", name="uq_ordered_delivery_request"),
        Index("ix_ordered_delivery_status_created", "status", "created_at"),
    )


class DeliveryRecoveryReceipt(NulSafeModel):
    """Idempotency marker for an acknowledged delivery's local history."""

    receipt_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column()

    __table_args__ = (Index("ix_delivery_recovery_created_at", "created_at"),)


class ChatHistory(NulSafeModel):
    msg_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(index=True)
    user_id: Mapped[str] = mapped_column(index=True)
    content_type: Mapped[str]
    content: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=datetime.now, index=True)
    user_name: Mapped[str]
    media_id: Mapped[int | None]  # 媒体消息专用
    vectorized: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    vectorized_version: Mapped[int] = mapped_column(Integer, default=0, index=True)

    @validates("content", "user_name")
    def _strip_nul(self, _key: str, value: str) -> str:
        # PostgreSQL text/varchar cannot store NUL, including in adapter nicknames.
        return value.replace("\x00", "")

    __table_args__ = (
        # 覆盖 group_memory 更新查询: WHERE session_id=? AND created_at>? AND content_type IN (...)
        Index("ix_chat_session_time", "session_id", "created_at"),
        Index("ix_chat_session_type_vector_version", "session_id", "content_type", "vectorized_version"),
        # 覆盖群内表情包热度聚合: session_id + content_type + media_id。
        Index(
            "ix_chat_session_type_media",
            "session_id",
            "content_type",
            "media_id",
        ),
    )


class HistoryMessageIndex(NulSafeModel):
    """Exact transport ID lookup for newly written compatibility history rows."""

    history_id: Mapped[int] = mapped_column(ForeignKey("nonebot_plugin_ai_groupmate_chathistory.msg_id", ondelete="CASCADE"), primary_key=True)
    platform_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(255))

    __table_args__ = (Index("ix_history_message_lookup", "session_id", "platform_id"),)


class HistoryIndexProgress(NulSafeModel):
    """Bounded historical index coverage for one existing conversation."""

    session_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    cutoff_id: Mapped[int] = mapped_column(Integer)
    last_created_at: Mapped[datetime | None] = mapped_column()
    last_history_id: Mapped[int] = mapped_column(Integer, default=0)
    complete: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column()

    __table_args__ = (Index("ix_history_index_progress_pending", "complete", "updated_at"),)


class ScheduledTask(NulSafeModel):
    """Persisted one-shot tasks. All timestamps use naive UTC in the database."""

    job_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(255))
    is_private: Mapped[bool] = mapped_column(Boolean)
    bot_id: Mapped[str | None] = mapped_column(String(255))
    bot_name: Mapped[str] = mapped_column(String(255), default="bot")
    task_type: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    run_at: Mapped[datetime]
    status: Mapped[str] = mapped_column(String(16), default="scheduled")
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    lease_until: Mapped[datetime | None]
    claim_token: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        Index("ix_scheduled_task_due", "status", "run_at"),
        Index("ix_scheduled_task_scope", "session_id", "is_private", "bot_id", "status"),
        Index("ix_scheduled_task_lease", "status", "lease_until"),
    )


class UserRelation(NulSafeModel):
    """用户关系/好感度表"""

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(index=True)
    user_name: Mapped[str]
    favorability: Mapped[int] = mapped_column(default=0)  # 好感度，默认0
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column(default=datetime.now, onupdate=datetime.now)

    @validates("user_name")
    def _strip_nul(self, _key: str, value: str) -> str:
        # Nicknames from adapters may contain NUL, which PostgreSQL rejects.
        return value.replace("\x00", "")

    def get_status_desc(self) -> str:
        """根据分数返回关系描述"""
        score = self.favorability
        if score < -70:
            return "明显疏远"
        if score < -40:
            return "保持距离"
        if score < -15:
            return "稍显克制"
        if score < 5:
            return "陌生/普通"
        if score < 25:
            return "有点熟"
        if score < 50:
            return "朋友/熟人"
        if score < 70:
            return "亲近/好友"
        if score < 90:
            return "非常亲近"
        return "最亲近的人"


class GroupMemory(NulSafeModel):
    """群体认知档案（每群一条记录）"""

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(unique=True, index=True)
    summary: Mapped[str] = mapped_column(default="")
    msg_count_at_last_update: Mapped[int] = mapped_column(default=0)
    updated_at: Mapped[datetime] = mapped_column(default=datetime.now, onupdate=datetime.now, index=True)


class AgentEvent(NulSafeModel):
    """Durable, scoped decisions about external events. Times are naive UTC."""

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    platform: Mapped[str] = mapped_column(String(64))
    bot_id: Mapped[str] = mapped_column(String(255))
    kind: Mapped[str] = mapped_column(String(64))
    actor_id: Mapped[str] = mapped_column(String(255))
    sealed_payload: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(64))
    attempts: Mapped[int]
    occurred_at: Mapped[datetime]
    review_at: Mapped[datetime | None]
    expires_at: Mapped[datetime]

    __table_args__ = (
        Index("ix_agent_event_due", "status", "review_at"),
        Index("ix_agent_event_expiry", "expires_at"),
    )


class FriendInvitation(NulSafeModel):
    """An account-specific, short-lived OneBot invitation. Timestamps in UTC."""

    sender_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    recipient: Mapped[str] = mapped_column(String(255), primary_key=True)
    token: Mapped[str] = mapped_column(String(32))
    host_id: Mapped[str] = mapped_column(String(255))
    group_id: Mapped[str] = mapped_column(String(255))
    origin: Mapped[str] = mapped_column(String(255))
    private: Mapped[bool]
    requester: Mapped[str] = mapped_column(String(255))
    task_name: Mapped[str] = mapped_column(String(80))
    version: Mapped[int]
    payload: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime]
    expires_at: Mapped[datetime]

    __table_args__ = (Index("ix_friend_invitation_status", "status", "expires_at"),)


class Initiative(NulSafeModel):
    """A bot's own local wishes, views and experiences. Times are naive UTC."""

    bot_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    title: Mapped[str] = mapped_column(String(40), primary_key=True)
    revision: Mapped[str] = mapped_column(String(32))
    kind: Mapped[str] = mapped_column(String(16))
    thought: Mapped[str] = mapped_column(Text)
    progress: Mapped[list[str] | None] = mapped_column(JSON)
    theme: Mapped[str | None] = mapped_column(String(40))
    first_attempt_at: Mapped[datetime | None]
    project: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    inspiration: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    feedback_at: Mapped[datetime | None]
    next_step: Mapped[str | None] = mapped_column(Text)
    share: Mapped[str | None] = mapped_column(Text)
    share_at: Mapped[datetime | None]
    share_retry_at: Mapped[datetime | None]
    share_review: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    sources: Mapped[list[int]] = mapped_column(JSON)
    signals: Mapped[list[str]] = mapped_column(JSON)
    peer: Mapped[str | None] = mapped_column(String(255))
    wake_at: Mapped[datetime | None]
    wake_reason: Mapped[str] = mapped_column(String(32))
    updated_at: Mapped[datetime]
    expires_at: Mapped[datetime]

    __table_args__ = (Index("ix_initiative_due", "wake_at"), Index("ix_initiative_expiry", "expires_at"),
                      Index("ix_initiative_share", "share_at"), Index("ix_initiative_feedback", "feedback_at"))


class InitiativePost(NulSafeModel):
    """Receipt of an autonomous group text. Times are naive UTC."""

    platform: Mapped[str] = mapped_column(String(64), primary_key=True)
    bot_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    message_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    title: Mapped[str] = mapped_column(String(40))
    excerpt: Mapped[str] = mapped_column(Text)
    opening: Mapped[bool] = mapped_column(Boolean)
    continued_by: Mapped[str | None] = mapped_column(String(255))
    reaction: Mapped[str | None] = mapped_column(String(16))
    engagement: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    stopped: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime]

    __table_args__ = (Index("ix_initiative_post_scope", "bot_id", "session_id", "platform", "created_at"),
                      Index("ix_initiative_post_expiry", "created_at"))


class GroupAffinity(NulSafeModel):
    """One bot's slowly learned group preference; timestamps are naive UTC."""

    bot_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    impression: Mapped[str] = mapped_column(Text, default="")
    evidence: Mapped[list[dict]] = mapped_column(JSON, default=list)
    last_message_id: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime]
    review_after: Mapped[datetime | None] = mapped_column(nullable=True)
    review_interval: Mapped[int] = mapped_column(Integer, default=900)


class ExplicitMemory(NulSafeModel):
    """Explicit user requests scoped to a conversation and bot; naive local time."""

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(255))
    user_id: Mapped[str] = mapped_column(String(255))
    bot_id: Mapped[str] = mapped_column(String(255))
    is_private: Mapped[bool] = mapped_column(Boolean)
    title: Mapped[str] = mapped_column(String(60))
    content: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))
    lifetime: Mapped[str] = mapped_column(String(16))
    source_quote: Mapped[str] = mapped_column(Text)
    source_msg_id: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    last_used_at: Mapped[datetime]
    expires_at: Mapped[datetime | None]

    __table_args__ = (
        UniqueConstraint("session_id", "user_id", "bot_id", "is_private", "title", name="uq_explicit_memory_scope_title"),
        Index("ix_explicit_memory_expiry", "lifetime", "expires_at", "last_used_at"),
    )


class TokenUsage(NulSafeModel):
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(index=True)
    session_type: Mapped[str] = mapped_column(String(16), default="group", index=True)
    user_id: Mapped[str] = mapped_column(index=True)
    user_name: Mapped[str] = mapped_column(default="")
    model: Mapped[str] = mapped_column(default="", index=True)
    request_id: Mapped[str] = mapped_column(default="", index=True)
    prompt_tokens: Mapped[int] = mapped_column(default=0)
    completion_tokens: Mapped[int] = mapped_column(default=0)
    cached_tokens: Mapped[int] = mapped_column(default=0)
    cache_creation_tokens: Mapped[int] = mapped_column(default=0)
    total_tokens: Mapped[int] = mapped_column(default=0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    agent_llm_calls: Mapped[int] = mapped_column(default=0)
    agent_tool_calls: Mapped[int] = mapped_column(default=0)
    agent_duration_ms: Mapped[int] = mapped_column(default=0)
    agent_tool_timeouts: Mapped[int] = mapped_column(default=0)
    agent_tool_timeout_tools: Mapped[list[str]] = mapped_column(JSON, default=list)
    agent_result_truncations: Mapped[int] = mapped_column(default=0)
    agent_side_effect_deduplications: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now, index=True)

    @validates("user_name")
    def _strip_nul(self, _key: str, value: str) -> str:
        # Keep usage writes safe even when they share a transaction with replies.
        return value.replace("\x00", "")

    __table_args__ = (
        Index("ix_token_usage_session_time", "session_id", "created_at"),
        Index("ix_token_usage_user_time", "user_id", "created_at"),
    )


class RuntimeConfigOverride(NulSafeModel):
    """WebUI 保存的插件配置覆盖项。"""

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    overrides: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )


class RelayInstanceIdentity(NulSafeModel):
    """Locally persisted identity used to authenticate with the relay."""

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    relay_url: Mapped[str]
    instance_id: Mapped[str] = mapped_column(unique=True)
    instance_token_ciphertext: Mapped[str] = mapped_column(Text)
    public_key_jwk: Mapped[dict[str, object]] = mapped_column(JSON)
    private_key_ciphertext: Mapped[str] = mapped_column(Text)
    key_id: Mapped[str]
    registered_at: Mapped[datetime] = mapped_column(default=datetime.now)


class PendingGroupConfig(NulSafeModel):
    """A short-lived relay ticket bound to one group or private user."""

    ticket_id: Mapped[str] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(16), default="group", index=True)
    # Kept as ``group_id`` for database compatibility. For private tickets it
    # stores the user ID; callers should use GroupModelRelay's target seam.
    group_id: Mapped[str] = mapped_column(index=True)
    operator_id: Mapped[str] = mapped_column(index=True)
    expires_at: Mapped[datetime] = mapped_column(index=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)


class GroupModelConfig(NulSafeModel):
    """Encrypted main-chat model configuration owned by one group."""

    group_id: Mapped[str] = mapped_column(primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    api_format: Mapped[str] = mapped_column(String(16), default="openai")
    base_url: Mapped[str] = mapped_column(Text)
    api_key_ciphertext: Mapped[str] = mapped_column(Text)
    chat_model: Mapped[str]
    chat_multimodal: Mapped[bool] = mapped_column(Boolean, default=True)
    reply_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    allow_global_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_by: Mapped[str]
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )
    last_tested_at: Mapped[datetime | None]
    last_test_status: Mapped[str] = mapped_column(String(32), default="untested")
    version: Mapped[int] = mapped_column(default=1)


class PrivateModelConfig(NulSafeModel):
    """Encrypted main-chat model configuration owned by one private user."""

    user_id: Mapped[str] = mapped_column(primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    api_format: Mapped[str] = mapped_column(String(16), default="openai")
    base_url: Mapped[str] = mapped_column(Text)
    api_key_ciphertext: Mapped[str] = mapped_column(Text)
    chat_model: Mapped[str]
    chat_multimodal: Mapped[bool] = mapped_column(Boolean, default=True)
    allow_global_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )
    last_tested_at: Mapped[datetime | None]
    last_test_status: Mapped[str] = mapped_column(String(32), default="untested")
    version: Mapped[int] = mapped_column(default=1)


class GlobalModelGroupUsage(NulSafeModel):
    """Current local-day public model reply usage for one group."""

    group_id: Mapped[str] = mapped_column(primary_key=True)
    usage_date: Mapped[date] = mapped_column(index=True)
    used_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )


class GlobalModelPrivateUserUsage(NulSafeModel):
    """Current local-day public model private reply usage for one user."""

    user_id: Mapped[str] = mapped_column(primary_key=True)
    usage_date: Mapped[date] = mapped_column(index=True)
    used_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )


class LastImageSearch(NulSafeModel):
    """Last search outcome for one user in one conversation."""

    session_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    result: Mapped[dict[str, object]] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(default=datetime.now)


class GoogleWebDetectionCache(NulSafeModel):
    """Normalized Web Detection result cached by the image SHA-256."""

    image_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    result: Mapped[dict[str, object]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )


class GoogleWebDetectionUsage(NulSafeModel):
    """Global per-Bot monthly request counter for the Google free-tier guard."""

    usage_month: Mapped[str] = mapped_column(String(7), primary_key=True)
    used_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        default=datetime.now,
        onupdate=datetime.now,
    )


class SerpApiImageCache(NulSafeModel):
    """Google Lens evidence, isolated from the older Vision provider cache."""

    image_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    result: Mapped[dict[str, object]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now, index=True)
    updated_at: Mapped[datetime] = mapped_column(default=datetime.now, onupdate=datetime.now)


class SerpApiImageUsage(NulSafeModel):
    """Local monthly search attempts; independent of the SerpApi account quota."""

    usage_month: Mapped[str] = mapped_column(String(7), primary_key=True)
    used_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(default=datetime.now, onupdate=datetime.now)


class ChatHistorySchema(BaseModel):
    msg_id: int
    session_id: str
    user_id: str
    content_type: str
    content: str
    created_at: datetime
    user_name: str
    media_id: int | None = None
    vectorized: bool | None = False
    vectorized_version: int = 0

    class Config:
        from_attributes = True  # ✅ 允许从 ORM 对象创建
