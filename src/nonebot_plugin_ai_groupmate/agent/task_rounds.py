"""Versioned, scoped draws. Hidden values never form part of the model's working notes."""

import re
import json
import hashlib
from copy import deepcopy
from uuid import uuid4
from typing import Literal
from secrets import SystemRandom
from datetime import datetime
from itertools import combinations
from collections import Counter

from pydantic import Field, BaseModel
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from langchain.tools import tool
from nonebot_plugin_orm import get_session

from ..model import TaskDelivery, AgentTaskRecord
from ..reply_guard import is_request_active
from .task_privacy import TaskAudience, register_items
from .tool_results import tool_failure, tool_skipped, tool_success
from .task_delivery import locked_task_record
from ..task_disclosure import ESCROW, ROUND_REF, PrivateItem, canonical

shuffle = SystemRandom().shuffle
RANKS = "23456789TJQKA"


class RoundPlan(BaseModel):
    players: list[str] = Field(
        min_length=1, max_length=32, description="按座次排列的真实用户 ID；Bot 参局时使用其真实 ID"
    )
    opening: dict[str, int] = Field(default_factory=dict, description="每人的初始虚拟筹码；不计分可省略")
    source: Literal["holdem", "custom"] = "holdem"
    pool: list[str] = Field(default_factory=list, max_length=256, description="custom 使用的公开候选词，可重复")
    hand_size: int = Field(default=1, ge=1, le=16, description="custom 每人分配几项")
    stages: list[int] = Field(default_factory=list, max_length=16, description="custom 每阶段要公开的项数")


def new_round(plan: RoundPlan):
    players = plan.players
    if len(set(players)) != len(players) or any(
        not p.strip() or len(p) > 255 or p != p.strip() or p == ESCROW for p in players
    ):
        raise ValueError("参与者 ID 必须唯一且有效。")
    opening = plan.opening or dict.fromkeys(players, 0)
    if set(opening) != set(players) or any(v < 0 for v in opening.values()):
        raise ValueError("初始余额必须覆盖每位参与者，且不能为负。")
    if plan.source == "holdem":
        if len(players) < 2 or plan.pool or plan.stages not in ([], [3, 1, 1]) or plan.hand_size not in {1, 2}:
            raise ValueError("德州使用标准牌组、两张底牌和固定翻转河阶段；只需填写 players 和 opening。")
        values = [rank + suit for rank in RANKS for suit in "cdhs"]
        count, stages, burn = 2, [3, 1, 1], 1
    else:
        values = list(plan.pool)
        count, stages, burn = plan.hand_size, plan.stages, 0
        if any(not re.fullmatch(r"[\w-]{1,64}", v) or not canonical(v).strip() for v in values) or any(
            n < 1 for n in stages
        ):
            raise ValueError("候选词限 1–64 个字母、数字、文字、下划线或连字符，每阶段至少公开一项。")
    if count * len(players) + sum(stages) + burn * len(stages) > len(values):
        raise ValueError("不放回分配所需数量超过材料池。")
    shuffle(values)
    stock = iter([{"value": v, "ref": "⟦r:" + uuid4().hex + "⟧"} for v in values])
    hands = {p: [] for p in players}
    for _ in range(count):
        for p in players:
            hands[p].append(next(stock))
    boards, burns = [], []
    for size in stages:
        burns.extend(next(stock) for _ in range(burn))
        boards.append([next(stock) for _ in range(size)])
    return {
        "plan": plan.model_dump(),
        "pool_id": hashlib.sha256(json.dumps(sorted(plan.pool), ensure_ascii=False).encode()).hexdigest()
        if plan.source == "custom"
        else None,
        "hands": hands,
        "stages": boards,
        "burns": burns,
        "stock": list(stock),
        "stage": 0,
        "status": "active",
        "opening": opening,
        "committed": dict.fromkeys(players, 0),
        "folded": [],
    }


def round_view(state, owner):
    stakes = state["committed"]
    balances = {p: v - stakes[p] for p, v in state["opening"].items()}
    pot = sum(stakes.values())
    if state["status"] == "void":
        balances, pot = state["opening"].copy(), 0
    elif state["status"] == "settled":
        balances = {p: v + state["payouts"].get(p, 0) for p, v in balances.items()}
        pot = 0
    stages = state.get("stages", [])[: state.get("stage", 0)]
    contested = len(state["opening"]) - len(state.get("folded", [])) > 1
    hands = {}
    for p, items in state.get("hands", {}).items():
        hand = {"refs": [i["ref"] for i in items]}
        if state["status"] != "void" and (
            p == owner or (contested and state["status"] in {"showdown", "settled"} and p not in state["folded"])
        ):
            hand["values"] = [i["value"] for i in items]
        hands[p] = hand
    return {
        "status": state["status"],
        "stage": state.get("stage", 0),
        "hands": hands,
        "board": [item for batch in stages for item in batch],
        "public_refs": [item["ref"] for item in stages[-1]] if stages else [],
        "opening": state["opening"],
        "committed": stakes,
        "folded": state.get("folded", []),
        "pot": pot,
        "balances": balances,
        **{k: state[k] for k in ("refund", "replacement", "payouts", "pots") if k in state},
    }


def hand_rank(cards):
    ranks = [RANKS.index(c[0]) + 2 for c in cards]
    groups = sorted(((n, r) for r, n in Counter(ranks).items()), reverse=True)
    flush = len({c[1] for c in cards}) == 1
    seq = sorted(set(ranks))
    straight = 5 if seq == [2, 3, 4, 5, 14] else seq[-1] if len(seq) == 5 and seq[-1] - seq[0] == 4 else 0
    if straight and flush:
        return (8, straight)
    if groups[0][0] == 4:
        return (7, groups[0][1], groups[1][1])
    if [n for n, _ in groups] == [3, 2]:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *sorted(ranks, reverse=True))
    if straight:
        return (4, straight)
    category = {3: 3, 2: 2 if groups[1][0] == 2 else 1, 1: 0}[groups[0][0]]
    return (category, *(r for _, r in groups))


def holdem_pots(state):
    # Seats are supplied clockwise starting with the button. Odd chips start left of it.
    players = state["plan"]["players"]
    live = [p for p in players[1:] + players[:1] if p not in state["folded"]]
    board = [i["value"] for stage in state["stages"][: state["stage"]] for i in stage]
    strengths = {}
    if len(live) > 1:
        if len(board) != 5:
            raise ValueError("仍有多名玩家，须完成河牌后比牌。")
        for p in live:
            cards = board + [i["value"] for i in state["hands"][p]]
            strengths[p] = max(hand_rank(hand) for hand in combinations(cards, 5))
    paid = dict.fromkeys(players, 0)
    pots = []
    previous = 0
    stakes = state["committed"]
    for level in sorted(set(stakes.values()) - {0}):
        contributors = [p for p in players if stakes[p] >= level]
        amount = (level - previous) * len(contributors)
        eligible = [p for p in live if p in contributors]
        if len(contributors) == 1:
            winners = contributors  # uncalled excess
        elif len(live) == 1:
            winners = live
        elif eligible:
            best = max(strengths[p] for p in eligible)
            winners = [p for p in eligible if strengths[p] == best]
        else:
            raise ValueError("边池无合法获胜者，请核对累计投入及弃牌记录。")
        share, odd = divmod(amount, len(winners))
        for index, p in enumerate(winners):
            paid[p] += share + (index < odd)
        pots.append({"amount": amount, "winners": winners})
        previous = level
    return paid, pots


async def render_material(bot_id, origin, private, name, text, recipient=None):
    """Resolve ONLY a complete system allocation, never interpolate free-form text."""
    refs = text.split()
    if not refs or not all(ROUND_REF.fullmatch(r) for r in refs):
        raise ValueError("整条正文只填本次分配的系统引用，按原顺序用空格分隔。")
    async with get_session() as db:
        row = await db.get(AgentTaskRecord, (bot_id, origin, private, name))
        state = row.round_state if row else None
        if not state or state["status"] not in {"active", "showdown"}:
            raise ValueError("该引用不属于当前有效轮次。")
        if recipient is not None:
            batches = [state["hands"].get(recipient, [])]
        else:
            batches = state["stages"][: state["stage"]]
        for index, batch in enumerate(batches):
            if refs == [i["ref"] for i in batch]:
                values = " ".join(i["value"] for i in batch)
                if state["plan"]["source"] == "custom":
                    # User-supplied tokens never override unrelated pre-existing secrets.
                    blocked = await TaskAudience(bot_id, origin, private).check(
                        values,
                        recipient or origin,
                        True if recipient is not None else private,
                        material_pool=state["pool_id"],
                    )
                    if blocked:
                        raise ValueError("这批自定义材料还受其他任务的保密规则约束。")
                if state["plan"]["source"] == "holdem":
                    label = "你的底牌" if recipient is not None else ("翻牌", "转牌", "河牌")[index]
                else:
                    label = "你的分配" if recipient is not None else "本轮公开"
                return f"{label}：{values}"
    raise ValueError("引用、接收者、材料顺序或公开阶段不匹配。")


def change_commitments(state, committed, folded):
    stakes = state["committed"]
    for p, amount in (committed or {}).items():
        if p not in stakes or not stakes[p] <= amount <= state["opening"][p]:
            raise ValueError("累计投入不能减少、超过期初余额或属于局外人。")
        if p in state["folded"] and stakes[p] != amount:
            raise ValueError("已弃牌者不能继续投入。")
        stakes[p] = amount
    additions = set(folded or [])
    if additions - stakes.keys():
        raise ValueError("弃牌者必须属于本轮。")
    state["folded"] = [p for p in stakes if p in additions or p in state["folded"]]
    if len(state["folded"]) == len(stakes):
        raise ValueError("至少保留一名参与者。")


def verify_bets(state):
    if state["plan"]["source"] != "holdem":
        return
    live = [p for p in state["opening"] if p not in state["folded"]]
    for p in live:
        due = min(state["opening"][p], max((n for other, n in state["committed"].items() if other != p), default=0))
        if len(live) > 1 and state["committed"][p] < due:
            raise ValueError("还有玩家需要跟注、全押或弃牌。")


def progress_round(state, action, committed, folded, stage, payouts):
    if state["status"] not in {"active", "showdown"}:
        raise ValueError("本轮已经结束。")
    if action == "settle":
        verify_bets(state)
        if state["plan"]["source"] == "holdem":
            if payouts is not None:
                raise ValueError("系统按牌型自动结算德州底池。")
            state["payouts"], state["pots"] = holdem_pots(state)
        else:
            if state["stage"] != len(state["stages"]):
                raise ValueError("请先完成公开阶段。")
            awards = payouts or {}
            if (
                set(awards) - state["opening"].keys()
                or any(n < 0 for n in awards.values())
                or sum(awards.values()) != sum(state["committed"].values())
            ):
                raise ValueError("分配的总额必须等于底池，并且只分给本轮成员。")
            state["payouts"] = awards
        state["status"] = "settled"
    elif state["status"] != "active":
        raise ValueError("摊牌后不能继续行动。")
    elif action == "update":
        change_commitments(state, committed, folded)
    elif action == "advance":
        verify_bets(state)
        if stage != state["stage"] + 1 or stage > len(state["stages"]) + 1:
            raise ValueError("请按顺序逐阶段公开材料。")
        if stage == len(state["stages"]) + 1:
            state["status"] = "showdown"
        else:
            state["stage"] = stage


async def insert_round(db, bot_id, origin, private, name, plan):
    state = new_round(plan)
    row = AgentTaskRecord(
        bot_id=bot_id,
        session_id=origin,
        is_private=private,
        name=name,
        version=1,
        updated_at=datetime.now(),
        completed=False,
        notes="已创建轮次，账本和材料见 round。",
        round_state=state,
    )
    db.add(row)
    await db.flush()
    protected = {item["value"] for batch in [*state["hands"].values(), *state["stages"]] for item in batch}
    await register_items(
        db,
        bot_id,
        origin,
        private,
        name,
        (PrivateItem(recipient=ESCROW, value=v, verify_at_end=False) for v in protected),
    )
    return row


def create_round_tool(bot_id, origin, private, request_id, binding):

    def result(row, action, replaced=None):
        if binding is not None:
            binding.name = row.name
        data = dict(name=row.name, version=row.version, completed=row.completed, **round_view(row.round_state, bot_id))
        if replaced:
            data["replaced_task"] = replaced
        if action == "inspect":
            return tool_success("task_read", "已读取轮次。", data={**data, "purpose": "inspect"})
        return tool_success("task_saved", "已保存到同名底稿。主持备注可用该名称和版本更新。", data=data)

    @tool("manage_task_round")
    async def manage_task_round(
        action: Literal["open", "inspect", "update", "advance", "restart", "settle"],
        name: str,
        expected_version: int = 0,
        plan: RoundPlan | None = None,
        committed: dict[str, int] | None = None,
        folded: list[str] | None = None,
        stage: int | None = None,
        new_name: str = "",
        payouts: dict[str, int] | None = None,
    ) -> str:
        """管理按任务保存的不放回抽取、分阶段公开及虚拟筹码。
        open 提供 plan，私发时只发送整手 refs，公开当前阶段只发送 public_refs。inspect 恢复原局。修改须填 expected_version。
        update 的 committed 是各人累计投入，folded 是新增弃牌者。advance 指定下一阶段序号，最后一次额外推进进入摊牌。
        settle 自动判定德州，custom 可传 payouts。restart 原子退款并换用全新名称；旧式底稿须提供已核实的 plan.opening 和 committed。
        """
        if request_id is not None and not await is_request_active(origin, request_id):
            return tool_skipped("request_expired", "原请求已结束。")
        supplied = {
            k
            for k, v in {
                "plan": plan,
                "committed": committed,
                "folded": folded,
                "stage": stage,
                "new_name": new_name or None,
                "payouts": payouts,
            }.items()
            if v is not None
        }
        accepted = {
            "open": {"plan"},
            "inspect": set(),
            "update": {"committed", "folded"},
            "advance": {"stage"},
            "restart": {"plan", "committed", "new_name"},
            "settle": {"payouts"},
        }
        if supplied - accepted[action]:
            return tool_failure(
                "invalid_round_operation",
                "该操作不接受这些字段：" + "、".join(sorted(supplied - accepted[action])),
                retryable=True,
            )
        name, new_name = name.strip(), new_name.strip()
        if any(
            not 1 <= len(n) <= 80 or "\x00" in n for n in ([name, new_name] if action == "restart" else [name])
        ) or (action == "restart" and name == new_name):
            return tool_failure("invalid_record", "请选用有效且独立的轮次名称。")
        key = (bot_id, origin, private, name)
        try:
            async with get_session() as db:
                if action == "inspect":
                    row = await db.get(AgentTaskRecord, key)
                else:
                    row = await locked_task_record(db, *key)
                successor = None
                if action == "open":
                    if plan is None or expected_version != 0:
                        raise ValueError("建局需提供 plan，版本为 0。")
                    if row:
                        if not row.round_state or row.round_state.get("plan") != plan.model_dump() or row.completed:
                            raise ValueError("任务名称已被使用，请读取原局或换名。")
                    else:
                        row = await insert_round(db, *key, plan)
                elif not row:
                    raise ValueError("本会话没有这个任务。")
                elif action == "inspect":
                    if not row.round_state:
                        raise ValueError("旧式任务请用 read_task_record 读取。")
                    return result(row, action)
                elif action == "restart" and row.round_state and row.round_state.get("replacement") == new_name:
                    successor = await db.get(AgentTaskRecord, (bot_id, origin, private, new_name))
                    if successor is None:
                        raise ValueError("未找到重开的轮次，请核实任务记录。")
                    return result(successor, action, name)
                elif expected_version != row.version:
                    return tool_failure("task_version_conflict", "请读取最新版本后再操作。", retryable=True)
                else:
                    state = deepcopy(row.round_state)
                    if action == "restart":
                        if row.completed or (state and state["status"] != "active"):
                            raise ValueError("只可作废仍在进行的轮次。")
                        if state:
                            if plan is not None or committed is not None:
                                raise ValueError("本轮已有账本，退款及新局沿用已保存的期初余额。")
                            plan = RoundPlan.model_validate(state["plan"])
                        else:
                            if (
                                not plan
                                or not plan.opening
                                or committed is None
                                or set(committed) != set(plan.players)
                                or set(plan.opening) != set(plan.players)
                            ):
                                raise ValueError("请先核对旧局每人的期初余额及实际投入，再提交完整账本。")
                            state = {
                                "opening": plan.opening,
                                "committed": dict.fromkeys(plan.players, 0),
                                "folded": [],
                            }
                            change_commitments(state, committed, None)
                        if await db.get(AgentTaskRecord, (bot_id, origin, private, new_name)):
                            raise ValueError("新任务名称已存在。")
                        successor = await insert_round(db, bot_id, origin, private, new_name, plan)
                        state.update(status="void", refund=state["committed"].copy(), replacement=new_name)
                        row.notes = "该轮已作废，退款明细及新轮名称见 round。"
                    else:
                        if not state:
                            raise ValueError("旧式任务请先核实账本后 restart。")
                        if action in {"advance", "settle"} and state["stage"]:
                            announced = await db.scalar(
                                select(func.count(TaskDelivery.id)).where(
                                    TaskDelivery.bot_id == bot_id,
                                    TaskDelivery.origin == origin,
                                    TaskDelivery.private_origin == private,
                                    TaskDelivery.task_name == name,
                                    TaskDelivery.destination_kind == "board",
                                    TaskDelivery.state == "sent",
                                )
                            )
                            if announced < state["stage"]:
                                raise ValueError(
                                    "本阶段的公共材料尚无成功回执。用 reply_user 发送 public_refs，收到回执后再推进。"
                                )
                        progress_round(state, action, committed, folded, stage, payouts)
                    if state["status"] in {"void", "settled", "showdown"}:
                        pending = await db.scalar(
                            select(TaskDelivery.id)
                            .where(
                                TaskDelivery.bot_id == bot_id,
                                TaskDelivery.origin == origin,
                                TaskDelivery.private_origin == private,
                                TaskDelivery.task_name == name,
                                TaskDelivery.state == "unknown",
                            )
                            .limit(1)
                        )
                        if pending:
                            raise ValueError("有投递回执尚未确认，核实后再结束或重开。")
                    if state["status"] == "settled":
                        row.notes = "本轮已结算，获胜者、分配明细及最终余额见 round。"
                    row.round_state = state
                    row.version += 1
                    row.updated_at = datetime.now()
                    row.completed = state["status"] in {"void", "settled"}
                response = result(
                    successor if successor is not None else row, action, name if successor is not None else None
                )
                await db.commit()
                return response
        except (ValueError, IntegrityError) as error:
            return tool_failure(
                "invalid_round_operation",
                str(error) if isinstance(error, ValueError) else "任务名称已被使用，请读回核实。",
                retryable=True,
            )

    return manage_task_round
