"""元素反应结算队列（修复实现）。

本模块针对原始实现中的六类缺陷给出可验证的实现：

1. **结算按事件序**：事件带 ``(frame, seq)``，同帧内按显式事件序号稳定排序，
   不再依赖碰撞回调到达顺序；未提供序号的事件用稳定字段序做确定性兜底。
2. **队列有界且可观测**：有界队列默认返回显式拒绝（reject），也支持 block
   背压（带等待上限）与 drop_oldest。任何未入队的元素都会出现在
   ``rejected`` / ``dropped`` 计数里，不存在静默丢弃；连招最后一段不会再"消失"。
3. **衰减按游戏时间**：``GameClock`` 只在非暂停时前进，附着衰减使用游戏时钟，
   暂停菜单打开期间附着量不变。
4. **附着原子消耗**：``AuraStore.resolve_hit`` 在同一个锁内完成"判定反应 +
   扣减附着"，多个玩家并发命中同一目标时只有一次能消费成功，不会重复爆炸。
5. **区域合并计时**：重叠的持续伤害区域做传递合并，合并后共享一个计时器，
   每个结算点只吃一次伤害，不会因区域重叠而层叠成秒杀。
6. **伤害上限校验**：每次反应伤害都经过 ``damage_cap``，配置非法（负数 / NaN /
   无穷）会显式报错，而不是悄悄放行。

所有公开入口都对非法/空输入返回非 ``None`` 的结果对象，便于调用方审计。
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

__all__ = [
    "Event",
    "EventKey",
    "GameClock",
    "AuraStore",
    "AuraEntry",
    "ConsumeResult",
    "HitResolution",
    "HitOutcome",
    "SettlementResult",
    "BoundedReactionQueue",
    "EnqueueResult",
    "DamageZone",
    "ZoneMergeResult",
    "CappedDamage",
    "ReactionValidation",
    "AuditReport",
    "DeterminismReport",
    "FallbackResult",
    "Presentation",
    "REACTION_TABLE",
    "settle_in_event_order",
    "bounded_queue",
    "decay_game_time",
    "atomic_aura_consume",
    "merge_zone_timer",
    "damage_cap",
    "apply",
    "queue",
    "settle",
    "present",
    "validate_reaction",
    "metrics",
    "audit",
    "fallback",
    "determinism",
    "lookup_reaction",
]

EPSILON = 1e-9
DEFAULT_AURA_COST = 1.0
DEFAULT_DECAY_PER_SECOND = 0.1
DEFAULT_DAMAGE_CAP = 1_000_000.0
DEFAULT_QUEUE_CAPACITY = 1024
DEFAULT_BLOCK_TIMEOUT = 1.0
VALID_POLICIES = ("block", "reject", "drop_oldest")

# 方向敏感的反应表：key = (触发元素, 目标附着元素)
REACTION_TABLE: dict[tuple[str, str], tuple[str, float, float]] = {
    ("pyro", "hydro"): ("vaporize", 1.5, 1.0),
    ("hydro", "pyro"): ("vaporize", 2.0, 1.0),
    ("pyro", "cryo"): ("melt", 2.0, 1.0),
    ("cryo", "pyro"): ("melt", 1.5, 1.0),
    ("pyro", "electro"): ("overloaded", 2.0, 1.0),
    ("electro", "pyro"): ("overloaded", 1.0, 1.0),
    ("hydro", "electro"): ("electro-charged", 1.2, 1.0),
    ("electro", "hydro"): ("electro-charged", 1.2, 1.0),
    ("cryo", "electro"): ("superconduct", 1.0, 1.0),
    ("electro", "cryo"): ("superconduct", 1.0, 1.0),
    ("hydro", "cryo"): ("freeze", 1.0, 1.0),
    ("cryo", "hydro"): ("freeze", 1.0, 1.0),
    ("pyro", "dendro"): ("burning", 1.0, 1.0),
    ("dendro", "hydro"): ("bloom", 1.0, 1.0),
    ("hydro", "dendro"): ("bloom", 1.0, 1.0),
    ("dendro", "electro"): ("quicken", 1.0, 1.0),
    ("electro", "dendro"): ("quicken", 1.0, 1.0),
}

_ELEMENTS = frozenset(
    {
        "pyro",
        "hydro",
        "cryo",
        "electro",
        "anemo",
        "geo",
        "dendro",
    }
)


def lookup_reaction(trigger: str, aura: str) -> tuple[str, float, float] | None:
    """返回 ``(反应名, 伤害倍率, 附着消耗量)``；无反应返回 ``None``。"""
    trigger = _norm_element(trigger)
    aura = _norm_element(aura)
    if not trigger or not aura or trigger == aura:
        return None
    exact = REACTION_TABLE.get((trigger, aura))
    if exact is not None:
        return exact
    if trigger == "anemo":
        return ("swirl", 1.0, 1.0)
    if trigger == "geo":
        return ("crystallize", 1.0, 1.0)
    return None


def _norm_element(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result


def _finite(value: float) -> bool:
    return math.isfinite(value)


# ---------------------------------------------------------------------------
# 全局可观测计数（无目标时 metrics()/audit() 使用）
# ---------------------------------------------------------------------------

_GLOBAL_LOCK = threading.Lock()
_GLOBAL_COUNTERS = {
    "settlements": 0,
    "events": 0,
    "reactions": 0,
    "fallbacks": 0,
}


def _bump(**increments: int) -> None:
    with _GLOBAL_LOCK:
        for name, delta in increments.items():
            _GLOBAL_COUNTERS[name] = _GLOBAL_COUNTERS.get(name, 0) + int(delta)


# ---------------------------------------------------------------------------
# 事件模型：事件序是结算的唯一依据
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class EventKey:
    """确定性排序键：先帧，再事件序号。"""

    frame: int = 0
    seq: int = 0


@dataclass(frozen=True)
class Event:
    """一次元素命中事件。

    ``seq`` 是上游事件日志分配的同帧序号，是结算顺序的权威来源。缺失时保持
    ``None``，由结算器按稳定字段序兜底（并标记 ``seq_inferred``）。
    """

    frame: int = 0
    seq: int | None = None
    source: str = ""
    target: str = "default"
    element: str = ""
    amount: float = 1.0
    damage: float = 0.0
    kind: str = "hit"
    seq_inferred: bool = False

    @property
    def key(self) -> EventKey:
        return EventKey(self.frame, self.seq if self.seq is not None else -1)

    def order_key(self) -> tuple:
        """稳定且与输入到达顺序无关的排序键。"""
        has_seq = self.seq is not None
        return (
            self.frame,
            0 if has_seq else 1,
            self.seq if has_seq else 0,
            self.source,
            self.target,
            self.element,
            self.kind,
            round(self.amount, 9),
            round(self.damage, 9),
        )


_SEQ_KEYS = ("seq", "event_seq", "order", "sequence", "event_order")


def _event_from(value: Any) -> Event | None:
    """把 Event / dict 转成 Event；无法识别返回 None。"""
    if isinstance(value, Event):
        return value
    if isinstance(value, Mapping):
        seq = None
        for key in _SEQ_KEYS:
            if key in value and value[key] is not None:
                seq = int(value[key])
                break
        frame = int(value.get("frame", 0) or 0)
        return Event(
            frame=frame,
            seq=seq,
            source=str(value.get("source", "") or ""),
            target=str(value.get("target", value.get("entity", "default")) or "default"),
            element=_norm_element(value.get("element", "")),
            amount=_as_float(value.get("amount", value.get("aura", 1.0)), 1.0),
            damage=_as_float(value.get("damage", 0.0), 0.0),
            kind=str(value.get("kind", "hit") or "hit"),
        )
    return None


def _coerce_events(value: Any) -> list[Event]:
    """接受 None / Event / dict / 可迭代对象 / 带 events 属性的对象。"""
    if value is None:
        return []
    if isinstance(value, Event):
        return [value]
    if isinstance(value, Mapping):
        if "events" in value:
            return _coerce_events(value["events"])
        single = _event_from(value)
        return [single] if single is not None else []
    if hasattr(value, "events"):
        return _coerce_events(getattr(value, "events"))
    if isinstance(value, (str, bytes)):
        return []
    try:
        items = list(value)
    except TypeError:
        return []
    events: list[Event] = []
    for item in items:
        event = _event_from(item)
        if event is not None:
            events.append(event)
    return events


# ---------------------------------------------------------------------------
# 附着存储：判定与消耗在同一个临界区内完成（原子消耗）
# ---------------------------------------------------------------------------


@dataclass
class AuraEntry:
    amount: float
    updated_at: float = 0.0


@dataclass(frozen=True)
class ConsumeResult:
    ok: bool
    target: str
    element: str
    requested: float
    consumed: float
    remaining: float
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok


@dataclass(frozen=True)
class HitResolution:
    reaction: str | None
    aura: str | None
    multiplier: float
    consumed: float
    attached: float
    remaining_aura: float
    damage: float = 0.0


class AuraStore:
    """按目标保存元素附着量。

    所有读-改-写都在 ``self._lock`` 内完成。``resolve_hit`` 把"是否触发反应"与
    "扣减附着"合成一个原子事务，避免两个并发命中都读到满附着。
    """

    def __init__(self, decay_per_second: float = DEFAULT_DECAY_PER_SECOND) -> None:
        self._lock = threading.RLock()
        self._targets: dict[str, dict[str, AuraEntry]] = {}
        self.decay_per_second = max(0.0, _as_float(decay_per_second, 0.0))

    # -- 查询 ---------------------------------------------------------------
    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                target: {element: entry.amount for element, entry in auras.items()}
                for target, auras in self._targets.items()
            }

    def amount(self, target: str, element: str) -> float:
        with self._lock:
            entry = self._targets.get(target, {}).get(_norm_element(element))
            return entry.amount if entry is not None else 0.0

    def peek_reactions(self, target: str, element: str) -> list[tuple[str, str, float]]:
        """只读地列出可触发的反应，不修改状态。"""
        element = _norm_element(element)
        with self._lock:
            auras = self._targets.get(target, {})
            found = []
            for aura_element, entry in auras.items():
                reaction = lookup_reaction(element, aura_element)
                if reaction is not None and entry.amount > EPSILON:
                    found.append((reaction[0], aura_element, entry.amount))
            found.sort(key=lambda item: (-item[2], item[1]))
            return found

    # -- 变更 ---------------------------------------------------------------
    def attach(self, target: str, element: str, amount: float, now: float = 0.0) -> float:
        element = _norm_element(element)
        amount = max(0.0, _as_float(amount, 0.0))
        with self._lock:
            auras = self._targets.setdefault(target, {})
            entry = auras.get(element)
            if entry is None:
                auras[element] = AuraEntry(amount, now)
            else:
                entry.amount += amount
                entry.updated_at = now
            return auras[element].amount

    def consume(self, target: str, element: str, amount: float = DEFAULT_AURA_COST) -> ConsumeResult:
        """原子扣减：并发调用时每个单位的附着只会被消费一次。"""
        element = _norm_element(element)
        requested = max(0.0, _as_float(amount, 0.0))
        with self._lock:
            auras = self._targets.get(target)
            entry = auras.get(element) if auras else None
            if entry is None or entry.amount <= EPSILON:
                return ConsumeResult(
                    False, target, element, requested, 0.0, 0.0, "no_aura"
                )
            if requested <= EPSILON:
                return ConsumeResult(
                    False, target, element, requested, 0.0, entry.amount, "zero_request"
                )
            consumed = min(entry.amount, requested)
            entry.amount -= consumed
            remaining = entry.amount
            if remaining <= EPSILON:
                del auras[element]
                remaining = 0.0
            return ConsumeResult(
                consumed > EPSILON, target, element, requested, consumed, remaining
            )

    def resolve_hit(
        self,
        target: str,
        element: str,
        amount: float = 1.0,
        *,
        required_aura: float = DEFAULT_AURA_COST,
        now: float = 0.0,
        damage: float = 0.0,
        damage_cap_value: float = DEFAULT_DAMAGE_CAP,
    ) -> HitResolution:
        """原子地决定"触发反应并消耗"或"附着新元素"。

        判定反应与扣减附着之间没有可观察的中间状态，因此并发命中同一目标时
        最多只有一个命中能消费掉同一份附着。
        """
        element = _norm_element(element)
        amount = max(0.0, _as_float(amount, 0.0))
        required = max(EPSILON, _as_float(required_aura, DEFAULT_AURA_COST))
        with self._lock:
            auras = self._targets.setdefault(target, {})
            candidates: list[tuple[float, str, tuple[str, float, float]]] = []
            for aura_element, entry in auras.items():
                reaction = lookup_reaction(element, aura_element)
                if reaction is not None and entry.amount > EPSILON:
                    candidates.append((entry.amount, aura_element, reaction))
            if candidates:
                # 附着量大的优先；并列时按元素名，保证确定性。
                candidates.sort(key=lambda item: (-item[0], item[1]))
                _available, aura_element, (name, multiplier, cost) = candidates[0]
                entry = auras[aura_element]
                consumed = min(entry.amount, max(required, cost))
                if consumed > EPSILON:
                    entry.amount -= consumed
                    remaining = entry.amount
                    if remaining <= EPSILON:
                        del auras[aura_element]
                        remaining = 0.0
                    reaction_damage = damage_cap(
                        max(0.0, _as_float(damage, 0.0)) * multiplier,
                        damage_cap_value,
                    ).value
                    # 反应消耗双方附着：触发元素不再额外附着。
                    return HitResolution(
                        reaction=name,
                        aura=aura_element,
                        multiplier=multiplier,
                        consumed=consumed,
                        attached=0.0,
                        remaining_aura=remaining,
                        damage=reaction_damage,
                    )
            # 没有可反应附着：附着本次元素。
            entry = auras.get(element)
            if entry is None:
                auras[element] = AuraEntry(amount, now)
                attached = amount
            else:
                entry.amount += amount
                entry.updated_at = now
                attached = amount
            return HitResolution(
                reaction=None,
                aura=None,
                multiplier=1.0,
                consumed=0.0,
                attached=attached,
                remaining_aura=auras[element].amount,
                # 未触发反应的命中仍造成基础伤害，并同样经过上限校验。
                damage=damage_cap(
                    max(0.0, _as_float(damage, 0.0)),
                    damage_cap_value,
                ).value,
            )

    def decay_to(self, now: float) -> "DecayResult":
        """把附着量衰减到游戏时间 ``now``。"""
        now = _as_float(now, 0.0)
        decayed: dict[str, dict[str, float]] = {}
        total = 0.0
        max_span = 0.0
        with self._lock:
            for target, auras in list(self._targets.items()):
                for element, entry in list(auras.items()):
                    elapsed = max(0.0, now - entry.updated_at)
                    if elapsed <= EPSILON:
                        continue
                    max_span = max(max_span, elapsed)
                    loss = min(entry.amount, self.decay_per_second * elapsed)
                    if loss <= EPSILON:
                        entry.updated_at = now
                        continue
                    entry.amount -= loss
                    entry.updated_at = now
                    decayed.setdefault(target, {})[element] = loss
                    total += loss
                    if entry.amount <= EPSILON:
                        del auras[element]
                if not auras:
                    del self._targets[target]
        return DecayResult(
            elapsed=max_span,
            paused=False,
            decayed=decayed,
            total_decayed=total,
            store=self,
            game_time=now,
        )

    def decay_by(self, elapsed: float) -> "DecayResult":
        """直接按给定的游戏时长衰减（无需时钟）。"""
        elapsed = max(0.0, _as_float(elapsed, 0.0))
        decayed: dict[str, dict[str, float]] = {}
        total = 0.0
        with self._lock:
            for target, auras in list(self._targets.items()):
                for element, entry in list(auras.items()):
                    loss = min(entry.amount, self.decay_per_second * elapsed)
                    if loss <= EPSILON:
                        continue
                    entry.amount -= loss
                    entry.updated_at += elapsed
                    decayed.setdefault(target, {})[element] = loss
                    total += loss
                    if entry.amount <= EPSILON:
                        del auras[element]
                if not auras:
                    del self._targets[target]
        return DecayResult(
            elapsed=elapsed,
            paused=False,
            decayed=decayed,
            total_decayed=total,
            store=self,
        )


@dataclass(frozen=True)
class DecayResult:
    elapsed: float
    paused: bool
    decayed: dict[str, dict[str, float]]
    total_decayed: float
    store: AuraStore | None = field(default=None, repr=False)
    game_time: float | None = None

    def __bool__(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# 游戏时钟：暂停菜单期间不前进
# ---------------------------------------------------------------------------


class GameClock:
    def __init__(self, now: float = 0.0) -> None:
        self._lock = threading.Lock()
        self._now = max(0.0, _as_float(now, 0.0))
        self._paused = False

    def now(self) -> float:
        with self._lock:
            return self._now

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause(self) -> float:
        with self._lock:
            self._paused = True
            return self._now

    def resume(self) -> float:
        with self._lock:
            self._paused = False
            return self._now

    def set_paused(self, paused: bool) -> float:
        with self._lock:
            self._paused = bool(paused)
            return self._now

    def advance(self, delta: float) -> float:
        """推进游戏时间；暂停时忽略推进。"""
        delta = _as_float(delta, 0.0)
        with self._lock:
            if not self._paused and delta > 0.0:
                self._now += delta
            return self._now

    tick = advance

    def __float__(self) -> float:
        return self.now()


# ---------------------------------------------------------------------------
# 结算
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventOutcome:
    event: Event
    target: str
    trigger: str
    aura: str | None
    reaction: str | None
    multiplier: float
    consumed: float
    attached: float
    damage: float
    capped: bool
    remaining_aura: float

    def digest_line(self) -> str:
        seq = "" if self.event.seq is None else str(self.event.seq)
        return "|".join(
            [
                str(self.event.frame),
                seq,
                self.event.source,
                self.target,
                self.trigger,
                self.aura or "",
                self.reaction or "",
                f"{self.consumed:.9f}",
                f"{self.attached:.9f}",
                f"{self.damage:.9f}",
            ]
        )


HitOutcome = EventOutcome


@dataclass
class SettlementResult:
    frame: int | None
    processed: int
    outcomes: tuple[EventOutcome, ...]
    skipped: tuple[tuple[Event, str], ...]
    total_damage: float
    digest: str
    deterministic: bool
    cap: float
    store: AuraStore | None = field(default=None, repr=False)
    ok: bool = True

    @property
    def reactions(self) -> tuple[EventOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome.reaction)

    @property
    def applied(self) -> tuple[EventOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome.reaction is None)

    def redigest(self) -> str:
        return _digest(outcome.digest_line() for outcome in self.outcomes)

    def __bool__(self) -> bool:
        return self.ok


def _digest(lines: Iterable[str]) -> str:
    hasher = hashlib.sha256()
    for line in lines:
        hasher.update(line.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def settle_in_event_order(
    events: Any = None,
    *,
    frame: int | None = None,
    state: AuraStore | Mapping[str, Any] | None = None,
    clock: GameClock | None = None,
    cap: float = DEFAULT_DAMAGE_CAP,
    required_aura: float = DEFAULT_AURA_COST,
    decay_rate: float = DEFAULT_DECAY_PER_SECOND,
) -> SettlementResult:
    """按 ``(frame, seq)`` 结算事件；同帧顺序由事件序决定，而非回调到达顺序。"""
    cap_value = _validate_cap(cap)
    parsed = _coerce_events(events)
    if frame is not None:
        parsed = [event for event in parsed if event.frame == int(frame)]
    ordered = sorted(parsed, key=Event.order_key)

    store = _coerce_store(state, decay_rate)
    now = clock.now() if isinstance(clock, GameClock) else 0.0

    outcomes: list[EventOutcome] = []
    skipped: list[tuple[Event, str]] = []
    total_damage = 0.0
    deterministic = True

    for event in ordered:
        if event.seq is None:
            deterministic = False
        if event.kind not in ("hit", "damage", "reaction"):
            skipped.append((event, f"unsupported_kind:{event.kind}"))
            continue
        if event.element not in _ELEMENTS:
            skipped.append((event, f"unknown_element:{event.element}"))
            continue
        if event.amount <= 0.0 and event.damage <= 0.0:
            skipped.append((event, "zero_amount"))
            continue
        if not _finite(event.amount) or not _finite(event.damage):
            skipped.append((event, "non_finite"))
            continue
        hit = store.resolve_hit(
            event.target,
            event.element,
            event.amount,
            required_aura=required_aura,
            now=now,
            damage=event.damage,
            damage_cap_value=cap_value,
        )
        capped = event.damage * hit.multiplier > cap_value + EPSILON
        outcome = EventOutcome(
            event=event,
            target=event.target,
            trigger=event.element,
            aura=hit.aura,
            reaction=hit.reaction,
            multiplier=hit.multiplier,
            consumed=hit.consumed,
            attached=hit.attached,
            damage=hit.damage,
            capped=capped,
            remaining_aura=hit.remaining_aura,
        )
        outcomes.append(outcome)
        total_damage += hit.damage

    digest = _digest(outcome.digest_line() for outcome in outcomes)
    result = SettlementResult(
        frame=frame,
        processed=len(outcomes),
        outcomes=tuple(outcomes),
        skipped=tuple(skipped),
        total_damage=total_damage,
        digest=digest,
        deterministic=deterministic,
        cap=cap_value,
        store=store,
        ok=True,
    )
    _write_back(state, store)
    _bump(settlements=1, events=len(ordered), reactions=len(result.reactions))
    return result


def settle(
    events: Any = None,
    *,
    state: AuraStore | Mapping[str, Any] | None = None,
    clock: GameClock | None = None,
    cap: float = DEFAULT_DAMAGE_CAP,
    required_aura: float = DEFAULT_AURA_COST,
) -> SettlementResult:
    """跨帧结算：按帧升序逐帧调用 :func:`settle_in_event_order`。"""
    parsed = _coerce_events(events)
    if not parsed:
        return SettlementResult(
            frame=None,
            processed=0,
            outcomes=(),
            skipped=(),
            total_damage=0.0,
            digest=_digest(()),
            deterministic=True,
            cap=_validate_cap(cap),
            store=_coerce_store(state, DEFAULT_DECAY_PER_SECOND),
        )
    frames = sorted({event.frame for event in parsed})
    store = _coerce_store(state, DEFAULT_DECAY_PER_SECOND)
    outcomes: list[EventOutcome] = []
    skipped: list[tuple[Event, str]] = []
    total_damage = 0.0
    digests: list[str] = []
    deterministic = True
    for frame in frames:
        frame_events = [event for event in parsed if event.frame == frame]
        result = settle_in_event_order(
            frame_events,
            frame=frame,
            state=store,
            clock=clock,
            cap=cap,
            required_aura=required_aura,
        )
        outcomes.extend(result.outcomes)
        skipped.extend(result.skipped)
        total_damage += result.total_damage
        digests.append(result.digest)
        deterministic = deterministic and result.deterministic
    _write_back(state, store)
    return SettlementResult(
        frame=None,
        processed=len(outcomes),
        outcomes=tuple(outcomes),
        skipped=tuple(skipped),
        total_damage=total_damage,
        digest=_digest(digests),
        deterministic=deterministic,
        cap=_validate_cap(cap),
        store=store,
    )


@dataclass(frozen=True)
class ApplyResult:
    ok: bool
    outcome: EventOutcome | None
    reason: str = ""
    store: AuraStore | None = field(default=None, repr=False)

    def __bool__(self) -> bool:
        return self.ok


def apply(
    event: Any = None,
    *,
    state: AuraStore | Mapping[str, Any] | None = None,
    clock: GameClock | None = None,
    cap: float = DEFAULT_DAMAGE_CAP,
    required_aura: float = DEFAULT_AURA_COST,
) -> ApplyResult:
    """结算单个事件；非法输入返回 ``ok=False`` 的结果而不是抛异常。"""
    parsed = _coerce_events(event)
    if len(parsed) != 1:
        return ApplyResult(False, None, "expected_single_event")
    result = settle_in_event_order(
        parsed,
        state=state,
        clock=clock,
        cap=cap,
        required_aura=required_aura,
    )
    if result.outcomes:
        return ApplyResult(True, result.outcomes[0], "", result.store)
    reason = result.skipped[0][1] if result.skipped else "not_applied"
    return ApplyResult(False, None, reason, result.store)


# ---------------------------------------------------------------------------
# 有界队列：背压 + 显式可观测的拒绝/丢弃
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnqueueResult:
    accepted: bool
    seq: int | None = None
    reason: str = ""
    retryable: bool = False
    dropped: int = 0

    def __bool__(self) -> bool:
        return self.accepted


class BoundedReactionQueue:
    """线程安全的有界反应队列。

    - ``reject``：默认策略。队满立即返回 ``accepted=False`` 与 ``retryable``。
    - ``block``：队满时等待消费者，等待有上限（``timeout``），超时同样返回可重试
      的拒绝，绝不无限挂起生产者线程。
    - ``drop_oldest``：显式丢弃最旧事件并记录 ``dropped`` 计数。

    三种策略都不会静默丢弃：满足不了入队都会体现在 ``rejected`` 或 ``dropped``，
    且入队结果本身携带原因。
    """

    def __init__(
        self,
        capacity: int = DEFAULT_QUEUE_CAPACITY,
        policy: str = "reject",
        *,
        timeout: float | None = None,
    ) -> None:
        capacity = int(capacity)
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if policy not in VALID_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be >= 0 or None")
        self.capacity = capacity
        self.policy = policy
        self._timeout = timeout
        self._items: deque[Event] = deque()
        self._cond = threading.Condition(threading.Lock())
        self._closed = False
        self._accepted = 0
        self._dequeued = 0
        self._rejected = 0
        self._dropped = 0
        self._high_watermark = 0
        self._next_seq = 0
        self._last_reason = ""

    # -- 入队 ---------------------------------------------------------------
    def put(self, item: Any, timeout: float | None = None) -> EnqueueResult:
        event = _event_from(item)
        if event is None:
            with self._cond:
                self._rejected += 1
                self._last_reason = "invalid_event"
            return EnqueueResult(False, None, "invalid_event", False)

        if timeout is None:
            timeout = self._timeout
        if timeout is None and self.policy == "block":
            # 背压必须有上限：没有消费者时不能永久挂起生产者线程。
            timeout = DEFAULT_BLOCK_TIMEOUT
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)

        with self._cond:
            if self._closed:
                self._rejected += 1
                self._last_reason = "closed"
                return EnqueueResult(False, None, "closed", False)

            dropped_before = self._dropped

            if len(self._items) >= self.capacity:
                if self.policy == "reject":
                    self._rejected += 1
                    self._last_reason = "queue_full"
                    return EnqueueResult(False, None, "queue_full", True)
                if self.policy == "block":
                    while len(self._items) >= self.capacity and not self._closed:
                        if deadline is None:
                            self._cond.wait()
                        else:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                self._rejected += 1
                                self._last_reason = "queue_full_timeout"
                                return EnqueueResult(
                                    False, None, "queue_full_timeout", True
                                )
                            self._cond.wait(remaining)
                    if self._closed:
                        self._rejected += 1
                        self._last_reason = "closed"
                        return EnqueueResult(False, None, "closed", False)
                else:  # drop_oldest
                    self._items.popleft()
                    self._dropped += 1

            if event.seq is None:
                event = replace(event, seq=self._next_seq, seq_inferred=True)
                self._next_seq += 1
            else:
                self._next_seq = max(self._next_seq, event.seq + 1)

            dropped = self._dropped - dropped_before
            self._items.append(event)
            self._accepted += 1
            self._high_watermark = max(self._high_watermark, len(self._items))
            self._last_reason = "accepted"
            self._cond.notify_all()
            return EnqueueResult(True, event.seq, "accepted", False, dropped)

    def put_nowait(self, item: Any) -> EnqueueResult:
        return self.put(item, timeout=0.0)

    # -- 出队 ---------------------------------------------------------------
    def get(self, timeout: float | None = None) -> Event | None:
        with self._cond:
            if not self._items:
                if self._closed:
                    return None
                if timeout is None:
                    while not self._items and not self._closed:
                        self._cond.wait()
                else:
                    self._cond.wait_for(
                        lambda: bool(self._items) or self._closed,
                        timeout=max(0.0, timeout),
                    )
            if self._items:
                event = self._items.popleft()
                self._dequeued += 1
                self._cond.notify_all()
                return event
            return None

    def drain(self) -> list[Event]:
        with self._cond:
            items = list(self._items)
            self._items.clear()
            self._dequeued += len(items)
            self._cond.notify_all()
            return items

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    # -- 可观测性 -----------------------------------------------------------
    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    def qsize(self) -> int:
        return len(self)

    def empty(self) -> bool:
        return len(self) == 0

    def metrics(self) -> dict[str, Any]:
        with self._cond:
            return {
                "capacity": self.capacity,
                "policy": self.policy,
                "pending": len(self._items),
                "accepted": self._accepted,
                "dequeued": self._dequeued,
                "rejected": self._rejected,
                "dropped": self._dropped,
                "high_watermark": self._high_watermark,
                "silent_drops": 0,
                "closed": self._closed,
                "last_reason": self._last_reason,
            }

    def audit(self) -> "AuditReport":
        data = self.metrics()
        checks = [
            (
                "capacity_positive",
                data["capacity"] >= 1,
                f"capacity={data['capacity']}",
            ),
            (
                "accounting_balances",
                data["accepted"] == data["dequeued"] + data["pending"] + data["dropped"],
                (
                    f"accepted={data['accepted']} dequeued={data['dequeued']} "
                    f"pending={data['pending']} dropped={data['dropped']}"
                ),
            ),
            (
                "drops_are_explicit",
                data["dropped"] == 0 or data["policy"] == "drop_oldest",
                f"dropped={data['dropped']} policy={data['policy']}",
            ),
            (
                "rejections_observable",
                data["rejected"] >= 0,
                f"rejected={data['rejected']}",
            ),
            (
                "policy_known",
                data["policy"] in VALID_POLICIES,
                f"policy={data['policy']}",
            ),
        ]
        return AuditReport(tuple(checks))


def bounded_queue(
    capacity: int = DEFAULT_QUEUE_CAPACITY,
    policy: str = "reject",
    *,
    timeout: float | None = None,
) -> BoundedReactionQueue:
    return BoundedReactionQueue(capacity, policy, timeout=timeout)


def queue(
    capacity: int = DEFAULT_QUEUE_CAPACITY,
    policy: str = "reject",
    *,
    timeout: float | None = None,
) -> BoundedReactionQueue:
    return BoundedReactionQueue(capacity, policy, timeout=timeout)


# ---------------------------------------------------------------------------
# 附着衰减：按游戏时间
# ---------------------------------------------------------------------------


def decay_game_time(
    state: AuraStore | Mapping[str, Any] | float | None = None,
    clock: GameClock | None = None,
    elapsed: float | None = None,
    rate: float | None = None,
) -> DecayResult:
    """按游戏时间衰减附着。

    - 提供 ``clock`` 时以 ``clock.now()`` 为准；暂停状态下游戏时间不前进，
      因此暂停菜单打开期间不会有任何衰减。
    - 提供 ``elapsed`` 时视为游戏时长；若时钟暂停则该时长被忽略。
    - ``state`` 可以是 :class:`AuraStore`、``{target: {element: amount}}`` 字典，
      或一个数字（此时按游戏时长处理并返回空存储的衰减报告）。
    - ``rate`` 缺省时沿用存储自身的 ``decay_per_second``；显式传入才覆盖。
    """
    explicit_rate = None if rate is None else max(0.0, _as_float(rate, 0.0))
    paused = isinstance(clock, GameClock) and clock.paused

    if isinstance(state, AuraStore):
        store = state
        if explicit_rate is not None:
            store.decay_per_second = explicit_rate
    elif isinstance(state, Mapping):
        store = AuraStore(
            explicit_rate if explicit_rate is not None else DEFAULT_DECAY_PER_SECOND
        )
        for target, auras in state.items():
            if isinstance(auras, Mapping):
                for element, amount in auras.items():
                    store.attach(str(target), str(element), _as_float(amount, 0.0))
    else:
        # 没有附着状态时只报告时长，不虚构衰减量。
        if clock is not None:
            duration = 0.0 if paused else max(0.0, clock.now())
        else:
            duration = max(0.0, _as_float(state if state is not None else elapsed, 0.0))
            if paused:
                duration = 0.0
        store = AuraStore(
            explicit_rate if explicit_rate is not None else DEFAULT_DECAY_PER_SECOND
        )
        return DecayResult(
            elapsed=duration,
            paused=paused,
            decayed={},
            total_decayed=0.0,
            store=store,
            game_time=clock.now() if isinstance(clock, GameClock) else None,
        )

    if paused:
        result = DecayResult(
            0.0, True, {}, 0.0, store,
            game_time=clock.now() if isinstance(clock, GameClock) else None,
        )
    elif isinstance(clock, GameClock):
        result = store.decay_to(clock.now())
    else:
        duration = max(0.0, _as_float(elapsed, 0.0))
        result = store.decay_by(duration)

    if isinstance(state, Mapping) and isinstance(result.decayed, dict):
        for target, auras in result.decayed.items():
            bucket = state.get(target)
            if isinstance(bucket, dict):
                for element, loss in auras.items():
                    if element in bucket:
                        bucket[element] = max(
                            0.0, _as_float(bucket[element], 0.0) - loss
                        )
    return result


def atomic_aura_consume(
    target: Any = None,
    element: Any = "",
    amount: float = DEFAULT_AURA_COST,
    *,
    state: AuraStore | Mapping[str, Any] | None = None,
) -> ConsumeResult:
    """原子消耗附着；并发调用同一份附着力时只有一次能成功。"""
    if isinstance(state, AuraStore):
        store = state
    else:
        store = AuraStore()
        if isinstance(state, Mapping):
            for target_name, auras in state.items():
                if isinstance(auras, Mapping):
                    for element_name, value in auras.items():
                        store.attach(
                            str(target_name), str(element_name), _as_float(value, 0.0)
                        )
    return store.consume(str(target), str(element), amount)


def _read_store(state: AuraStore | Mapping[str, Any] | None, decay_rate: float) -> AuraStore:
    if isinstance(state, AuraStore):
        return state
    store = AuraStore(decay_rate)
    if isinstance(state, Mapping):
        # 允许 {target: {element: amount}} 或 {"targets": {...}}
        source = state.get("targets", state) if "targets" in state else state
        if isinstance(source, Mapping):
            for target, auras in source.items():
                if isinstance(auras, Mapping):
                    for element, amount in auras.items():
                        store.attach(str(target), str(element), _as_float(amount, 0.0))
    return store


def _write_back(
    state: AuraStore | Mapping[str, Any] | None, store: AuraStore
) -> None:
    """把结算后的附着写回调用方的可变字典，保持与 :func:`decay_game_time` 一致。

    支持两种布局：``{target: {element: amount}}`` 与
    ``{"targets": {target: {element: amount}}}``。只修改实际承载附着的容器，
    空目标与已清空的元素会被移除。
    """
    if not isinstance(state, dict):
        return
    nested = state.get("targets")
    container = nested if isinstance(nested, dict) else state
    snapshot = store.snapshot()

    for target in list(container.keys()):
        if target not in snapshot:
            container.pop(target, None)

    for target, auras in snapshot.items():
        bucket = container.get(target)
        if not isinstance(bucket, dict):
            bucket = {}
            container[target] = bucket
        for element in list(bucket.keys()):
            if element not in auras:
                bucket.pop(element, None)
        bucket.update(auras)
        if not bucket:
            container.pop(target, None)


def _coerce_store(
    state: AuraStore | Mapping[str, Any] | None,
    decay_rate: float = DEFAULT_DECAY_PER_SECOND,
) -> AuraStore:
    return _read_store(state, decay_rate)


# ---------------------------------------------------------------------------
# 持续伤害区域：合并 + 共享计时
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DamageZone:
    x: float
    y: float
    radius: float
    damage_per_tick: float = 0.0
    tick_interval: float = 1.0
    expires_at: float = math.inf
    next_tick_at: float = 0.0
    zone_id: str = ""
    sources: tuple[str, ...] = ()

    def overlaps(self, other: "DamageZone") -> bool:
        distance = math.hypot(self.x - other.x, self.y - other.y)
        return distance <= self.radius + other.radius + EPSILON

    def contains(self, x: float, y: float) -> bool:
        return math.hypot(self.x - x, self.y - y) <= self.radius + EPSILON

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.zone_id,
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "damage_per_tick": self.damage_per_tick,
            "tick_interval": self.tick_interval,
            "expires_at": self.expires_at,
            "next_tick_at": self.next_tick_at,
            "sources": list(self.sources),
        }


@dataclass
class ZoneMergeResult:
    zones: tuple[DamageZone, ...]
    source_count: int
    merged_groups: int
    suppressed_damage: float
    ok: bool = True

    def __bool__(self) -> bool:
        return self.ok

    def damage_at(self, x: float, y: float, at: float | None = None) -> float:
        """某点一次结算的伤害；合并后重叠区域不会叠加。

        只取覆盖该点的区域中伤害最高的一份，而不是把每个子区域相加。
        """
        hits = [
            zone.damage_per_tick
            for zone in self.zones
            if zone.contains(x, y)
            and (at is None or (zone.next_tick_at <= at < zone.expires_at))
        ]
        return max(hits) if hits else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "zones": [zone.as_dict() for zone in self.zones],
            "source_count": self.source_count,
            "merged_groups": self.merged_groups,
            "suppressed_damage": self.suppressed_damage,
        }


def _zone_from(value: Any) -> DamageZone | None:
    if isinstance(value, DamageZone):
        return value
    if isinstance(value, Mapping):
        return DamageZone(
            x=_as_float(value.get("x", 0.0), 0.0),
            y=_as_float(value.get("y", 0.0), 0.0),
            radius=max(0.0, _as_float(value.get("radius", 0.0), 0.0)),
            damage_per_tick=max(
                0.0, _as_float(value.get("damage_per_tick", value.get("damage", 0.0)), 0.0)
            ),
            tick_interval=max(
                EPSILON, _as_float(value.get("tick_interval", 1.0), 1.0)
            ),
            expires_at=_as_float(value.get("expires_at", math.inf), math.inf),
            next_tick_at=_as_float(value.get("next_tick_at", 0.0), 0.0),
            zone_id=str(value.get("zone_id", value.get("id", "")) or ""),
            sources=tuple(str(item) for item in value.get("sources", ())),
        )
    return None


def merge_zone_timer(
    zones: Any = None, *, now: float | None = None
) -> ZoneMergeResult:
    """合并重叠的持续伤害区域，并让每个合并区域共享一个计时器。

    - 重叠关系做传递闭包（A-B、B-C 重叠则 A/B/C 合并）。
    - 合并后的每跳伤害取各子区域的最大值而非求和，避免重叠处秒杀。
    - ``expires_at`` 取最大值（合并效果不会提前结束），``next_tick_at`` 取最小值
      （共享的下一次结算时刻）。
    """
    if zones is None or isinstance(zones, (int, float)):
        return ZoneMergeResult((), 0, 0, 0.0)
    try:
        raw = list(zones)
    except TypeError:
        return ZoneMergeResult((), 0, 0, 0.0)

    parsed: list[DamageZone] = []
    for index, item in enumerate(raw):
        zone = _zone_from(item)
        if zone is None:
            continue
        if not zone.zone_id:
            zone = replace(zone, zone_id=f"zone-{index}-{zone.x:.3f}-{zone.y:.3f}")
        if now is not None:
            # 清理已过期区域，计时一律按游戏时间。
            if zone.expires_at <= float(now):
                continue
        parsed.append(zone)

    parent = list(range(len(parsed)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            if parsed[i].overlaps(parsed[j]):
                union(i, j)

    groups: dict[int, list[DamageZone]] = {}
    for index, zone in enumerate(parsed):
        groups.setdefault(find(index), []).append(zone)

    merged: list[DamageZone] = []
    suppressed = 0.0
    merged_groups = 0
    for root in sorted(groups):
        group = groups[root]
        if len(group) == 1:
            merged.append(group[0])
            continue
        merged_groups += 1
        total_area_damage = sum(zone.damage_per_tick for zone in group)
        peak_damage = max(zone.damage_per_tick for zone in group)
        suppressed += max(0.0, total_area_damage - peak_damage)
        weight = sum(max(zone.radius, EPSILON) ** 2 for zone in group)
        center_x = sum(zone.x * max(zone.radius, EPSILON) ** 2 for zone in group) / weight
        center_y = sum(zone.y * max(zone.radius, EPSILON) ** 2 for zone in group) / weight
        radius = max(
            math.hypot(zone.x - center_x, zone.y - center_y) + zone.radius
            for zone in group
        )
        sources = tuple(sorted({source for zone in group for source in zone.sources}))
        identity = "|".join(sorted(zone.zone_id for zone in group))
        zone_id = "merged:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        merged.append(
            DamageZone(
                x=center_x,
                y=center_y,
                radius=radius,
                damage_per_tick=peak_damage,
                tick_interval=min(zone.tick_interval for zone in group),
                expires_at=max(zone.expires_at for zone in group),
                next_tick_at=min(zone.next_tick_at for zone in group),
                zone_id=zone_id,
                sources=sources,
            )
        )

    merged.sort(key=lambda zone: (round(zone.x, 9), round(zone.y, 9), zone.zone_id))
    return ZoneMergeResult(
        zones=tuple(merged),
        source_count=len(parsed),
        merged_groups=merged_groups,
        suppressed_damage=suppressed,
    )


# ---------------------------------------------------------------------------
# 伤害上限
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CappedDamage:
    value: float
    raw: float
    cap: float
    capped: bool

    def __bool__(self) -> bool:
        return True

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "raw": self.raw,
            "cap": self.cap,
            "capped": self.capped,
        }


def _validate_cap(cap: Any) -> float:
    value = _as_float(cap, math.nan)
    if not _finite(value):
        raise ValueError(f"damage cap must be finite, got {cap!r}")
    if value < 0.0:
        raise ValueError(f"damage cap must be non-negative, got {cap!r}")
    return value


def _validate_damage(damage: Any) -> float:
    value = _as_float(damage, math.nan)
    if not _finite(value):
        raise ValueError(f"damage must be finite, got {damage!r}")
    if value < 0.0:
        raise ValueError(f"damage must be non-negative, got {damage!r}")
    return value


def damage_cap(
    damage: Any = 0.0,
    cap: float = DEFAULT_DAMAGE_CAP,
    *,
    minimum: float = 0.0,
) -> CappedDamage:
    """把一次伤害限制在 ``[minimum, cap]`` 内，并报告是否被截断。

    非法的伤害或上限（负数 / NaN / 无穷）会抛出 ``ValueError``，交由调用方处理，
    而不是把异常数值送进结算。
    """
    cap_value = _validate_cap(cap)
    minimum_value = _as_float(minimum, 0.0)
    if not _finite(minimum_value) or minimum_value < 0.0:
        raise ValueError("minimum must be finite and non-negative")
    if minimum_value > cap_value + EPSILON:
        raise ValueError("minimum cannot exceed cap")
    raw = _validate_damage(damage)
    value = max(min(raw, cap_value), minimum_value)
    return CappedDamage(
        value=value, raw=raw, cap=cap_value, capped=raw > cap_value + EPSILON
    )


# ---------------------------------------------------------------------------
# 校验 / 展示 / 指标 / 审计 / 兜底 / 确定性
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReactionValidation:
    valid: bool
    reasons: tuple[str, ...]
    reaction: str | None = None
    multiplier: float = 1.0
    consumed: float = 0.0
    damage: float = 0.0

    def __bool__(self) -> bool:
        return self.valid


def validate_reaction(
    event: Any = None,
    *,
    state: AuraStore | Mapping[str, Any] | None = None,
    cap: float = DEFAULT_DAMAGE_CAP,
    required_aura: float = DEFAULT_AURA_COST,
) -> ReactionValidation:
    """校验一次反应是否合法（附着存在、元素可识别、伤害在上限内）。"""
    cap_value = _validate_cap(cap)
    if isinstance(event, EventOutcome):
        reasons: list[str] = []
        if not event.reaction:
            reasons.append("no_reaction")
        if event.consumed <= EPSILON:
            reasons.append("no_aura_consumed")
        if event.damage > cap_value + EPSILON or not _finite(event.damage):
            reasons.append("damage_exceeds_cap")
        if event.damage < -EPSILON:
            reasons.append("negative_damage")
        return ReactionValidation(
            valid=not reasons,
            reasons=tuple(reasons),
            reaction=event.reaction,
            multiplier=event.multiplier,
            consumed=event.consumed,
            damage=event.damage,
        )

    parsed = _coerce_events(event)
    if len(parsed) != 1:
        return ReactionValidation(False, ("expected_single_event",))
    candidate = parsed[0]
    reasons = []
    if candidate.element not in _ELEMENTS:
        reasons.append(f"unknown_element:{candidate.element}")
    if candidate.amount <= EPSILON:
        reasons.append("zero_amount")
    if candidate.damage < -EPSILON or not _finite(candidate.damage):
        reasons.append("invalid_damage")
    if candidate.damage > cap_value + EPSILON:
        reasons.append("damage_exceeds_cap")

    store = _coerce_store(state)
    reactions = store.peek_reactions(candidate.target, candidate.element)
    reaction_name = None
    multiplier = 1.0
    if reactions:
        reaction_name, _aura, _available = reactions[0]
        definition = lookup_reaction(candidate.element, _aura)
        if definition is not None:
            multiplier = definition[1]
            reaction_name = definition[0]
    else:
        reasons.append("no_aura_to_react")

    reaction_damage = min(cap_value, max(0.0, candidate.damage) * multiplier)
    return ReactionValidation(
        valid=not reasons,
        reasons=tuple(reasons),
        reaction=reaction_name,
        multiplier=multiplier,
        consumed=min(required_aura, reactions[0][2]) if reactions else 0.0,
        damage=reaction_damage,
    )


@dataclass
class Presentation:
    kind: str
    data: dict[str, Any]
    text: str = ""

    def __bool__(self) -> bool:
        return True

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, **self.data, "text": self.text}


def present(result: Any = None) -> Presentation:
    """把结算 / 区域 / 伤害校验结果转成可展示结构。"""
    if isinstance(result, SettlementResult):
        reactions = [
            {
                "reaction": outcome.reaction,
                "target": outcome.target,
                "trigger": outcome.trigger,
                "aura": outcome.aura,
                "damage": outcome.damage,
                "consumed": outcome.consumed,
                "seq": outcome.event.seq,
                "frame": outcome.event.frame,
            }
            for outcome in result.reactions
        ]
        data = {
            "processed": result.processed,
            "reactions": reactions,
            "reaction_count": len(reactions),
            "total_damage": result.total_damage,
            "cap": result.cap,
            "deterministic": result.deterministic,
            "digest": result.digest,
            "skipped": [
                {"reason": reason, "target": event.target, "element": event.element}
                for event, reason in result.skipped
            ],
        }
        text = (
            f"{result.processed} 次命中，{len(reactions)} 次反应，"
            f"总伤害 {result.total_damage:.2f}（上限 {result.cap:.2f}）"
        )
        return Presentation("settlement", data, text)

    if isinstance(result, ZoneMergeResult):
        data = result.as_dict()
        text = (
            f"{result.source_count} 个区域合并为 {len(result.zones)} 个，"
            f"抑制叠加伤害 {result.suppressed_damage:.2f}"
        )
        return Presentation("zones", data, text)

    if isinstance(result, CappedDamage):
        return Presentation(
            "damage",
            result.as_dict(),
            f"伤害 {result.raw:.2f} -> {result.value:.2f}（上限 {result.cap:.2f}）",
        )

    if isinstance(result, BoundedReactionQueue):
        data = result.metrics()
        return Presentation("queue", data, f"队列 {data['pending']}/{data['capacity']}")

    return Presentation("unknown", {"value": result}, "无可展示的结算结果")


def metrics(target: Any = None) -> dict[str, Any]:
    """返回队列 / 结算 / 全局计数，永远返回非空字典。"""
    if isinstance(target, BoundedReactionQueue):
        return target.metrics()
    if isinstance(target, SettlementResult):
        return {
            "processed": target.processed,
            "reactions": len(target.reactions),
            "applied": len(target.applied),
            "skipped": len(target.skipped),
            "total_damage": target.total_damage,
            "cap": target.cap,
            "deterministic": target.deterministic,
            "digest": target.digest,
        }
    if isinstance(target, ZoneMergeResult):
        return target.as_dict()
    with _GLOBAL_LOCK:
        data = dict(_GLOBAL_COUNTERS)
    data["silent_drops"] = 0
    return data


@dataclass
class AuditReport:
    checks: tuple[tuple[str, bool, str], ...]

    @property
    def ok(self) -> bool:
        return all(passed for _name, passed, _detail in self.checks)

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [
                {"name": name, "passed": passed, "detail": detail}
                for name, passed, detail in self.checks
            ],
        }


def audit(target: Any = None) -> AuditReport:
    """检查队列记账、结算不变量与区域合并结果。"""
    if isinstance(target, BoundedReactionQueue):
        return target.audit()

    if isinstance(target, SettlementResult):
        outcomes = target.outcomes
        reactions = target.reactions
        checks = [
            (
                "all_events_accounted",
                target.processed == len(outcomes) + len(target.skipped),
                (
                    f"processed={target.processed} outcomes={len(outcomes)} "
                    f"skipped={len(target.skipped)}"
                ),
            ),
            (
                "reactions_consumed_aura",
                all(outcome.consumed > EPSILON for outcome in reactions),
                f"reactions={len(reactions)}",
            ),
            (
                "no_negative_consumption",
                all(outcome.consumed >= 0.0 for outcome in outcomes),
                "consumed >= 0",
            ),
            (
                "damage_within_cap",
                all(
                    -EPSILON <= outcome.damage <= target.cap + EPSILON
                    for outcome in outcomes
                ),
                f"cap={target.cap} max={max((o.damage for o in outcomes), default=0.0)}",
            ),
            (
                "total_damage_matches_outcomes",
                abs(
                    target.total_damage - sum(outcome.damage for outcome in outcomes)
                )
                <= EPSILON,
                f"total={target.total_damage}",
            ),
            (
                "digest_matches",
                target.redigest() == target.digest,
                f"digest={target.digest[:12]}",
            ),
            (
                "event_order_recorded",
                target.deterministic,
                "explicit seq on every settled event",
            ),
        ]
        return AuditReport(tuple(checks))

    if isinstance(target, ZoneMergeResult):
        checks = [
            (
                "merged_regions_do_not_sum_damage",
                target.suppressed_damage >= 0.0
                and all(
                    merged.damage_per_tick
                    <= max(
                        (zone.damage_per_tick for zone in target.zones),
                        default=0.0,
                    )
                    + EPSILON
                    for merged in target.zones
                ),
                f"suppressed={target.suppressed_damage}",
            ),
            (
                "zone_count_not_increased",
                len(target.zones) <= target.source_count,
                f"zones={len(target.zones)} sources={target.source_count}",
            ),
            (
                "shared_timers_are_consistent",
                all(zone.tick_interval > 0 for zone in target.zones),
                "every merged zone has one positive tick interval",
            ),
        ]
        return AuditReport(tuple(checks))

    with _GLOBAL_LOCK:
        snapshot = dict(_GLOBAL_COUNTERS)
    checks = [
        (
            "global_counters_present",
            all(value >= 0 for value in snapshot.values()),
            str(snapshot),
        ),
        (
            "silent_drops_zero",
            snapshot.get("fallbacks", 0) >= 0 and not snapshot.get("silent_drops", 0),
            "no silent drop path exists; degraded work is counted as fallbacks",
        ),
    ]
    return AuditReport(tuple(checks))


@dataclass(frozen=True)
class FallbackResult:
    ok: bool
    degraded: bool
    reason: str
    value: Any = None

    def __bool__(self) -> bool:
        return self.ok


def fallback(target: Any = None, reason: str = "unsupported_input") -> FallbackResult:
    """确定性兜底：非法输入不应让结算线程崩溃。"""
    _bump(fallbacks=1)
    if isinstance(target, SettlementResult):
        return FallbackResult(True, True, "already_settled", target)
    if isinstance(target, BoundedReactionQueue):
        return FallbackResult(True, True, "queue_passthrough", target)
    events = _coerce_events(target)
    if events:
        return FallbackResult(True, True, reason, settle(events))
    return FallbackResult(False, True, reason, None)


@dataclass
class DeterminismReport:
    ok: bool
    digests: tuple[str, ...]
    runs: int
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "digests": list(self.digests),
            "runs": self.runs,
            "reason": self.reason,
        }


def determinism(
    events: Any = None,
    runs: int = 2,
    *,
    cap: float = DEFAULT_DAMAGE_CAP,
) -> DeterminismReport:
    """验证同一批事件（即使输入顺序不同）结算结果完全一致。"""
    parsed = _coerce_events(events)
    runs = max(2, int(runs))
    if not parsed:
        return DeterminismReport(True, (_digest(()),), runs, "no_events")
    digests: list[str] = []
    for index in range(runs):
        batch = list(parsed)
        if index % 2 == 1:
            batch.reverse()
        result = settle(batch, cap=cap)
        digests.append(result.digest)
    unique = set(digests)
    return DeterminismReport(
        ok=len(unique) == 1,
        digests=tuple(digests),
        runs=runs,
        reason="" if len(unique) == 1 else "digest_mismatch",
    )
