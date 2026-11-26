"""六个故障点的行为测试。

契约测试（tests/test_element_reaction_queue.py）只检查入口返回非 None；
本文件验证每个修复点真的按要求工作，而不只是"能跑"。
"""

import threading

import pytest

import gameplay.element_reaction_queue as mod


# ---------------------------------------------------------------------------
# 1. 结算按事件序：同帧内由事件序号决定，与回调到达顺序无关
# ---------------------------------------------------------------------------


def test_same_frame_order_is_independent_of_arrival_order():
    events = [
        {"frame": 7, "seq": 0, "source": "p1", "target": "boss", "element": "hydro", "amount": 1},
        {"frame": 7, "seq": 1, "source": "p2", "target": "boss", "element": "pyro", "amount": 1, "damage": 100},
    ]
    forward = mod.settle_in_event_order(events)
    backward = mod.settle_in_event_order(list(reversed(events)))

    assert forward.digest == backward.digest
    assert [o.reaction for o in forward.outcomes] == [None, "vaporize"]
    assert forward.total_damage == pytest.approx(150.0)


def test_seq_decides_reactivity_within_a_frame():
    # 火命中水附着 -> 蒸发；水命中火附着 -> 蒸发（另一倍率）。
    # 关键不是哪个方向有反应，而是顺序由 seq 决定且结果可复现。
    fire_first = [
        {"frame": 3, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 100},
        {"frame": 3, "seq": 1, "target": "boss", "element": "hydro", "amount": 1, "damage": 100},
    ]
    result = mod.settle_in_event_order(fire_first)
    assert [o.reaction for o in result.outcomes] == [None, "vaporize"]
    # 第二个事件水触发反应，倍率 2.0（水打火附着）
    assert result.outcomes[1].multiplier == pytest.approx(2.0)

    # 把 seq 调换：先水后火，倍率变成 1.5（火打水附着）。
    swapped = [dict(event, seq=1 - event["seq"]) for event in fire_first]
    swapped_result = mod.settle_in_event_order(swapped)
    assert [o.reaction for o in swapped_result.outcomes] == [None, "vaporize"]
    assert swapped_result.outcomes[1].multiplier == pytest.approx(1.5)
    assert swapped_result.digest != result.digest


def test_missing_seq_is_deterministic_but_flagged():
    events = [
        {"frame": 0, "source": "a", "target": "boss", "element": "hydro", "amount": 1},
        {"frame": 0, "source": "b", "target": "boss", "element": "pyro", "amount": 1, "damage": 10},
    ]
    first = mod.settle_in_event_order(events)
    second = mod.settle_in_event_order(list(reversed(events)))
    assert first.digest == second.digest
    assert first.deterministic is False


def test_settle_processes_frames_in_order():
    events = [
        {"frame": 2, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 10},
        {"frame": 1, "seq": 0, "target": "boss", "element": "hydro", "amount": 1},
    ]
    result = mod.settle(events)
    assert [o.event.frame for o in result.outcomes] == [1, 2]
    assert result.outcomes[1].reaction == "vaporize"


# ---------------------------------------------------------------------------
# 2. 队列有界且可观测：没有静默丢弃
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", mod.VALID_POLICIES)
def test_queue_never_silently_drops(policy):
    capacity = 3
    queue = mod.bounded_queue(capacity, policy, timeout=0)
    total = 10
    outcomes = [queue.put({"element": "pyro", "seq": i}) for i in range(total)]
    stats = queue.metrics()

    assert stats["capacity"] == capacity
    assert stats["pending"] <= capacity
    assert stats["silent_drops"] == 0
    # 每一次入队尝试都有去向：要么被接受，要么被显式拒绝。
    assert stats["accepted"] + stats["rejected"] == total
    # 接受的事件要么还在队列里，要么被显式淘汰（drop_oldest）。
    assert stats["accepted"] == stats["dequeued"] + stats["pending"] + stats["dropped"]
    if policy == "reject":
        assert stats["rejected"] == total - capacity
        assert stats["dropped"] == 0
    if policy == "drop_oldest":
        assert stats["dropped"] == total - capacity
        assert stats["rejected"] == 0
    for outcome in outcomes:
        if not outcome.accepted:
            assert outcome.reason  # 拒绝必须带上可观测的原因


def test_rejected_enqueue_reports_retryable_reason():
    queue = mod.bounded_queue(1, "reject")
    assert queue.put({"element": "pyro", "seq": 0}).accepted
    rejected = queue.put({"element": "hydro", "seq": 1})
    assert rejected.accepted is False
    assert rejected.reason == "queue_full"
    assert rejected.retryable is True


def test_blocking_queue_backpressure_wakes_consumer():
    queue = mod.bounded_queue(1, "block", timeout=1.0)
    assert queue.put({"element": "pyro", "seq": 0})

    def produce():
        queue.put({"element": "hydro", "seq": 1}, timeout=1.0)

    producer = threading.Thread(target=produce)
    producer.start()
    first = queue.get(timeout=1.0)
    producer.join(timeout=2.0)

    assert first is not None
    assert queue.qsize() == 1
    assert queue.metrics()["accepted"] == 2
    assert queue.metrics()["rejected"] == 0


def test_blocking_queue_without_consumer_does_not_hang_forever():
    queue = mod.bounded_queue(1, "block", timeout=0.05)
    assert queue.put({"element": "pyro", "seq": 0})
    stuck = queue.put({"element": "hydro", "seq": 1})  # 无消费者
    assert stuck.accepted is False
    assert stuck.reason == "queue_full_timeout"
    assert stuck.retryable is True


def test_default_queue_policy_is_observable_reject():
    # 默认不能是无限阻塞：队满必须立刻返回可观测的拒绝。
    queue = mod.bounded_queue(1)
    assert queue.metrics()["policy"] == "reject"
    assert queue.put({"element": "pyro", "seq": 0}).accepted
    assert queue.put({"element": "hydro", "seq": 1}).accepted is False


def test_final_combo_hit_is_not_lost():
    # 连招最后一段不能被静默丢弃：要么入队，要么显式拒绝并可重试。
    queue = mod.bounded_queue(2, "block")
    results = [queue.put({"element": "pyro", "seq": i}, timeout=0) for i in range(2)]
    final = queue.put({"element": "hydro", "seq": 2}, timeout=0)
    assert all(r.accepted for r in results)
    assert final.accepted is False and final.retryable is True


def test_queue_invalid_capacity_is_rejected():
    with pytest.raises(ValueError):
        mod.bounded_queue(0)


# ---------------------------------------------------------------------------
# 3. 衰减按游戏时间：暂停时附着不下降
# ---------------------------------------------------------------------------


def test_decay_uses_game_clock_not_wall_clock():
    clock = mod.GameClock()
    store = mod.AuraStore(decay_per_second=0.5)
    store.attach("boss", "pyro", 2.0, now=clock.now())

    clock.advance(2.0)
    result = mod.decay_game_time(store, clock)

    assert result.total_decayed == pytest.approx(1.0)
    assert store.amount("boss", "pyro") == pytest.approx(1.0)


def test_pause_menu_freezes_aura_decay():
    clock = mod.GameClock()
    store = mod.AuraStore(decay_per_second=1.0)
    store.attach("boss", "pyro", 2.0, now=clock.now())

    clock.pause()
    clock.advance(60.0)  # 暂停菜单开着，游戏时间不走
    paused = mod.decay_game_time(store, clock)

    assert paused.paused is True
    assert paused.total_decayed == 0.0
    assert store.amount("boss", "pyro") == pytest.approx(2.0)

    clock.resume()
    clock.advance(1.0)
    resumed = mod.decay_game_time(store, clock)
    assert resumed.total_decayed == pytest.approx(1.0)


def test_decay_does_not_reaction_into_basic_attack_after_pause():
    # 暂停恢复后，附着仍在 -> 该反应的命中依然反应。
    clock = mod.GameClock()
    store = mod.AuraStore(decay_per_second=1.0)
    store.attach("boss", "hydro", 1.0, now=clock.now())

    clock.pause()
    clock.advance(30.0)
    mod.decay_game_time(store, clock)
    clock.resume()
    clock.advance(0.1)
    mod.decay_game_time(store, clock)

    result = mod.settle_in_event_order(
        [{"frame": 1, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 100}],
        state=store,
        clock=clock,
    )
    assert result.outcomes[0].reaction == "vaporize"


# ---------------------------------------------------------------------------
# 4. 附着原子消耗：并发命中不重复触发
# ---------------------------------------------------------------------------


def test_aura_consume_is_atomic_under_concurrency():
    store = mod.AuraStore()
    store.attach("boss", "hydro", 1.0)
    successful = []
    barrier = threading.Barrier(12)
    lock = threading.Lock()

    def strike():
        barrier.wait()
        result = store.consume("boss", "hydro", 1.0)
        if result.ok:
            with lock:
                successful.append(result)

    threads = [threading.Thread(target=strike) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(successful) == 1
    assert store.amount("boss", "hydro") == 0.0


def test_resolve_hit_fires_reaction_only_once_for_same_aura():
    store = mod.AuraStore()
    store.attach("boss", "hydro", 1.0)
    reactions = []
    lock = threading.Lock()

    def strike():
        hit = store.resolve_hit("boss", "pyro", 1.0, damage=10)
        if hit.reaction:
            with lock:
                reactions.append(hit.reaction)

    threads = [threading.Thread(target=strike) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert reactions == ["vaporize"]


# ---------------------------------------------------------------------------
# 5. 区域合并计时：重叠区域共享计时、不叠加伤害
# ---------------------------------------------------------------------------


def test_overlapping_zones_merge_into_one_timer():
    zones = [
        {"x": 0, "y": 0, "radius": 1, "damage_per_tick": 100, "expires_at": 10, "next_tick_at": 1},
        {"x": 1.5, "y": 0, "radius": 1, "damage_per_tick": 100, "expires_at": 12, "next_tick_at": 2},
        {"x": 20, "y": 0, "radius": 1, "damage_per_tick": 50, "expires_at": 5, "next_tick_at": 1},
    ]
    merged = mod.merge_zone_timer(zones)

    assert len(merged.zones) == 2
    assert merged.merged_groups == 1
    assert merged.suppressed_damage == pytest.approx(100.0)


def test_overlap_damage_does_not_stack():
    zones = [{"x": 0, "y": 0, "radius": 2, "damage_per_tick": 100}] * 12
    merged = mod.merge_zone_timer(zones)
    # 十几个小区域不应在重叠处叠加成秒杀：一次结算仍是单份伤害。
    assert merged.damage_at(0, 0) == pytest.approx(100.0)


def test_transitive_overlap_merges_all():
    zones = [
        {"x": 0, "y": 0, "radius": 1.0},
        {"x": 1.5, "y": 0, "radius": 1.0},
        {"x": 3.0, "y": 0, "radius": 1.0},
    ]
    merged = mod.merge_zone_timer(zones)
    assert len(merged.zones) == 1
    assert merged.merged_groups == 1


def test_merged_zone_shares_earliest_tick_and_latest_expiry():
    zones = [
        {"x": 0, "y": 0, "radius": 1, "expires_at": 10, "next_tick_at": 3},
        {"x": 1, "y": 0, "radius": 1, "expires_at": 14, "next_tick_at": 1},
    ]
    merged = mod.merge_zone_timer(zones).zones[0]
    assert merged.next_tick_at == pytest.approx(1.0)
    assert merged.expires_at == pytest.approx(14.0)


def test_expired_zones_removed_by_game_time():
    zones = [
        {"x": 0, "y": 0, "radius": 1, "expires_at": 5},
        {"x": 10, "y": 0, "radius": 1, "expires_at": 50},
    ]
    merged = mod.merge_zone_timer(zones, now=5.0)
    assert len(merged.zones) == 1


# ---------------------------------------------------------------------------
# 6. 伤害上限校验
# ---------------------------------------------------------------------------


def test_damage_cap_clamps_and_reports():
    capped = mod.damage_cap(5_000_000, 1_000_000)
    assert capped.value == 1_000_000
    assert capped.capped is True
    assert capped.raw == 5_000_000

    untouched = mod.damage_cap(50, 1_000_000)
    assert untouched.value == 50
    assert untouched.capped is False


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_invalid_cap_raises(bad):
    with pytest.raises(ValueError):
        mod.damage_cap(10, bad)


def test_settlement_damage_respects_cap():
    events = [
        {"frame": 0, "seq": 0, "target": "boss", "element": "hydro", "amount": 1},
        {"frame": 0, "seq": 1, "target": "boss", "element": "pyro", "amount": 1, "damage": 10_000_000},
    ]
    result = mod.settle_in_event_order(events, cap=1_000_000)
    reaction = result.reactions[0]
    assert reaction.damage == pytest.approx(1_000_000)
    assert reaction.capped is True
    assert result.total_damage <= 1_000_000


def test_basic_hit_damage_is_counted_and_capped():
    plain = mod.settle_in_event_order(
        [{"frame": 0, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 80}]
    )
    assert plain.outcomes[0].reaction is None
    assert plain.total_damage == pytest.approx(80.0)

    capped = mod.settle_in_event_order(
        [{"frame": 0, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 9e8}],
        cap=1_000_000,
    )
    assert capped.outcomes[0].damage == pytest.approx(1_000_000)
    assert capped.outcomes[0].capped is True
    assert mod.audit(capped).ok is True


# ---------------------------------------------------------------------------
# 其余入口的可观测性 / 审计 / 兜底
# ---------------------------------------------------------------------------


def test_metrics_are_never_empty():
    assert mod.metrics() is not None
    assert "silent_drops" in mod.metrics()
    queue = mod.bounded_queue(4)
    assert mod.metrics(queue)["capacity"] == 4


def test_audit_flags_pass_on_healthy_settlement():
    events = [
        {"frame": 0, "seq": 0, "target": "boss", "element": "hydro", "amount": 1},
        {"frame": 0, "seq": 1, "target": "boss", "element": "pyro", "amount": 1, "damage": 20},
    ]
    result = mod.settle_in_event_order(events)
    report = mod.audit(result)
    assert report.ok is True
    assert all(passed for _name, passed, _detail in report.checks)


def test_validate_reaction_detects_missing_aura():
    store = mod.AuraStore()
    invalid = mod.validate_reaction(
        {"target": "boss", "element": "pyro", "amount": 1, "damage": 10}, state=store
    )
    assert invalid.valid is False
    assert "no_aura_to_react" in invalid.reasons

    store.attach("boss", "hydro", 1.0)
    valid = mod.validate_reaction(
        {"target": "boss", "element": "pyro", "amount": 1, "damage": 10}, state=store
    )
    assert valid.valid is True
    assert valid.reaction == "vaporize"


def test_present_describes_settlement():
    events = [
        {"frame": 0, "seq": 0, "target": "boss", "element": "hydro", "amount": 1},
        {"frame": 0, "seq": 1, "target": "boss", "element": "pyro", "amount": 1, "damage": 20},
    ]
    view = mod.present(mod.settle_in_event_order(events))
    assert view.kind == "settlement"
    assert view.data["reaction_count"] == 1
    assert "反应" in view.text


def test_fallback_does_not_raise_on_garbage():
    result = mod.fallback(object())
    assert result.degraded is True
    assert result is not None


def test_determinism_end_to_end():
    events = [
        {"frame": 0, "seq": 0, "target": "boss", "element": "hydro", "amount": 1},
        {"frame": 0, "seq": 1, "target": "boss", "element": "pyro", "amount": 1, "damage": 30},
        {"frame": 1, "seq": 0, "target": "boss", "element": "cryo", "amount": 1, "damage": 10},
    ]
    report = mod.determinism(events, runs=6)
    assert report.ok is True
    assert len(set(report.digests)) == 1


def test_apply_single_event():
    store = mod.AuraStore()
    store.attach("boss", "hydro", 1.0)
    applied = mod.apply(
        {"target": "boss", "element": "pyro", "amount": 1, "damage": 40}, state=store
    )
    assert applied.ok is True
    assert applied.outcome.reaction == "vaporize"
    assert applied.outcome.damage == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# 附着状态写回：字典与 AuraStore 语义一致
# ---------------------------------------------------------------------------


def test_dict_state_reflects_consumed_aura():
    state = {"boss": {"hydro": 1.0}}
    result = mod.settle(
        [{"frame": 0, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 10}],
        state=state,
    )
    assert result.outcomes[0].reaction == "vaporize"
    assert state == {}  # 附着被消耗后字典里不再残留幽灵附着


def test_dict_state_attaches_new_element():
    state = {}
    mod.settle(
        [{"frame": 0, "seq": 0, "target": "boss", "element": "hydro", "amount": 1}],
        state=state,
    )
    assert state == {"boss": {"hydro": 1.0}}


def test_nested_targets_state_reflects_reaction():
    state = {"targets": {"boss": {"hydro": 1.0}}}
    result = mod.settle(
        [{"frame": 0, "seq": 0, "target": "boss", "element": "pyro", "amount": 1, "damage": 10}],
        state=state,
    )
    assert result.outcomes[0].reaction == "vaporize"
    assert state == {"targets": {}}  # 更新的是嵌套容器，不产生顶层幽灵键
