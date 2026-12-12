"""Behaviour tests for GreeterBrain and ArmDriver. No robot or Viam server needed.

    python -m pytest -q
"""
import asyncio

import pytest

from greeter import ArmDriver, GreeterBrain, Person, Settings, to_people


def person(cx, cy=0.5, area=0.1, conf=0.9):
    return Person(cx=cx, cy=cy, area=area, confidence=conf)


def run(brain, frames, start=0.0, tick=0.2):
    """Feed a list of per-tick detection lists; return the commands."""
    out, t = [], start
    for f in frames:
        out.append(brain.step(f, t))
        t += tick
    return out


def test_turns_toward_person_on_the_right():
    b = GreeterBrain(Settings(smoothing=1.0))
    cmd = b.step([person(0.8)], 0.0)
    assert cmd.state == "greeting"
    assert cmd.pan < 0  # right of image -> clockwise (negative) base rotation


def test_mapping_uses_field_of_view_and_clamps():
    b = GreeterBrain(Settings(hfov_deg=60, pan_limits=(-20, 20)))
    assert b.to_angles(0.5, 0.5) == (0.0, 0.0)
    assert b.to_angles(1.0, 0.5)[0] == -20  # would be -30, clamped to the safe range
    assert b.to_angles(0.0, 0.5)[0] == 20


def test_ignores_low_confidence_and_tiny_boxes():
    b = GreeterBrain(Settings())
    assert b.people([person(0.5, conf=0.3), person(0.5, area=0.001)]) == []


def test_keeps_person_through_short_flicker():
    s = Settings(dropout_grace=1.0, smoothing=1.0)
    b = GreeterBrain(s)
    frames = [[person(0.8)]] + [[]] * 3 + [[person(0.8)]]  # 0.6 s gap
    cmds = run(b, frames)
    assert [c.state for c in cmds[1:4]] == ["holding_through_dropout"] * 3
    assert all(c.pan < 0 for c in cmds)  # never swung back to center


def test_lets_go_after_long_dropout():
    s = Settings(dropout_grace=1.0, idle_after=100)
    b = GreeterBrain(s)
    cmds = run(b, [[person(0.8)]] + [[]] * 10)  # 2 s of nothing
    assert b.target is None
    assert cmds[-1].state == "rest"


def test_holds_then_moves_on_to_next_person():
    s = Settings(hold=1.0, smoothing=1.0)
    b = GreeterBrain(s)
    a, c = person(0.2, area=0.2), person(0.8, area=0.1)
    cmds = run(b, [[a, c]] * 12)  # 2.4 s with two people
    assert cmds[0].pan > 0        # biggest (closest) person first, on the left
    assert cmds[-1].pan < 0       # then attention moves to the other person


def test_does_not_regreet_same_spot_during_cooldown():
    s = Settings(hold=1.0, cooldown=8.0, idle_after=100)
    b = GreeterBrain(s)
    run(b, [[person(0.5)]] * 15)  # 3 s with the same single person
    assert b.target is None       # greeted once, now cooling down
    assert len(b.recently_greeted) == 1


def test_cooldown_holds_when_the_box_changes_height():
    s = Settings(hold=1.0, cooldown=8.0, idle_after=100)
    b = GreeterBrain(s)
    run(b, [[person(0.5, cy=0.5)]] * 15)
    assert b.target is None
    # Same person, but the detector now returns a much shorter box.
    run(b, [[person(0.52, cy=0.25)]] * 5, start=3.0)
    assert b.target is None


def test_idle_scan_when_nobody_around():
    s = Settings(idle_after=1.0, smoothing=1.0)
    b = GreeterBrain(s)
    cmds = run(b, [[]] * 40, start=0.0)
    assert cmds[-1].state == "idle_scan"
    assert max(abs(c.pan) for c in cmds) <= s.idle_sweep_deg + 1e-6


def test_to_people_filters_labels_and_normalizes():
    class D:
        def __init__(self, name, conf, x0, y0, x1, y1):
            self.class_name, self.confidence = name, conf
            self.x_min, self.y_min, self.x_max, self.y_max = x0, y0, x1, y1
    out = to_people([D("Person", 0.9, 0, 0, 320, 240), D("dog", 0.9, 0, 0, 10, 10)], 640, 480, ("person",))
    assert len(out) == 1
    assert out[0].cx == pytest.approx(0.25) and out[0].area == pytest.approx(0.25)


class FakeArm:
    """Stands in for a Viam arm; can be told to fail, hang, or move slowly."""
    def __init__(self, fail_after=None, hang=False, delay=0.0):
        self.sent, self.fail_after, self.hang, self.delay, self.stops = [], fail_after, hang, delay, 0

    async def get_joint_positions(self):
        class J: values = [0.0] * 6
        return J()

    async def move_to_joint_positions(self, positions):
        if self.hang:
            await asyncio.sleep(10)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise RuntimeError("pose unreachable")
        self.sent.append(list(positions.values))

    async def stop(self):
        self.stops += 1


def test_hold_starts_only_when_arm_is_facing_person():
    s = Settings(hold=1.0, max_attention=100, smoothing=1.0)
    b = GreeterBrain(s)
    t = 0.0
    for _ in range(15):                      # 3 s with the arm still far away
        b.step([person(0.9)], t, arm_pan=0.0); t += 0.2
    assert b.target is not None and b.target.arrived is None
    for _ in range(4):                       # arm arrives; hold not finished yet
        b.step([person(0.9)], t, arm_pan=-26.0); t += 0.2
    assert b.target is not None
    for _ in range(4):
        b.step([person(0.9)], t, arm_pan=-26.0); t += 0.2
    assert b.target is None                  # greeted after 1 s of real attention


def test_gives_up_if_arm_never_arrives():
    s = Settings(hold=1.0, max_attention=2.0)
    b = GreeterBrain(s)
    t = 0.0
    for _ in range(12):
        b.step([person(0.9)], t, arm_pan=0.0); t += 0.2
    assert b.target is None and len(b.recently_greeted) == 1


def test_first_hello_is_a_wave_and_second_is_perk_and_nod():
    s = Settings(hold=3.0, cooldown=8.0, smoothing=1.0, idle_after=100)
    b = GreeterBrain(s)
    t, first, second = 0.0, [], []
    while t < 4.0:                          # first visit
        first.append(b.step([person(0.5)], t)); t += 0.2
    assert any(c.state == "waving" for c in first)
    assert max(abs(c.wave) for c in first) > 15       # the wrist really swings
    assert all(c.lift == 0 for c in first)            # no perk-up the first time
    while t < 11.0:                         # still standing there during the 8 s cooldown
        c = b.step([person(0.5)], t); t += 0.2
        assert c.wave == 0 and c.lift == 0
    while t < 16.0:                         # cooldown over: second hello
        second.append(b.step([person(0.5)], t)); t += 0.2
    assert any(c.state == "perk_and_nod" for c in second)
    assert all(c.wave == 0 for c in second)           # no second wave
    assert max(c.lift for c in second) == s.perk_deg  # perks up
    assert min(c.tilt for c in second) < -10          # and nods


def test_flip_pan_reverses_direction():
    assert GreeterBrain(Settings(pan_sign=1.0)).to_angles(0.8, 0.5)[0] > 0


def test_driver_skips_tiny_moves_and_clamps():
    async def go():
        arm = FakeArm()
        d = ArmDriver(arm, Settings(deadband_deg=2.0, pan_limits=(-80, 80)))
        await d.start()
        d.go(10, 0); await d.settle()
        d.go(11, 0); await d.settle()      # within deadband: skipped
        d.go(500, 0); await d.settle()     # clamped to the pan limit
        await d.close()
        return arm.sent
    sent = asyncio.run(go())
    assert [p[0] for p in sent] == [0.0, 10, 80, 0.0]   # rest, move, clamped move, rest on close


def test_driver_does_not_block_and_skips_stale_targets():
    async def go():
        arm = FakeArm(delay=0.2)
        d = ArmDriver(arm, Settings())
        await d.start()
        t0 = asyncio.get_event_loop().time()
        for pan in (10, 20, 30, 40):
            d.go(pan, 0)                   # returns immediately
        waited = asyncio.get_event_loop().time() - t0
        await asyncio.sleep(0.05)          # worker has picked up the first target it saw
        d.go(60, 0)
        await d.settle()
        return waited, arm.sent, d.current
    waited, sent, current = asyncio.run(go())
    assert waited < 0.05
    assert [p[0] for p in sent[1:]] == [40, 60]   # 10, 20 and 30 were never sent
    assert current[0] == 60


def test_driver_survives_unreachable_moves():
    async def go():
        arm = FakeArm(fail_after=1)        # only the rest pose succeeds
        d = ArmDriver(arm, Settings())
        await d.start()
        for pan in (20, 30, 40):
            d.go(pan, 0); await d.settle() # must not raise
        return arm, d
    arm, d = asyncio.run(go())
    assert arm.stops >= 3
    assert d.failures >= 3


def test_driver_times_out_a_hung_move():
    async def go():
        arm = FakeArm()
        d = ArmDriver(arm, Settings(move_timeout=0.2))
        await d.start()
        arm.hang = True
        d.go(10, 0); await d.settle()      # would hang for 10 s without the timeout
        return d
    d = asyncio.run(go())
    assert d.failures == 1
