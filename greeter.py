"""Greeter: a booth robot arm that notices people, acknowledges them, and moves on.

Run:
    pip install -r requirements.txt
    set VIAM_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY (see README)
    python greeter.py

The decision-making lives in GreeterBrain, which has no Viam dependencies,
so it can be tested without a robot (see test_greeter.py). ArmDriver moves
the arm in the background so the loop keeps watching while the arm travels.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

log = logging.getLogger("greeter")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class Settings:
    # Viam resource names (must match the machine config)
    arm_name: str = "arm"
    camera_name: str = "cam"
    detector_name: str = "people_detector"

    # What counts as a person
    person_labels: Tuple[str, ...] = ("person",)
    min_confidence: float = 0.5
    min_box_area: float = 0.01          # fraction of the frame; ignores tiny far-away boxes

    # Camera geometry (laptop webcams are roughly 60-78 degrees wide)
    hfov_deg: float = 65.0
    vfov_deg: float = 40.0
    pan_sign: float = -1.0              # -1: image-right is a negative base rotation; flip with --flip-pan

    # Behaviour timing (seconds)
    tick: float = 0.2                   # how often we look and decide
    hold: float = 3.0                   # attention a person gets once the arm is facing them
    max_attention: float = 8.0          # let go even if the arm never gets there
    dropout_grace: float = 1.0          # keep a person through brief detection gaps
    cooldown: float = 8.0               # don't re-greet the same spot right away
    idle_after: float = 4.0             # start the idle scan after this long with nobody
    move_timeout: float = 5.0           # give up on a single arm command after this

    # Motion shaping
    smoothing: float = 0.5              # 0..1, higher follows faster
    deadband_deg: float = 2.0           # skip tiny moves so the arm doesn't jitter
    arrive_tol_deg: float = 5.0         # "facing the person" means within this many degrees
    match_radius: float = 0.18          # normalized distance to call it the same person
    tilt_gain: float = 0.5              # how much vertical position tilts the "head"

    # Joint layout and safe ranges (degrees)
    pan_joint: int = 0                  # base rotation
    tilt_joint: Optional[int] = 3       # wrist joint used as a nod/tilt; None to disable
    pan_limits: Tuple[float, float] = (-80.0, 80.0)
    tilt_limits: Tuple[float, float] = (-30.0, 30.0)
    idle_sweep_deg: float = 30.0
    idle_period: float = 12.0           # seconds for one full idle sweep

    # Greetings. First time: a wave. Same spot again after the cooldown: perk up and nod.
    wave_joint: Optional[int] = 4       # wrist joint that swings side to side
    wave_deg: float = 25.0
    wave_cycles: int = 3
    wave_time: float = 1.8              # seconds for the whole wave
    lift_joint: Optional[int] = 2       # elbow joint; opening it raises the forearm ("perk up")
    perk_deg: float = 10.0
    nod_deg: float = 15.0
    nod_time: float = 0.8
    remember: float = 120.0             # how long a greeted spot counts as "seen before"

    # For a ur5e-style 6-joint arm. For arms with a different joint count,
    # extra joints keep their current position.
    # Upper arm vertical, forearm level and reaching forward, tool pointing the
    # same way. With the arm bent like this, turning the base is easy to see.
    rest_pose: Tuple[float, ...] = (0.0, -90.0, -90.0, 0.0, 90.0, 0.0)


# ---------------------------------------------------------------------------
# Pure decision logic
# ---------------------------------------------------------------------------

@dataclass
class Person:
    cx: float           # 0..1, left to right in the image
    cy: float           # 0..1, top to bottom
    area: float         # 0..1 fraction of the frame
    confidence: float


@dataclass
class Target:
    cx: float
    cy: float
    started: float
    last_seen: float
    seen: bool = True               # was the person detected on the latest tick?
    arrived: Optional[float] = None  # when the arm first faced them
    returning: bool = False          # greeted this spot before: perk up and nod, don't wave again


@dataclass
class Command:
    pan: float
    tilt: float
    state: str          # "greeting", "waving", "perk_and_nod", "holding_through_dropout", "idle_scan", "rest"
    wave: float = 0.0   # wrist swing, degrees
    lift: float = 0.0   # shoulder "perk up", degrees


@dataclass
class GreeterBrain:
    s: Settings = field(default_factory=Settings)
    target: Optional[Target] = None
    recently_greeted: List[Tuple[float, float, float]] = field(default_factory=list)  # (cx, cy, until)
    known_spots: List[Tuple[float, float, float]] = field(default_factory=list)       # (cx, cy, until)
    last_activity: float = 0.0
    idle_started: Optional[float] = None
    pan: float = 0.0
    tilt: float = 0.0

    # --- image to arm mapping ------------------------------------------------
    def to_angles(self, cx: float, cy: float) -> Tuple[float, float]:
        """Camera sits at the arm's base, facing the same way as pan = 0.

        Each image column maps linearly onto the camera's horizontal field of
        view. (The exact mapping uses atan; the linear version is within about
        1.5 degrees for a 65 degree lens, which is less than the deadband.)
        """
        pan = self.s.pan_sign * (cx - 0.5) * self.s.hfov_deg
        tilt = -(cy - 0.5) * self.s.vfov_deg * self.s.tilt_gain
        return clamp(pan, *self.s.pan_limits), clamp(tilt, *self.s.tilt_limits)

    # --- filtering -----------------------------------------------------------
    def people(self, detections: Sequence[Person]) -> List[Person]:
        return [p for p in detections
                if p.confidence >= self.s.min_confidence and p.area >= self.s.min_box_area]

    def _cooling_down(self, p: Person, now: float) -> bool:
        self.recently_greeted = [g for g in self.recently_greeted if g[2] > now]
        return any(self._same_spot(p, g) for g in self.recently_greeted)

    def _same_spot(self, p: Person, spot: Tuple[float, float, float]) -> bool:
        """Memory matches on left-right position only.

        A detector's box for one person changes height from frame to frame
        (head only, then head and shoulders), which moves its center up and
        down. Left-right position is the stable part.
        """
        return abs(p.cx - spot[0]) < self.s.match_radius

    # --- one decision per tick -----------------------------------------------
    def step(self, detections: Sequence[Person], now: float, arm_pan: Optional[float] = None) -> Command:
        """arm_pan is where the arm actually is (degrees from rest), if known."""
        people = self.people(detections)

        if self.target is not None:
            t = self.target
            match = nearest(people, t.cx, t.cy, self.s.match_radius)
            t.seen = match is not None
            if match is not None:
                t.cx, t.cy, t.last_seen = match.cx, match.cy, now

            # The hold only starts once the arm is really facing the person.
            wanted_pan, _ = self.to_angles(t.cx, t.cy)
            actual = self.pan if arm_pan is None else arm_pan
            if t.arrived is None and abs(wanted_pan - actual) <= self.s.arrive_tol_deg:
                t.arrived = now

            greeted = t.arrived is not None and now - t.arrived >= self.s.hold
            overdue = now - t.started >= self.s.max_attention
            if greeted or overdue:
                self.recently_greeted.append((t.cx, t.cy, now + self.s.cooldown))
                self.known_spots.append((t.cx, t.cy, now + self.s.remember))
                log.info("%s person at x=%.2f, moving on", "greeted" if greeted else "gave up on", t.cx)
                self.target = None
            elif not t.seen and now - t.last_seen > self.s.dropout_grace:
                log.info("lost person at x=%.2f", t.cx)
                self.target = None

        if self.target is None:
            fresh = [p for p in people if not self._cooling_down(p, now)]
            if fresh:
                # Biggest box is usually the closest person, so greet them first.
                best = max(fresh, key=lambda p: (p.area, p.confidence))
                self.known_spots = [k for k in self.known_spots if k[2] > now]
                back = any(self._same_spot(best, k) for k in self.known_spots)
                self.target = Target(best.cx, best.cy, started=now, last_seen=now, returning=back)
                log.info("%s at x=%.2f (conf %.2f)", "familiar spot" if back else "new person",
                         best.cx, best.confidence)

        if self.target is not None:
            self.last_activity, self.idle_started = now, None
            pan, tilt = self.to_angles(self.target.cx, self.target.cy)
            state = "greeting" if self.target.seen else "holding_through_dropout"
        elif now - self.last_activity >= self.s.idle_after:
            if self.idle_started is None:
                self.idle_started = now  # sweep starts from its center, not mid-swing
            phase = 2 * math.pi * ((now - self.idle_started) % self.s.idle_period) / self.s.idle_period
            pan, tilt, state = self.s.idle_sweep_deg * math.sin(phase), 0.0, "idle_scan"
        else:
            self.idle_started = None
            pan, tilt, state = self.pan, 0.0, "rest"

        a = self.s.smoothing
        self.pan = self.pan + a * (pan - self.pan)
        self.tilt = self.tilt + a * (tilt - self.tilt)

        # Gestures ride on top of the smoothed aim, once the arm is facing the person.
        wave = lift = nod = 0.0
        t = self.target
        if t is not None and t.arrived is not None:
            e = now - t.arrived
            if not t.returning:
                if e < self.s.wave_time:      # first hello: a wave
                    wave = self.s.wave_deg * math.sin(2 * math.pi * self.s.wave_cycles * e / self.s.wave_time)
                    state = "waving" if t.seen else state
            else:                             # second hello: perk up, then one nod
                lift = self.s.perk_deg * min(1.0, e / 0.4)
                if e < self.s.nod_time:
                    nod = -self.s.nod_deg * math.sin(math.pi * e / self.s.nod_time)
                state = "perk_and_nod" if t.seen else state
        return Command(round(self.pan, 2), round(self.tilt + nod, 2), state, round(wave, 2), round(lift, 2))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def nearest(people: Sequence[Person], cx: float, cy: float, radius: float) -> Optional[Person]:
    best, best_d = None, radius
    for p in people:
        d = dist(p.cx, p.cy, cx, cy)
        if d <= best_d:
            best, best_d = p, d
    return best


# ---------------------------------------------------------------------------
# Viam plumbing
# ---------------------------------------------------------------------------

def to_people(detections, width: int, height: int, labels: Sequence[str]) -> List[Person]:
    out = []
    wanted = {l.lower() for l in labels}
    w, h = max(1, width), max(1, height)
    for d in detections:
        if d.class_name.lower() not in wanted:
            continue
        x0, x1 = d.x_min / w, d.x_max / w
        y0, y1 = d.y_min / h, d.y_max / h
        out.append(Person(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2,
                          area=max(0.0, (x1 - x0) * (y1 - y0)), confidence=d.confidence))
    return out


class ArmDriver:
    """Moves the arm in the background, always heading for the newest target.

    go() never waits for the arm. A worker task sends one move at a time and,
    when it finishes, picks up whatever the latest request is. That way a slow
    arm doesn't blind the control loop, and stale targets are simply skipped.
    """

    def __init__(self, arm, s: Settings):
        self.arm, self.s = arm, s
        self.base: List[float] = []
        self.current: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)   # last reached (pan, tilt, wave, lift)
        self.failures = 0
        self._want: Optional[Tuple[float, ...]] = None
        self._wake = asyncio.Event()
        self._busy = False
        self._worker: Optional[asyncio.Task] = None

    async def start(self):
        current = list((await self.arm.get_joint_positions()).values)
        self.base = list(self.s.rest_pose[:len(current)]) + current[len(self.s.rest_pose):]
        await self._send(self.base)
        self._worker = asyncio.create_task(self._run())
        log.info("arm has %d joints; moved to rest pose", len(current))

    def go(self, pan: float, tilt: float, wave: float = 0.0, lift: float = 0.0):
        self._want = (clamp(pan, *self.s.pan_limits), clamp(tilt, *self.s.tilt_limits),
                      clamp(wave, -45.0, 45.0), clamp(lift, -20.0, 20.0))
        self._wake.set()

    async def settle(self):
        """Wait until the worker has nothing left to do (used by tests and shutdown)."""
        while self._busy or self._wake.is_set():
            await asyncio.sleep(0.01)

    async def close(self):
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except (asyncio.CancelledError, Exception):
                pass
        if self.base:
            await self._send(self.base)  # leave the arm in its rest pose

    def _pose(self, pan: float, tilt: float, wave: float = 0.0, lift: float = 0.0) -> List[float]:
        pose = list(self.base)
        for joint, offset in ((self.s.pan_joint, pan), (self.s.tilt_joint, tilt),
                              (self.s.wave_joint, wave), (self.s.lift_joint, lift)):
            if joint is not None and joint < len(pose):
                pose[joint] = self.base[joint] + offset
        return pose

    async def _send(self, pose: List[float]) -> bool:
        from viam.proto.component.arm import JointPositions
        try:
            await asyncio.wait_for(self.arm.move_to_joint_positions(JointPositions(values=pose)),
                                   timeout=self.s.move_timeout)
            self.failures = 0
            return True
        except asyncio.CancelledError:
            raise
        except Exception as e:  # unreachable pose, timeout, or connection hiccup
            self.failures += 1
            log.warning("arm move failed (%s: %s); failure %d", type(e).__name__, e, self.failures)
            try:
                await asyncio.wait_for(self.arm.stop(), timeout=2)
            except Exception:
                pass
            return False

    async def _run(self):
        while True:
            await self._wake.wait()
            self._wake.clear()
            self._busy = True
            try:
                want = self._want
                if all(abs(w - c) < self.s.deadband_deg for w, c in zip(want, self.current)):
                    continue
                if await self._send(self._pose(*want)):
                    self.current = want
                elif self.failures >= 3:
                    # Several misses in a row: fall back to rest and pause briefly.
                    log.warning("returning to rest pose after repeated failures")
                    if await self._send(list(self.base)):
                        self.current = (0.0, 0.0, 0.0, 0.0)
                    await asyncio.sleep(1.0)
            finally:
                self._busy = False


async def connect():
    from viam.robot.client import RobotClient
    address = os.environ["VIAM_ADDRESS"]
    opts = RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"],
                                            api_key_id=os.environ["VIAM_API_KEY_ID"])
    return await RobotClient.at_address(address, opts)


async def run(s: Settings, duration: Optional[float] = None):
    from viam.components.arm import Arm
    from viam.components.camera import Camera
    from viam.services.vision import VisionClient

    robot = await connect()
    driver = None
    try:
        arm = Arm.from_robot(robot, s.arm_name)
        cam = Camera.from_robot(robot, s.camera_name)
        detector = VisionClient.from_robot(robot, s.detector_name)

        # Detection boxes come back in pixels, so learn the frame size once.
        images, _ = await cam.get_images()
        img = images[0]
        width, height = getattr(img, "width", None) or 0, getattr(img, "height", None) or 0
        if not width:
            from PIL import Image
            import io
            width, height = Image.open(io.BytesIO(img.data)).size
        log.info("camera frame is %dx%d", width, height)

        brain, driver = GreeterBrain(s), ArmDriver(arm, s)
        await driver.start()
        brain.last_activity = time.monotonic()
        last_state, misses = None, 0
        end = time.monotonic() + duration if duration else None

        while end is None or time.monotonic() < end:
            t0 = time.monotonic()
            try:
                dets = await asyncio.wait_for(detector.get_detections_from_camera(s.camera_name), timeout=3)
                people, misses = to_people(dets, width, height, s.person_labels), 0
            except Exception as e:
                # A dropped frame should look like "nobody seen", not crash the booth.
                misses += 1
                if misses == 1 or misses % 25 == 0:
                    log.warning("detection failed %d time(s) (%s: %s)", misses, type(e).__name__, e)
                people = []
                await asyncio.sleep(min(2.0, 0.1 * misses))  # back off while it's broken
            cmd = brain.step(people, t0, arm_pan=driver.current[0])
            if cmd.state != last_state:
                log.info("state: %s", cmd.state)
                last_state = cmd.state
            driver.go(cmd.pan, cmd.tilt, cmd.wave, cmd.lift)
            await asyncio.sleep(max(0.0, s.tick - (time.monotonic() - t0)))
    finally:
        if driver:
            await driver.close()
        await robot.close()


def main():
    p = argparse.ArgumentParser(description="Greeter booth robot")
    p.add_argument("--hold", type=float, default=Settings.hold, help="seconds of attention per person")
    p.add_argument("--hfov", type=float, default=Settings.hfov_deg, help="camera horizontal field of view")
    p.add_argument("--flip-pan", action="store_true", help="reverse the turn direction")
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.verbose:
        log.setLevel(logging.DEBUG)
    s = Settings(hold=a.hold, hfov_deg=a.hfov, pan_sign=1.0 if a.flip_pan else -1.0)
    try:
        asyncio.run(run(s, a.duration))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
