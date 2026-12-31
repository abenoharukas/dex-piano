"""Rail and finger coordination for rapid staccato passages."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, pairwise, product
from typing import NamedTuple

from ik import FINGERS
from physics import CONTROL_DT, KEY_INFO, LEFT_ORIGIN_X_M, MIDI_TO_KEY
from protocol import (
    EVAL_CONFIG,
    FROZEN_IDLE_JOINTS,
    FROZEN_LEFT_IDLE_JOINTS,
    Note,
    Score,
    Targets,
)


class Motion(NamedTuple):
    left_joints: list[dict[str, float]]
    left_rail: list[tuple[float, float, float]]
    right_joints: list[dict[str, float]]
    right_rail: list[tuple[float, float, float]]
    pedals: list[float]


@dataclass
class RapidPlan:
    motion: Motion
    rehearsal_summary: dict

    def reset_runtime_state(self):
        # Feedback uses the current measurement only.
        pass


def is_rapid(score: Score) -> bool:
    """Select passages with sustained rapid leaps, within the rehearsal horizon."""
    if not score.notes or min(n.start_s for n in score.notes) < 0.16:
        return False
    if (
        max(n.end_s for n in score.notes)
        > 0.5 * EVAL_CONFIG.max_rehearsal_sim_steps * EVAL_CONFIG.sim_timestep_s
    ):
        return False
    if any(n.pitch not in MIDI_TO_KEY for n in score.notes):
        return False
    jumps = sum(
        0.04 <= b.start_s - a.start_s < 0.20 and abs(b.pitch - a.pitch) >= 10
        for a, b in zip(score.notes, score.notes[1:])
    )
    return jumps >= 8 and jumps >= len(score.notes) * 0.1


def key(n: Note):
    return KEY_INFO[MIDI_TO_KEY[n.pitch]]


@dataclass
class Strike:
    tick: int
    x: float
    y: float
    z: float
    notes: tuple[Note, ...]
    fingers: tuple[int, ...]
    yaw: tuple[float, ...]
    rolls: list[float]
    cost: float = 0.0


def poses(notes: tuple[Note, ...], sign: int) -> list[Strike | None]:
    """Fit a shared rail position to ordered pads. The thumb anchors wide grips.

    Offsets in metres are approximate lateral reaches at impact, with yaw
    corrections limited by the finger stops. Mixed chords need extra curl
    over the front of the white keys, and extension toward the black keys.
    """
    if not notes:
        return [None]
    out = []
    t = round(sum(n.start_s for n in notes) / len(notes) / CONTROL_DT)
    black = [key(n)[2] for n in notes]
    mixed = any(black) and not all(black)
    for fingers in combinations(range(5), len(notes)):
        if sign < 0:
            fingers = fingers[::-1]
        xs = [key(n)[1] for n in notes]
        offsets = [sign * (-0.054, 0.002, 0.027, 0.052, 0.071)[i] for i in fingers]
        wrist = [x - o for x, o in zip(xs, offsets)]
        wx = (max(wrist) + min(wrist)) / 2
        if 0 in fingers:
            wx = wrist[fingers.index(0)]
        elif len(notes) == 1:
            wx += sign * {1: 0.011, 4: -0.014}.get(fingers[0], 0.0)
        err = max(abs(x - wx) for x in wrist)
        if err > 0.036:
            continue
        yaw = tuple(max(-0.31, min(0.31, (wx - x) / 0.055)) for x in wrist)
        cost = sum(v * v for v in yaw) * 2 + 4300 * max(0, err - 0.015)
        if len(notes) >= 3:
            cost += max(0, (max(xs) - min(xs)) - 0.095) * 7000
        if 0 in fingers and all(black) and len(notes) > 1:
            cost += 200
        if len(notes) > 1 and not all(black) and 0 in fingers and sum(not b for b in black) > 1:
            cost += 450
        if 0 in fingers:
            cost += 6.0 if len(notes) == 1 else (260.0 if not any(black) else 55.0)
        if any(black) and not all(black):
            cost += 4
            if 0 in fingers and black[fingers.index(0)]:
                cost += 260
            if len(notes) >= 3 and 0 in fingers and not black[fingers.index(0)]:
                cost += 70
        if 0 in fingers:
            wy = 0.128 if black[fingers.index(0)] else 0.093
        elif mixed:
            wy = 0.034
        else:
            wy = 0.070 if black[0] else (0.020 if 4 in fingers else 0.004)
        wz = 0.011 if all(black) else -0.001
        if 0 in fingers:
            wz = 0.004 if black[fingers.index(0)] else -0.005
        rolls = []
        for i, b in zip(fingers, black):
            if i == 0:
                rolls.append(0.95 if b else 1.12)
            else:
                rolls.append(
                    (0.56 if b and mixed else (0.65 if not b and mixed else 0.64)) - (0.03 if i == 4 else 0)
                )
        out.append(Strike(t, wx, wy, wz, notes, fingers, yaw, rolls, cost))
    return out


def travel(prev: Strike | None, cur: Strike | None) -> float:
    """Penalize travel exceeding the time left after finger extraction."""
    if cur is None:
        return 0
    if prev is None:
        return cur.cost
    d = max(abs(prev.x - cur.x), abs(prev.y - cur.y) * 1.05)
    gap = (cur.tick - prev.tick) * CONTROL_DT
    excess = max(0, d - 1.57 * max(0, gap - 0.036))
    reuse = any(i in prev.fingers for i in cur.fingers)
    return cur.cost + (d / max(0.09, gap)) ** 2 * 3 + 30000 * excess**2 + (10 if reuse and gap < 0.13 else 0)


def assign(score: Score) -> list[list[Strike]] | None:
    """Beam search over contiguous hand splits, retaining each hand's last pose.

    Very tight rolls can share a pose. Each note retains its own onset for
    rehearsal and measurement. Return None when the regular planner is needed.
    """
    beam = [(0.0, None, None, [])]
    groups = []
    for n in score.notes:
        if (
            (
                groups
                and 0.020 < n.start_s - groups[-1][0].start_s < 0.070
                and 0.02 < n.start_s - groups[-1][-1].start_s < 0.037
                and n.pitch > groups[-1][0].pitch
                and n.pitch - groups[-1][0].pitch < 10
            )
            or groups
            and n.start_s == groups[-1][0].start_s
        ):
            groups[-1].append(n)
        else:
            groups.append([n])
    for group in groups:
        chord = tuple(sorted(group, key=lambda n: n.pitch))
        options = []
        for j in range(len(chord) + 1):
            for left, right in product(poses(chord[:j], -1), poses(chord[j:], 1)):
                if left and right and right.x - left.x < 0.108:
                    continue
                options.append((left, right))
        best = {}
        for cost, pl, pr, hist in beam:
            for left, right in options:
                nl, nr = left or pl, right or pr
                gap_cost = 0
                if nl and nr:
                    dt = abs(nr.tick - nl.tick) * CONTROL_DT
                    gap_cost = 27000 * max(0, 0.136 + nl.x - nr.x - max(0, dt - 0.045) * 1.35) ** 2
                c = cost + travel(pl, left) + travel(pr, right) + gap_cost
                k = (id(nl), id(nr))
                if k not in best or c < best[k][0]:
                    best[k] = (c, nl, nr, hist + [(left, right)])
        if not best:
            return None
        beam = sorted(best.values(), key=lambda x: x[0])[:60]
    # Borrow one tick on each side of a jump near the rail speed limit.
    selected = [[p for p in col if p] for col in zip(*beam[0][-1])]
    for hand in selected:
        for prev, cur in pairwise(hand):
            need = round(max(abs(prev.x - cur.x), abs(prev.y - cur.y)) / 0.032) + 2
            if cur.tick - prev.tick < need and cur.tick - prev.tick >= 4:
                prev.tick -= 1
                cur.tick += 1
        for prev, cur in pairwise(hand):
            cur.tick = max(prev.tick + 2, cur.tick)
        # A dense grace group can still exceed the slide's top speed. Take
        # spare ticks from its neighbours, preserving a minimum lift interval.
        for i, (prev, cur) in enumerate(pairwise(hand)):
            if abs(cur.x - prev.x) <= 0.032 * (cur.tick - prev.tick):
                continue
            earliest = max(hand[i - 1].tick + 2 if i else 5, round(prev.notes[0].start_s / CONTROL_DT) - 2)
            latest = min(
                hand[i + 2].tick - 2 if i + 2 < len(hand) else cur.tick + 2,
                round(cur.notes[0].start_s / CONTROL_DT) + 2,
            )
            prev.tick = min(prev.tick, max(earliest, prev.tick - 2))
            cur.tick = max(cur.tick, min(latest, cur.tick + 1))
        if any(
            abs(a.tick * CONTROL_DT - n.start_s) > EVAL_CONFIG.match_window_s for a in hand for n in a.notes
        ):
            return None
    return selected


def compile_hand(events: list[Strike], sign: int, size: int):
    """Schedule preshape, attack and lift at the 50 Hz control rate."""
    name = "right" if sign > 0 else "left"
    origin = 0 if sign > 0 else LEFT_ORIGIN_X_M
    idle = dict(FROZEN_IDLE_JOINTS if sign > 0 else FROZEN_LEFT_IDLE_JOINTS)
    idle[name + "_little-finger_pitch_joint"] = -sign * 0.10
    idle[name + "_thumb_yaw1_joint"] = sign * 0.32
    idle[name + "_thumb_pitch_joint"] = -0.275
    idle[name + "_thumb_roll_joint"] = -0.42
    joints = [idle.copy() for _ in range(size)]
    xyz = []
    start = 0
    x, y = origin, 0
    for event_index, a in enumerate(events):
        if 0 in a.fingers:
            for k in range(max(0, a.tick - 15), a.tick + 2):
                joints[k][name + "_thumb_yaw1_joint"] = sign * 1.01
        end = a.tick - 1
        for k in range(start, end):
            u = (k + 1 - start) / (end - start)
            xyz.append((x + (a.x - x) * u, y + (a.y - y) * u, 0.032))
        x, y = a.x, a.y
        for k in range(max(start, end), a.tick):
            xyz.append((x, y, a.z))
        start = a.tick
        prev = events[event_index - 1] if event_index else None
        for f, yaw, roll, n in zip(a.fingers, a.yaw, a.rolls, a.notes):
            j = name + "_" + FINGERS[f]
            if f:
                for k in range(max(0, a.tick - 6), a.tick + 2):
                    joints[k][j + "-finger_yaw_joint"] = yaw
            late = prev and 0 in prev.fingers and f and (a.tick - prev.tick <= 2)
            if late:
                roll = 1.22
            for k in range(max(0, a.tick - (2 if late else 5)), a.tick):
                if f:
                    if not key(n)[2] and any(key(note)[2] for note in a.notes) and 0 not in a.fingers:
                        joints[k][j + "-finger_roll2_joint"] = -1.29
                        joints[k][j + "-finger_roll3_joint"] = -0.43
                    if key(n)[2] and not all(key(note)[2] for note in a.notes) and 0 not in a.fingers:
                        joints[k][j + "-finger_roll2_joint"] = -0.20
                        joints[k][j + "-finger_roll3_joint"] = -0.22
                    joints[k][j + "-finger_roll1_joint"] = roll * (sign if f != 4 else -1)
                else:
                    joints[k][j + "_roll_joint"] = -roll
    xyz.extend([(x, y, 0.032)] * (size - len(xyz)))
    for a in events:
        for i, dz in [(-3, 0.021), (-2, 0.010), (-1, 0.0), (0, 0.015), (1, 0.024)]:
            k = a.tick + i
            xyz[k] = (*xyz[k][:2], min(xyz[k][2], a.z + dz))
        k = a.tick
        xyz[k] = (a.x + 0.23 * (xyz[k][0] - a.x), a.y + 0.23 * (xyz[k][1] - a.y), a.z + 0.015)
    return joints, xyz


def compile_plan(score: Score, events: list[list[Strike]]) -> Motion:
    size = round(max(n.end_s for n in score.notes) / CONTROL_DT) + 100
    lj, lw = compile_hand(events[0], -1, size)
    rj, rw = compile_hand(events[1], 1, size)
    for k in range(size):
        # Staggered wrists can pass closer. Yield first with the less busy hand.
        gap = (0.107 if abs(rw[k][1] - lw[k][1]) > 0.09 else 0.135) - (rw[k][0] - lw[k][0])
        if gap > 0:
            lt = min((abs(a.tick - k) for a in events[0]), default=100)
            rt = min((abs(a.tick - k) for a in events[1]), default=100)
            portion = max(0, min(1, 0.5 + (lt - rt) * 0.16))
            lw[k] = (lw[k][0] - gap * portion, *lw[k][1:])
            rw[k] = (rw[k][0] + gap * (1 - portion), *rw[k][1:])
    pedal = []
    i = 0
    value = 0.0
    for k in range(size):
        while i < len(score.pedals) and score.pedals[i].time_s <= k * CONTROL_DT + 0.010:
            value = float(score.pedals[i].value >= 64)
            i += 1
        pedal.append(value)
    return Motion(lj, lw, rj, rw, pedal)


def rail(goal, pos, vel, offset):
    """Invert the nominal 20 ms slide response using measured position and velocity.

    The horizontal and vertical slides differ in damping and servo gain.
    Gravity compensation acts on the vertical slide only.
    """
    return tuple(
        x + (g - o - x - b * v) / a + ff
        for g, x, v, o, a, b, ff in zip(
            goal, pos, vel, (offset, 0, 0), (0.214, 0.214, 0.260), (0.007, 0.007, 0.005), (0, 0, 0.0032)
        )
    )


def step(plan: Motion, t: float, obs) -> Targets:
    lj, lw, rj, rw, pedal = plan
    k = min(len(lw) - 1, round(t / CONTROL_DT))
    return Targets(
        rail(rw[k], obs.wrist_qpos, obs.wrist_qvel, 0),
        rj[k],
        pedal[k],
        rail(lw[k], obs.left_wrist_qpos, obs.left_wrist_qvel, LEFT_ORIGIN_X_M),
        lj[k],
    )
