"""Short-horizon shooting on the nominal piano model."""

from __future__ import annotations

import random

import mujoco
import numpy as np

from ik import FINGERS
from physics import CONTROL_DT, LEFT_ORIGIN_X_M, PEDAL_MAX_RAD, PhysicalPianoMonitor
from protocol import EVAL_CONFIG
from rapid_piano import Motion, Strike, rail
from rehearsal import NominalRehearsalEngine


def _score_group(mon, group):
    """Rank physical health, misses and extra keys ahead of timing error."""
    ons = [e for e in mon.events if e.event == "on"]
    err = []
    errors = []
    misses = []
    for side, a in group:
        for j, n in enumerate(a.notes):
            e = min(
                (e for e in ons if e.midi == n.pitch), key=lambda e: abs(e.time_s - n.start_s), default=None
            )
            if e and abs(e.time_s - n.start_s) < EVAL_CONFIG.match_window_s:
                ons.remove(e)
                err.append((e.time_s - n.start_s) * 1000)
                errors.append((err[-1], side, a, j))
            else:
                misses.append((side, a, j))
    loss = sum(min(60, abs(t)) for t in err)
    if not misses and not ons:
        loss += max((abs(v) for v in err), default=0) * 2
    return (not mon.health.passed, len(misses) + 2 * len(ons), len(ons), loss), misses, ons, errors


class Rehearsal(NominalRehearsalEngine):
    def __init__(self, plan: Motion):
        super().__init__()
        self._reset_initial()
        self.plan = plan
        self.used = 0
        self.mon = PhysicalPianoMonitor(self.model)
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(self.model, self.spec))
        self.rails = [
            (self.left_wrist_qadr, self.left_wrist_names, LEFT_ORIGIN_X_M),
            (self.wrist_qadr, self.wrist_names, 0),
        ]
        self.ids = [np.array([self.act_ids[j] for j in plan[i][0]]) for i in [0, 2]]

    def run(self, lo: int, hi: int) -> None:
        m, d = self.model, self.data
        mon = self.mon
        for k in range(lo, hi):
            for i, (adr, wnames, x) in enumerate(self.rails):
                targets = rail(self.plan[2 * i + 1][k], d.qpos[adr], d.qvel[adr], x)
                for j, v in zip(wnames, targets):
                    low, high = self.act_limits[j]
                    d.ctrl[self.act_ids[j]] = max(low, min(high, v))
                d.ctrl[self.ids[i]] = list(self.plan[2 * i][k].values())
            d.ctrl[self.pedal_aid] = self.plan.pedals[k] * PEDAL_MAX_RAD
            for _ in range(self.substeps):
                self.stribeck.step_update(m, d)
                mujoco.mj_step(m, d)
                mon.observe_substep(d)
        self.used += (hi - lo) * self.substeps

    def optimize(self, lo, hi, group, allowance, rng):
        """Compare candidate strikes starting from identical mechanical state.

        Restore the monitor too. A rejected trial must never leave a stale
        finger contact or change hysteresis in the next candidate.
        """
        from physics import PhysicsHealthStats

        m, d, mon = self.model, self.data, self.mon
        mujoco.mj_getState(m, d, self.state, self.spec)
        pressed = mon.key_pressed.copy()
        contacts = {key: sources.copy() for key, sources in mon._active_key_contacts.items() if sources}
        pedal = mon.damper_engaged
        start = self.used

        def attempt():
            mujoco.mj_setState(m, d, self.state, self.spec)
            mon.key_pressed = pressed.copy()
            for key, sources in mon._active_key_contacts.items():
                sources.clear()
                if key in contacts:
                    sources.update(contacts[key])
            mon.damper_engaged = pedal
            mon.pedal_events.clear()
            mon.events.clear()
            mon.health = PhysicsHealthStats()
            self.run(lo, hi)
            return _score_group(mon, group)

        best, misses, extras, errors = attempt()
        if not best[0] and best[1] == 0 and max(abs(e[0]) for e in errors) <= 5:
            return 0
        timing_tries = 0
        for it in range(210):
            if self.used - start + 2 * (hi - lo) * self.substeps > allowance:
                break
            timing = not best[0] and best[1] == 0
            if timing and (timing_tries >= 6 or max(abs(e[0]) for e in errors) <= 4):
                break
            joints, xyz, old, prev = self.propose(
                lo, hi, group, rng, it, timing, timing_tries, errors, extras, misses
            )
            timing_tries += int(timing)
            rank, mis, ex, errs = attempt()
            if rank < best:
                best, misses, extras, errors = rank, mis, ex, errs
            else:
                xyz[lo:hi] = prev
                joints[lo:hi] = old
        # Once pitches are correct, trim outlier attacks without losing the chord.
        if not best[0] and not best[1]:
            for trial in range(32):
                if self.used - start + 2 * (hi - lo) * self.substeps > allowance:
                    break
                bias, side, a, j = max(errors, key=lambda e: abs(e[0]))
                if abs(bias) < 12:
                    break
                joints, xyz = self.plan[side * 2 : side * 2 + 2]
                prev, old = xyz[lo:hi], joints[lo:hi]
                f = a.fingers[j]
                joint = ("left", "right")[side] + "_" + FINGERS[f]
                k = a.tick
                sign = 1 if bias > 0 else -1
                roll = sign * rng.uniform(0, 0.35)
                depth = sign * rng.uniform(0, 0.012)
                for u in range(max(lo, k - 4), min(hi, k + 2)):
                    x, y, z = xyz[u]
                    w = 1 if k - 2 <= u <= k else 0.4
                    if trial % 3 != 0:
                        xyz[u] = (x, y, z - depth * w)
                    if trial % 3 != 1:
                        q = joints[u].copy()
                        jn = joint + ("-finger_roll1_joint" if f else "_roll_joint")
                        q[jn] = max(0.04, min(1.45, abs(q[jn]) + roll)) * (1 if side and 0 < f < 4 else -1)
                        joints[u] = q
                rank, mis, ex, errs = attempt()
                if rank < best:
                    best, errors = rank, errs
                else:
                    xyz[lo:hi] = prev
                    joints[lo:hi] = old
        # Leave the simulator at the end of the winning branch.
        if it:
            attempt()
        return int(best[0] or bool(best[1]))

    def propose(self, lo, hi, group, rng, it, timing, timing_tries, errors, extras, misses):
        """Try axis trims first, then coupled wrist and finger adjustments."""
        side, a = rng.choice(group)
        j = rng.randrange(len(a.notes))
        if extras or misses:
            if extras and (not misses or rng.random() < 0.6):
                e = rng.choice(extras)
                source = (
                    rng.choice(e.contact_sources)
                    if len(e.contact_sources) > 1
                    else next(iter(e.contact_sources), "")
                )
                side, a, j = min(
                    ((s, b, h) for s, b in group for h, f in enumerate(b.fingers)),
                    key=lambda v: (
                        (0 if ("left", "right")[v[0]] in source else 0.4)
                        + (0 if FINGERS[v[1].fingers[v[2]]] in source else 0.1)
                        + abs(v[1].tick * CONTROL_DT - e.time_s)
                    ),
                )
            else:
                side, a, j = rng.choice(misses)
        if timing:
            bias, side, a, j = max(errors, key=lambda e: abs(e[0]))
        name = ("left", "right")[side]
        joints, xyz = self.plan[side * 2 : side * 2 + 2]
        f = a.fingers[j]
        joint = name + "_" + FINGERS[f]
        k = a.tick
        prev = xyz[lo:hi]
        old = joints[lo:hi]
        dx = dy = dz = dr = dyaw = 0.0
        if timing:
            sign = 1 if bias > 0 else -1
            if timing_tries in (0, 2, 4):
                dz = -sign * [0.002, 0.004, 0.006][timing_tries // 2]
            else:
                dr = sign * [0.05, 0.12, 0.23][timing_tries // 2]
        elif it < 6:
            dx, dy, dz = [
                (0.0, 0.0, 0.003),
                (0.0, 0.0, -0.004),
                (0.005, 0.0, 0.0),
                (-0.005, 0.0, 0.0),
                (0.0, -0.009, 0.0),
                (0.0, 0.009, 0.0),
            ][it]
        else:
            scale = rng.choice([0.5, 1.0, 1.5])
            dx, dy, dz, dr, dyaw = [rng.uniform(-x, x) * scale for x in [0.007, 0.014, 0.005, 0.15, 0.14]]
            if it % 3 == 0:
                dx = dy = dz = 0.0
            if it % 4 == 0:
                dr = dyaw = 0.0
            if it >= 80:
                if it % 2 == 0:
                    dx = dy = dz = 0.0
                    dr = rng.uniform(-0.3, 0.3)
                    dyaw = rng.uniform(-0.35, 0.35)
                elif it % 5 == 1:
                    dx *= 2
                    dy *= 2
                    dz *= 2
        if extras and it % 5 == 2 and f:
            # Center the finger that grazed a neighbour before lowering it further.
            delta = a.notes[j].pitch - min(extras, key=lambda e: abs(e.time_s - a.notes[j].start_s)).midi
            sign = 1 if delta > 0 else -1
            dyaw = -sign * rng.uniform(0.06, 0.20)
            dx = sign * rng.uniform(0.001, 0.006)
            dy = dr = 0.0
            dz = 0.0 if it < 10 else dz
        curl = rng.uniform(-0.5, 0.5) if it >= 60 and f else 0
        delay = rng.choice([-1, 0, 0, 1, 2]) if it >= 60 else 0
        for u in range(max(lo, k - 5), min(hi, k + 2)):
            x, y, z = xyz[u]
            w = min(1, (u - k + 6) / 4) if it < 60 or it % 3 else float(k - 2 <= u <= k)
            xyz[u] = (x + dx * w, y + dy * w, z + dz * w)
            if u >= k + min(1, delay):
                continue
            q = joints[u].copy()
            if delay and lo <= u - delay < hi:
                q.update({jn: v for jn, v in old[u - delay - lo].items() if jn.startswith(joint)})
            if f:
                jn = joint + "-finger_roll2_joint"
                q[jn] = max(-1.55, min(0.0, q[jn] + curl))
                jn = joint + "-finger_yaw_joint"
                q[jn] = max(-0.31, min(0.31, q[jn] + dyaw))
                jn = joint + "-finger_roll1_joint"
                q[jn] = max(0.04, min(1.2, abs(q[jn]) + dr)) * (1 if side and f != 4 else -1)
            else:
                jn = joint + "_roll_joint"
                q[jn] = max(-1.45, min(-0.1, q[jn] - dr))
            joints[u] = q
        return joints, xyz, old, prev


def refine(plan: Motion, events: list[list[Strike]]) -> dict[str, int]:
    """Rehearse overlapping attacks together, reserving a pass for every group."""
    engine = Rehearsal(plan)
    groups = []
    for side, a in sorted(
        ((side, a) for side, col in enumerate(events) for a in col), key=lambda p: p[1].tick
    ):
        if not groups or a.tick - groups[-1][-1][1].tick >= 6:
            groups.append([])
        groups[-1].append((side, a))
    unresolved = 0
    last = 0
    stop = groups[-1][-1][1].tick + 3
    for group in groups:
        lo = max(last, group[0][1].tick - 5)
        hi = group[-1][1].tick + 2
        engine.run(last, lo)
        remaining = EVAL_CONFIG.max_rehearsal_sim_steps - engine.used - (stop - hi) * engine.substeps
        unresolved += engine.optimize(lo, hi, group, remaining, random.Random(EVAL_CONFIG.seed))
        last = hi
    return {
        "unresolved_groups": unresolved,
        "sim_steps_used": engine.used,
        "budget_sim_steps": EVAL_CONFIG.max_rehearsal_sim_steps,
    }
