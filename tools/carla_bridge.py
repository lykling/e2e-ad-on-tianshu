#!/usr/bin/env python3
# Copyright 2026 Pride Leong.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CARLA bridge: the Python half of the M3 closed loop.

Relays RGB camera frames from CARLA to the tianshu flow over TCP and
applies the returned steering + desired speed to the ego vehicle.
Protocol: bridge -> flow [u32 length][u8 cmd][u8 v_q][RGB bytes] (v3
downlink, len counts the RGB payload only; v_q = speed m/s * 17 feeds
the net's ego-speed input plane), flow -> bridge [f32 steer][f32 v_des]
(v2 uplink). The loop is lockstep: one frame per synchronous tick, the
next tick waits for the reply (2s timeout holds the last steer and
v_des).

Longitudinal control (Phase S): a P controller tracks v_des - throttle
when below target, brake when above; a full-stop hold engages when both
v_des and the measured speed sit near zero. --throttle caps the throttle
authority, --vmax clamps v_des so the demo stays inside the steering
envelope the weights were validated on.

Run against a headless server started with:
    ./CarlaUE4.sh -RenderOffScreen -nosound
then start the flow with E2E_CARLA=1.

Driving quality is not a gate (real-road-trained weights vs simulator
domain gap); acceptance is loop integrity at ~10 Hz for the duration.
"""

import argparse
import os
import queue
import socket
import struct
import sys
import threading
import time

import carla
import numpy as np


def recv_exact(conn, n: int):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="localhost", help="CARLA server host")
    ap.add_argument("--port", type=int, default=2000, help="CARLA server port")
    ap.add_argument("--bridge-port", type=int, default=24567)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--throttle", type=float, default=0.3,
                    help="max throttle the P controller may command")
    ap.add_argument("--vmax", type=float, default=3.0,
                    help="v_des clamp [m/s]. Defaults track the M6-proven "
                         "regime: commanded 3.0 settles to ~2.2-2.3 m/s "
                         "actual through P droop (the steering weights' "
                         "validated cruise; 14 km/h crashes at the spawn "
                         "junction, crawling starves junction crossings "
                         "against the light phases)")
    ap.add_argument("--vfloor", type=float, default=1.5,
                    help="progress floor on v_des [m/s] while NOT held by a red "
                         "light - the imitation corpus barely demonstrates "
                         "launching from standstill (red-light equilibria "
                         "dominate v=0 scenes), so the rule shell guarantees "
                         "forward progress")
    ap.add_argument("--creep-speed", type=float, default=0.8,
                    help="crawl speed [m/s] toward the true stop line while held "
                         "but still >3 m from it (the light's stop waypoints; "
                         "stop at the line, not where the trigger zone caught "
                         "the car)")
    ap.add_argument("--thr-kp", type=float, default=0.2,
                    help="throttle gain per m/s of (v_des - v)")
    ap.add_argument("--brake-kp", type=float, default=0.25,
                    help="brake gain per m/s of (v - v_des)")
    ap.add_argument("--sync", action="store_true",
                    help="synchronous mode (deterministic acceptance runs); default is "
                         "asynchronous, where the world runs realtime-smooth in the "
                         "spectator window and the control loop paces on camera frames")
    ap.add_argument("--record", default="",
                    help="directory for saving the ego camera view as PNGs (encode "
                         "afterwards with ffmpeg; the intended way to watch the loop "
                         "on hosts whose on-screen 3D present path is slow)")
    ap.add_argument("--steer-alpha", type=float, default=1.0,
                    help="steer EMA factor: cmd = alpha*net + (1-alpha)*prev "
                         "(1.0 = off, no smoothing; 0.5/0.3 used for damping "
                         "overcorrection oscillation)")
    ap.add_argument("--steer-rate", type=float, default=0.0,
                    help="per-frame wheel-angle rate limit in rad (0 = off); bounds "
                         "how fast the commanded steer may change between ticks")
    ap.add_argument("--log-every", type=int, default=30,
                    help="telemetry print period in ticks (default 30; use 10 for "
                         "curve-entry timing analysis)")
    ap.add_argument("--spawn-offset", type=int, default=0,
                    help="start scanning for a free spawn point at this index "
                         "(modulo the map's spawn point count); mirrors "
                         "carla_collect for route diversity")
    ap.add_argument("--record-chase", default="",
                    help="also record a rear chase camera to this directory; "
                         "frames are indexed to match --record for side-by-side "
                         "composition")
    ap.add_argument("--turn-plan", default="",
                    help="comma list of junction turns for the net's command "
                         "input, e.g. 'l,l' - each junction encountered advances "
                         "the plan; entries l/r/s map to left/right/straight. "
                         "The command activates while a junction sits within "
                         "~20 m ahead (matching the trainer's labeling window)")
    ap.add_argument("--tick-log", default="",
                    help="per-tick CSV (tick,speed,v_eff,held,off,j,cmd,x,y,"
                         "stop_line_dist) for full-resolution analysis; the "
                         "console line samples every --log-every ticks and "
                         "junction interiors are excluded from its lane "
                         "judgment - only this file sees everything")
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(15.0)
    world = client.get_world()
    print(f"bridge: connected, map {world.get_map().name}")

    settings = world.get_settings()
    settings.synchronous_mode = args.sync
    if args.sync:
        settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.bridge_port))
    srv.listen(1)
    print(f"bridge: waiting for the flow on 127.0.0.1:{args.bridge_port}")
    conn, _ = srv.accept()
    conn.settimeout(2.0)
    print("bridge: flow connected")
    tick_log = None
    if args.tick_log:
        tick_log = open(args.tick_log, "w", buffering=1)
        tick_log.write("tick,speed_kmh,v_eff,held,off,j,cmd,x,y,stop_line_m\n")
        print(f"bridge: per-tick log -> {args.tick_log}")

    bps = world.get_blueprint_library()
    vehicle = None
    camera = None
    chase_camera = None
    collision_sensor = None
    frames: "queue.Queue[carla.Image]" = queue.Queue()
    chase_frames: "queue.Queue[carla.Image]" = queue.Queue()
    spectator = world.get_spectator()
    carla_map = world.get_map()
    ticks = sent = timeouts = 0
    steer = 0.0
    steer_raw = 0.0  # undamped network output, telemetry only
    v_des = 0.0  # held until the first reply; 0 = standstill until then
    v_des_list = []
    v_raw_list = []  # net outputs before the [0, vmax] clamp
    throttle_cmd = 0.0
    brake_cmd = 0.0
    speeds = []
    record_dir = args.record
    chase_dir = args.record_chase
    if record_dir:
        os.makedirs(record_dir, exist_ok=True)
        print(f"bridge: recording camera view to {record_dir}")
    if chase_dir:
        os.makedirs(chase_dir, exist_ok=True)
        print(f"bridge: recording chase view to {chase_dir}")
    try:
        spawn_points = world.get_map().get_spawn_points()
        for i in range(len(spawn_points)):
            sp = spawn_points[(args.spawn_offset + i) % len(spawn_points)]
            vehicle = world.try_spawn_actor(bps.find("vehicle.tesla.model3"), sp)
            if vehicle is not None:
                break
        if vehicle is None:
            sys.exit("bridge: no free spawn point")
        # Park the spectator behind the spawn so the ego is visible from
        # the first tick even before it moves.
        tr0 = vehicle.get_transform()
        fwd0 = tr0.get_forward_vector()
        spectator.set_transform(carla.Transform(
            carla.Location(x=tr0.location.x - fwd0.x * 8, y=tr0.location.y - fwd0.y * 8,
                           z=tr0.location.z + 4),
            carla.Rotation(pitch=-15.0, yaw=tr0.rotation.yaw)))
        cam_bp = bps.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "640")
        cam_bp.set_attribute("image_size_y", "480")
        cam_bp.set_attribute("fov", "90")
        if not args.sync:
            cam_bp.set_attribute("sensor_tick", "0.1")
        camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=vehicle)
        camera.listen(frames.put)
        if chase_dir:
            chase_bp = bps.find("sensor.camera.rgb")
            chase_bp.set_attribute("image_size_x", "640")
            chase_bp.set_attribute("image_size_y", "480")
            chase_bp.set_attribute("fov", "90")
            if not args.sync:
                chase_bp.set_attribute("sensor_tick", "0.1")
            chase_camera = world.spawn_actor(
                chase_bp, carla.Transform(carla.Location(x=-6.5, z=2.8),
                                          carla.Rotation(pitch=-15.0)), attach_to=vehicle)
            chase_camera.listen(chase_frames.put)

        def save_chase(idx: int) -> None:
            # Keep the latest queued chase frame; in sync mode both cameras
            # render per world.tick(), so it matches (at most one tick late).
            if not chase_dir:
                return
            latest = None
            while True:
                try:
                    latest = chase_frames.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                latest.save_to_disk(os.path.join(chase_dir, f"{idx:06d}.png"))

        # Rule safety shell: the net is a pure pixels->steer mapping with
        # no collision concept; on impact the shell takes over (full
        # brake), records the stop, and ends the run cleanly.
        collision_event = threading.Event()
        collision_sensor = world.spawn_actor(bps.find("sensor.other.collision"),
                                             carla.Transform(), attach_to=vehicle)
        collision_sensor.listen(lambda _: collision_event.set())

        # Steering scale: the model outputs wheel angle in radians; CARLA
        # expects steer normalized to the vehicle's maximum wheel lock.
        import math
        max_steer_rad = math.radians(
            vehicle.get_physics_control().wheels[0].max_steer_angle)
        print(f"bridge: max wheel lock {max_steer_rad:.2f} rad")

        deadline = time.time() + args.duration
        rec_idx = 0
        brake_ticks = 0
        collided = False
        plan = [{"l": 1, "r": 2, "s": 0}[p.strip().lower()]
                for p in args.turn_plan.split(",") if p.strip()]
        plan_i = 0
        prev_near = False
        while time.time() < deadline:
            if collision_event.is_set():
                if not collided:
                    collided = True
                    print("bridge: collision - rule shell engaged (full brake, run ends)")
                vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
                if args.sync:
                    world.tick()
                try:
                    img = frames.get(timeout=0.2)
                    if record_dir:
                        img.save_to_disk(os.path.join(record_dir, f"{rec_idx:06d}.png"))
                        save_chase(rec_idx)
                        rec_idx += 1
                except queue.Empty:
                    pass
                brake_ticks += 1
                if brake_ticks >= 15:  # ~1.5s of visible braking
                    break
                continue
            if args.sync:
                world.tick()
            try:
                img = frames.get(timeout=0.5)
            except queue.Empty:
                continue
            ticks += 1
            arr = np.frombuffer(img.raw_data, dtype=np.uint8)
            arr = arr.reshape(img.height, img.width, 4)
            rgb = arr[:, :, :3][:, :, ::-1].tobytes()  # BGRA -> RGB
            wp_now = carla_map.get_waypoint(vehicle.get_location())
            nxt = wp_now.next(20.0)
            junction_near = wp_now.is_junction or bool(nxt and nxt[-1].is_junction)
            if prev_near and not junction_near:
                plan_i += 1  # a junction passed: advance the turn plan
            prev_near = junction_near
            nav_cmd = (plan[plan_i]
                       if plan and plan_i < len(plan) and junction_near else 0)
            if record_dir:
                img.save_to_disk(os.path.join(record_dir, f"{rec_idx:06d}.png"))
                save_chase(rec_idx)
                rec_idx += 1
            # Protocol v3 downlink: [u32 len][u8 cmd][u8 v_q][RGB]; len
            # counts RGB only, v_q = v m/s * 17 (byte/255 == v/15 plane).
            vv = vehicle.get_velocity()
            v_ms = (vv.x**2 + vv.y**2 + vv.z**2) ** 0.5
            v_q = max(0, min(255, round(v_ms * 17.0)))
            try:
                conn.sendall(struct.pack("<I", len(rgb)) + bytes([nav_cmd, v_q]) + rgb)
                sent += 1
            except OSError:
                print("bridge: flow disconnected")
                break
            reply = None
            try:
                reply = recv_exact(conn, 8)
            except socket.timeout:
                timeouts += 1
            if reply is not None:
                # Protocol v2 uplink: [f32 steer][f32 v_des].
                steer_raw, v_des = struct.unpack("<ff", reply)
                steer_raw = max(-1.0, min(1.0, steer_raw / max_steer_rad))
                v_raw_list.append(v_des)  # pre-clamp net output, telemetry
                v_des = max(0.0, min(args.vmax, v_des))
                # Damping knobs (default off: alpha=1, rate=0): EMA plus an
                # optional rate limit, in normalized steer units despite
                # --steer-rate being given in rad. Counters overcorrection
                # oscillation from weights with oversized output range.
                cmd = args.steer_alpha * steer_raw + (1.0 - args.steer_alpha) * steer
                if args.steer_rate > 0.0:
                    rate_norm = args.steer_rate / max_steer_rad
                    cmd = max(steer - rate_norm, min(steer + rate_norm, cmd))
                steer = cmd
            v_des_list.append(v_des)
            # Full-resolution lane state, every tick: the console line
            # samples every --log-every ticks and its lane judgment skips
            # junction interiors - only the tick log sees everything.
            loc3 = vehicle.get_transform().location
            wp_tick = carla_map.get_waypoint(loc3)
            ctr = wp_tick.transform
            right_v = ctr.get_right_vector()
            off = ((loc3.x - ctr.location.x) * right_v.x
                   + (loc3.y - ctr.location.y) * right_v.y)
            # Rule shell on longitudinal legality: a red/yellow light ahead
            # of a not-yet-committed car forces a stop; once inside the
            # junction box the car commits and drives through (braking
            # mid-junction blocks the box and eats the remaining phase).
            # A held car creeps up to the TRUE stop line (the light's stop
            # waypoints - the pole itself sits past the line) and stops
            # within ~3 m of it, instead of stopping wherever the trigger
            # zone caught it.
            held = False
            creep = False
            sl_dist = ""
            if v_ms < 4.0 and not wp_now.is_junction:
                try:
                    light = vehicle.get_traffic_light()
                    state = vehicle.get_traffic_light_state()
                    if (light is not None and state
                            in (carla.TrafficLightState.Red,
                                carla.TrafficLightState.Yellow)):
                        strict = (2.0 if state == carla.TrafficLightState.Red
                                  else 4.0)
                        if v_ms < strict:
                            held = True
                            sl = min((loc3.distance(w.transform.location)
                                      for w in light.get_stop_waypoints()),
                                     default=99.0)
                            sl_dist = f"{sl:.1f}"
                            creep = sl > 3.0
                except RuntimeError:
                    pass
            if held:
                v_eff = args.creep_speed if creep else 0.0
            else:
                v_eff = max(v_des, args.vfloor)
            err = v_eff - v_ms
            if v_eff < 0.3 and v_ms < 0.3:
                throttle_cmd, brake_cmd = 0.0, 1.0  # hold a full stop
            else:
                throttle_cmd = max(0.0, min(args.throttle, err * args.thr_kp))
                brake_cmd = max(0.0, min(1.0, -err * args.brake_kp))
            vehicle.apply_control(carla.VehicleControl(throttle=throttle_cmd,
                                                       brake=brake_cmd, steer=steer))
            speeds.append(3.6 * v_ms)
            if tick_log is not None:
                tick_log.write(
                    f"{ticks},{3.6 * v_ms:.2f},{v_eff:.2f},{int(held)},"
                    f"{off:+.2f},{int(wp_tick.is_junction)},{nav_cmd},"
                    f"{loc3.x:.2f},{loc3.y:.2f},{sl_dist}\n")
            # Chase the ego with the spectator so a windowed server shows
            # the loop without manual camera flying.
            tr = vehicle.get_transform()
            fwd = tr.get_forward_vector()
            spectator.set_transform(carla.Transform(
                carla.Location(x=tr.location.x - fwd.x * 8, y=tr.location.y - fwd.y * 8,
                               z=tr.location.z + 4),
                carla.Rotation(pitch=-15.0, yaw=tr.rotation.yaw)))
            if ticks % args.log_every == 0:
                print(f"bridge: tick={ticks} speed={speeds[-1]:5.1f} km/h "
                      f"v_des={v_des:4.1f}/{v_eff:4.1f}{'*' if held else ' '} "
                      f"thr={throttle_cmd:.2f} brk={brake_cmd:.2f} "
                      f"steer={steer:+.3f} raw={steer_raw:+.3f} cmd={nav_cmd} "
                      f"pos=({loc3.x:6.1f},{loc3.y:6.1f}) off={off:+.2f} "
                      f"j={int(wp_tick.is_junction)} timeouts={timeouts}"
                      + (f" sl={sl_dist}" if sl_dist else ""))
        print("bridge: duration reached - destroying actors (the car disappearing"
              " is this teardown, not a crash)")
    finally:
        if collision_sensor is not None:
            collision_sensor.destroy()
        if chase_camera is not None:
            chase_camera.destroy()
        if camera is not None:
            camera.destroy()
        if vehicle is not None:
            vehicle.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)
        conn.close()
        srv.close()
        if tick_log is not None:
            tick_log.close()

    avg = sum(speeds) / len(speeds) if speeds else 0.0
    if v_des_list:
        arr = np.array(v_des_list)
        raw = np.array(v_raw_list) if v_raw_list else arr
        stopped = sum(1 for s in speeds if s < 1.0)
        print(f"bridge: v_des avg={arr.mean():.2f} std={arr.std():.2f} "
              f"min={arr.min():.2f} max={arr.max():.2f} m/s | net raw "
              f"avg={raw.mean():.2f} std={raw.std():.2f} | "
              f"ticks under 1 km/h: {stopped}")
    print(f"bridge: done ticks={ticks} frames_sent={sent} steer_timeouts={timeouts} "
          f"avg_speed={avg:.1f} km/h")
    print("bridge: PASS" if sent >= 50 and timeouts < sent * 0.1 else "bridge: FAIL")


if __name__ == "__main__":
    main()
