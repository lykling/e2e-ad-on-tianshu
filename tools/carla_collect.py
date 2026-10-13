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

"""Collect fine-tuning data in CARLA with the autopilot as the teacher.

The ego vehicle drives itself (CARLA traffic manager); every synchronous
tick saves the camera frame (SAME mount as the bridge: 640x480, fov 90,
x=1.6 z=1.7 — train/serve consistency) plus the autopilot's steering
converted back to wheel radians, in the exact HMB segment layout the
trainer and C++ loader already ingest (steering.csv + center/<ts>.png).
Frames below the speed floor are skipped (standing-at-light samples
carry no useful steering signal for a constant-throttle demo).

Run against an offscreen server (38 ticks/s headless -> sim time runs
~3.8x wall clock), then fine-tune:
    .venv/bin/python tools/train_pilotnet.py --data <out> \
        --init-weights weights/pilotnet.bin --out weights/pilotnet_carla.bin
"""

import argparse
import math
import os
import queue
import sys
import time

import carla


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", default="data/carla_sim/Town10HD")
    ap.add_argument("--minutes", type=float, default=10.0, help="sim minutes to collect")
    ap.add_argument("--speed-floor", type=float, default=1.5,
                    help="m/s; slower frames are treated as standstill (see "
                         "--min-move: red-light stops ARE recorded once the "
                         "ego has moved, at 2 Hz; use 0.2 to keep them)")
    ap.add_argument("--min-move", type=float, default=5.0,
                    help="m of travel since spawn before standstill frames "
                         "are recorded (spawn-standstill carries no signal; "
                         "red-light and follow stops do)")
    ap.add_argument("--rotate-every", type=float, default=0.0,
                    help="seconds between in-run spawn teleports (default off: teleporting "
                         "strands the autopilot; use short bursts at different "
                         "--spawn-offset values for route diversity instead)")
    ap.add_argument("--spawn-offset", type=int, default=0,
                    help="start scanning spawn points from this index (burst diversity)")
    ap.add_argument("--tick-offset", type=int, default=0,
                    help="add this to frame indices (append mode naming)")
    ap.add_argument("--append", action="store_true",
                    help="append to the csv instead of rewriting (burst collection)")
    ap.add_argument("--lr-cameras", action="store_true",
                    help="mount left/right cameras at y=-1/+1 and record "
                         "PilotNet-style recovery views with adjusted labels")
    ap.add_argument("--lr-offset-rad", type=float, default=0.15,
                    help="steer label added to left-camera rows (subtracted on "
                         "right); corrects roughly a 1 m lateral offset")
    ap.add_argument("--image-ext", default="jpg", choices=("jpg", "png"),
                    help="server-side frame encoder (jpg: smaller and cheaper "
                         "to encode than png)")
    ap.add_argument("--npc", type=int, default=0,
                    help="background traffic vehicles (autopilot, lights "
                         "respected); gives the ego follow-and-stop events "
                         "to imitate")
    args = ap.parse_args()

    center_dir = os.path.join(args.out, "center")
    os.makedirs(center_dir, exist_ok=True)
    cam_frames: "dict[str, queue.Queue]" = {"center": queue.Queue()}
    if args.lr_cameras:
        for side in ("left", "right"):
            os.makedirs(os.path.join(args.out, side), exist_ok=True)
            cam_frames[side] = queue.Queue()

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    print(f"collect: map {world.get_map().name}")

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    # A listening port does not mean the world is loaded; the first RPC
    # after boot can time out on big maps. Retry until the server settles.
    for attempt in range(6):
        try:
            world.apply_settings(settings)
            break
        except RuntimeError:
            print(f"collect: world warming up (attempt {attempt + 1}/6)")
            time.sleep(5)
    else:
        sys.exit("collect: world never became ready")

    # The traffic manager must be told about synchronous mode explicitly:
    # with the world sync and the TM async, registered vehicles never
    # receive commands and stand still forever (every spawn looks like a
    # dead spot). Flakily auto-syncs on some servers; never rely on it.
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    bps = world.get_blueprint_library()
    vehicle = None
    cameras: list = []
    frames: "queue.Queue[carla.Image]" = cam_frames["center"]
    spawn_points = world.get_map().get_spawn_points()
    spawn_cursor = 0

    def spawn_ego():
        # Burst mode: start scanning from the offset for route diversity;
        # destroying+respawning mid-run races sensor callbacks (client C++
        # crash) and teleporting strands the autopilot, so diversity comes
        # from SHORT SESSIONS at different offsets, each with one teardown.
        nonlocal vehicle, cameras, spawn_cursor
        spawn_cursor = args.spawn_offset
        for _ in range(len(spawn_points)):
            sp = spawn_points[spawn_cursor % len(spawn_points)]
            spawn_cursor += 1
            vehicle = world.try_spawn_actor(bps.find("vehicle.tesla.model3"), sp)
            if vehicle is not None:
                break
        if vehicle is None:
            return None
        vehicle.set_autopilot(True)
        for q in cam_frames.values():  # drop stale frames from a dead ego
            while not q.empty():
                q.get_nowait()
        lateral = {"center": 0.0, "left": -1.0, "right": 1.0}
        cam_bp = bps.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "640")
        cam_bp.set_attribute("image_size_y", "480")
        cam_bp.set_attribute("fov", "90")
        for name, q in cam_frames.items():
            cam = world.spawn_actor(
                cam_bp,
                carla.Transform(carla.Location(x=1.6, y=lateral[name], z=1.7)),
                attach_to=vehicle)
            cameras.append(cam)
            cam.listen(q.put)
        return vehicle

    if spawn_ego() is None:
        sys.exit("collect: no free spawn point")

    # Background traffic: same TM, autopilot, lights on by default. Far
    # spawn points only - a nearby NPC blocks the ego's birth lane.
    # Blueprint ids shift across CARLA versions, so the pool is whatever
    # four-wheel vehicles the library actually offers.
    npcs = []
    if args.npc > 0:
        ego_loc = vehicle.get_location()
        car_bps = [bp for bp in bps.filter("vehicle.*")
                   if int(bp.get_attribute("number_of_wheels")) == 4]
        for i, sp in enumerate(spawn_points):
            if len(npcs) >= args.npc:
                break
            if sp.location.distance(ego_loc) < 40.0:
                continue
            npc = world.try_spawn_actor(car_bps[(i * 7) % len(car_bps)], sp)
            if npc is not None:
                npc.set_autopilot(True)
                npcs.append(npc)
        print(f"collect: {len(npcs)}/{args.npc} npc vehicles spawned, "
              f"{len(world.get_actors().filter('traffic.traffic_light*'))} traffic lights")

    max_steer_rad = math.radians(vehicle.get_physics_control().wheels[0].max_steer_angle)
    total_ticks = int(args.minutes * 60 * 10)
    kept = skipped_slow = respawns = stalled = 0
    standstill = at_light_ticks = 0
    travel = 0.0
    last_loc = vehicle.get_location()
    t0 = time.time()
    # Pace to realtime: the server-side PNG encoder cannot keep up with
    # unbounded sync ticking (save_to_disk backpressure stalls the sensor
    # pipeline and world.tick() deadlocks); at 10Hz recording is proven.
    next_tick = time.time() + 0.1
    last_spawn_tick = 0
    csv_path = os.path.join(args.out, "steering.csv")
    write_header = not (args.append and os.path.exists(csv_path))
    with open(csv_path, "a" if args.append else "w") as csv:
        if write_header:
            csv.write("timestamp,frame,camera,steering_angle,x,y,speed\n")
        for tick in range(total_ticks):
            time.sleep(max(0.0, next_tick - time.time()))
            next_tick += 0.1
            world.tick()
            try:
                v = vehicle.get_velocity()
                speed = (v.x**2 + v.y**2 + v.z**2) ** 0.5
                steer_rad = vehicle.get_control().steer * max_steer_rad
            except RuntimeError:
                respawns += 1
                print(f"collect: ego died at tick {tick}, respawning ({respawns})")
                if spawn_ego() is None:
                    print("collect: no free spawn point, stopping")
                    break
                travel = 0.0
                last_loc = vehicle.get_location()
                continue
            loc = vehicle.get_location()
            travel += loc.distance(last_loc)
            last_loc = loc
            if speed < args.speed_floor:
                at_light = vehicle.is_at_traffic_light()
                if at_light:
                    at_light_ticks += 1
                if at_light or travel >= args.min_move:
                    # A red light or a follow-stop after real driving is the
                    # very signal Phase S imitates: keep standing frames,
                    # subsampled to 2 Hz (near-duplicates at 10 Hz otherwise).
                    stalled = 0
                    standstill += 1
                    if standstill % 5 != 0:
                        continue
                else:
                    skipped_slow += 1
                    stalled += 1
                    if stalled > 90:  # ~9s stuck: this spawn is a dead spot for
                        # the autopilot - end the burst, the next one starts
                        # from a different offset (diversity by construction)
                        print(f"collect: ego stalled at tick {tick}, ending burst early")
                        break
                    continue
            else:
                stalled = 0
                standstill = 0
            try:
                img = frames.get(timeout=0.5)
            except queue.Empty:
                continue
            name = f"{args.tick_offset + tick:07d}.{args.image_ext}"
            saved = {"center": img}
            for side in ("left", "right"):
                if side in cam_frames:
                    try:
                        saved[side] = cam_frames[side].get(timeout=0.3)
                    except queue.Empty:
                        pass
            for cname, cimg in saved.items():
                cimg.save_to_disk(os.path.join(args.out, cname, name))
                # Left/right mounts see the road as if the car sat ~1 m off
                # center; the adjusted label is the steering that recovers
                # from that offset (the recovery behavior we want to teach).
                label = steer_rad
                if cname == "left":
                    label += args.lr_offset_rad
                elif cname == "right":
                    label -= args.lr_offset_rad
                csv.write(f"{(args.tick_offset + tick) * 100},{name},{cname},"
                          f"{label:.6f},{loc.x:.2f},{loc.y:.2f},{speed:.2f}\n")
            kept += 1
            if tick % 300 == 0:
                csv.flush()
                print(f"collect: tick {tick}/{total_ticks} kept={kept} "
                      f"speed={speed * 3.6:.0f} km/h wall={time.time()-t0:.0f}s "
                      f"respawns={respawns} lights={at_light_ticks}")

    print(f"collect: done kept={kept} skipped_slow={skipped_slow} respawns={respawns} "
          f"at_light_ticks={at_light_ticks}")

    # Teardown order matters: the traffic manager's client thread keeps
    # commanding registered vehicles, so autopilot must be off (and the
    # TM out of sync mode) before any destroy, or the TM races a
    # destroyed actor and aborts the client process.
    for cam in cameras:
        try:
            cam.stop()
            cam.destroy()
        except RuntimeError:
            pass
    try:
        tm.set_synchronous_mode(False)
    except RuntimeError:
        pass
    for npc in npcs:
        try:
            npc.set_autopilot(False)
            npc.destroy()
        except RuntimeError:
            pass
    try:
        if vehicle is not None:
            vehicle.set_autopilot(False)
            vehicle.destroy()
    except RuntimeError:
        pass
    settings.synchronous_mode = False
    world.apply_settings(settings)


if __name__ == "__main__":
    main()
