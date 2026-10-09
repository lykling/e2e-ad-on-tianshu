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
    ap.add_argument("--speed-floor", type=float, default=1.5, help="m/s; slower frames skipped")
    args = ap.parse_args()

    center_dir = os.path.join(args.out, "center")
    os.makedirs(center_dir, exist_ok=True)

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

    bps = world.get_blueprint_library()
    vehicle = None
    camera = None
    frames: "queue.Queue[carla.Image]" = queue.Queue()
    spawn_points = world.get_map().get_spawn_points()
    spawn_cursor = 0

    def spawn_ego():
        # (Re)spawn the autopilot pair; CARLA occasionally destroys the ego
        # mid-run, and some spawn points are traffic-manager dead spots the
        # autopilot never leaves - rotate through points on every spawn and
        # let the stall detector in the loop trigger the next rotation.
        nonlocal vehicle, camera, spawn_cursor
        for _ in range(len(spawn_points)):
            sp = spawn_points[spawn_cursor % len(spawn_points)]
            spawn_cursor += 1
            vehicle = world.try_spawn_actor(bps.find("vehicle.tesla.model3"), sp)
            if vehicle is not None:
                break
        if vehicle is None:
            return None
        vehicle.set_autopilot(True)
        cam_bp = bps.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "640")
        cam_bp.set_attribute("image_size_y", "480")
        cam_bp.set_attribute("fov", "90")
        camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=vehicle)
        camera.listen(frames.put)
        return vehicle

    if spawn_ego() is None:
        sys.exit("collect: no free spawn point")

    max_steer_rad = math.radians(vehicle.get_physics_control().wheels[0].max_steer_angle)
    total_ticks = int(args.minutes * 60 * 10)
    kept = skipped_slow = respawns = stalled = 0
    t0 = time.time()
    # Pace to realtime: the server-side PNG encoder cannot keep up with
    # unbounded sync ticking (save_to_disk backpressure stalls the sensor
    # pipeline and world.tick() deadlocks); at 10Hz recording is proven.
    next_tick = time.time() + 0.1
    with open(os.path.join(args.out, "steering.csv"), "w") as csv:
        csv.write("timestamp,frame,steering_angle\n")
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
                continue
            if speed < args.speed_floor:
                skipped_slow += 1
                stalled += 1
                if stalled > 60:  # ~6s without moving: dead spawn, rotate
                    print(f"collect: ego stalled at tick {tick}, rotating spawn point")
                    stalled = 0
                    try:
                        camera.stop()
                        camera.destroy()
                        vehicle.destroy()
                    except RuntimeError:
                        pass
                    if spawn_ego() is None:
                        print("collect: no free spawn point, stopping")
                        break
                continue
            stalled = 0
            try:
                img = frames.get(timeout=0.5)
            except queue.Empty:
                continue
            name = f"{tick:07d}.png"
            img.save_to_disk(os.path.join(center_dir, name))
            csv.write(f"{tick * 100},{name},{steer_rad:.6f}\n")
            kept += 1
            if tick % 300 == 0:
                csv.flush()
                print(f"collect: tick {tick}/{total_ticks} kept={kept} "
                      f"speed={speed * 3.6:.0f} km/h wall={time.time()-t0:.0f}s "
                      f"respawns={respawns}")

    print(f"collect: done kept={kept} skipped_slow={skipped_slow} respawns={respawns}")

    try:
        if camera is not None:
            camera.stop()
            camera.destroy()
    except RuntimeError:
        pass
    try:
        if vehicle is not None:
            vehicle.destroy()
    except RuntimeError:
        pass
    settings.synchronous_mode = False
    world.apply_settings(settings)


if __name__ == "__main__":
    main()
