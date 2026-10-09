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

"""CARLA headless smoke: connect to a running server, spawn an ego vehicle
with an RGB camera in synchronous mode, capture one frame to disk, and tear
everything down cleanly. This is the Phase B feasibility gate: it proves the
simulator runs on this machine (Vulkan headless) and the client stack talks
to it. Run with the .venv-carla interpreter against a server started with
`./CarlaUE4.sh -RenderOffScreen -nosound`.
"""

import sys
import time

import carla


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/carla_frame.png"
    client = carla.Client("localhost", 2000)
    client.set_timeout(15.0)
    world = client.get_world()
    print(f"map: {world.get_map().name}")

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    bps = world.get_blueprint_library()
    vehicle = None
    camera = None
    try:
        vehicle = world.spawn_actor(bps.find("vehicle.tesla.model3"),
                                    world.get_map().get_spawn_points()[0])
        cam_bp = bps.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "640")
        cam_bp.set_attribute("image_size_y", "360")
        cam_bp.set_attribute("fov", "90")
        camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=vehicle)

        frames = []
        camera.listen(frames.append)
        for _ in range(20):
            world.tick()
        deadline = time.time() + 5.0
        while not frames and time.time() < deadline:
            time.sleep(0.1)
        if not frames:
            sys.exit("error: no frame captured")
        img = frames[-1]
        img.save_to_disk(out)
        print(f"captured {len(frames)} frames; saved {img.width}x{img.height} -> {out}")
        print("smoke: PASS")
    finally:
        if camera is not None:
            camera.destroy()
        if vehicle is not None:
            vehicle.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)


if __name__ == "__main__":
    main()
