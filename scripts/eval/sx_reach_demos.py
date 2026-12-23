"""Generate a separate B601-DM simulation training grid for the static reach task."""

import argparse
from pathlib import Path

import numpy as np

from ora.playground.presets import JPEG_QUALITY
from ora.playground.stations.sx_sim import PROMPT, SIDES, Station
from ora.robot.protocol import encode_jpeg_rgb

VARIANT = "bimanual-b601-dm"


def demonstration(station: Station, offset: np.ndarray) -> tuple[list[bytes], np.ndarray, np.ndarray]:
    """Teach smooth measured-anchor chunks. Only the demonstrator can see the target."""
    station.reset(seed=20000)
    station.place_disk(offset)
    initial = station.capture()
    images = [encode_jpeg_rgb(view, JPEG_QUALITY) for view in initial["images"]]
    states, commands = [], []
    for _ in range(8):
        anchor = station.capture_state()
        chunk = np.tile(np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * len(SIDES), np.float32), (5, 1))
        chunk[:, :3] = np.linspace(0.08, 0.4, 5)[:, None] * (station.goal - anchor[:3])
        states.append(anchor)
        commands.append(chunk)
        station.execute(chunk, anchor, lambda: None)
    if not station.metrics()["success"]:
        raise RuntimeError(f"demonstration failed at {offset}: {station.distance()} m")
    return images, np.stack(states), np.stack(commands)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    grid = np.linspace(-0.08, 0.08, 15)
    offsets = np.array([(x, y) for x in grid for y in grid])
    station = Station(VARIANT, seed=20000)
    try:
        rows = [demonstration(station, offset) for offset in offsets]
        images, states, actions = zip(*rows, strict=True)
        np.savez_compressed(
            args.output,
            images=np.asarray(images),
            states=states,
            actions=actions,
            prompt=PROMPT,
            embodiment_id=str(station.robot.id),
        )
        print(f"{len(rows)} demonstrations, {len(rows) * len(states[0])} chunks")
    finally:
        station.close()


if __name__ == "__main__":
    main()
