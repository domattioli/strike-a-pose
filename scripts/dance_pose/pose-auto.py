#!/usr/bin/env python3
"""Read PNGs with a local MediaPipe model and emit pixel landmarks as JSON."""
import argparse
import json

import mediapipe as mp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('frames', nargs='+')
    args = parser.parse_args()
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=args.model),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1,
    )
    results = []
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for path in args.frames:
            image = mp.Image.create_from_file(path)
            detection = landmarker.detect(image)
            landmarks = detection.pose_landmarks[0] if detection.pose_landmarks else []
            results.append([{'x': point.x * image.width, 'y': point.y * image.height,
                             'visibility': point.visibility} for point in landmarks])
    print(json.dumps(results))


if __name__ == '__main__':
    main()
