# Dance pose pipeline

Scripts that extract poses from dance GIFs with four detectors (MediaPipe, YOLO, ViTPose,
RTMPose), fuse them, score them and draw overlays. They were copied from the author's website
repository (commit `9dcf923`) to keep the pose work next to this project.

This is an archived copy. It does not run on its own here: it reads the `dance-data/` folder and
`scripts/dance/lib/gains.mjs` of the website repository, neither of which is included.

Model weights are not committed. The ViTPose detector downloads
`usyd-community/vitpose-plus-base` from Hugging Face on first use. Python packages are listed in
`requirements.txt`; `requirements-cloud.txt` is for cloud runs.
