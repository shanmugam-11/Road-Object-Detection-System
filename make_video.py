"""Turn a folder of KITTI frames into an MP4.
Usage: python make_video.py "path\\to\\image_02\\data"
"""
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg

if len(sys.argv) != 2:
    sys.exit('Usage: python make_video.py "path\\to\\frames_folder"')

frames = sorted(Path(sys.argv[1]).glob("*.png"))
if not frames:
    sys.exit("No PNG frames found in that folder.")

height, width = cv2.imread(str(frames[0])).shape[:2]
output = Path(__file__).parent / "input" / "videos" / "kitti_drive.mp4"
output.parent.mkdir(parents=True, exist_ok=True)

writer = imageio_ffmpeg.write_frames(
    str(output), (width, height), fps=10,  # KITTI cameras record at 10 FPS
    codec="libx264", pix_fmt_in="bgr24", macro_block_size=2,
)
writer.send(None)
for path in frames:
    writer.send(cv2.resize(cv2.imread(str(path)), (width, height)))
writer.close()
print(f"Saved {len(frames)} frames to {output}")
