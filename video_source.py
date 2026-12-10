# video_source.py -- one place that reads a "camera", whatever it is
#   "http://.../shot.jpg"  -> phone running IP Webcam
#   0, 1                   -> laptop / USB webcam
#   "videos/cam1.mp4"      -> a recorded video played IN REAL TIME, like a live camera (no loop)
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np

_captures = {}
_play_start = [None]


def start_clock():
    """Call once, when every camera is ready, so all recorded videos start at the same moment."""
    _play_start[0] = time.time()


def is_video_file(source):
    return isinstance(source, str) and not source.startswith("http")


def finished(source):
    e = _captures.get(source)
    return bool(e and e['done'])


def _read_http(url):
    with urlopen(url, timeout=2) as response:
        data = response.read()
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def _read_webcam(index):
    e = _captures.get(index)
    if e is None:
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        e = _captures[index] = {'cap': cap, 'done': False}
    ok, frame = e['cap'].read()
    return frame if ok else None


def _read_video_realtime(path):
    """Play the file at its own speed against the wall clock. If the AI is slower than the
    video, frames are SKIPPED (exactly what a live camera does). The video is never looped."""
    e = _captures.get(path)
    if e is None:
        cap = cv2.VideoCapture(path)
        e = _captures[path] = {'cap': cap, 'fps': cap.get(cv2.CAP_PROP_FPS) or 25.0,
                               'pos': -1, 'done': False}
    if e['done']:
        return None
    if _play_start[0] is None:
        start_clock()
    target = int((time.time() - _play_start[0]) * e['fps'])
    if target <= e['pos']:
        time.sleep(0.005)          # we are ahead of the video clock: wait for the next frame
        return None
    cap = e['cap']
    while e['pos'] < target - 1:   # we are behind: skip frames
        if not cap.grab():
            e['done'] = True
            return None
        e['pos'] += 1
    ok, frame = cap.read()
    e['pos'] += 1
    if not ok:
        e['done'] = True
        return None
    return frame


def read_frame(source):
    if isinstance(source, int):
        return _read_webcam(source)
    if is_video_file(source):
        return _read_video_realtime(source)
    return _read_http(source)