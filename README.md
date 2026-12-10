# Multi-Camera Person Tracking and Re-Identification

Assigns each person an ID that can remain consistent across multiple cameras. Supports
recorded videos, phone cameras (IP Webcam app), laptop webcams, and recorded videos
played back like live cameras.

**Status:** Research prototype (final-year project). Accuracy has not yet been measured
on labelled data. See [Known limitations](#known-limitations).

## How it works

1. **Detect:** YOLO (YOLO26) detects people in each frame.
2. **Describe:** OSNet-AIN converts each person's appearance into a 512-value feature
   vector.
3. **Track within a camera:** The tracker follows people between frames using their
   bounding-box position and appearance. New tracks must be confirmed over several
   frames; disappeared tracks are retained temporarily and may be re-linked.
4. **Match across cameras:** A shared identity record stores appearance features by
   person and camera. New people are compared with known identities and assigned
   jointly so two people in the same camera cannot take the same ID.
5. **Correct:** When a clear view consistently fits another known ID better, the live
   tracker can correct a mistaken or swapped label.

No model was trained for this project. YOLO is trained on COCO. The OSNet-AIN
re-identification weights used here are from the torchreid model zoo and are trained
on MSMT17, DukeMTMC-reID, and CUHK03.

## Project files

| File or directory | Purpose |
|---|---|
| `live_main.py` | Live mode: phone snapshots, webcams, or recorded videos played in real time |
| `live_tracker.py` | Live tracking and cross-camera identity logic |
| `video_source.py` | Reads supported camera sources and plays video files once in real time |
| `detector.py` | YOLO detection, dark-frame brightening, and re-ID feature extraction |
| `config.py` | Shared settings and thresholds |
| `main.py` | Offline recorded-video mode: tracks each camera, then matches identities |
| `app.py` | Dashboard for managing projects and running `main.py` |
| `tracker.py`, `feature_extractor.py` | Tracking and feature database used by offline mode |
| `visualizer.py` | Draws bounding boxes and ID labels |
| `utils.py` | Shared helper functions |
| `torchreid/` | Local torchreid source used by the project |
| `models/` | Place model weights here; model files are not included |

## Setup (Windows)

1. Open Command Prompt in the project folder and create a virtual environment:
   ```cmd
   py -m venv venv
   venv\Scripts\activate
   ```
   Activate `venv\Scripts\activate` each time you open a new Command Prompt. Inside the
   virtual environment, use `python` rather than `py`.

2. Install the dependencies:
   ```cmd
   pip install ultralytics torch torchvision opencv-python numpy scipy gdown tensorboard
   ```
   The project includes its own `torchreid` source folder.

3. Download the re-ID weights into the `models` folder:
   ```cmd
   mkdir models
   gdown 1nIrszJVYSHf3Ej8-j6DTFdWz8EnO42PB -O models\osnet_ain_x1_0_reid.pth
   ```
   The file must be named `osnet_ain_x1_0_reid.pth`, matching `reid_weights` in
   `config.py`. If `gdown` fails, download it in a browser from
   [Google Drive](https://drive.google.com/file/d/1nIrszJVYSHf3Ej8-j6DTFdWz8EnO42PB/view).

4. The repository already sets `weights_only=False` in
   `torchreid\utils\torchtools.py` to load this checkpoint with PyTorch 2.6+. Only load
   checkpoint files from a trusted source.

5. YOLO downloads its model the first time it runs, so an internet connection is
   required for the initial run.

## Run live mode

1. Open `live_main.py` and edit `CAMERA_URLS`, adding one entry per camera:
   ```python
   CAMERA_URLS = {
       1: "http://PHONE-IP:8080/shot.jpg",  # phone running IP Webcam
       2: 0,                                # laptop webcam
       3: r"D:\path\to\video.mp4",          # recorded video, played like a live camera
   }
   ```
   On Windows, prefix file paths with `r` or use forward slashes. Without a raw string,
   backslashes such as `\v` can be interpreted as escape sequences.

   For a phone, install IP Webcam, start its server, and use its `/shot.jpg` URL. Keep
   the phone awake and connected to the same Wi-Fi network as the computer.

2. Run:
   ```cmd
   python live_main.py
   ```

3. The **Cameras** window shows the feeds side by side:
   - Green box with `ID: n`: confirmed person.
   - Yellow box with `Waiting...`: track is still being checked.
   - Press `q` in the window to quit.
   - Recorded videos play once at their original speed. Frames may be skipped if
     processing cannot keep up. If every source is a video file, the program stops
     after all videos finish and prints the final known identities.

## Run recorded-video mode and dashboard

1. Put the input videos in `projects/<project-name>/videos`.
2. Run the dashboard:
   ```cmd
   python app.py
   ```
   Or run a project directly:
   ```cmd
   python main.py --project demoRoom
   ```
3. Offline mode processes each camera in three passes: track people within each video,
   match identities across videos, and write annotated output videos under that
   project's `outputs` directory. It uses the complete videos before deciding matches,
   so use it for review and evaluation rather than as a live system.
4. `main.py` creates its own `ReIDConfig(...)`; settings explicitly supplied there
   override defaults from `config.py`.

## Settings

Edit shared settings in `config.py`. Note that `main.py` overrides some values when it
creates its offline-mode configuration.

| Setting | Meaning |
|---|---|
| `yolo_model` | YOLO model name (`live_main.py` selects `yolo26n.pt`) |
| `reid_weights` | Path to the re-ID weights file |
| `detect_low_conf` / `new_track_conf` | Weak detections may continue an existing track; new tracks require higher confidence |
| `min_height_frac`, `min_aspect` | Minimum person-box size and height-to-width ratio |
| `static_min_conf` | Minimum confidence for a stationary object to be accepted as a person |
| `dark_mean_brightness` | Brightness threshold below which frames are brightened |
| `confirm_hits` | Number of frames required before a new person gets an ID |
| `lost_keep_frames` | How long a missing track is retained |
| `relink_similarity` | Similarity required to re-link a returning person |
| `min_link_similarity` | Similarity floor for joining a detection to an existing track |
| `feature_match_threshold` | Similarity threshold for matching identities on the same camera |
| `cross_camera_drop` | Allowed reduction in similarity for another camera |
| `swap_margin` | How much better another ID must fit before the live tracker corrects a label |
| `reid_gray` | Compare appearances in grayscale; may help with washed-out camera colours |

Change one threshold at a time. Raising a similarity threshold generally reduces false
merges but may create more split identities; lowering it can do the opposite. The live
terminal prints similarity scores when identities are assigned to help with tuning.

## Troubleshooting

| Problem | Suggested fix |
|---|---|
| `No module named 'ultralytics'` | Activate the virtual environment and install the dependencies |
| `CANNOT OPEN VIDEO` | Check the video path and filename; use a raw Windows path string |
| `Weights only load failed` | Confirm that the checkpoint is from a trusted source and that the repository's `weights_only=False` change is present |
| `WARNING: re-ID weights file not found` | Check that `models\osnet_ain_x1_0_reid.pth` exists and has the exact filename |
| CPU usage is high | Lower `PROCESS_WIDTH` in `live_main.py`, close other applications, or use a GPU where supported |
| One person gets different IDs across cameras | Compare the printed similarity scores; consider `reid_gray` or carefully tune `feature_match_threshold` |
| Phone feed dims or stops | Disable screen timeout and keep the phone charging |

## Known limitations

- Accuracy has not been measured on labelled video; there are no ID-switch or IDF1
  results yet.
- People wearing identical clothes may look alike to the model.
- Large lighting differences between cameras can reduce matching quality.
- Dark scenes can lower YOLO confidence and cause people in dark clothing to be missed.
- Someone fully hidden for a long time may receive a new ID.
- Live mode may run at only a few frames per second on a CPU-only computer.
- A cloud GPU cannot directly reach phone cameras on a local network; use recorded
  videos in that environment.
- Feature vectors, not names or face images, are stored, but consent notices, deletion
  controls, and access controls have not been implemented.

## Planned work

- Measure accuracy on labelled video, including ID switches and IDF1.
- Fine-tune YOLO on project footage in both dark and bright conditions.
- Add a marker to follow one selected person across views.
- Test with three or more cameras and more people.
- Add privacy controls and a short user guide.
