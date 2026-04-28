from pathlib import Path
from nuscenes.nuscenes import NuScenes

DATAROOT = Path(__file__).parent / "data" / "nuscenes"


def load_nusc(version="v1.0-mini"):
    return NuScenes(version=version, dataroot=str(DATAROOT), verbose=False)


CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

FRONT_CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"]
BACK_CAMERAS  = ["CAM_BACK",  "CAM_BACK_LEFT",  "CAM_BACK_RIGHT"]


def iter_cam_front(nusc):
    """Yield (img_path, timestamp, scene_name, sample_token) for CAM_FRONT only."""
    for scene in nusc.scene:
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            cam = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            img_path = DATAROOT / cam["filename"]
            yield str(img_path), cam["timestamp"], scene["name"], token
            token = sample["next"]


def iter_all_cameras(nusc):
    """Yield (img_path, timestamp, scene_name, camera, sample_token) for all 6 cameras."""
    for scene in nusc.scene:
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            for cam_name in CAMERAS:
                cam = nusc.get("sample_data", sample["data"][cam_name])
                img_path = DATAROOT / cam["filename"]
                yield str(img_path), cam["timestamp"], scene["name"], cam_name, token
            token = sample["next"]


def iter_single_scene(nusc, scene_name, cameras=None):
    """Yield frames for one named scene. cameras defaults to all 6."""
    cams = cameras or CAMERAS
    scene = next((s for s in nusc.scene if s["name"] == scene_name), None)
    if scene is None:
        raise ValueError(f"Scene '{scene_name}' not found. Available: {list_scenes(nusc)}")
    token = scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        for cam_name in cams:
            cam = nusc.get("sample_data", sample["data"][cam_name])
            img_path = DATAROOT / cam["filename"]
            yield str(img_path), cam["timestamp"], scene_name, cam_name, token
        token = sample["next"]


def list_scenes(nusc):
    """Return list of (scene_name, n_frames, description) tuples."""
    result = []
    for s in nusc.scene:
        count = 0
        token = s["first_sample_token"]
        while token:
            count += 1
            token = nusc.get("sample", token)["next"]
        result.append((s["name"], count, s["description"][:60]))
    return result


def print_scenes(nusc):
    print(f"{'Scene':<15} {'Frames':>6}  Description")
    print("─" * 70)
    for name, n, desc in list_scenes(nusc):
        print(f"{name:<15} {n:>6}  {desc}")
