"""Settings for the two camera modes. Change values here, not in the code."""
from dataclasses import dataclass, field


@dataclass
class Config:
    mode: str = "broadcast"          # "broadcast" or "tactical"
    detector: str = "yolo"           # "yolo" (free, local), "roboflow-local" or "roboflow-cloud"
    rf_model: str = "soccer-players-xy9vk/2"
    model: str = "yolo11n.pt"        # player detector (COCO: person + sports ball)
    openvino: bool = True            # export the model to OpenVINO for Intel CPUs (2-3x faster)
    det_fps: float = 5.0             # how often players are detected (frames per second of video)
    ball_fps: float = 12.5           # how often the ball is looked for (cheap, so more often)
    imgsz: int = 960                 # detector input size
    tiles: int = 1                   # 1 = whole frame; 2 = left/right halves (small, far players)
    conf: float = 0.20               # detector confidence threshold
    # pitch mask (HSV) used to drop spectators, bench and overlays
    grass_h: tuple = (28, 95)
    grass_s_min: int = 35
    grass_v_min: int = 35
    # broadcast only: skip shots that are not the wide play view
    min_field_frac: float = 0.30     # at least this share of the frame must be pitch
    max_player_h: float = 0.22       # median player height / frame height above this = close-up
    cut_threshold: float = 0.55      # colour-histogram similarity below this = camera cut
    # tracking
    track_buffer_s: float = 2.0      # keep a lost player's ID alive this long
    # ball path solver
    ball_max_speed_mps: float = 38.0 # fastest plausible ball speed
    ball_gap_frames: int = 6         # how many ball frames a gap may bridge
    out_video: bool = True
    extra: dict = field(default_factory=dict)


def for_mode(mode: str, **kw) -> Config:
    c = Config(mode=mode)
    if mode == "tactical":
        c.imgsz, c.tiles, c.ball_fps = 960, 2, 15.0
    c.__dict__.update({k: v for k, v in kw.items() if v is not None})
    return c
