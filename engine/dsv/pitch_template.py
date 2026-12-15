"""Real-pitch positions (metres) of the 28 keypoints of the Roboflow 'football-field-detection' model.

x runs along the pitch from the left goal line (0) to the right goal line (105); y runs from the far
touchline (0) to the near touchline (68). Standard markings: penalty box 16.5 x 40.32 m, goal area
5.5 x 18.32 m, centre circle and penalty arc radius 9.15 m, penalty spot 11 m.
The index -> landmark layout was worked out from the dataset's labelled frames (see Stage 2 notes).
"""
import numpy as np

L, W = 105.0, 68.0
BOX_L, BOX_W = 16.5, 40.32
GA_L, GA_W = 5.5, 18.32
R = 9.15
ARC_DY = float(np.sqrt(R ** 2 - (BOX_L - 11.0) ** 2))  # where the penalty arc meets the box edge

_y = {"box_far": (W - BOX_W) / 2, "ga_far": (W - GA_W) / 2, "ga_near": (W + GA_W) / 2, "box_near": (W + BOX_W) / 2}

TEMPLATE = {
    # left goal line, far -> near
    0: (0, 0), 1: (0, _y["box_far"]), 2: (0, _y["ga_far"]), 3: (0, _y["ga_near"]), 4: (0, _y["box_near"]), 5: (0, W),
    6: (GA_L, _y["ga_far"]), 7: (GA_L, _y["ga_near"]),
    8: (BOX_L, _y["box_far"]), 9: (BOX_L, _y["box_near"]),
    25: (BOX_L, W / 2 - ARC_DY), 24: (BOX_L, W / 2 + ARC_DY),
    # halfway line, far -> near
    17: (L / 2, 0), 18: (L / 2, W / 2 - R), 19: (L / 2, W / 2 + R), 10: (L / 2, W),
    # right goal line, far -> near
    16: (L, 0), 15: (L, _y["box_far"]), 14: (L, _y["ga_far"]), 13: (L, _y["ga_near"]), 12: (L, _y["box_near"]), 11: (L, W),
    22: (L - GA_L, _y["ga_far"]), 23: (L - GA_L, _y["ga_near"]),
    21: (L - BOX_L, _y["box_far"]), 20: (L - BOX_L, _y["box_near"]),
    27: (L - BOX_L, W / 2 - ARC_DY), 26: (L - BOX_L, W / 2 + ARC_DY),
}
POINTS = np.array([TEMPLATE[i] for i in range(28)], np.float64)
