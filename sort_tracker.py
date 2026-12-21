import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test, bb_gt):
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    denom = area_test + area_gt - wh
    return np.where(denom > 0, wh / denom, 0.0)


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        # State: [x1, y1, x2, y2, vx1, vy1, vx2, vy2]
        self.x = np.zeros((8, 1), dtype=np.float32)
        self.x[:4, 0] = bbox[:4]

        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float32)
        self.H[:4, :4] = np.eye(4, dtype=np.float32)

        self.P = np.eye(8, dtype=np.float32) * 10.0
        self.P[4:, 4:] *= 100.0

        self.R = np.eye(4, dtype=np.float32) * 1.0
        self.Q = np.eye(8, dtype=np.float32) * 0.01
        self.Q[4:, 4:] *= 0.1

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.hits = 1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.time_since_update += 1
        return self.x[:4, 0].copy()

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        z = np.array(bbox[:4], dtype=np.float32).reshape((4, 1))
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        eye8 = np.eye(8, dtype=np.float32)
        self.P = (eye8 - K @ self.H) @ self.P

    def get_state(self):
        return self.x[:4, 0].copy()


class Sort:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []

    def update(self, dets=np.empty((0, 5))):
        predicted = []
        to_delete = []

        for idx, trk in enumerate(self.trackers):
            pos = trk.predict()
            if np.any(np.isnan(pos)):
                to_delete.append(idx)
            else:
                predicted.append(pos)

        for idx in reversed(to_delete):
            self.trackers.pop(idx)

        trks = np.array(predicted, dtype=np.float32) if predicted else np.empty((0, 4), dtype=np.float32)
        matched, unmatched_dets, unmatched_trks = self._associate(dets, trks)

        for trk_idx, det_idx in matched:
            self.trackers[trk_idx].update(dets[det_idx, :4])

        for det_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[det_idx, :4]))

        results = []
        active_trackers = []
        for trk in self.trackers:
            if trk.time_since_update <= self.max_age:
                active_trackers.append(trk)
                if trk.time_since_update == 0 and trk.hits >= self.min_hits:
                    box = trk.get_state()
                    results.append([box[0], box[1], box[2], box[3], trk.id])

        self.trackers = active_trackers
        return np.array(results, dtype=np.float32) if results else np.empty((0, 5), dtype=np.float32)

    def _associate(self, dets, trks):
        if len(trks) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(dets)), np.empty(0, dtype=int)
        if len(dets) == 0:
            return np.empty((0, 2), dtype=int), np.empty(0, dtype=int), np.arange(len(trks))

        iou_matrix = iou_batch(dets[:, :4], trks)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched = []
        unmatched_dets = []
        unmatched_trks = []

        matched_det_set = set()
        matched_trk_set = set()

        for d_idx, t_idx in zip(row_ind, col_ind):
            if iou_matrix[d_idx, t_idx] >= self.iou_threshold:
                matched.append([t_idx, d_idx])
                matched_det_set.add(d_idx)
                matched_trk_set.add(t_idx)

        for d_idx in range(len(dets)):
            if d_idx not in matched_det_set:
                unmatched_dets.append(d_idx)

        for t_idx in range(len(trks)):
            if t_idx not in matched_trk_set:
                unmatched_trks.append(t_idx)

        return (
            np.array(matched, dtype=int) if matched else np.empty((0, 2), dtype=int),
            np.array(unmatched_dets),
            np.array(unmatched_trks),
        )