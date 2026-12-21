from collections import defaultdict, deque
import csv
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from sort_tracker import Sort

# COCO vehicle class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def get_congestion_level(active_count):
    if active_count >= 12:
        return "HIGH"
    if active_count >= 5:
        return "MEDIUM"
    return "LOW"


def match_detection_class(box_xyxy, detections_with_cls):
    x1, y1, x2, y2 = box_xyxy
    best_cls = "vehicle"
    best_iou = 0.0

    for dx1, dy1, dx2, dy2, cls_name in detections_with_cls:
        xx1 = max(x1, dx1)
        yy1 = max(y1, dy1)
        xx2 = min(x2, dx2)
        yy2 = min(y2, dy2)
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        if inter <= 0.0:
            continue
        area_a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_b = max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1)
        union = area_a + area_b - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best_iou:
            best_iou = iou
            best_cls = cls_name

    return best_cls


def run_traffic_monitor(
    video_path="traffic.mp4",
    model_weights="yolov8n.pt",
    conf_thresh=0.4,
    output_dir="output",
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_weights)
    tracker = Sort(max_age=25, min_hits=3, iou_threshold=0.2)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    line_y = int(height * 0.6)
    video_out_file = out_path / "traffic_output.mp4"
    csv_out_file = out_path / "traffic_counts.csv"

    writer = cv2.VideoWriter(
        str(video_out_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    trajectories = defaultdict(lambda: deque(maxlen=30))
    prev_centers = {}
    track_classes = {}
    counted_ids = set()
    counts_by_dir = {"inbound_down": 0, "outbound_up": 0}
    counts_by_class = {name: 0 for name in CLASS_NAMES.values()}
    frame_idx = 0

    with open(csv_out_file, mode="w", newline="", encoding="utf-8") as f_csv:
        csv_writer = csv.writer(f_csv)
        csv_writer.writerow(
            [
                "timestamp",
                "frame",
                "active_vehicles",
                "congestion",
                "total_counted",
                "down_count",
                "up_count",
                "car",
                "motorcycle",
                "bus",
                "truck",
            ]
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            results = model(frame, conf=conf_thresh, verbose=False)[0]
            detections = []
            detections_with_cls = []

            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id in CLASS_NAMES:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    score = float(box.conf[0].item())
                    cls_name = CLASS_NAMES[cls_id]
                    detections.append([x1, y1, x2, y2, score])
                    detections_with_cls.append((float(x1), float(y1), float(x2), float(y2), cls_name))

            dets_np = np.array(detections, dtype=np.float32) if detections else np.empty((0, 5), dtype=np.float32)
            tracked = tracker.update(dets_np)

            cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 2)

            for x1, y1, x2, y2, track_id in tracked:
                tid = int(track_id)
                cls_name = match_detection_class((x1, y1, x2, y2), detections_with_cls)
                if tid not in track_classes or cls_name != "vehicle":
                    track_classes[tid] = cls_name
                label_cls = track_classes.get(tid, "vehicle")

                cx = int((x1 + x2) / 2.0)
                cy = int(y2)  # Bottom-center aligns well with road counting line
                trajectories[tid].append((cx, cy))

                if tid in prev_centers:
                    _, prev_y = prev_centers[tid]
                    if tid not in counted_ids:
                        if prev_y < line_y and cy >= line_y:
                            counted_ids.add(tid)
                            counts_by_dir["inbound_down"] += 1
                            if label_cls in counts_by_class:
                                counts_by_class[label_cls] += 1
                        elif prev_y > line_y and cy <= line_y:
                            counted_ids.add(tid)
                            counts_by_dir["outbound_up"] += 1
                            if label_cls in counts_by_class:
                                counts_by_class[label_cls] += 1

                prev_centers[tid] = (cx, cy)

                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
                cv2.putText(
                    frame,
                    f"ID {tid} ({label_cls})",
                    (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

                pts = list(trajectories[tid])
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], (255, 120, 0), 2)

            active_count = len(tracked)
            total_counted = len(counted_ids)
            congestion = get_congestion_level(active_count)

            cv2.putText(frame, f"Active: {active_count} | Congestion: {congestion}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.putText(frame, f"Total Counted: {total_counted}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Down: {counts_by_dir['inbound_down']} | Up: {counts_by_dir['outbound_up']}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 200, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Car:{counts_by_class['car']} Bike:{counts_by_class['motorcycle']} Bus:{counts_by_class['bus']} Truck:{counts_by_class['truck']}",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )

            writer.write(frame)
            csv_writer.writerow(
                [
                    datetime.now().isoformat(timespec="seconds"),
                    frame_idx,
                    active_count,
                    congestion,
                    total_counted,
                    counts_by_dir["inbound_down"],
                    counts_by_dir["outbound_up"],
                    counts_by_class["car"],
                    counts_by_class["motorcycle"],
                    counts_by_class["bus"],
                    counts_by_class["truck"],
                ]
            )

            cv2.imshow("Smart Traffic Monitoring System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved video: {video_out_file}")
    print(f"Saved CSV:   {csv_out_file}")

if __name__ == "__main__":
    run_traffic_monitor(video_path="TRAFFIC..mp4.mp4", model_weights="yolov8n.pt", conf_thresh=0.4)







    #### python traffic_monitor.py