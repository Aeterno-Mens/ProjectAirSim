#!/usr/bin/env python3
"""
scenario_A_yolo_depth_v5.py
Сценарий А v5 — КРИТИЧЕСКИЕ ИСПРАВЛЕНИЯ

Исправления v5:
───────────────────────────────────────────────────────────────────────
1. DOUBLE-AWAIT BUG FIX (главная причина STUCK/UNKNOWN манёвров)
   ProjectAirSim API: move_*_async() возвращает TASK, а не корутину.
   Нужно два await:
     task = await drone.move_by_velocity_body_frame_async(...)
     await task     ← без этого дрон двигается 1-2 кадра (0.17м вместо 6м!)
   Источник: docs/transition_from_airsim.md

2. THRESHOLD FLOOR (fix thr=0.00)
   near_thr = max(near_thr, MIN_THRESHOLD) предотвращает деление на 0
   и ложные срабатывания когда ROI содержит только небо/пустоту.

3. APPROACH RATE DETECTION
   Отслеживаем I_center за последние N кадров.
   Если trend > 0 и I_center растёт → мы летим В препятствие → early warning.
   Позволяет начать манёвр заранее, а не когда уже вплотную.
   
4. SYNTAX FIX в cleanup (if self.client: / try: indent)

5. Все double-await исправлены: takeoff, move, hover, land
"""
import asyncio
import sys
import os
import time
import json
import math
import cv2
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import deque

from projectairsim import ProjectAirSimClient, World, Drone
from projectairsim.image_utils import ImageDisplay
from projectairsim.utils import projectairsim_log

# ============================================================================
# ПУТИ
# ============================================================================
DA_REPO    = Path("D:/Windows/ProjectAirSim/Depth-Anything-V2")
DA_WEIGHTS = DA_REPO / "checkpoints" / "depth_anything_v2_vits.pth"
YOLO_MODEL = "D:/Windows/last.onnx"

SCENE_CONFIG    = "scene_basic_drone_a.jsonc"
SIM_CONFIG_PATH = "sim_config"
OUTPUT_DIR      = Path("scenario_a_v5_output")

# ============================================================================
# ПАРАМЕТРЫ ПОЛЁТА
# ============================================================================
FORWARD_SPEED_MS       = 2.0
AVOIDANCE_SPEED_MS     = 2.5
AVOIDANCE_DURATION_S   = 2.5     # Дрон пройдёт 2.5×2.5 = 6.25м (с double-await)
AVOIDANCE_COOLDOWN_SEC = 3.5
MISSION_DURATION_SEC   = 120

# ============================================================================
# ПАРАМЕТРЫ DA
# ============================================================================
DA_ROI_Y_TOP    = 0.12
DA_ROI_Y_BOTTOM = 0.55
DA_ROI_X_LEFT   = 0.10
DA_ROI_X_RIGHT  = 0.90

DA_NEAR_PERCENTILE    = 75
DA_OBSTACLE_FRAC      = 0.25    # Порог intensity для детекции
DA_EDGE_THRESH        = 0.08
DA_EDGE_OBSTACLE_FRAC = 0.05
DA_REQUIRE_BOTH       = False

# FIX: минимальный порог для near_threshold (предотвращает thr=0.00)
DA_MIN_THRESHOLD      = 0.001

# APPROACH RATE: отслеживаем рост I_center за последние N кадров
DA_APPROACH_WINDOW    = 8       # Скользящее окно (кадров)
DA_APPROACH_RATE_THR  = 0.015  # Рост I_center > 0.015/кадр → flying INTO obstacle

GT_MIN_M = 1.0
GT_MAX_M = 50.0

OG_RANGE_M       = 10.0
OG_CELLS         = 50
OG_DECAY         = 0.88
OG_SAVE_INTERVAL = 25

# ============================================================================
# VISDRONE КЛАССЫ
# ============================================================================
VISDRONE_CLASSES = {
    0: "pedestrian", 1: "people",    2: "bicycle",
    3: "car",        4: "van",       5: "truck",
    6: "tricycle",   7: "awning-tricycle",
    8: "bus",        9: "motor",
}

# ============================================================================
# ИМПОРТЫ
# ============================================================================
if str(DA_REPO) not in sys.path:
    sys.path.insert(0, str(DA_REPO))

try:
    from depth_anything_v2.dpt import DepthAnythingV2
    DA_AVAILABLE = True
except ImportError as e:
    DA_AVAILABLE = False
    print(f"[WARN] DA: {e}")

try:
    from ultralytics import YOLO as UltralyticsYOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

try:
    from scipy.stats import spearmanr, linregress
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False


# ============================================================================
# APPROACH RATE TRACKER
# ============================================================================

class ApproachRateTracker:
    """
    Отслеживает скорость изменения I_center (интенсивности в центре ROI).
    
    Идея: Если дрон летит прямо в препятствие, I_center растёт.
    Скорость роста (approach_rate) — ранний признак столкновения.
    
    Использование:
        tracker.update(intensity_center)
        result = tracker.get_approach()
        # result["approaching"] = True если летим в препятствие
        # result["rate"] = скорость роста (>0 = приближаемся)
        # result["trend_strength"] = насколько стабильный тренд (R²)
    """

    def __init__(self, window=DA_APPROACH_WINDOW):
        self.window   = window
        self.history  = deque(maxlen=window)
        self.t_history = deque(maxlen=window)

    def update(self, intensity_center):
        self.history.append(float(intensity_center))
        self.t_history.append(time.time())

    def get_approach(self):
        if len(self.history) < 4:
            return {"approaching": False, "rate": 0.0, "trend_strength": 0.0,
                    "mean": 0.0, "min": 0.0, "max": 0.0}

        vals  = np.array(self.history)
        times = np.array(self.t_history)
        times = times - times[0]  # Нормировка от 0

        # Линейный тренд через linregress
        if SCIPY_AVAILABLE and len(vals) >= 4:
            slope, intercept, r, p, se = linregress(times, vals)
            r2 = r ** 2
        else:
            # Простая аппроксимация без scipy
            slope = (vals[-1] - vals[0]) / max(times[-1] - times[0], 0.1)
            r2    = 0.5  # Неизвестно

        approaching = (slope > DA_APPROACH_RATE_THR and r2 > 0.5)

        return {
            "approaching":    approaching,
            "rate":           round(float(slope), 4),
            "trend_strength": round(float(r2), 3),
            "mean":           round(float(np.mean(vals)), 3),
            "min":            round(float(np.min(vals)), 3),
            "max":            round(float(np.max(vals)), 3),
        }


# ============================================================================
# POSITION TELEMETRY
# ============================================================================

class PositionTelemetry:

    def __init__(self, drone):
        self.drone     = drone
        self.track     = []
        self.maneuvers = []

    def get_pos(self):
        try:
            kin = self.drone.get_ground_truth_kinematics()
            pos = kin["pose"]["position"]
            vel = kin.get("linear_velocity", {})
            return {
                "x":  round(float(pos.get("x", 0)), 3),
                "y":  round(float(pos.get("y", 0)), 3),
                "z":  round(float(pos.get("z", 0)), 3),
                "vx": round(float(vel.get("x", 0)), 3),
                "vy": round(float(vel.get("y", 0)), 3),
                "vz": round(float(vel.get("z", 0)), 3),
                "t":  time.time(),
            }
        except Exception as e:
            return {"x": 0, "y": 0, "z": 0, "vx": 0, "vy": 0, "vz": 0,
                    "t": time.time(), "err": str(e)}

    def record_track(self, cycle):
        if cycle % 5 == 0:
            pos         = self.get_pos()
            pos["cycle"] = cycle
            self.track.append(pos)

    def record_maneuver_start(self, direction, analysis, approach):
        pos = self.get_pos()
        entry = {
            "direction":        direction,
            "pos_before":       pos,
            "pos_after":        None,
            "delta":            None,
            "intensity_before": round(analysis.get("intensity_score", 0), 3),
            "intensity_after":  None,
            "edge_before":      round(analysis.get("edge_score", 0), 3),
            "approach_rate":    approach.get("rate", 0),
            "approach_r2":      approach.get("trend_strength", 0),
            "was_approaching":  approach.get("approaching", False),
            "t_start":          time.time(),
            "verdict":          None,
        }
        self.maneuvers.append(entry)
        return len(self.maneuvers) - 1

    def record_maneuver_end(self, idx, analysis_after):
        if idx < 0 or idx >= len(self.maneuvers):
            return
        entry   = self.maneuvers[idx]
        pos_aft = self.get_pos()
        pb      = entry["pos_before"]
        dx      = pos_aft["x"] - pb["x"]
        dy      = pos_aft["y"] - pb["y"]
        dz      = pos_aft["z"] - pb["z"]
        dist_xy = math.sqrt(dx**2 + dy**2)
        i_after = round(analysis_after.get("intensity_score", 0), 3) if analysis_after else None

        if i_after is not None:
            if dist_xy < 0.3:
                verdict = "STUCK"
            elif entry["intensity_before"] - i_after > 0.05:
                verdict = "EFFECTIVE"
            elif i_after - entry["intensity_before"] > 0.05:
                verdict = "WORSENED"
            else:
                verdict = "NEUTRAL"
        else:
            verdict = "UNKNOWN"

        entry.update({
            "pos_after":       pos_aft,
            "delta":           {"dx": round(dx,3), "dy": round(dy,3),
                                "dz": round(dz,3), "dist_xy": round(dist_xy,3)},
            "intensity_after": i_after,
            "t_end":           time.time(),
            "duration_sec":    round(time.time() - entry["t_start"], 2),
            "verdict":         verdict,
        })
        i_str = f"{i_after:.3f}" if i_after is not None else "?"
        print(f"  [POS] ({pb['x']:.1f},{pb['y']:.1f},{pb['z']:.1f}) → "
              f"({pos_aft['x']:.1f},{pos_aft['y']:.1f},{pos_aft['z']:.1f}) | "
              f"dist={dist_xy:.2f}м | I: {entry['intensity_before']:.3f}→{i_str} | {verdict}")

    def summary(self):
        if not self.maneuvers:
            return {}
        verdicts = [m.get("verdict","UNKNOWN") for m in self.maneuvers if m.get("verdict")]
        dists    = [m["delta"]["dist_xy"] for m in self.maneuvers if m.get("delta")]
        return {
            "total":       len(self.maneuvers),
            "verdicts":    {v: verdicts.count(v) for v in set(verdicts)},
            "dist_xy_avg": round(float(np.mean(dists)),3) if dists else None,
            "dist_xy_min": round(float(np.min(dists)),3)  if dists else None,
            "dist_xy_max": round(float(np.max(dists)),3)  if dists else None,
            "approaching_triggered": sum(1 for m in self.maneuvers
                                         if m.get("was_approaching")),
        }


# ============================================================================
# DEPTH ANYTHING MODULE
# ============================================================================

class DepthAnythingModule:

    def __init__(self, device):
        self.device    = device
        self.model     = None
        self.loaded    = False
        self.inf_times = []

    def load(self):
        if not DA_AVAILABLE:
            return False
        print(f"[LOAD] Depth Anything V2 ViT-S -> {self.device}")
        try:
            self.model = DepthAnythingV2(encoder='vits', features=64,
                                         out_channels=[48, 96, 192, 384])
            if not DA_WEIGHTS.exists():
                print(f"  [ERR] {DA_WEIGHTS}"); return False
            state = torch.load(DA_WEIGHTS, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval().to(self.device)
            self.loaded = True
            print("  [OK]")
            return True
        except Exception as e:
            print(f"  [ERR] {e}"); return False

    def infer(self, rgb_image):
        if not self.loaded:
            return None, 0.0
        try:
            t0   = time.perf_counter()
            h, w = rgb_image.shape[:2]
            img  = cv2.resize(rgb_image, (518, 518), interpolation=cv2.INTER_LINEAR)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img  = (img.astype(np.float32) / 255.0 - mean) / std
            t    = torch.from_numpy(img.transpose(2,0,1)).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                pred = self.model(t)
                if isinstance(pred, list): pred = pred[0]
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(0), size=(h,w), mode='bilinear', align_corners=False
            ).squeeze(0)
            depth = pred.squeeze().cpu().numpy().astype(np.float32)
            ms    = (time.perf_counter() - t0) * 1000
            self.inf_times.append(ms)
            return depth, ms
        except Exception as e:
            print(f"  [ERR] DA infer: {e}"); return None, 0.0

    def analyze_obstacles(self, depth_map):
        if depth_map is None:
            return self._empty()
        h, w = depth_map.shape
        y1   = int(h * DA_ROI_Y_TOP)
        y2   = int(h * DA_ROI_Y_BOTTOM)

        roi_strip = depth_map[y1:y2, :]
        if roi_strip.size == 0:
            return self._empty()

        # FIX: минимальный порог чтобы избежать thr=0.00
        near_thr = max(float(np.percentile(roi_strip, DA_NEAR_PERCENTILE)),
                       DA_MIN_THRESHOLD)

        sectors_x = {
            "far_left":  (0,              int(w * 0.22)),
            "left":      (int(w * 0.12),  int(w * 0.42)),
            "center":    (int(w * 0.28),  int(w * 0.72)),
            "right":     (int(w * 0.58),  int(w * 0.88)),
            "far_right": (int(w * 0.78),  w),
        }

        int_scores = {}
        for name, (sx1, sx2) in sectors_x.items():
            roi = depth_map[y1:y2, sx1:sx2]
            int_scores[name] = float(np.mean(roi > near_thr)) if roi.size > 0 else 0.0

        int_center   = int_scores["center"]
        int_obstacle = int_center > DA_OBSTACLE_FRAC

        # Edge detection
        dn      = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        sx      = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
        sy      = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
        edges   = np.sqrt(sx**2 + sy**2)
        edges  /= (edges.max() + 1e-6)
        cx1, cx2  = sectors_x["center"]
        edge_roi  = edges[y1:y2, cx1:cx2]
        edge_score = float(np.mean(edge_roi > DA_EDGE_THRESH)) if edge_roi.size > 0 else 0.0
        edge_obst  = edge_score > DA_EDGE_OBSTACLE_FRAC

        obstacle  = (int_obstacle and edge_obst) if DA_REQUIRE_BOTH else (int_obstacle or edge_obst)

        direction = "forward"
        if obstacle:
            lateral = {k: int_scores[k] for k in ("far_left","left","right","far_right")}
            best    = min(lateral, key=lateral.get)
            if lateral[best] < DA_OBSTACLE_FRAC * 0.6:
                direction = "left" if best in ("far_left","left") else "right"
            else:
                direction = "up"

        return {
            "obstacle":        obstacle,
            "direction":       direction,
            "intensity_score": int_center,
            "edge_score":      edge_score,
            "sector_scores":   int_scores,
            "near_threshold":  near_thr,
        }

    @staticmethod
    def _empty():
        return {"obstacle": False, "direction": "forward",
                "intensity_score": 0.0, "edge_score": 0.0,
                "sector_scores": {}, "near_threshold": 0.0}

    def update_occupancy_grid(self, occ_grid, depth_map):
        h, w = depth_map.shape
        cs   = 2 * OG_RANGE_M / OG_CELLS
        cxy  = OG_CELLS // 2
        occ_grid *= OG_DECAY
        da_min, da_max = depth_map.min(), depth_map.max()
        if da_max - da_min < 1e-6: return
        da_norm   = (depth_map - da_min) / (da_max - da_min)
        da_meters = GT_MAX_M - da_norm * (GT_MAX_M - GT_MIN_M)
        fov_rad   = np.deg2rad(90.0)
        angles    = np.linspace(-fov_rad/2, fov_rad/2, w)
        row       = da_meters[int(h * 0.45), :]
        for ci, angle in enumerate(angles):
            d = row[ci]
            if d < GT_MIN_M or d > OG_RANGE_M: continue
            gx = int(cxy - d * np.cos(angle) / cs)
            gy = int(cxy + d * np.sin(angle) / cs)
            if 0 <= gx < OG_CELLS and 0 <= gy < OG_CELLS:
                occ_grid[gx, gy] = min(1.0, occ_grid[gx, gy] + 0.35)


# ============================================================================
# OBJECT TRACKER (YOLO + DeepSORT)
# ============================================================================

class ObjectTracker:

    def __init__(self, device):
        self.device   = device
        self.yolo     = None
        self.tracker  = None
        self.loaded   = False
        self._history = {}
        self.stats    = {"frames": 0, "total_dets": 0}

    def load(self, yolo_path):
        if not YOLO_AVAILABLE: return False
        path = Path(yolo_path)
        if not path.exists():
            print(f"  [WARN] YOLO не найден: {yolo_path}"); return False
        print(f"[LOAD] YOLO26n ({path.suffix.upper()}) -> {path.name}")
        try:
            self.yolo = (UltralyticsYOLO(str(path), task='detect')
                         if path.suffix == '.onnx' else UltralyticsYOLO(str(path)))
            if self.device == 'cuda' and path.suffix != '.onnx':
                self.yolo.to('cuda')
            self.loaded = True
            print(f"  [OK] YOLO готов | классы: {list(VISDRONE_CLASSES.values())}")
        except Exception as e:
            print(f"  [ERR] {e}")
            try:
                self.yolo = UltralyticsYOLO(str(path))
                self.loaded = True
                print("  [OK] YOLO (fallback)")
            except:
                return False

        if DEEPSORT_AVAILABLE:
            try:
                self.tracker = DeepSort(max_age=30, n_init=3,
                                        nms_max_overlap=1.0,
                                        max_cosine_distance=0.3)
                print("  [OK] DeepSORT активирован")
            except Exception as e:
                print(f"  [WARN] DeepSORT: {e}")
        else:
            print("  [INFO] DeepSORT stub (pip install deep-sort-realtime)")
        return True

    def detect_and_track(self, bgr, da_depth=None, near_thr=1.0, conf=0.30):
        if not self.loaded or bgr is None: return []
        self.stats["frames"] += 1
        h, w = bgr.shape[:2]
        try:
            results  = self.yolo.predict(bgr, verbose=False, conf=conf)
            raw_dets = []
            for r in results[0].boxes:
                x1, y1, x2, y2 = [int(v) for v in r.xyxy[0].tolist()]
                af = ((x2-x1)*(y2-y1)) / (w*h)
                if af < 0.003: continue
                cid  = int(r.cls)
                name = (self.yolo.names.get(cid, VISDRONE_CLASSES.get(cid, f"cls{cid}"))
                        if isinstance(self.yolo.names, dict)
                        else VISDRONE_CLASSES.get(cid, f"cls{cid}"))
                raw_dets.append({"bbox": [x1,y1,x2,y2], "class_id": cid,
                                 "class_name": name, "confidence": float(r.conf)})
            self.stats["total_dets"] += len(raw_dets)
        except Exception as e:
            print(f"  [WARN] YOLO: {e}"); raw_dets = []

        if self.tracker and raw_dets:
            ds_in = [([d["bbox"][0], d["bbox"][1],
                       d["bbox"][2]-d["bbox"][0], d["bbox"][3]-d["bbox"][1]],
                      d["confidence"], d["class_id"]) for d in raw_dets]
            try:
                track_res = self.tracker.update_tracks(ds_in, frame=bgr)
                tracks = []
                for tr in track_res:
                    if not tr.is_confirmed(): continue
                    ltrb = tr.to_ltrb()
                    tid  = tr.track_id
                    cid  = int(tr.det_class) if tr.det_class is not None else -1
                    bbox = [int(v) for v in ltrb]
                    cx, cy = (bbox[0]+bbox[2])//2, (bbox[1]+bbox[3])//2
                    if tid not in self._history:
                        self._history[tid] = deque(maxlen=5)
                    hist = self._history[tid]
                    vx = vy = 0.0
                    if hist:
                        vx, vy = cx - hist[-1][0], cy - hist[-1][1]
                    hist.append((cx, cy))
                    cl = self._closeness(da_depth, bbox, near_thr)
                    tracks.append({
                        "track_id":   tid,
                        "class_name": VISDRONE_CLASSES.get(cid, f"cls{cid}"),
                        "bbox":       bbox,
                        "confidence": float(tr.det_conf) if tr.det_conf else 0.0,
                        "distance_da": cl,
                        "velocity_px": [round(vx,1), round(vy,1)],
                        "age":        tr.age,
                        "is_close":   cl > 1.0 if cl else False,
                    })
                return tracks
            except Exception as e:
                print(f"  [WARN] DeepSORT: {e}")

        # Fallback: per-frame без трекинга
        return [{"track_id": -(i+1), "class_name": d["class_name"],
                 "bbox": d["bbox"], "confidence": d["confidence"],
                 "distance_da": self._closeness(da_depth, d["bbox"], near_thr),
                 "velocity_px": [0.,0.], "age": 1,
                 "is_close": False} for i, d in enumerate(raw_dets)]

    @staticmethod
    def _closeness(da_depth, bbox, near_thr):
        if da_depth is None or near_thr <= 0: return None
        x1, y1, x2, y2 = bbox
        fh, fw = da_depth.shape
        dx = max(1, (x2-x1)//5); dy = max(1, (y2-y1)//5)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        p = da_depth[max(0,cy-dy):min(fh,cy+dy), max(0,cx-dx):min(fw,cx+dx)]
        return float(np.median(p)) / (near_thr + 1e-6) if p.size > 0 else None


# ============================================================================
# SPEARMAN
# ============================================================================

def compute_spearman(da_depth, gt_depth, samples):
    if not SCIPY_AVAILABLE or da_depth is None or gt_depth is None: return None
    mask = (gt_depth > GT_MIN_M) & (gt_depth < GT_MAX_M) & np.isfinite(da_depth)
    if np.sum(mask) < 500: return None
    corr, _ = spearmanr(-da_depth[mask], gt_depth[mask])
    samples.append(float(corr))
    return float(corr)


# ============================================================================
# DEBUG FRAME
# ============================================================================

def build_debug_frame(bgr, da_depth, tracks, analysis, approach, stats, da_edges=None):
    if bgr is None: return None
    vis = bgr.copy()
    h, w = vis.shape[:2]

    ry1, ry2 = int(h * DA_ROI_Y_TOP), int(h * DA_ROI_Y_BOTTOM)
    rx1, rx2 = int(w * DA_ROI_X_LEFT), int(w * DA_ROI_X_RIGHT)
    cx1, cx2 = int(w * 0.28), int(w * 0.72)
    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 255, 255), 1)
    cv2.rectangle(vis, (cx1, ry1), (cx2, ry2), (0, 200, 255), 1)

    # Треки YOLO
    for tr in tracks:
        x1, y1x, x2, y2x = tr["bbox"]
        tid  = tr.get("track_id", -1)
        cl   = tr.get("distance_da") or 0.0
        has_t = tid > 0
        color = (0,0,255) if tr.get("is_close") else ((200,100,0) if not has_t else (0,200,0))
        cv2.rectangle(vis, (x1,y1x), (x2,y2x), color, 2)
        lbl = f"{'#'+str(tid) if has_t else 'det'} {tr['class_name']} {tr['confidence']:.2f}"
        if cl: lbl += f" cl={cl:.1f}"
        cv2.putText(vis, lbl, (x1, max(0,y1x-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    # DA minimap
    if da_depth is not None:
        mini = cv2.applyColorMap(
            cv2.normalize(da_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLORMAP_INFERNO)
        vis[h-125:h-5, 5:165] = cv2.resize(mini, (160,120))
        cv2.putText(vis, "DA (bright=near)", (8,h-128), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,200,0), 1)
    if da_edges is not None:
        mini_e = cv2.applyColorMap((da_edges*255).astype(np.uint8), cv2.COLORMAP_BONE)
        vis[h-125:h-5, 170:330] = cv2.resize(mini_e, (160,120))
        cv2.putText(vis, "DA edges", (173,h-128), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,220,255), 1)

    # Статус
    if analysis:
        obs   = analysis.get("obstacle", False)
        bdir  = analysis.get("direction", "?")
        isc   = analysis.get("intensity_score", 0)
        esc   = analysis.get("edge_score", 0)
        nt    = analysis.get("near_threshold", 0)
        app   = approach or {}
        rate  = app.get("rate", 0)
        appr  = app.get("approaching", False)
        color = (0,0,255) if obs else ((0,165,255) if appr else (0,200,0))
        ds_s  = "DS:ON" if DEEPSORT_AVAILABLE else "DS:stub"

        cv2.putText(vis, f"I={isc:.2f} E={esc:.2f} rate={rate:+.3f} [{ds_s}]",
                    (5,18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        status = ("OBSTACLE" if obs else ("APPROACHING" if appr else "clear"))
        cv2.putText(vis, f"{status} -> {bdir} | Avoid:{stats['avoidances']}",
                    (5,38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 2)
        cv2.putText(vis, f"thr={nt:.3f} YOLO={stats['yolo_close']}",
                    (5,58), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,180,180), 1)
        if stats.get("last_sp"):
            sp    = stats["last_sp"]
            spc   = (100,255,100) if sp > 0.7 else (100,100,255)
            cv2.putText(vis, f"Sp={sp:.3f}", (5,76), cv2.FONT_HERSHEY_SIMPLEX, 0.35, spc, 1)
    return vis


# ============================================================================
# СЦЕНАРИЙ А v5
# ============================================================================

class ScenarioA_v5:

    def __init__(self):
        self.device   = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.da       = DepthAnythingModule(self.device)
        self.detector = ObjectTracker(self.device)
        self.approach = ApproachRateTracker()
        self.occ_grid = np.zeros((OG_CELLS, OG_CELLS), dtype=np.float32)

        self.client    = None
        self.world     = None
        self.drone     = None
        self.image_display = ImageDisplay()
        self.log       = projectairsim_log()
        self.telemetry = None

        self.rgb_raw   = None
        self.depth_raw = None
        self.sp_samples = []
        self.stats = {"cycles": 0, "avoidances": 0, "approach_early": 0,
                      "yolo_close": 0, "last_sp": None}
        self.last_avoid_time = 0.0
        self.avoiding        = False
        OUTPUT_DIR.mkdir(exist_ok=True)

    def on_rgb(self, _, msg):   self.rgb_raw   = msg
    def on_depth(self, _, msg): self.depth_raw = msg

    def _parse_rgb(self, msg):
        if msg is None: return None, None
        try:
            raw, w, h = None, 640, 480
            if isinstance(msg, dict):
                for k in ['image_data','data','buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw=msg[k]; w=msg.get('width',w); h=msg.get('height',h); break
            elif isinstance(msg, (bytes, bytearray)): raw = msg
            if raw is None: return None, None
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except: return None, None

    def _parse_gt_depth(self, msg):
        if msg is None: return None
        try:
            raw, w, h = None, 640, 480
            if isinstance(msg, dict):
                for k in ['image_data','data','buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw=msg[k]; w=msg.get('width',w); h=msg.get('height',h); break
            elif isinstance(msg, (bytes, bytearray)): raw = msg
            if raw is None: return None
            bpp = len(raw)/(w*h)
            if abs(bpp-4)<0.1: return np.frombuffer(raw, dtype=np.float32).reshape(h,w)
            elif abs(bpp-2)<0.1: return (np.frombuffer(raw,dtype=np.uint16).astype(np.float32)/1000.).reshape(h,w)
            return None
        except: return None

    # ---- DOUBLE-AWAIT HELPERS -----------------------------------------------

    async def _move(self, vf, vr, vd, duration):
        """
        Корректное движение с double-await (исправление главного бага v4).
        task = await drone.move_...() → получаем task
        await task                    → выполняем task до конца
        """
        task = await self.drone.move_by_velocity_body_frame_async(
            v_forward=vf, v_right=vr, v_down=vd, duration=duration)
        await task

    async def _hover(self):
        task = await self.drone.hover_async()
        await task

    # ---- УКЛОНЕНИЕ -----------------------------------------------------------

    async def _avoid(self, analysis, approach):
        direction = analysis["direction"]
        man_idx   = self.telemetry.record_maneuver_start(direction, analysis, approach)
        scores    = analysis.get("sector_scores", {})
        app_str   = f" APPROACH rate={approach.get('rate',0):+.3f}" if approach.get("approaching") else ""
        print(f"\n[AVOID] dir={direction} | "
              f"I={analysis['intensity_score']:.2f} E={analysis['edge_score']:.2f}{app_str} | "
              f"sectors: " + " ".join(f"{k[:2]}={v:.2f}" for k,v in scores.items()))

        # DOUBLE-AWAIT: дрон реально пройдёт speed × duration метров
        spd = AVOIDANCE_SPEED_MS
        dur = AVOIDANCE_DURATION_S
        if direction == "left":
            await self._move(0, -spd, 0, dur)
        elif direction == "right":
            await self._move(0,  spd, 0, dur)
        else:  # up
            await self._move(0, 0, -spd, dur)

        await self._hover()
        await asyncio.sleep(0.3)

        # DA после манёвра
        rgb_p, _ = self._parse_rgb(self.rgb_raw)
        da_p, _  = self.da.infer(rgb_p) if rgb_p is not None else (None, 0)
        a_post   = self.da.analyze_obstacles(da_p) if da_p is not None else None
        self.telemetry.record_maneuver_end(man_idx, a_post)
        print("[AVOID] завершён")

    # ---- MAIN ----------------------------------------------------------------

    async def main(self):
        print("=" * 62)
        print("Scenario A v5: double-await FIX + approach rate + thr floor")
        print("=" * 62)
        print(f"DA:       {'OK' if DA_AVAILABLE else 'MISSING!'}")
        print(f"YOLO:     {'OK' if YOLO_AVAILABLE else 'skip'}")
        print(f"DeepSORT: {'ACTIVE' if DEEPSORT_AVAILABLE else 'stub'}")
        print(f"scipy:    {'OK' if SCIPY_AVAILABLE else 'skip'}")
        print(f"Device:   {self.device}")
        print(f"Avoidance: {AVOIDANCE_SPEED_MS}m/s × {AVOIDANCE_DURATION_S}s "
              f"= {AVOIDANCE_SPEED_MS*AVOIDANCE_DURATION_S:.1f}m expected")
        print()

        if not self.da.load(): print("[ERR] DA!"); return
        self.detector.load(YOLO_MODEL)

        sim_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), SIM_CONFIG_PATH)
        self.client = ProjectAirSimClient()
        self.client.connect()
        self.world = World(self.client, SCENE_CONFIG,
                           delay_after_load_sec=2, sim_config_path=sim_cfg)
        self.drone = Drone(self.client, self.world, "Drone1")
        self.telemetry = PositionTelemetry(self.drone)

        cam     = "FrontCamera" if "FrontCamera" in self.drone.sensors else "Chase"
        scene_t = self.drone.sensors[cam]["scene_camera"]
        depth_t = self.drone.sensors[cam].get("depth_camera")

        self.image_display.add_image("RGB", subwin_idx=0)
        self.image_display.add_image("DA",  subwin_idx=1)
        self.client.subscribe(scene_t, lambda _,r: self.image_display.receive(r,"RGB"))
        self.client.subscribe(scene_t, self.on_rgb)
        if depth_t and SCIPY_AVAILABLE:
            self.client.subscribe(depth_t, self.on_depth)
        self.image_display.start()

        # ВЗЛЁТ — double-await везде
        self.drone.enable_api_control()
        self.drone.arm()
        print("[FLY] Takeoff...")
        takeoff_task = await self.drone.takeoff_async()
        await takeoff_task
        await asyncio.sleep(2.0)

        print("[FLY] Набор высоты...")
        await self._move(0, 0, -6.0, 6.0)
        await asyncio.sleep(1.0)
        print("[FLY] Ready\n")

        print(f"[MISSION] {MISSION_DURATION_SEC}s | v={FORWARD_SPEED_MS}m/s")
        print(f"Thresholds: I>{DA_OBSTACLE_FRAC} OR E>{DA_EDGE_OBSTACLE_FRAC} "
              f"OR approach_rate>{DA_APPROACH_RATE_THR}\n")

        mission_start = time.time()
        frame_idx     = 0

        try:
            while time.time() - mission_start < MISSION_DURATION_SEC:
                self.stats["cycles"] += 1
                t0  = time.time()
                cyc = self.stats["cycles"]

                arr_rgb, arr_bgr = self._parse_rgb(self.rgb_raw)
                gt_depth         = self._parse_gt_depth(self.depth_raw)
                if arr_rgb is None:
                    await self._move(FORWARD_SPEED_MS, 0, 0, 0.1)
                    await asyncio.sleep(0.05)
                    continue

                self.telemetry.record_track(cyc)

                da_depth, da_ms = self.da.infer(arr_rgb)
                analysis        = self.da.analyze_obstacles(da_depth)

                # Approach rate tracking
                self.approach.update(analysis["intensity_score"])
                app = self.approach.get_approach()
                if app["approaching"]: self.stats["approach_early"] += 1

                if da_depth is not None:
                    self.da.update_occupancy_grid(self.occ_grid, da_depth)

                nt     = analysis.get("near_threshold", 1.0)
                tracks = self.detector.detect_and_track(arr_bgr, da_depth, nt)
                for tr in tracks:
                    if tr.get("is_close"): self.stats["yolo_close"] += 1

                sp = compute_spearman(da_depth, gt_depth, self.sp_samples)
                if sp is not None: self.stats["last_sp"] = sp

                # DA edges
                da_edges = None
                if da_depth is not None:
                    dn   = cv2.normalize(da_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    ex   = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
                    ey   = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
                    mag  = np.sqrt(ex**2 + ey**2)
                    da_edges = (mag / (mag.max() + 1e-6)).astype(np.float32)

                # ПРИНЯТИЕ РЕШЕНИЙ
                cooldown_ok   = (time.time() - self.last_avoid_time) >= AVOIDANCE_COOLDOWN_SEC
                # Триггер: явное препятствие ИЛИ устойчивое приближение
                should_avoid  = analysis["obstacle"] or (app["approaching"] and
                                                         analysis["intensity_score"] > 0.15)

                if should_avoid and cooldown_ok and not self.avoiding:
                    self.stats["avoidances"] += 1
                    self.avoiding = True
                    reason = "OBSTACLE" if analysis["obstacle"] else "APPROACH"
                    print(f"\n[!] {reason} | I={analysis['intensity_score']:.2f} "
                          f"E={analysis['edge_score']:.2f} rate={app['rate']:+.3f} "
                          f"R²={app['trend_strength']:.2f} | DA={da_ms:.0f}ms")
                    await self._avoid(analysis, app)
                    self.last_avoid_time = time.time()
                    self.avoiding = False
                elif not should_avoid:
                    await self._move(FORWARD_SPEED_MS, 0, 0, 0.3)

                if cyc % OG_SAVE_INTERVAL == 0:
                    frame_idx += 1
                    dbg = build_debug_frame(arr_bgr, da_depth, tracks,
                                            analysis, app, self.stats, da_edges)
                    if dbg is not None:
                        cv2.imwrite(str(OUTPUT_DIR / f"frame_{frame_idx:04d}.jpg"),
                                    dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])

                if cyc % 100 == 0:
                    elapsed = time.time() - mission_start
                    sp_avg  = np.mean(self.sp_samples[-20:]) if len(self.sp_samples)>=5 else None
                    man_sum = self.telemetry.summary()
                    eff     = man_sum.get("verdicts",{}).get("EFFECTIVE",0)
                    stuck   = man_sum.get("stuck_count",0)
                    print(f"[LOG] t={elapsed:.0f}s | cyc={cyc} | avoid={self.stats['avoidances']} | "
                          f"eff={eff} stuck={stuck} | "
                          f"Sp={f'{sp_avg:.3f}' if sp_avg else 'N/A'} | DA={da_ms:.0f}ms")

                await asyncio.sleep(max(0, 0.05 - (time.time() - t0)))

        except Exception as e:
            self.log.error(f"Error: {e}", exc_info=True)
        finally:
            self._print_summary()
            self._save_log()
            print("\n[FLY] Landing...")
            try:
                land_task = await self.drone.land_async()
                await land_task
                await asyncio.sleep(3.0)
            except: pass
            self.image_display.stop()
            try:
                self.drone.disarm()
                self.drone.disable_api_control()
            except: pass
            # FIX: правильный отступ в cleanup
            if self.client:
                try:
                    if hasattr(self.client, 'unsubscribe_all'):
                        self.client.unsubscribe_all()
                    await asyncio.sleep(0.5)
                except: pass
                await asyncio.sleep(2.0)
                try:
                    self.client.disconnect()
                except: pass
            print("[OK] Done")

    def _print_summary(self):
        sp  = self.sp_samples
        da  = self.da.inf_times
        man = self.telemetry.summary() if self.telemetry else {}
        print(f"\n{'='*58}")
        print("MISSION SUMMARY v5")
        print(f"{'='*58}")
        print(f"  Cycles:          {self.stats['cycles']}")
        print(f"  Avoidances:      {self.stats['avoidances']}")
        print(f"  Approach-early:  {self.stats['approach_early']} (early warning triggers)")
        print(f"  YOLO close:      {self.stats['yolo_close']}")
        print(f"\n  POSITION TELEMETRY (double-await fixed):")
        if man.get("total"):
            print(f"  Total: {man['total']} | avg_dist={man.get('dist_xy_avg','?')}m")
            for v, cnt in man.get("verdicts",{}).items():
                print(f"    {v}: {cnt}")
            print(f"  approach_triggered: {man.get('approaching_triggered',0)}")
        print(f"\n  DeepSORT: {'ACTIVE' if DEEPSORT_AVAILABLE else 'stub'}")
        if sp: print(f"  Spearman: {np.mean(sp):.4f} ± {np.std(sp):.4f}")
        if da: print(f"  DA avg ms: {np.mean(da):.1f}")

    def _save_log(self):
        sp = self.sp_samples; da = self.da.inf_times
        man = self.telemetry.summary() if self.telemetry else {}
        report = {
            "timestamp": datetime.now().isoformat(), "version": "v5",
            "scene": SCENE_CONFIG,
            "v5_fixes": ["double-await for all move commands",
                         "thr floor = 0.001 (no more thr=0.00)",
                         "approach_rate detection",
                         "cleanup indent fix"],
            "models": {"depth_anything": str(DA_WEIGHTS), "yolo": YOLO_MODEL,
                       "deepsort": "active" if DEEPSORT_AVAILABLE else "stub"},
            "params": {
                "da_roi": {"y_top": DA_ROI_Y_TOP, "y_bottom": DA_ROI_Y_BOTTOM,
                           "x_left": DA_ROI_X_LEFT, "x_right": DA_ROI_X_RIGHT},
                "da_near_percentile": DA_NEAR_PERCENTILE,
                "da_obstacle_frac": DA_OBSTACLE_FRAC,
                "da_min_threshold": DA_MIN_THRESHOLD,
                "da_approach_window": DA_APPROACH_WINDOW,
                "da_approach_rate_thr": DA_APPROACH_RATE_THR,
                "avoidance_speed_ms": AVOIDANCE_SPEED_MS,
                "avoidance_duration_s": AVOIDANCE_DURATION_S,
                "expected_displacement_m": AVOIDANCE_SPEED_MS * AVOIDANCE_DURATION_S,
                "cooldown_sec": AVOIDANCE_COOLDOWN_SEC,
            },
            "results": {
                "total_cycles": self.stats["cycles"],
                "total_avoidances": self.stats["avoidances"],
                "approach_early_count": self.stats["approach_early"],
                "yolo_close": self.stats["yolo_close"],
                "position_telemetry": man,
                "maneuver_details": self.telemetry.maneuvers if self.telemetry else [],
                "position_track_sample": (self.telemetry.track[:20]
                                          if self.telemetry else []),
                "spearman": {"mean": float(np.mean(sp)) if sp else None,
                             "std":  float(np.std(sp))  if sp else None,
                             "min":  float(np.min(sp))  if sp else None,
                             "n":    len(sp)},
                "da_performance": {"avg_ms": float(np.mean(da)) if da else None,
                                   "max_ms": float(np.max(da))  if da else None},
            },
        }
        path = OUTPUT_DIR / "mission_log.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[LOG] {path}")


if __name__ == "__main__":
    asyncio.run(ScenarioA_v5().main())