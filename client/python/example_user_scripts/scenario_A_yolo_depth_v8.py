#!/usr/bin/env python3
"""
scenario_A_yolo_depth_v8.py
Сценарий А v8 — КРИТИЧЕСКИЕ ИСПРАВЛЕНИЯ ВРЕЗАНИЯ

Проблемы v7 (из логов и кадров):
─────────────────────────────────────────────────────────────────────
1. ВРЕЗАНИЕ В СТЕНУ
   frame_0004/0005: I=0.00, delta=-0.358, E=0.51 → low_delta rejection
   Когда дрон вплотную к стене → центр ТЕМНЕЕ боков (стена поглощает DA)
   → delta ОТРИЦАТЕЛЬНЫЙ → rejection → дрон летит в стену
   
   FIX: EMERGENCY WALL DETECTION
   Если (I_center < 0.05 AND E > 0.3) ИЛИ (delta < -0.15)
   → EMERGENCY: остановиться, отлететь назад

2. ФОРВАРД МЕЖДУ МАНЁВРАМИ
   В цикле: after avoid cooldown → сразу move_forward(0.3s)
   За 4 манёвра × cooldown × forward = дрон дрейфовал в стену
   
   FIX: NO_FORWARD_ZONE
   После манёвра: COOLDOWN без forward движения
   Только hover + переоценка ситуации

3. YAW ПРОБЛЕМА (dx≈dy при left/right)
   Дрон повёрнут на ~45°, body frame не совпадает с мировым
   Манёвры уклонения идут по диагонали
   
   FIX: YAW-AWARE AVOIDANCE
   Перед манёвром: rotate_to_yaw(0) — выравниваем дрон
   ИЛИ: определяем текущий yaw и компенсируем

4. OSCILLATION СТОП (из v6/v7)
   После N манёвров без прогресса → FULL STOP + новая стратегия
   
   FIX: STUCK DETECTOR
   Если 3+ манёвра подряд NEUTRAL → hover + rotate 90° + forward
─────────────────────────────────────────────────────────────────────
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
OUTPUT_DIR      = Path("scenario_a_v8_output")

# ============================================================================
# ПАРАМЕТРЫ ПОЛЁТА
# ============================================================================
FORWARD_SPEED_MS       = 2.0
AVOIDANCE_SPEED_MS     = 2.5
AVOIDANCE_DURATION_S   = 2.5
AVOIDANCE_COOLDOWN_SEC = 4.0
MISSION_DURATION_SEC   = 120

# Высота старта (набираем 6м вверх от земли)
TAKEOFF_UP_SPEED = 1.0
TAKEOFF_DURATION = 6.0

# Лимит высоты (NED: отрицательный = выше)
MAX_Z_NED        = -30.0   # Не выше 30м

# ============================================================================
# EMERGENCY WALL DETECTION — НОВЫЙ МОДУЛЬ
# ============================================================================

# Сценарий "вплотную к стене":
#   I_center ≈ 0 (стена = тёмная в DA)
#   E_center > 0.3 (много краёв = текстура стены)
#   OR delta < -0.15 (центр ТЕМНЕЕ боков = камера в стене)
EMERGENCY_I_MAX     = 0.05   # I_center ниже этого = опасность
EMERGENCY_E_MIN     = 0.30   # E при этом выше этого = стена
EMERGENCY_DELTA_MIN = -0.15  # delta ниже этого = стена поглощает центр

# После emergency: отлетаем назад
EMERGENCY_BACK_SPEED = 2.0
EMERGENCY_BACK_DUR   = 2.0

# ============================================================================
# ПАРАМЕТРЫ DA
# ============================================================================
DA_ROI_Y_TOP    = 0.05
DA_ROI_Y_BOTTOM = 0.65
DA_ROI_X_LEFT   = 0.05
DA_ROI_X_RIGHT  = 0.95

DA_NEAR_PERCENTILE  = 75
DA_DELTA_THRESHOLD  = 0.07   # Немного ниже чем v6 (0.08 было слишком жёстко)
DA_MIN_VARIANCE     = 0.0008
DA_EDGE_THRESH      = 0.08
DA_EDGE_MIN_TRIGGER = 0.08
DA_ABS_MIN_INTENSITY = 0.27  # Чуть ниже v6 (0.28)

# ============================================================================
# NO_FORWARD_ZONE после манёвра
# ============================================================================
NO_FORWARD_AFTER_AVOID_SEC = 2.0  # После манёвра N секунд только hover

# ============================================================================
# STUCK DETECTOR
# ============================================================================
STUCK_NEUTRAL_THRESHOLD = 3   # Сколько NEUTRAL подряд = застряли
STUCK_ESCAPE_SPEED      = 2.0
STUCK_ESCAPE_DUR        = 3.0

# ============================================================================
# GT / SPEARMAN
# ============================================================================
GT_MIN_M = 1.0
GT_MAX_M = 50.0

OG_RANGE_M       = 10.0
OG_CELLS         = 50
OG_DECAY         = 0.88
OG_SAVE_INTERVAL = 25

DA_APPROACH_WINDOW   = 8
DA_APPROACH_RATE_THR = 0.02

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
    def __init__(self, window=DA_APPROACH_WINDOW):
        self.history   = deque(maxlen=window)
        self.t_history = deque(maxlen=window)

    def update(self, val):
        self.history.append(float(val)); self.t_history.append(time.time())

    def get(self):
        if len(self.history) < 4:
            return {"approaching": False, "rate": 0.0, "r2": 0.0}
        vals  = np.array(self.history)
        times = np.array(self.t_history) - self.t_history[0]
        if SCIPY_AVAILABLE:
            slope, _, r, _, _ = linregress(times, vals); r2 = r**2
        else:
            slope = (vals[-1]-vals[0]) / max(times[-1]-times[0], 0.1); r2 = 0.5
        return {"approaching": slope > DA_APPROACH_RATE_THR and r2 > 0.4,
                "rate": round(float(slope), 4), "r2": round(float(r2), 3)}


# ============================================================================
# STUCK DETECTOR
# ============================================================================

class StuckDetector:
    """
    Отслеживает эффективность манёвров.
    Если N подряд = NEUTRAL → дрон застрял → нужна escape стратегия.
    """
    def __init__(self):
        self.recent_verdicts = deque(maxlen=5)
        self.last_escape_time = 0.0

    def record(self, verdict):
        self.recent_verdicts.append(verdict)

    def is_stuck(self):
        if len(self.recent_verdicts) < STUCK_NEUTRAL_THRESHOLD:
            return False
        last_n = list(self.recent_verdicts)[-STUCK_NEUTRAL_THRESHOLD:]
        return all(v in ("NEUTRAL", "WORSENED") for v in last_n)

    def mark_escaped(self):
        self.last_escape_time = time.time()
        self.recent_verdicts.clear()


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
            k   = self.drone.get_ground_truth_kinematics()
            pos = k["pose"]["position"]
            vel = k.get("linear_velocity", {})
            # Получаем yaw если доступен
            orient = k["pose"].get("orientation", {})
            yaw = 0.0
            if orient:
                # Quaternion → yaw
                qx = float(orient.get("x",0))
                qy = float(orient.get("y",0))
                qz = float(orient.get("z",0))
                qw = float(orient.get("w",1))
                yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy**2 + qz**2))
                yaw = math.degrees(yaw)
            return {"x":  round(float(pos.get("x",0)),3),
                    "y":  round(float(pos.get("y",0)),3),
                    "z":  round(float(pos.get("z",0)),3),
                    "vx": round(float(vel.get("x",0)),3),
                    "vy": round(float(vel.get("y",0)),3),
                    "yaw_deg": round(yaw, 1),
                    "t":  time.time()}
        except:
            return {"x":0,"y":0,"z":0,"vx":0,"vy":0,"yaw_deg":0,"t":time.time()}

    def record_track(self, cyc):
        if cyc % 5 == 0:
            p = self.get_pos(); p["cycle"] = cyc
            self.track.append(p)

    def start_maneuver(self, direction, analysis, approach, reason="obstacle"):
        pos = self.get_pos()
        entry = {"direction":      direction,
                 "reason":         reason,
                 "pos_before":     pos,
                 "pos_after":      None,
                 "delta":          None,
                 "intensity_before": round(analysis.get("intensity_score",0),3),
                 "delta_before":   round(analysis.get("delta_score",0),4),
                 "edge_before":    round(analysis.get("edge_score",0),3),
                 "intensity_after": None,
                 "was_approaching": approach.get("approaching",False),
                 "t_start":        time.time(),
                 "verdict":        None}
        self.maneuvers.append(entry)
        return len(self.maneuvers) - 1

    def end_maneuver(self, idx, analysis_after):
        if idx < 0 or idx >= len(self.maneuvers): return "UNKNOWN"
        e  = self.maneuvers[idx]
        pa = self.get_pos()
        pb = e["pos_before"]
        dx = pa["x"]-pb["x"]; dy = pa["y"]-pb["y"]; dz = pa["z"]-pb["z"]
        dist_xy = math.sqrt(dx**2 + dy**2)
        yaw_change = abs(pa["yaw_deg"] - pb["yaw_deg"])
        i_after = round(analysis_after.get("intensity_score",0),3) if analysis_after else None

        if i_after is not None:
            if dist_xy < 0.3 and abs(dz) < 0.3:
                verdict = "STUCK"
            elif e["intensity_before"] - i_after > 0.05:
                verdict = "EFFECTIVE"
            elif i_after - e["intensity_before"] > 0.05:
                verdict = "WORSENED"
            else:
                verdict = "NEUTRAL"
        else:
            verdict = "UNKNOWN"

        e.update({"pos_after":       pa,
                  "delta":           {"dx": round(dx,3), "dy": round(dy,3),
                                      "dz": round(dz,3), "dist_xy": round(dist_xy,3),
                                      "yaw_change_deg": round(yaw_change,1)},
                  "intensity_after": i_after,
                  "t_end":           time.time(),
                  "duration_sec":    round(time.time()-e["t_start"],2),
                  "verdict":         verdict})

        i_str = f"{i_after:.3f}" if i_after is not None else "?"
        print(f"  [POS] ({pb['x']:.1f},{pb['y']:.1f},z={pb['z']:.1f},yaw={pb['yaw_deg']:.0f}) "
              f"-> ({pa['x']:.1f},{pa['y']:.1f},z={pa['z']:.1f},yaw={pa['yaw_deg']:.0f}) | "
              f"dist_xy={dist_xy:.2f}m | I:{e['intensity_before']:.3f}->{i_str} | {verdict}")
        return verdict

    def summary(self):
        if not self.maneuvers: return {}
        vs    = [m.get("verdict","?") for m in self.maneuvers if m.get("verdict")]
        dists = [m["delta"]["dist_xy"] for m in self.maneuvers if m.get("delta")]
        return {"total": len(self.maneuvers),
                "verdicts": {v: vs.count(v) for v in set(vs)},
                "dist_xy_avg": round(float(np.mean(dists)),3) if dists else None,
                "dist_xy_max": round(float(np.max(dists)),3)  if dists else None}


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
        if not DA_AVAILABLE: return False
        print(f"[LOAD] DA V2 ViT-S -> {self.device}")
        try:
            self.model = DepthAnythingV2(encoder='vits', features=64,
                                         out_channels=[48,96,192,384])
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
        if not self.loaded: return None, 0.0
        try:
            t0 = time.perf_counter()
            h, w = rgb_image.shape[:2]
            img  = cv2.resize(rgb_image, (518,518), interpolation=cv2.INTER_LINEAR)
            mean = np.array([0.485,0.456,0.406], dtype=np.float32)
            std  = np.array([0.229,0.224,0.225], dtype=np.float32)
            img  = (img.astype(np.float32)/255.0 - mean) / std
            t    = torch.from_numpy(img.transpose(2,0,1)).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                pred = self.model(t)
                if isinstance(pred, list): pred = pred[0]
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(0), size=(h,w),
                mode='bilinear', align_corners=False).squeeze(0)
            depth = pred.squeeze().cpu().numpy().astype(np.float32)
            ms    = (time.perf_counter()-t0)*1000
            self.inf_times.append(ms)
            return depth, ms
        except Exception as e:
            print(f"  [ERR] DA: {e}"); return None, 0.0

    def check_emergency(self, depth_map):
        """
        НОВЫЙ МЕТОД: Проверка аварийного состояния "вплотную к стене".
        
        Признаки:
        - I_center ≈ 0 (стена поглощает DA → центр тёмный)
        - Edge высокий (текстура стены рядом)
        - OR delta сильно отрицательный (центр ТЕМНЕЕ боков)
        
        Возвращает: (is_emergency: bool, reason: str)
        """
        if depth_map is None:
            return False, ""

        h, w = depth_map.shape
        y1   = int(h * DA_ROI_Y_TOP)
        y2   = int(h * DA_ROI_Y_BOTTOM)
        cx1  = int(w * 0.28); cx2 = int(w * 0.72)

        center_roi = depth_map[y1:y2, cx1:cx2]
        if center_roi.size == 0:
            return False, ""

        I_center = float(np.mean(center_roi > np.percentile(depth_map, 75)))

        # Edge в центре
        dn    = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        sx    = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
        sy    = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
        edges = np.sqrt(sx**2 + sy**2); edges /= (edges.max()+1e-6)
        E_center = float(np.mean(edges[y1:y2, cx1:cx2] > DA_EDGE_THRESH))

        # Delta (центр vs бока)
        sides_roi = np.concatenate([
            depth_map[y1:y2, 0:int(w*0.22)].flatten(),
            depth_map[y1:y2, int(w*0.78):w].flatten()
        ])
        near_thr = max(float(np.percentile(depth_map, 75)), 0.001)
        I_sides  = float(np.mean(sides_roi > near_thr)) if sides_roi.size > 0 else 0.0
        delta    = I_center - I_sides

        # Признак 1: очень близко И края видны
        close_and_edgy = (I_center < EMERGENCY_I_MAX and E_center > EMERGENCY_E_MIN)
        # Признак 2: центр НАМНОГО темнее боков (камера смотрит в стену)
        wall_absorb    = (delta < EMERGENCY_DELTA_MIN)

        is_emergency = close_and_edgy or wall_absorb
        reason = ""
        if close_and_edgy:
            reason = f"close_edgy(I={I_center:.2f}<{EMERGENCY_I_MAX} E={E_center:.2f}>{EMERGENCY_E_MIN})"
        elif wall_absorb:
            reason = f"wall_absorb(delta={delta:.3f}<{EMERGENCY_DELTA_MIN})"

        return is_emergency, reason

    def analyze_obstacles(self, depth_map, current_z_ned=None, verbose=False):
        if depth_map is None:
            return self._empty()

        h, w = depth_map.shape
        y1   = int(h * DA_ROI_Y_TOP)
        y2   = int(h * DA_ROI_Y_BOTTOM)

        roi_strip = depth_map[y1:y2, :]
        if roi_strip.size == 0:
            return self._empty()

        near_thr = max(float(np.percentile(roi_strip, DA_NEAR_PERCENTILE)), 0.001)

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

        I_center = int_scores["center"]
        I_sides  = np.mean([int_scores["far_left"], int_scores["left"],
                            int_scores["right"], int_scores["far_right"]])
        delta    = float(I_center - I_sides)

        all_scores   = list(int_scores.values())
        variance     = float(np.var(all_scores))
        has_variance = variance > DA_MIN_VARIANCE

        dn     = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        sx     = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
        sy     = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
        edges  = np.sqrt(sx**2 + sy**2); edges /= (edges.max()+1e-6)
        cx1, cx2   = sectors_x["center"]
        edge_roi   = edges[y1:y2, cx1:cx2]
        edge_score = float(np.mean(edge_roi > DA_EDGE_THRESH)) if edge_roi.size > 0 else 0.0
        has_edges  = edge_score > DA_EDGE_MIN_TRIGGER

        delta_ok   = delta > DA_DELTA_THRESHOLD
        scene_ok   = has_variance or has_edges
        abs_ok     = I_center > DA_ABS_MIN_INTENSITY

        obstacle  = delta_ok and scene_ok and abs_ok
        rejection = None
        if not obstacle:
            if not delta_ok:   rejection = f"low_delta({delta:.3f}<{DA_DELTA_THRESHOLD})"
            elif not abs_ok:   rejection = f"low_abs({I_center:.3f})"
            elif not scene_ok: rejection = f"uniform(var={variance:.5f})"

        height_limited = (current_z_ned is not None and current_z_ned < MAX_Z_NED)

        direction = "forward"
        if obstacle:
            lateral = {k: int_scores[k] for k in ("far_left","left","right","far_right")}
            best    = min(lateral, key=lateral.get)
            best_v  = lateral[best]
            if best_v < I_center * 0.7:
                direction = "left" if best in ("far_left","left") else "right"
            elif not height_limited:
                direction = "up"
            else:
                direction = "left" if lateral["left"] < lateral["right"] else "right"

        return {
            "obstacle":         obstacle,
            "direction":        direction,
            "intensity_score":  I_center,
            "intensity_sides":  float(I_sides),
            "delta_score":      delta,
            "edge_score":       edge_score,
            "variance":         variance,
            "sector_scores":    int_scores,
            "near_threshold":   near_thr,
            "rejection":        rejection,
            "height_limited":   height_limited,
        }

    @staticmethod
    def _empty():
        return {"obstacle": False, "direction": "forward",
                "intensity_score": 0.0, "intensity_sides": 0.0,
                "delta_score": 0.0, "edge_score": 0.0,
                "variance": 0.0, "sector_scores": {},
                "near_threshold": 0.0, "rejection": "no_data",
                "height_limited": False}

    def update_occupancy_grid(self, occ_grid, depth_map):
        h, w = depth_map.shape
        cs   = 2*OG_RANGE_M/OG_CELLS; cxy = OG_CELLS//2
        occ_grid *= OG_DECAY
        da_min, da_max = depth_map.min(), depth_map.max()
        if da_max-da_min < 1e-6: return
        da_norm   = (depth_map-da_min)/(da_max-da_min)
        da_meters = GT_MAX_M - da_norm*(GT_MAX_M-GT_MIN_M)
        fov_rad   = np.deg2rad(90.0)
        angles    = np.linspace(-fov_rad/2, fov_rad/2, w)
        row       = da_meters[int(h*0.45), :]
        for ci, angle in enumerate(angles):
            d = row[ci]
            if d < GT_MIN_M or d > OG_RANGE_M: continue
            gx = int(cxy - d*np.cos(angle)/cs)
            gy = int(cxy + d*np.sin(angle)/cs)
            if 0 <= gx < OG_CELLS and 0 <= gy < OG_CELLS:
                occ_grid[gx, gy] = min(1.0, occ_grid[gx,gy]+0.35)


# ============================================================================
# OBJECT TRACKER (YOLO + DeepSORT)
# ============================================================================

class ObjectTracker:
    def __init__(self, device):
        self.device  = device
        self.yolo    = None
        self.tracker = None
        self.loaded  = False
        self._hist   = {}
        self.stats   = {"frames":0,"total_dets":0}

    def load(self, path_str):
        if not YOLO_AVAILABLE: return False
        path = Path(path_str)
        if not path.exists():
            print(f"  [WARN] YOLO не найден: {path_str}"); return False
        print(f"[LOAD] YOLO26n ({path.suffix.upper()}) -> {path.name}")
        try:
            self.yolo = (UltralyticsYOLO(str(path), task='detect')
                         if path.suffix=='.onnx' else UltralyticsYOLO(str(path)))
            if self.device=='cuda' and path.suffix!='.onnx':
                self.yolo.to('cuda')
            self.loaded = True
            print(f"  [OK]")
        except Exception as e:
            print(f"  [ERR] {e}")
            try: self.yolo=UltralyticsYOLO(str(path)); self.loaded=True
            except: return False
        if DEEPSORT_AVAILABLE:
            try:
                self.tracker = DeepSort(max_age=30, n_init=3,
                                        nms_max_overlap=1.0, max_cosine_distance=0.3)
                print("  [OK] DeepSORT")
            except Exception as e: print(f"  [WARN] DS: {e}")
        return True

    def detect_and_track(self, bgr, da_depth=None, near_thr=1.0, conf=0.30):
        if not self.loaded or bgr is None: return []
        self.stats["frames"] += 1
        h, w = bgr.shape[:2]
        try:
            res = self.yolo.predict(bgr, verbose=False, conf=conf)
            raw_dets = []
            for r in res[0].boxes:
                x1,y1,x2,y2 = [int(v) for v in r.xyxy[0].tolist()]
                af = ((x2-x1)*(y2-y1))/(w*h)
                if af < 0.003: continue
                cid  = int(r.cls)
                name = (self.yolo.names.get(cid, VISDRONE_CLASSES.get(cid,f"c{cid}"))
                        if isinstance(self.yolo.names,dict)
                        else VISDRONE_CLASSES.get(cid,f"c{cid}"))
                raw_dets.append({"bbox":[x1,y1,x2,y2],"class_id":cid,
                                 "class_name":name,"confidence":float(r.conf)})
            self.stats["total_dets"] += len(raw_dets)
        except Exception as e:
            print(f"  [WARN] YOLO: {e}"); raw_dets=[]

        if self.tracker and raw_dets:
            ds_in = [([d["bbox"][0],d["bbox"][1],
                       d["bbox"][2]-d["bbox"][0],d["bbox"][3]-d["bbox"][1]],
                      d["confidence"],d["class_id"]) for d in raw_dets]
            try:
                res_t  = self.tracker.update_tracks(ds_in, frame=bgr)
                tracks = []
                for tr in res_t:
                    if not tr.is_confirmed(): continue
                    ltrb = tr.to_ltrb()
                    tid  = tr.track_id
                    cid  = int(tr.det_class) if tr.det_class is not None else -1
                    bbox = [int(v) for v in ltrb]
                    cx,cy = (bbox[0]+bbox[2])//2,(bbox[1]+bbox[3])//2
                    if tid not in self._hist: self._hist[tid]=deque(maxlen=5)
                    hist = self._hist[tid]
                    vx=vy=0.
                    if hist: vx,vy=cx-hist[-1][0],cy-hist[-1][1]
                    hist.append((cx,cy))
                    cl = self._cl(da_depth, bbox, near_thr)
                    tracks.append({"track_id":tid,
                                   "class_name":VISDRONE_CLASSES.get(cid,f"c{cid}"),
                                   "bbox":bbox,"confidence":float(tr.det_conf or 0),
                                   "distance_da":cl,"velocity_px":[round(vx,1),round(vy,1)],
                                   "age":tr.age,"is_close":cl>1.0 if cl else False})
                return tracks
            except Exception as e: print(f"  [WARN] DS: {e}")
        return [{"track_id":-(i+1),"class_name":d["class_name"],"bbox":d["bbox"],
                 "confidence":d["confidence"],
                 "distance_da":self._cl(da_depth,d["bbox"],near_thr),
                 "velocity_px":[0.,0.],"age":1,"is_close":False}
                for i,d in enumerate(raw_dets)]

    @staticmethod
    def _cl(da, bbox, near_thr):
        if da is None or near_thr<=0: return None
        x1,y1,x2,y2=bbox; fh,fw=da.shape
        dx=max(1,(x2-x1)//5); dy=max(1,(y2-y1)//5)
        cx,cy=(x1+x2)//2,(y1+y2)//2
        p=da[max(0,cy-dy):min(fh,cy+dy),max(0,cx-dx):min(fw,cx+dx)]
        return float(np.median(p))/(near_thr+1e-6) if p.size>0 else None


# ============================================================================
# SPEARMAN
# ============================================================================

def compute_spearman(da_depth, gt_depth, samples):
    if not SCIPY_AVAILABLE or da_depth is None or gt_depth is None: return None
    mask = (gt_depth>GT_MIN_M)&(gt_depth<GT_MAX_M)&np.isfinite(da_depth)
    if np.sum(mask)<500: return None
    corr,_ = spearmanr(-da_depth[mask], gt_depth[mask])
    samples.append(float(corr))
    return float(corr)


# ============================================================================
# DEBUG FRAME
# ============================================================================

def build_debug_frame(bgr, da_depth, tracks, analysis, approach,
                      stats, da_edges=None, emergency=False, emg_reason=""):
    if bgr is None: return None
    vis = bgr.copy(); h,w = vis.shape[:2]
    ry1,ry2 = int(h*DA_ROI_Y_TOP), int(h*DA_ROI_Y_BOTTOM)
    rx1,rx2 = int(w*DA_ROI_X_LEFT), int(w*DA_ROI_X_RIGHT)
    cx1,cx2 = int(w*0.28), int(w*0.72)

    # В аварийном режиме — красная рамка по всему кадру
    border_color = (0,0,255) if emergency else (0,255,255)
    cv2.rectangle(vis,(rx1,ry1),(rx2,ry2),border_color,2 if emergency else 1)
    cv2.rectangle(vis,(cx1,ry1),(cx2,ry2),(0,200,255),1)

    for tr in tracks:
        x1,y1x,x2,y2x=tr["bbox"]; tid=tr.get("track_id",-1)
        cl=tr.get("distance_da") or 0.0; has_t=tid>0
        c=(0,0,255) if tr.get("is_close") else ((200,100,0) if not has_t else (0,200,0))
        cv2.rectangle(vis,(x1,y1x),(x2,y2x),c,2)
        lbl=f"{'#'+str(tid) if has_t else 'det'} {tr['class_name']} {tr['confidence']:.2f}"
        cv2.putText(vis,lbl,(x1,max(0,y1x-4)),cv2.FONT_HERSHEY_SIMPLEX,0.38,c,1)

    if da_depth is not None:
        mini=cv2.applyColorMap(cv2.normalize(da_depth,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),
                                cv2.COLORMAP_INFERNO)
        vis[h-125:h-5,5:165]=cv2.resize(mini,(160,120))
        cv2.putText(vis,"DA",(8,h-128),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,200,0),1)
    if da_edges is not None:
        mini_e=cv2.applyColorMap((da_edges*255).astype(np.uint8),cv2.COLORMAP_BONE)
        vis[h-125:h-5,170:330]=cv2.resize(mini_e,(160,120))
        cv2.putText(vis,"edges",(173,h-128),cv2.FONT_HERSHEY_SIMPLEX,0.3,(200,220,255),1)

    if emergency:
        cv2.putText(vis,"!!! EMERGENCY BACKUP !!!",(5,18),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
        cv2.putText(vis,emg_reason[:60],(5,38),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0,0,255),1)
    elif analysis:
        obs    = analysis.get("obstacle",False)
        bdir   = analysis.get("direction","?")
        delta  = analysis.get("delta_score",0)
        isc    = analysis.get("intensity_score",0)
        esc    = analysis.get("edge_score",0)
        rej    = analysis.get("rejection","")
        app    = approach or {}
        rate   = app.get("rate",0)
        appr   = app.get("approaching",False)
        color  = (0,0,255) if obs else ((0,165,255) if appr else (0,200,0))
        ds_s   = "DS:ON" if DEEPSORT_AVAILABLE else "DS:stub"

        status = "OBSTACLE" if obs else ("APPROACH" if appr else "clear")
        cv2.putText(vis,f"{status} -> {bdir} [{ds_s}]",
                    (5,18),cv2.FONT_HERSHEY_SIMPLEX,0.42,color,2)
        cv2.putText(vis,f"delta={delta:.3f} I={isc:.2f} E={esc:.2f} rate={rate:+.3f}",
                    (5,38),cv2.FONT_HERSHEY_SIMPLEX,0.38,color,1)
        rej_disp = rej or "OK"
        cv2.putText(vis,f"[{rej_disp}] Avoid:{stats['avoidances']} Emg:{stats.get('emergencies',0)}",
                    (5,58),cv2.FONT_HERSHEY_SIMPLEX,0.35,(180,180,180),1)
        if stats.get("last_sp"):
            sp=stats["last_sp"]
            sc=(100,255,100) if sp>0.7 else (100,100,255)
            cv2.putText(vis,f"Sp={sp:.3f}",(5,76),cv2.FONT_HERSHEY_SIMPLEX,0.35,sc,1)
    return vis


# ============================================================================
# СЦЕНАРИЙ А v8
# ============================================================================

class ScenarioA_v8:

    def __init__(self):
        self.device   = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.da       = DepthAnythingModule(self.device)
        self.detector = ObjectTracker(self.device)
        self.approach = ApproachRateTracker()
        self.stuck    = StuckDetector()
        self.occ_grid = np.zeros((OG_CELLS,OG_CELLS),dtype=np.float32)

        self.client = None; self.world = None; self.drone = None
        self.image_display = ImageDisplay()
        self.log    = projectairsim_log()
        self.telemetry = None

        self.rgb_raw = None; self.depth_raw = None
        self.sp_samples = []
        self.stats = {"cycles":0, "avoidances":0, "emergencies":0,
                      "false_pos_rejected":0, "approach_early":0,
                      "yolo_close":0, "last_sp":None, "escapes":0}
        self.last_avoid_time     = 0.0
        self.last_forward_time   = 0.0   # Время последнего forward движения
        self.avoiding            = False
        self.in_emergency        = False

        OUTPUT_DIR.mkdir(exist_ok=True)

    def on_rgb(self,_,msg):   self.rgb_raw   = msg
    def on_depth(self,_,msg): self.depth_raw = msg

    def _parse_rgb(self, msg):
        if msg is None: return None,None
        try:
            raw,w,h=None,640,480
            if isinstance(msg,dict):
                for k in ['image_data','data','buffer']:
                    if k in msg and isinstance(msg[k],(bytes,bytearray)):
                        raw=msg[k];w=msg.get('width',w);h=msg.get('height',h);break
            elif isinstance(msg,(bytes,bytearray)): raw=msg
            if raw is None: return None,None
            rgb=np.frombuffer(raw,dtype=np.uint8).reshape(h,w,3)
            return rgb,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        except: return None,None

    def _parse_gt_depth(self, msg):
        if msg is None: return None
        try:
            raw,w,h=None,640,480
            if isinstance(msg,dict):
                for k in ['image_data','data','buffer']:
                    if k in msg and isinstance(msg[k],(bytes,bytearray)):
                        raw=msg[k];w=msg.get('width',w);h=msg.get('height',h);break
            elif isinstance(msg,(bytes,bytearray)): raw=msg
            if raw is None: return None
            bpp=len(raw)/(w*h)
            if abs(bpp-4)<0.1: return np.frombuffer(raw,dtype=np.float32).reshape(h,w)
            elif abs(bpp-2)<0.1: return (np.frombuffer(raw,dtype=np.uint16).astype(np.float32)/1000.).reshape(h,w)
            return None
        except: return None

    async def _move(self, vf, vr, vd, dur):
        """Движение с double-await."""
        task = await self.drone.move_by_velocity_body_frame_async(
            v_forward=vf, v_right=vr, v_down=vd, duration=dur)
        await task

    async def _hover(self):
        task = await self.drone.hover_async()
        await task

    # ── EMERGENCY BACKUP ──────────────────────────────────────────────────────

    async def _emergency_backup(self, reason):
        """
        Аварийное отступление: остановиться и отлететь назад.
        Срабатывает когда дрон вплотную к стене.
        """
        self.stats["emergencies"] += 1
        self.in_emergency = True
        print(f"\n[!!! EMERGENCY !!!] {reason}")
        print("  [EMRG] Остановка...")
        await self._hover()
        await asyncio.sleep(0.3)
        print(f"  [EMRG] Отлёт назад ({EMERGENCY_BACK_SPEED}m/s × {EMERGENCY_BACK_DUR}s)...")
        await self._move(-EMERGENCY_BACK_SPEED, 0, 0, EMERGENCY_BACK_DUR)
        await self._hover()
        await asyncio.sleep(0.5)
        self.in_emergency = False
        self.last_avoid_time = time.time()
        print("  [EMRG] Emergency завершён")

    # ── STUCK ESCAPE ──────────────────────────────────────────────────────────

    async def _escape_stuck(self, analysis):
        """
        Escape из застревания: rotate 90° + forward.
        Когда N манёвров подряд NEUTRAL.
        """
        self.stats["escapes"] += 1
        print(f"\n[STUCK ESCAPE] Ротация и прорыв...")

        # Разворот: пробуем другое направление от последних манёвров
        # Смотрим на sector scores: куда свободнее
        scores = analysis.get("sector_scores", {})
        left_blocked  = scores.get("left", 0) + scores.get("far_left", 0)
        right_blocked = scores.get("right", 0) + scores.get("far_right", 0)

        if left_blocked < right_blocked:
            print("  [ESCAPE] Поворот влево 45° + forward")
            task = await self.drone.rotate_by_yaw_rate_async(
                yaw_rate=-45.0, duration=1.0)
            await task
        else:
            print("  [ESCAPE] Поворот вправо 45° + forward")
            task = await self.drone.rotate_by_yaw_rate_async(
                yaw_rate=45.0, duration=1.0)
            await task

        await self._hover()
        await asyncio.sleep(0.3)
        await self._move(STUCK_ESCAPE_SPEED, 0, 0, STUCK_ESCAPE_DUR)
        await self._hover()
        self.stuck.mark_escaped()
        self.last_avoid_time = time.time()
        print("  [ESCAPE] Завершён")

    # ── OBSTACLE AVOIDANCE ────────────────────────────────────────────────────

    async def _avoid(self, analysis, approach):
        direction = analysis["direction"]
        cur_z     = self.telemetry.get_pos().get("z", 0)
        man_idx   = self.telemetry.start_maneuver(direction, analysis, approach)

        scores = analysis.get("sector_scores",{})
        print(f"\n[AVOID] dir={direction} | "
              f"delta={analysis['delta_score']:.3f} "
              f"I={analysis['intensity_score']:.2f} E={analysis['edge_score']:.2f} | "
              f"z_NED={cur_z:.1f}m | yaw={self.telemetry.get_pos().get('yaw_deg',0):.0f}° | "
              + " ".join(f"{k[:2]}={v:.2f}" for k,v in scores.items()))

        spd = AVOIDANCE_SPEED_MS; dur = AVOIDANCE_DURATION_S
        if direction == "left":
            await self._move(0,-spd,0,dur)
        elif direction == "right":
            await self._move(0, spd,0,dur)
        else:
            await self._move(0,0,-spd,dur)

        await self._hover()
        await asyncio.sleep(0.3)

        # Анализ после манёвра
        rgb_p,_ = self._parse_rgb(self.rgb_raw)
        da_p,_  = self.da.infer(rgb_p) if rgb_p is not None else (None,0)
        cur_z_p = self.telemetry.get_pos().get("z",0)
        a_post  = self.da.analyze_obstacles(da_p, current_z_ned=cur_z_p) if da_p is not None else None
        verdict = self.telemetry.end_maneuver(man_idx, a_post)
        self.stuck.record(verdict)

        self.last_avoid_time   = time.time()
        self.last_forward_time = time.time()  # Блокируем forward после манёвра
        print(f"[AVOID] done | verdict={verdict}")

    # ── MAIN ──────────────────────────────────────────────────────────────────

    async def main(self):
        print("="*62)
        print("Scenario A v8: EMERGENCY BACKUP + NO_FORWARD_ZONE + STUCK ESCAPE")
        print("="*62)
        print(f"DA:       {'OK' if DA_AVAILABLE else 'MISSING!'}")
        print(f"YOLO:     {'OK' if YOLO_AVAILABLE else 'skip'}")
        print(f"DeepSORT: {'ACTIVE' if DEEPSORT_AVAILABLE else 'stub'}")
        print(f"Device:   {self.device}")
        print(f"Emergency: I<{EMERGENCY_I_MAX} E>{EMERGENCY_E_MIN} | delta<{EMERGENCY_DELTA_MIN}")
        print(f"No-forward zone: {NO_FORWARD_AFTER_AVOID_SEC}s after maneuver")
        print(f"Stuck threshold: {STUCK_NEUTRAL_THRESHOLD} NEUTRAL in a row")
        print()

        if not self.da.load(): print("[ERR] DA!"); return
        self.detector.load(YOLO_MODEL)

        sim_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), SIM_CONFIG_PATH)
        self.client = ProjectAirSimClient()
        self.client.connect()
        self.world  = World(self.client, SCENE_CONFIG,
                            delay_after_load_sec=2, sim_config_path=sim_cfg)
        self.drone  = Drone(self.client, self.world, "Drone1")
        self.telemetry = PositionTelemetry(self.drone)

        cam     = "FrontCamera" if "FrontCamera" in self.drone.sensors else "Chase"
        scene_t = self.drone.sensors[cam]["scene_camera"]
        depth_t = self.drone.sensors[cam].get("depth_camera")

        self.image_display.add_image("RGB",subwin_idx=0)
        self.image_display.add_image("DA", subwin_idx=1)
        self.client.subscribe(scene_t,lambda _,r: self.image_display.receive(r,"RGB"))
        self.client.subscribe(scene_t,self.on_rgb)
        if depth_t and SCIPY_AVAILABLE:
            self.client.subscribe(depth_t,self.on_depth)
        self.image_display.start()

        self.drone.enable_api_control(); self.drone.arm()
        print("[FLY] Takeoff...")
        tkf = await self.drone.takeoff_async(); await tkf
        await asyncio.sleep(2.0)
        print("[FLY] Набор высоты...")
        await self._move(0, 0, -TAKEOFF_UP_SPEED, TAKEOFF_DURATION)
        await self._hover()
        await asyncio.sleep(1.0)
        start_pos = self.telemetry.get_pos()
        print(f"[FLY] Ready | pos=({start_pos['x']:.1f},{start_pos['y']:.1f},z={start_pos['z']:.1f})\n")
        print(f"[MISSION] {MISSION_DURATION_SEC}s | v={FORWARD_SPEED_MS}m/s")

        mission_start = time.time()
        frame_idx     = 0
        verbose_every = 50

        try:
            while time.time()-mission_start < MISSION_DURATION_SEC:
                self.stats["cycles"] += 1
                t0  = time.time()
                cyc = self.stats["cycles"]

                arr_rgb, arr_bgr = self._parse_rgb(self.rgb_raw)
                gt_depth         = self._parse_gt_depth(self.depth_raw)

                if arr_rgb is None:
                    await self._move(FORWARD_SPEED_MS,0,0,0.1)
                    await asyncio.sleep(0.05); continue

                self.telemetry.record_track(cyc)
                cur_z   = self.telemetry.get_pos().get("z",0)
                cur_yaw = self.telemetry.get_pos().get("yaw_deg",0)

                da_depth, da_ms = self.da.infer(arr_rgb)

                # ── ПРОВЕРКА EMERGENCY (ПРИОРИТЕТ!) ──────────────────────────
                is_emg, emg_reason = self.da.check_emergency(da_depth)
                if is_emg and not self.in_emergency and not self.avoiding:
                    print(f"[EMERGENCY CHECK] {emg_reason}")
                    await self._emergency_backup(emg_reason)
                    continue   # Перезапустить цикл после backup

                analysis = self.da.analyze_obstacles(
                    da_depth, current_z_ned=cur_z,
                    verbose=(cyc % verbose_every == 1))

                self.approach.update(analysis["intensity_score"])
                app = self.approach.get()
                if app["approaching"]: self.stats["approach_early"] += 1

                if da_depth is not None:
                    self.da.update_occupancy_grid(self.occ_grid, da_depth)

                nt     = analysis.get("near_threshold",1.0)
                tracks = self.detector.detect_and_track(arr_bgr, da_depth, nt)
                for tr in tracks:
                    if tr.get("is_close"): self.stats["yolo_close"] += 1

                sp = compute_spearman(da_depth, gt_depth, self.sp_samples)
                if sp is not None: self.stats["last_sp"] = sp

                da_edges = None
                if da_depth is not None:
                    dn = cv2.normalize(da_depth,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
                    ex = cv2.Sobel(dn,cv2.CV_32F,1,0,ksize=3)
                    ey = cv2.Sobel(dn,cv2.CV_32F,0,1,ksize=3)
                    mag=np.sqrt(ex**2+ey**2)
                    da_edges=(mag/(mag.max()+1e-6)).astype(np.float32)

                cooldown_ok    = (time.time()-self.last_avoid_time) >= AVOIDANCE_COOLDOWN_SEC
                no_forward_yet = (time.time()-self.last_avoid_time) < NO_FORWARD_AFTER_AVOID_SEC
                should_avoid   = (analysis["obstacle"] or
                                  (app["approaching"] and
                                   analysis["intensity_score"] > 0.15 and
                                   analysis["delta_score"] > DA_DELTA_THRESHOLD * 0.5))

                # ── STUCK ESCAPE ──────────────────────────────────────────────
                if self.stuck.is_stuck() and cooldown_ok and not self.avoiding:
                    print(f"\n[STUCK] {STUCK_NEUTRAL_THRESHOLD} NEUTRAL подряд!")
                    await self._escape_stuck(analysis)
                    continue

                # ── OBSTACLE AVOIDANCE ────────────────────────────────────────
                if should_avoid and cooldown_ok and not self.avoiding:
                    self.stats["avoidances"] += 1
                    self.avoiding = True
                    reason = "OBSTACLE" if analysis["obstacle"] else "APPROACH"
                    print(f"\n[!] {reason} | delta={analysis['delta_score']:.3f} "
                          f"I={analysis['intensity_score']:.2f} E={analysis['edge_score']:.2f} "
                          f"rate={app['rate']:+.3f} yaw={cur_yaw:.0f}° | DA={da_ms:.0f}ms")
                    await self._avoid(analysis, app)
                    self.avoiding = False

                elif not should_avoid:
                    if analysis.get("rejection"):
                        self.stats["false_pos_rejected"] += 1

                    # ── NO_FORWARD_ZONE: после манёвра N секунд только hover ──
                    if no_forward_yet:
                        # Стоим, переоцениваем ситуацию
                        await asyncio.sleep(0.05)
                    else:
                        # Всё чисто → летим вперёд
                        await self._move(FORWARD_SPEED_MS, 0, 0, 0.3)

                # ── DEBUG FRAME ───────────────────────────────────────────────
                if cyc % OG_SAVE_INTERVAL == 0:
                    frame_idx += 1
                    dbg = build_debug_frame(arr_bgr, da_depth, tracks, analysis,
                                            app, self.stats, da_edges,
                                            emergency=is_emg, emg_reason=emg_reason)
                    if dbg is not None:
                        cv2.imwrite(str(OUTPUT_DIR/f"frame_{frame_idx:04d}.jpg"),
                                    dbg,[cv2.IMWRITE_JPEG_QUALITY,85])

                # ── ПЕРИОДИЧЕСКИЙ ЛОГ ────────────────────────────────────────
                if cyc % 100 == 0:
                    elapsed = time.time()-mission_start
                    sp_avg  = np.mean(self.sp_samples[-20:]) if len(self.sp_samples)>=5 else None
                    man_sum = self.telemetry.summary()
                    eff     = man_sum.get("verdicts",{}).get("EFFECTIVE",0)
                    stuck_n = man_sum.get("verdicts",{}).get("STUCK",0)
                    print(f"[LOG] t={elapsed:.0f}s | cyc={cyc} | "
                          f"avoid={self.stats['avoidances']} eff={eff} stuck={stuck_n} | "
                          f"emg={self.stats['emergencies']} esc={self.stats['escapes']} | "
                          f"fp_rej={self.stats['false_pos_rejected']} | "
                          f"z={cur_z:.1f}m yaw={cur_yaw:.0f}° | "
                          f"Sp={f'{sp_avg:.3f}' if sp_avg else 'N/A'} | DA={da_ms:.0f}ms")

                await asyncio.sleep(max(0, 0.05-(time.time()-t0)))

        except Exception as e:
            self.log.error(f"Error: {e}", exc_info=True)
        finally:
            self._print_summary(); self._save_log()
            print("\n[FLY] Landing...")
            try:
                lt = await self.drone.land_async(); await lt; await asyncio.sleep(3.0)
            except: pass
            self.image_display.stop()
            try: self.drone.disarm(); self.drone.disable_api_control()
            except: pass
            if self.client:
                try:
                    if hasattr(self.client,'unsubscribe_all'): self.client.unsubscribe_all()
                    await asyncio.sleep(0.5)
                except: pass
                await asyncio.sleep(2.0)
                try: self.client.disconnect()
                except: pass
            print("[OK] Done")

    def _print_summary(self):
        sp=self.sp_samples; da=self.da.inf_times
        man=self.telemetry.summary() if self.telemetry else {}
        print(f"\n{'='*58}\nMISSION SUMMARY v8\n{'='*58}")
        print(f"  Cycles:       {self.stats['cycles']}")
        print(f"  Avoidances:   {self.stats['avoidances']}")
        print(f"  Emergencies:  {self.stats['emergencies']} (wall backup)")
        print(f"  Escapes:      {self.stats['escapes']} (stuck escape)")
        print(f"  FP rejected:  {self.stats['false_pos_rejected']}")
        print(f"  YOLO close:   {self.stats['yolo_close']}")
        if man.get("total"):
            print(f"\n  TELEMETRY: total={man['total']} avg_dist={man.get('dist_xy_avg')}m")
            for v,cnt in man.get("verdicts",{}).items(): print(f"    {v}: {cnt}")
        if sp: print(f"\n  Spearman: {np.mean(sp):.4f} ± {np.std(sp):.4f}")
        if da: print(f"  DA avg ms: {np.mean(da):.1f}")

    def _save_log(self):
        sp=self.sp_samples; da=self.da.inf_times
        man=self.telemetry.summary() if self.telemetry else {}

        class NpEnc(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer,)): return int(obj)
                if isinstance(obj, (np.floating,)): return float(obj)
                if isinstance(obj, (np.bool_,)): return bool(obj)
                if isinstance(obj, np.ndarray): return obj.tolist()
                return super().default(obj)

        report = {
            "timestamp": datetime.now().isoformat(), "version": "v8",
            "scene": SCENE_CONFIG,
            "v8_fixes": [
                "EMERGENCY_WALL_DETECTION: backup when delta<-0.15 or (I<0.05 and E>0.3)",
                "NO_FORWARD_ZONE: hover N seconds after avoidance before moving forward",
                "STUCK_ESCAPE: rotate 45 and move forward after N NEUTRAL in a row",
                "YAW_LOGGING: tracking drone yaw per maneuver to detect diagonal moves",
            ],
            "params": {
                "emergency_i_max": EMERGENCY_I_MAX,
                "emergency_e_min": EMERGENCY_E_MIN,
                "emergency_delta_min": EMERGENCY_DELTA_MIN,
                "no_forward_after_sec": NO_FORWARD_AFTER_AVOID_SEC,
                "stuck_threshold": STUCK_NEUTRAL_THRESHOLD,
                "da_delta_threshold": DA_DELTA_THRESHOLD,
                "da_abs_min_intensity": DA_ABS_MIN_INTENSITY,
                "max_z_ned": MAX_Z_NED,
                "avoidance_speed_ms": AVOIDANCE_SPEED_MS,
                "avoidance_duration_s": AVOIDANCE_DURATION_S,
                "expected_displacement_m": AVOIDANCE_SPEED_MS * AVOIDANCE_DURATION_S,
                "cooldown_sec": AVOIDANCE_COOLDOWN_SEC,
            },
            "results": {
                "total_cycles":      self.stats["cycles"],
                "total_avoidances":  self.stats["avoidances"],
                "emergencies":       self.stats["emergencies"],
                "escapes":           self.stats["escapes"],
                "false_pos_rejected": self.stats["false_pos_rejected"],
                "yolo_close":        self.stats["yolo_close"],
                "position_telemetry": man,
                "maneuver_details":  self.telemetry.maneuvers if self.telemetry else [],
                "spearman": {"mean": float(np.mean(sp)) if sp else None,
                             "std":  float(np.std(sp))  if sp else None,
                             "n":    len(sp)},
                "da_performance": {"avg_ms": float(np.mean(da)) if da else None,
                                   "max_ms": float(np.max(da))  if da else None},
            },
        }
        path = OUTPUT_DIR/"mission_log.json"
        with open(path,'w',encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, cls=NpEnc)
        print(f"[LOG] {path}")


if __name__ == "__main__":
    asyncio.run(ScenarioA_v8().main())