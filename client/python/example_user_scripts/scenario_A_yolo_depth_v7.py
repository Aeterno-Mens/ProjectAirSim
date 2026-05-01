#!/usr/bin/env python3
"""
scenario_A_yolo_depth_v7.py
Сценарий А v7 — ИСПРАВЛЕНИЕ ОСЦИЛЛЯЦИИ

v6 проблема: случайное переключение left/right из-за шума DA
Когда здание в центре — все боковые секторы равны → случайный выбор

v7 исправления:
─────────────────────────────────────────────────────────────────────
1. DIRECTION HYSTERESIS (главный фикс)
   - Запоминаем последнее "чистое" направление
   - Переключаемся только если:
     a) Новое направление значительно ЛУЧШЕ (>50% delta)
     б) ИЛИ прошло достаточно времени без улучшения
   - Это устраняет "прыгание" между left/right

2. OCCUPANCY MEMORY
   - Запоминаем какой бок был "чистым" в последние N секунд
   - Если left был чистым 2+ раза подряд → продолжаем влево
   - Сбрасываем память если прошло >5 секунд

3. EXPANDED LATERAL ROI
   - Расширяем x_left=0.05 (было 0.10)
   - Расширяем x_right=0.95 (было 0.90)
   - Это позволяет лучше видеть проходы СБОКУ от здания

4. EDGE-BASED END DETECTION
   - Анализируем edge density на КРАЯХ секторов
   - Если edge только на inner edge сектора → это продолжение препятствия
   - Если edge на outer edge → это КРАЙ, там проход

5. IMPROVED DIRECTION SELECTION
   - Не просто "минимум" — а анализ КОНТЕКСТА
   - Если оба бока "грязные" → смотрим на Occupancy Grid
   - Если оба "чистые" → едем вперёд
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
OUTPUT_DIR      = Path("scenario_a_v7_output")

# ============================================================================
# ПАРАМЕТРЫ ПОЛЁТА
# ============================================================================
FORWARD_SPEED_MS       = 2.0
AVOIDANCE_SPEED_MS     = 2.5
AVOIDANCE_DURATION_S   = 2.5
AVOIDANCE_COOLDOWN_SEC = 3.5
MISSION_DURATION_SEC   = 120

MAX_Z_NED = -50.0

# ============================================================================
# ПАРАМЕТРЫ DA — v7 ИСПРАВЛЕНИЯ
# ============================================================================

# РАСШИРЕННЫЙ LATERAL ROI (v7: лучше видим проходы)
DA_ROI_Y_TOP    = 0.05
DA_ROI_Y_BOTTOM = 0.65
DA_ROI_X_LEFT   = 0.05   # ← Расширили с 0.10 (видим больше слева)
DA_ROI_X_RIGHT  = 0.95   # ← Расширили с 0.90 (видим больше справа)

DA_NEAR_PERCENTILE = 75

# Относительный контраст
DA_DELTA_THRESHOLD = 0.08

# Variance и Edge guards
DA_MIN_VARIANCE     = 0.0010
DA_EDGE_THRESH      = 0.08
DA_EDGE_MIN_FOR_TRIGGER = 0.08

# Абсолютный floor
DA_ABS_MIN_INTENSITY = 0.28

# ── v7: NEW PARAMETERS ────────────────────────────────────────────────────

# HYSTERESIS: не переключаться без веской причины
DIRECTION_HYSTERESIS_SEC   = 2.5   # Минимум между переключениями
DIRECTION_SWITCH_BONUS    = 0.05   # Новое направление должно быть на X лучше

# OCCUPANCY MEMORY: запоминаем какой бок был чистым
OCCUPANCY_MEMORY_SIZE     = 5     # Запоминаем последние N проверок
OCCUPANCY_MEMORY_TIMEOUT  = 6.0   # Сбрасываем через N секунд
OCCUPANCY_CLEAN_THRESH    = 0.20  # Что считать "чистым" (< 20% близких пикселей)

# EDGE END DETECTION
EDGE_OUTER_THRESH    = 0.15   # Край на outer edge = проход
EDGE_INNER_EDGE_FRAC = 0.60  # Если >60% edge во inner half сектора = продолжение препятствия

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
        self.window    = window
        self.history   = deque(maxlen=window)
        self.t_history = deque(maxlen=window)

    def update(self, val):
        self.history.append(float(val))
        self.t_history.append(time.time())

    def get(self):
        if len(self.history) < 4:
            return {"approaching": False, "rate": 0.0, "r2": 0.0}
        vals  = np.array(self.history)
        times = np.array(self.t_history) - self.t_history[0]
        if SCIPY_AVAILABLE:
            slope, _, r, _, _ = linregress(times, vals)
            r2 = r**2
        else:
            slope = (vals[-1] - vals[0]) / max(times[-1] - times[0], 0.1)
            r2    = 0.5
        return {"approaching": slope > DA_APPROACH_RATE_THR and r2 > 0.4,
                "rate": round(float(slope), 4), "r2": round(float(r2), 3)}


# ============================================================================
# DIRECTION MEMORY (v7 NEW)
# ============================================================================

class DirectionMemory:
    """
    Запоминает какой бок был "чистым" и не даёт осциллировать.
    
    Логика:
    - Записываем "clean" для каждого направления когда оно было выбрано
    - Если одно направление было чистым 2+ раза подряд → доверяем ему
    - Сбрасываем через OCCUPANCY_MEMORY_TIMEOUT секунд
    """
    
    def __init__(self):
        self.history = deque(maxlen=OCCUPANCY_MEMORY_SIZE)
        self.last_switch_time = 0.0
        self.last_direction = None
        
    def record(self, direction, is_clean):
        """Записываем результат уклонения"""
        self.history.append({
            "direction": direction,
            "clean": is_clean,
            "time": time.time()
        })
        
    def should_continue_same_direction(self, new_direction, new_scores):
        """
        Решаем: продолжать в том же направлении или переключиться?
        
        Возвращает: (continue_same, reason)
        """
        now = time.time()
        time_since_switch = now - self.last_switch_time
        
        # Слишком быстрое переключение — применяем hysteresis
        if self.last_direction is not None and new_direction != self.last_direction:
            if time_since_switch < DIRECTION_HYSTERESIS_SEC:
                # Проверяем: новое направление НАМНОГО лучше?
                last_score = self._get_last_score(self.last_direction)
                new_score = self._get_score(new_direction, new_scores)
                
                # Если новое незначительно лучше — игнорируем
                if last_score is not None and new_score is not None:
                    if new_score >= last_score - DIRECTION_SWITCH_BONUS:
                        return True, f"hysteresis({time_since_switch:.1f}s<{DIRECTION_HYSTERESIS_SEC}s)"
        
        # Смотрим на память: было ли это направление чистым?
        recent = [h for h in self.history 
                  if now - h["time"] < OCCUPANCY_MEMORY_TIMEOUT]
        
        same_dir_recent = [h for h in recent if h["direction"] == new_direction]
        clean_count = sum(1 for h in same_dir_recent if h["clean"])
        
        # Если это направление было чистым 2+ раза → продолжаем
        if clean_count >= 2:
            return True, f"memory(clean={clean_count})"
        
        # Обновляем время переключения
        if new_direction != self.last_direction:
            self.last_switch_time = now
            self.last_direction = new_direction
            
        return False, "switch_allowed"
    
    def _get_last_score(self, direction):
        """Получить последний score для направления"""
        for h in reversed(self.history):
            if h["direction"] == direction:
                return h.get("score")
        return None
    
    def _get_score(self, direction, scores):
        """Получить текущий score для направления"""
        key = direction.lower()
        if key == "left":
            return min(scores.get("far_left", 1.0), scores.get("left", 1.0))
        elif key == "right":
            return min(scores.get("far_right", 1.0), scores.get("right", 1.0))
        return 1.0  # forward = нейтральный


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
            return {"x": round(float(pos.get("x",0)),3),
                    "y": round(float(pos.get("y",0)),3),
                    "z": round(float(pos.get("z",0)),3),
                    "vx": round(float(vel.get("x",0)),3),
                    "vy": round(float(vel.get("y",0)),3),
                    "t": time.time()}
        except:
            return {"x":0,"y":0,"z":0,"vx":0,"vy":0,"t":time.time()}

    def record_track(self, cyc):
        if cyc % 5 == 0:
            p = self.get_pos(); p["cycle"] = cyc
            self.track.append(p)

    def start_maneuver(self, direction, analysis, approach):
        pos = self.get_pos()
        entry = {"direction": direction, "pos_before": pos, "pos_after": None,
                 "delta": None,
                 "intensity_before": round(analysis.get("intensity_score",0),3),
                 "delta_before":     round(analysis.get("delta_score",0),4),
                 "intensity_after":  None,
                 "was_approaching": approach.get("approaching", False),
                 "approach_rate":   approach.get("rate", 0),
                 "t_start": time.time(), "verdict": None}
        self.maneuvers.append(entry)
        return len(self.maneuvers) - 1

    def end_maneuver(self, idx, analysis_after):
        if idx < 0 or idx >= len(self.maneuvers): return
        e  = self.maneuvers[idx]
        pa = self.get_pos()
        pb = e["pos_before"]
        dx = pa["x"]-pb["x"]; dy = pa["y"]-pb["y"]; dz = pa["z"]-pb["z"]
        dist_xy = math.sqrt(dx**2+dy**2)
        i_after = round(analysis_after.get("intensity_score",0),3) if analysis_after else None
        if i_after is not None:
            if dist_xy < 0.3:      verdict = "STUCK"
            elif e["intensity_before"] - i_after > 0.05: verdict = "EFFECTIVE"
            elif i_after - e["intensity_before"] > 0.05: verdict = "WORSENED"
            else:                  verdict = "NEUTRAL"
        else: verdict = "UNKNOWN"
        e.update({"pos_after": pa,
                  "delta": {"dx": round(dx,3),"dy": round(dy,3),
                            "dz": round(dz,3),"dist_xy": round(dist_xy,3)},
                  "intensity_after": i_after, "t_end": time.time(),
                  "duration_sec": round(time.time()-e["t_start"],2), "verdict": verdict})
        print(f"  [POS] ({pb['x']:.1f},{pb['y']:.1f},z={pb['z']:.1f}) -> "
              f"({pa['x']:.1f},{pa['y']:.1f},z={pa['z']:.1f}) | "
              f"dist_xy={dist_xy:.2f}m dz={dz:.2f}m | "
              f"I: {e['intensity_before']:.3f}->{i_after if i_after else '?'} | {verdict}")

    def summary(self):
        if not self.maneuvers: return {}
        vs   = [m.get("verdict","?") for m in self.maneuvers if m.get("verdict")]
        dists= [m["delta"]["dist_xy"] for m in self.maneuvers if m.get("delta")]
        return {"total": len(self.maneuvers),
                "verdicts": {v: vs.count(v) for v in set(vs)},
                "dist_xy_avg": round(float(np.mean(dists)),3) if dists else None,
                "dist_xy_max": round(float(np.max(dists)),3)  if dists else None}


# ============================================================================
# DEPTH ANYTHING MODULE — v7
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
            t0   = time.perf_counter()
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

    def analyze_obstacles(self, depth_map, current_z_ned=None, verbose=False):
        """
        v7: Добавлен Edge-Based End Detection
        Анализируем не только intensity, но и где находятся края
        """
        if depth_map is None:
            return self._empty()

        h, w = depth_map.shape
        y1   = int(h * DA_ROI_Y_TOP)
        y2   = int(h * DA_ROI_Y_BOTTOM)

        roi_strip = depth_map[y1:y2, :]
        if roi_strip.size == 0:
            return self._empty()

        near_thr = max(float(np.percentile(roi_strip, DA_NEAR_PERCENTILE)), 0.001)

        # Расширенные секторы (учитываем новый DA_ROI_X)
        # Far_left и far_right теперь больше видят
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

        delta = float(I_center - I_sides)

        all_scores = list(int_scores.values())
        variance   = float(np.var(all_scores))
        has_variance = variance > DA_MIN_VARIANCE

        # Edge detection
        dn     = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        sx     = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
        sy     = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
        edges  = np.sqrt(sx**2 + sy**2); edges /= (edges.max()+1e-6)
        cx1, cx2   = sectors_x["center"]
        edge_roi   = edges[y1:y2, cx1:cx2]
        edge_score = float(np.mean(edge_roi > DA_EDGE_THRESH)) if edge_roi.size > 0 else 0.0
        has_edges  = edge_score > DA_EDGE_MIN_FOR_TRIGGER

        # ── v7: EDGE END DETECTION ─────────────────────────────────────────
        # Анализируем где больше edge — на inner или outer edge секторов
        edge_analysis = self._analyze_edge_distribution(edges, sectors_x, y1, y2)
        
        # ── Итоговое решение ─────────────────────────────────────────────
        delta_ok   = delta > DA_DELTA_THRESHOLD
        scene_ok   = has_variance or has_edges
        abs_ok     = I_center > DA_ABS_MIN_INTENSITY

        obstacle  = delta_ok and scene_ok and abs_ok
        rejection = None
        if not obstacle:
            if not delta_ok:
                rejection = f"low_delta({delta:.3f}<{DA_DELTA_THRESHOLD})"
            elif not abs_ok:
                rejection = f"low_abs({I_center:.3f}<{DA_ABS_MIN_INTENSITY})"
            elif not scene_ok:
                rejection = f"uniform(var={variance:.5f})"

        height_limited = (current_z_ned is not None and current_z_ned < MAX_Z_NED)

        # ── Выбор направления ────────────────────────────────────────────
        direction = "forward"
        if obstacle:
            # Базовый выбор — минимум среди боков
            lateral = {k: int_scores[k] for k in ("far_left","left","right","far_right")}
            best    = min(lateral, key=lateral.get)
            best_v  = lateral[best]
            
            # v7: Учитываем edge_analysis для выбора
            # Если edge показывает "край" на одной стороне — это хороший знак
            edge_hint = edge_analysis.get("best_edge_direction", None)
            if edge_hint:
                # Edge на outer edge = проход рядом
                if edge_hint == "left" and best in ("left", "far_left"):
                    best_v *= 0.8  # Усиливаем выбор
                elif edge_hint == "right" and best in ("right", "far_right"):
                    best_v *= 0.8

            if best_v < I_center * 0.7:
                direction = "left" if best in ("far_left","left") else "right"
            elif not height_limited:
                direction = "up"
            else:
                direction = "left" if lateral["left"] < lateral["right"] else "right"

        if verbose:
            print(f"  [DA] I_center={I_center:.3f} I_sides={I_sides:.3f} "
                  f"delta={delta:.3f} var={variance:.5f} edge={edge_score:.3f}")
            print(f"       delta_ok={delta_ok} var_ok={has_variance} "
                  f"edge_ok={has_edges} abs_ok={abs_ok} -> obs={obstacle}")
            print(f"  [v7] edge_analysis: {edge_analysis}")
            if rejection: print(f"       rejected: {rejection}")

        return {
            "obstacle":        obstacle,
            "direction":       direction,
            "intensity_score": I_center,
            "intensity_sides": float(I_sides),
            "delta_score":     delta,
            "edge_score":      edge_score,
            "variance":        variance,
            "sector_scores":   int_scores,
            "near_threshold":  near_thr,
            "rejection":       rejection,
            "height_limited":  height_limited,
            "edge_analysis":   edge_analysis,  # v7 new
        }

    def _analyze_edge_distribution(self, edges, sectors_x, y1, y2):
        """
        v7: Анализирует распределение edge внутри секторов
        
        Возвращает dict:
          - best_edge_direction: где больше edge на outer edge
          - edge_inner_frac: доля edge во inner half (для определения продолжения)
        """
        result = {
            "best_edge_direction": None,
            "edge_inner_frac": {},
            "has_clear_passage": False
        }
        
        edge_width = 5  # pixels для анализа edge
        
        for name in ("far_left", "left", "right", "far_right"):
            sx1, sx2 = sectors_x[name]
            mid = (sx1 + sx2) // 2
            sector_edges = edges[y1:y2, sx1:sx2]
            
            if sector_edges.size == 0:
                result["edge_inner_frac"][name] = 0.0
                continue
            
            # Inner half: от mid до sx2 (для left) или sx1 до mid (для right)
            if name in ("far_left", "left"):
                inner = sector_edges[:, :min(20, sector_edges.shape[1])]
                outer = sector_edges[:, max(0, sector_edges.shape[1]-20):]
            else:
                inner = sector_edges[:, max(0, sector_edges.shape[1]-20):]
                outer = sector_edges[:, :min(20, sector_edges.shape[1])]
            
            inner_frac = float(np.mean(inner > DA_EDGE_THRESH)) if inner.size > 0 else 0.0
            result["edge_inner_frac"][name] = inner_frac
            
            # Outer edge > threshold = проход рядом
            outer_mean = float(np.mean(outer > EDGE_OUTER_THRESH)) if outer.size > 0 else 0.0
            if outer_mean > 0.05:
                if name in ("far_left", "left"):
                    result["best_edge_direction"] = "left"
                else:
                    result["best_edge_direction"] = "right"
        
        # Если оба края "чистые" — это хороший знак
        left_inner = result["edge_inner_frac"].get("left", 0)
        right_inner = result["edge_inner_frac"].get("right", 0)
        if left_inner < EDGE_INNER_EDGE_FRAC and right_inner < EDGE_INNER_EDGE_FRAC:
            result["has_clear_passage"] = True
        
        return result

    @staticmethod
    def _empty():
        return {"obstacle": False, "direction": "forward",
                "intensity_score": 0.0, "intensity_sides": 0.0,
                "delta_score": 0.0, "edge_score": 0.0,
                "variance": 0.0, "sector_scores": {},
                "near_threshold": 0.0, "rejection": "no_data",
                "height_limited": False, "edge_analysis": {}}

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
# OBJECT TRACKER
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
            if self.device=='cuda' and path.suffix!='.onnx': self.yolo.to('cuda')
            self.loaded = True
            print(f"  [OK] VisDrone 10 cls")
        except Exception as e:
            print(f"  [ERR] {e}")
            try: self.yolo=UltralyticsYOLO(str(path)); self.loaded=True; print("  [OK] fallback")
            except: return False
        if DEEPSORT_AVAILABLE:
            try:
                self.tracker = DeepSort(max_age=30, n_init=3,
                                        nms_max_overlap=1.0, max_cosine_distance=0.3)
                print("  [OK] DeepSORT")
            except Exception as e: print(f"  [WARN] DeepSORT: {e}")
        else:
            print("  [INFO] DeepSORT stub")
        return True

    def detect_and_track(self, bgr, da_depth=None, near_thr=1.0, conf=0.30):
        if not self.loaded or bgr is None: return []
        self.stats["frames"] += 1
        h, w = bgr.shape[:2]
        try:
            res      = self.yolo.predict(bgr, verbose=False, conf=conf)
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
                res_t = self.tracker.update_tracks(ds_in, frame=bgr)
                tracks = []
                for tr in res_t:
                    if not tr.is_confirmed(): continue
                    ltrb = tr.to_ltrb()
                    tid  = tr.track_id
                    cid  = int(tr.det_class) if tr.det_class is not None else -1
                    bbox = [int(v) for v in ltrb]
                    cx,cy= (bbox[0]+bbox[2])//2,(bbox[1]+bbox[3])//2
                    if tid not in self._hist: self._hist[tid]=deque(maxlen=5)
                    hist = self._hist[tid]
                    vx=vy=0.
                    if hist: vx,vy=cx-hist[-1][0],cy-hist[-1][1]
                    hist.append((cx,cy))
                    cl = self._cl(da_depth, bbox, near_thr)
                    tracks.append({"track_id":tid,"class_name":VISDRONE_CLASSES.get(cid,f"c{cid}"),
                                   "bbox":bbox,"confidence":float(tr.det_conf or 0),
                                   "distance_da":cl,"velocity_px":[round(vx,1),round(vy,1)],
                                   "age":tr.age,"is_close":cl>1.0 if cl else False})
                return tracks
            except Exception as e: print(f"  [WARN] DS: {e}")
        return [{"track_id":-(i+1),"class_name":d["class_name"],"bbox":d["bbox"],
                 "confidence":d["confidence"],"distance_da":self._cl(da_depth,d["bbox"],near_thr),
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

def build_debug_frame(bgr, da_depth, tracks, analysis, approach, stats, da_edges=None):
    if bgr is None: return None
    vis = bgr.copy(); h,w = vis.shape[:2]
    ry1,ry2 = int(h*DA_ROI_Y_TOP), int(h*DA_ROI_Y_BOTTOM)
    rx1,rx2 = int(w*DA_ROI_X_LEFT), int(w*DA_ROI_X_RIGHT)
    cx1,cx2 = int(w*0.28), int(w*0.72)
    cv2.rectangle(vis,(rx1,ry1),(rx2,ry2),(0,255,255),1)
    cv2.rectangle(vis,(cx1,ry1),(cx2,ry2),(0,200,255),1)

    for tr in tracks:
        x1,y1x,x2,y2x=tr["bbox"]; tid=tr.get("track_id",-1)
        cl=tr.get("distance_da") or 0.0; has_t=tid>0
        c=(0,0,255) if tr.get("is_close") else ((200,100,0) if not has_t else (0,200,0))
        cv2.rectangle(vis,(x1,y1x),(x2,y2x),c,2)
        lbl=f"{'#'+str(tid) if has_t else 'det'} {tr['class_name']} {tr['confidence']:.2f}"
        if cl: lbl+=f" cl={cl:.1f}"
        cv2.putText(vis,lbl,(x1,max(0,y1x-4)),cv2.FONT_HERSHEY_SIMPLEX,0.38,c,1)

    if da_depth is not None:
        mini=cv2.applyColorMap(cv2.normalize(da_depth,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),cv2.COLORMAP_INFERNO)
        vis[h-125:h-5,5:165]=cv2.resize(mini,(160,120))
        cv2.putText(vis,"DA",(8,h-128),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,200,0),1)
    if da_edges is not None:
        mini_e=cv2.applyColorMap((da_edges*255).astype(np.uint8),cv2.COLORMAP_BONE)
        vis[h-125:h-5,170:330]=cv2.resize(mini_e,(160,120))
        cv2.putText(vis,"edges",(173,h-128),cv2.FONT_HERSHEY_SIMPLEX,0.3,(200,220,255),1)

    if analysis:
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
        cv2.putText(vis,f"[{rej_disp}] Avoid:{stats['avoidances']}",
                    (5,58),cv2.FONT_HERSHEY_SIMPLEX,0.35,(180,180,180),1)
        if stats.get("last_sp"):
            sp=stats["last_sp"]
            sc=(100,255,100) if sp>0.7 else (100,100,255)
            cv2.putText(vis,f"Sp={sp:.3f}",(5,76),cv2.FONT_HERSHEY_SIMPLEX,0.35,sc,1)
    return vis


# ============================================================================
# СЦЕНАРИЙ А v7
# ============================================================================

class ScenarioA_v7:

    def __init__(self):
        self.device   = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.da       = DepthAnythingModule(self.device)
        self.detector = ObjectTracker(self.device)
        self.approach = ApproachRateTracker()
        self.dir_mem  = DirectionMemory()  # v7: новый компонент
        self.occ_grid = np.zeros((OG_CELLS,OG_CELLS),dtype=np.float32)

        self.client = None; self.world = None; self.drone = None
        self.image_display = ImageDisplay()
        self.log    = projectairsim_log()
        self.telemetry = None

        self.rgb_raw = None; self.depth_raw = None
        self.sp_samples = []
        self.stats = {"cycles":0,"avoidances":0,"false_pos_rejected":0,
                      "approach_early":0,"yolo_close":0,"last_sp":None,
                      "hysteresis_blocks":0,  # v7: счётчик блокированных переключений
                      "direction_memory_hits":0}  # v7
        self.last_avoid_time = 0.0
        self.avoiding = False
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
        task = await self.drone.move_by_velocity_body_frame_async(
            v_forward=vf, v_right=vr, v_down=vd, duration=dur)
        await task

    async def _hover(self):
        task = await self.drone.hover_async()
        await task

    async def _avoid(self, analysis, approach, chosen_direction):
        direction = chosen_direction  # ← v7: используем проверенное направление
        cur_z     = self.telemetry.get_pos().get("z", 0)
        man_idx   = self.telemetry.start_maneuver(direction, analysis, approach)

        scores = analysis.get("sector_scores",{})
        print(f"\n[AVOID] dir={direction} | "
              f"delta={analysis['delta_score']:.3f} "
              f"I={analysis['intensity_score']:.2f} E={analysis['edge_score']:.2f} | "
              f"z_NED={cur_z:.1f}m | sectors: "
              + " ".join(f"{k[:2]}={v:.2f}" for k,v in scores.items()))

        spd = AVOIDANCE_SPEED_MS; dur = AVOIDANCE_DURATION_S
        if direction == "left":
            await self._move(0,-spd,0,dur)
        elif direction == "right":
            await self._move(0, spd,0,dur)
        else:  # up
            await self._move(0,0,-spd,dur)

        await self._hover()
        await asyncio.sleep(0.3)

        rgb_p,_ = self._parse_rgb(self.rgb_raw)
        da_p,_  = self.da.infer(rgb_p) if rgb_p is not None else (None,0)
        cur_z_p = self.telemetry.get_pos().get("z",0)
        a_post  = self.da.analyze_obstacles(da_p, current_z_ned=cur_z_p) if da_p is not None else None
        self.telemetry.end_maneuver(man_idx, a_post)
        
        # v7: Записываем результат в DirectionMemory
        is_clean = False
        if a_post:
            i_after = a_post.get("intensity_score", 0)
            i_before = analysis.get("intensity_score", 0)
            is_clean = i_after < i_before - 0.03  # Улучшилось?
        self.dir_mem.record(direction, is_clean)
        
        print("[AVOID] done")

    async def main(self):
        print("="*62)
        print("Scenario A v7: HYSTERESIS + DIRECTION MEMORY (fix oscillation)")
        print("="*62)
        print(f"DA:       {'OK' if DA_AVAILABLE else 'MISSING!'}")
        print(f"YOLO:     {'OK' if YOLO_AVAILABLE else 'skip'}")
        print(f"DeepSORT: {'ACTIVE' if DEEPSORT_AVAILABLE else 'stub'}")
        print(f"Device:   {self.device}")
        print(f"v7 NEW:")
        print(f"  - DIRECTION_HYSTERESIS_SEC: {DIRECTION_HYSTERESIS_SEC}s")
        print(f"  - OCCUPANCY_MEMORY_TIMEOUT: {OCCUPANCY_MEMORY_TIMEOUT}s")
        print(f"  - Expanded ROI: x=[{DA_ROI_X_LEFT:.0%},{DA_ROI_X_RIGHT:.0%}]")
        print(f"  - Edge-based end detection")
        print()

        if not self.da.load(): print("[ERR] DA!"); return
        self.detector.load(YOLO_MODEL)

        sim_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), SIM_CONFIG_PATH)
        try:
            self.client = ProjectAirSimClient()
            self.client.connect()
        except Exception as e:
            error_msg = str(e).lower()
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
        await self._move(0,0,-1.0,6.0)
        await asyncio.sleep(1.0)
        print("[FLY] Ready\n")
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
                cur_z = self.telemetry.get_pos().get("z",0)

                da_depth,da_ms = self.da.infer(arr_rgb)
                analysis = self.da.analyze_obstacles(
                    da_depth, current_z_ned=cur_z,
                    verbose=(cyc % verbose_every == 1))

                self.approach.update(analysis["intensity_score"])
                app = self.approach.get()
                if app["approaching"]: self.stats["approach_early"] += 1

                if da_depth is not None:
                    self.da.update_occupancy_grid(self.occ_grid,da_depth)

                nt     = analysis.get("near_threshold",1.0)
                tracks = self.detector.detect_and_track(arr_bgr,da_depth,nt)
                for tr in tracks:
                    if tr.get("is_close"): self.stats["yolo_close"] += 1

                sp = compute_spearman(da_depth,gt_depth,self.sp_samples)
                if sp is not None: self.stats["last_sp"] = sp

                da_edges = None
                if da_depth is not None:
                    dn = cv2.normalize(da_depth,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
                    ex = cv2.Sobel(dn,cv2.CV_32F,1,0,ksize=3)
                    ey = cv2.Sobel(dn,cv2.CV_32F,0,1,ksize=3)
                    mag=np.sqrt(ex**2+ey**2)
                    da_edges=(mag/(mag.max()+1e-6)).astype(np.float32)

                cooldown_ok  = (time.time()-self.last_avoid_time) >= AVOIDANCE_COOLDOWN_SEC
                should_avoid = (analysis["obstacle"] or
                                (app["approaching"] and analysis["intensity_score"]>0.15
                                 and analysis["delta_score"]>DA_DELTA_THRESHOLD*0.5))

                if should_avoid and cooldown_ok and not self.avoiding:
                    self.stats["avoidances"] += 1
                    self.avoiding = True
                    reason = "OBSTACLE" if analysis["obstacle"] else "APPROACH"
                    
                    # ── v7: HYSTERESIS LOGIC ────────────────────────────────
                    raw_direction = analysis["direction"]
                    scores = analysis.get("sector_scores", {})
                    
                    continue_same, block_reason = self.dir_mem.should_continue_same_direction(
                        raw_direction, scores)
                    
                    if continue_same and raw_direction != "forward":
                        chosen_direction = self.dir_mem.last_direction
                        self.stats["hysteresis_blocks"] += 1
                        print(f"\n[v7 HYSTERESIS] blocked: {block_reason} | "
                              f"raw={raw_direction} -> using={chosen_direction}")
                    else:
                        chosen_direction = raw_direction
                        if block_reason == "memory(clean=2)":
                            self.stats["direction_memory_hits"] += 1
                    # ── end hysteresis ───────────────────────────────────
                    
                    print(f"\n[!] {reason} | delta={analysis['delta_score']:.3f} "
                          f"I={analysis['intensity_score']:.2f} E={analysis['edge_score']:.2f} "
                          f"rate={app['rate']:+.3f} z={cur_z:.1f}m | DA={da_ms:.0f}ms")
                    await self._avoid(analysis, app, chosen_direction)
                    self.last_avoid_time = time.time()
                    self.avoiding = False
                elif not should_avoid:
                    if analysis.get("rejection"):
                        self.stats["false_pos_rejected"] += 1
                    await self._move(FORWARD_SPEED_MS,0,0,0.3)

                if cyc % OG_SAVE_INTERVAL == 0:
                    frame_idx += 1
                    dbg = build_debug_frame(arr_bgr,da_depth,tracks,analysis,app,self.stats,da_edges)
                    if dbg is not None:
                        cv2.imwrite(str(OUTPUT_DIR/f"frame_{frame_idx:04d}.jpg"),
                                    dbg,[cv2.IMWRITE_JPEG_QUALITY,85])

                if cyc % 100 == 0:
                    elapsed = time.time()-mission_start
                    sp_avg  = np.mean(self.sp_samples[-20:]) if len(self.sp_samples)>=5 else None
                    man_sum = self.telemetry.summary()
                    eff     = man_sum.get("verdicts",{}).get("EFFECTIVE",0)
                    stuck   = man_sum.get("verdicts",{}).get("STUCK",0)
                    hyst    = self.stats.get("hysteresis_blocks", 0)
                    mem_hit = self.stats.get("direction_memory_hits", 0)
                    print(f"[LOG] t={elapsed:.0f}s | cyc={cyc} | "
                          f"avoid={self.stats['avoidances']} eff={eff} stuck={stuck} | "
                          f"fp_rej={self.stats['false_pos_rejected']} | "
                          f"hysteresis={hyst} mem={mem_hit} | "
                          f"z={cur_z:.1f}m | Sp={f'{sp_avg:.3f}' if sp_avg else 'N/A'}")

                await asyncio.sleep(max(0,0.05-(time.time()-t0)))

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
        print(f"\n{'='*58}\nMISSION SUMMARY v7\n{'='*58}")
        print(f"  Cycles:          {self.stats['cycles']}")
        print(f"  Avoidances:      {self.stats['avoidances']}")
        print(f"  FP rejected:     {self.stats['false_pos_rejected']}")
        print(f"  Approach-early:  {self.stats['approach_early']}")
        print(f"  YOLO close:      {self.stats['yolo_close']}")
        print(f"  v7 STATS:")
        print(f"    hysteresis_blocks:  {self.stats.get('hysteresis_blocks', 0)}")
        print(f"    direction_memory:  {self.stats.get('direction_memory_hits', 0)}")
        if man.get("total"):
            print(f"\n  TELEMETRY: total={man['total']} avg_dist={man.get('dist_xy_avg')}m")
            for v,cnt in man.get("verdicts",{}).items(): print(f"    {v}: {cnt}")
        if sp: print(f"\n  Spearman: {np.mean(sp):.4f} +/- {np.std(sp):.4f}")
        if da: print(f"  DA avg ms: {np.mean(da):.1f}")

    def _save_log(self):
        sp=self.sp_samples; da=self.da.inf_times
        man=self.telemetry.summary() if self.telemetry else {}
        
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                import numpy as np
                if isinstance(obj, np.integer): return int(obj)
                elif isinstance(obj, np.floating): return float(obj)
                elif isinstance(obj, np.bool_): return bool(obj)
                elif isinstance(obj, np.ndarray): return obj.tolist()
                return super().default(obj)
        
        report={"timestamp":datetime.now().isoformat(),"version":"v7",
                "scene":SCENE_CONFIG,
                "v7_fixes":[
                    "DIRECTION_HYSTERESIS: block rapid left/right switching",
                    "OCCUPANCY_MEMORY: remember clean directions",
                    "EXPANDED_LATERAL_ROI: x=[0.05,0.95] for better passage detection",
                    "EDGE_END_DETECTION: analyze edge distribution for passages"
                ],
                "params":{
                    "direction_hysteresis_sec": DIRECTION_HYSTERESIS_SEC,
                    "direction_switch_bonus": DIRECTION_SWITCH_BONUS,
                    "occupancy_memory_size": OCCUPANCY_MEMORY_SIZE,
                    "occupancy_memory_timeout": OCCUPANCY_MEMORY_TIMEOUT,
                    "da_delta_threshold": DA_DELTA_THRESHOLD,
                    "da_abs_min_intensity": DA_ABS_MIN_INTENSITY,
                    "da_min_variance": DA_MIN_VARIANCE,
                    "da_edge_min_for_trigger": DA_EDGE_MIN_FOR_TRIGGER,
                    "max_z_ned": MAX_Z_NED,
                    "avoidance_speed_ms": AVOIDANCE_SPEED_MS,
                    "avoidance_duration_s": AVOIDANCE_DURATION_S,
                    "cooldown_sec": AVOIDANCE_COOLDOWN_SEC
                },
                "results":{
                    "total_cycles": self.stats["cycles"],
                    "total_avoidances": self.stats["avoidances"],
                    "false_pos_rejected": self.stats["false_pos_rejected"],
                    "approach_early": self.stats["approach_early"],
                    "yolo_close": self.stats["yolo_close"],
                    "v7_stats": {
                        "hysteresis_blocks": self.stats.get("hysteresis_blocks", 0),
                        "direction_memory_hits": self.stats.get("direction_memory_hits", 0),
                    },
                    "position_telemetry": man,
                    "maneuver_details": self.telemetry.maneuvers if self.telemetry else [],
                    "spearman":{"mean":float(np.mean(sp)) if sp else None,
                                "std":float(np.std(sp)) if sp else None,
                                "n":len(sp)},
                    "da_performance":{"avg_ms":float(np.mean(da)) if da else None,
                                      "max_ms":float(np.max(da)) if da else None}
                }}
        path=OUTPUT_DIR/"mission_log.json"
        with open(path,'w',encoding='utf-8') as f: 
            json.dump(report,f,indent=2,ensure_ascii=False, cls=NumpyEncoder)
        print(f"[LOG] {path}")


if __name__ == "__main__":
    asyncio.run(ScenarioA_v7().main())