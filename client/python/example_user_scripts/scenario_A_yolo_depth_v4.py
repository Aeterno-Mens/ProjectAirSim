#!/usr/bin/env python3
"""
scenario_A_yolo_depth_v4.py
Сценарий А v4 — Позиционная телеметрия + ONNX-фикс + DeepSORT-заготовка

Что добавлено/исправлено:
───────────────────────────────────────────────────────────────────────
1. POSITION TELEMETRY LOG
   Каждый манёвр уклонения записывает:
   - Позицию дрона ДО манёвра (x, y, z в NED, метры)
   - Позицию ПОСЛЕ манёвра
   - Фактическое смещение (delta_x, delta_y, delta_z)
   - DA-состояние до/после
   - Время манёвра
   → Позволяет судить: была ли реальная угроза и куда улетел дрон

2. YOLO ONNX ФИКС
   Правильная загрузка .onnx через ultralytics:
   - YOLO(path, task='detect') для ONNX
   - Явный список VisDrone классов
   - Fallback на .pt если ONNX не открылся

3. DEEPSORT STUB
   Класс ObjectTracker: готовая структура для будущей интеграции.
   Сейчас работает как per-frame детектор без трекинга.
   Для активации трекинга: pip install deep-sort-realtime

4. АНАЛИЗ FALSE POSITIVE
   Для каждого манёвра вычисляется:
   - Дистанция смещения (насколько реально переместился дрон)
   - Изменение DA-intensity до/после (подтверждение что угроза исчезла)
   → Помогает отличить реальное уклонение от ложного срабатывания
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
YOLO_MODEL = "D:/Windows/last.onnx"   # ONNX модель VisDrone / YOLO26n

SCENE_CONFIG    = "scene_basic_drone_a.jsonc"
SIM_CONFIG_PATH = "sim_config"
OUTPUT_DIR      = Path("scenario_a_v4_output")

# ============================================================================
# ПАРАМЕТРЫ ПОЛЁТА
# ============================================================================
FORWARD_SPEED_MS       = 2.0
AVOIDANCE_SPEED_MS     = 1.5
AVOIDANCE_COOLDOWN_SEC = 2.5
MISSION_DURATION_SEC   = 120

# ============================================================================
# ПАРАМЕТРЫ DA
# ============================================================================
DA_ROI_Y_TOP    = 0.12
DA_ROI_Y_BOTTOM = 0.55
DA_ROI_X_LEFT   = 0.10
DA_ROI_X_RIGHT  = 0.90

DA_NEAR_PERCENTILE    = 75
DA_OBSTACLE_FRAC      = 0.25
DA_EDGE_THRESH        = 0.08
DA_EDGE_OBSTACLE_FRAC = 0.05
DA_REQUIRE_BOTH       = False

GT_MIN_M = 1.0
GT_MAX_M = 50.0

OG_RANGE_M       = 10.0
OG_CELLS         = 50
OG_DECAY         = 0.88
OG_SAVE_INTERVAL = 25

# ============================================================================
# КЛАССЫ VISDRONE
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
    from scipy.stats import spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# DeepSORT — опционально
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False


# ============================================================================
# POSITION TELEMETRY MODULE
# ============================================================================

class PositionTelemetry:
    """
    Логирование позиции дрона для анализа манёвров.
    
    Записывает:
    - Треки позиции каждые N циклов
    - Полные данные манёвра: позиция ДО / ПОСЛЕ, смещение, DA-изменение
    
    Позволяет ответить на вопросы:
    Q: Дрон реально сместился при манёвре?
    A: delta_xy > 0.5м → да, смещение реальное
    
    Q: Помог ли манёвр (исчезло ли препятствие)?
    A: intensity_after < intensity_before → да, угроза уменьшилась
    
    Q: Были ли ложные срабатывания?
    A: delta_xy < 0.3м ИЛИ intensity_after ≈ intensity_before → подозрение
    """

    def __init__(self, drone):
        self.drone        = drone
        self.track        = []       # Трек позиции (каждые N циклов)
        self.maneuvers    = []       # Подробные данные манёвров
        self._track_every = 5        # Записывать позицию каждые 5 циклов

    def get_pos(self):
        """Получить текущую позицию дрона из симулятора."""
        try:
            kin = self.drone.get_ground_truth_kinematics()
            pos = kin["pose"]["position"]
            vel = kin.get("linear_velocity", {})
            return {
                "x": round(float(pos.get("x", 0)), 3),   # NED: вперёд
                "y": round(float(pos.get("y", 0)), 3),   # NED: вправо
                "z": round(float(pos.get("z", 0)), 3),   # NED: вниз (отриц = высота)
                "vx": round(float(vel.get("x", 0)), 3),
                "vy": round(float(vel.get("y", 0)), 3),
                "vz": round(float(vel.get("z", 0)), 3),
                "t": time.time(),
            }
        except Exception as e:
            return {"x": 0, "y": 0, "z": 0, "vx": 0, "vy": 0, "vz": 0,
                    "t": time.time(), "err": str(e)}

    def record_track(self, cycle):
        """Записать точку трека (вызывается каждые N циклов)."""
        if cycle % self._track_every == 0:
            pos = self.get_pos()
            pos["cycle"] = cycle
            self.track.append(pos)

    def record_maneuver_start(self, direction, analysis):
        """Начало манёвра: запись позиции ДО."""
        pos_before = self.get_pos()
        entry = {
            "direction":       direction,
            "pos_before":      pos_before,
            "pos_after":       None,
            "delta":           None,
            "intensity_before": round(analysis.get("intensity_score", 0), 3),
            "intensity_after":  None,
            "edge_before":     round(analysis.get("edge_score", 0), 3),
            "t_start":         time.time(),
            "t_end":           None,
            "duration_sec":    None,
            "verdict":         None,   # Заполняется после манёвра
        }
        self.maneuvers.append(entry)
        return len(self.maneuvers) - 1  # Индекс для обновления

    def record_maneuver_end(self, idx, analysis_after):
        """Конец манёвра: запись позиции ПОСЛЕ и вычисление delta."""
        if idx < 0 or idx >= len(self.maneuvers):
            return
        entry = self.maneuvers[idx]
        pos_after = self.get_pos()
        pb = entry["pos_before"]

        dx = pos_after["x"] - pb["x"]
        dy = pos_after["y"] - pb["y"]
        dz = pos_after["z"] - pb["z"]
        dist_xy = math.sqrt(dx**2 + dy**2)

        i_after = round(analysis_after.get("intensity_score", 0), 3) if analysis_after else None

        # Вердикт: насколько манёвр был эффективным
        if i_after is not None and dist_xy > 0.2:
            i_delta = (entry["intensity_before"] - i_after)
            if dist_xy < 0.3:
                verdict = "STUCK"        # Дрон почти не сдвинулся
            elif i_delta > 0.05:
                verdict = "EFFECTIVE"    # Угроза уменьшилась
            elif i_delta < -0.05:
                verdict = "WORSENED"     # Стало хуже — улетел в сторону препятствия
            else:
                verdict = "NEUTRAL"      # Сместился, угроза не изменилась
        else:
            verdict = "UNKNOWN"

        entry.update({
            "pos_after":       pos_after,
            "delta":           {"dx": round(dx,3), "dy": round(dy,3), "dz": round(dz,3),
                                "dist_xy": round(dist_xy, 3)},
            "intensity_after": i_after,
            "t_end":           time.time(),
            "duration_sec":    round(time.time() - entry["t_start"], 2),
            "verdict":         verdict,
        })

        # Вывод в консоль
        print(f"  [POS] ДО:({pb['x']:.1f},{pb['y']:.1f},{pb['z']:.1f}) "
              f"ПОСЛЕ:({pos_after['x']:.1f},{pos_after['y']:.1f},{pos_after['z']:.1f})")
        print(f"  [POS] Смещение: dx={dx:.2f} dy={dy:.2f} dist_xy={dist_xy:.2f}м | "
              f"I: {entry['intensity_before']:.3f} -> {i_after:.3f if i_after else '?'} | "
              f"Вердикт: {verdict}")

    def summary(self):
        """Статистика по манёврам."""
        if not self.maneuvers:
            return {}
        verdicts = [m.get("verdict", "UNKNOWN") for m in self.maneuvers
                    if m.get("verdict")]
        dists = [m["delta"]["dist_xy"] for m in self.maneuvers
                 if m.get("delta")]
        return {
            "total":     len(self.maneuvers),
            "verdicts":  {v: verdicts.count(v) for v in set(verdicts)},
            "dist_xy_avg": round(float(np.mean(dists)), 3) if dists else None,
            "dist_xy_min": round(float(np.min(dists)), 3) if dists else None,
            "dist_xy_max": round(float(np.max(dists)), 3) if dists else None,
            "stuck_count": verdicts.count("STUCK"),
        }


# ============================================================================
# DEEPSORT TRACKING MODULE (stub + реальная реализация если доступен)
# ============================================================================

class ObjectTracker:
    """
    DETECT подсистема: YOLO26n + DeepSORT трекинг.
    
    Текущий статус:
    - YOLO26n (VisDrone) → детекция объектов  [РЕАЛИЗОВАНО]
    - DeepSORT           → трекинг ID         [STUB → активируется ниже]
    - Kalman filter      → прогноз траектории  [FUTURE WORK]
    
    Для активации DeepSORT:
        pip install deep-sort-realtime
    
    Структура трека (для отчёта):
    {
        "track_id":    int,          # Уникальный ID объекта
        "class_name":  str,          # Класс VisDrone
        "bbox":        [x1,y1,x2,y2],
        "confidence":  float,
        "distance_da": float,        # DA-based closeness
        "velocity_px": [vx, vy],     # Скорость в пикселях/кадр (Kalman, future)
        "age":         int,          # Сколько кадров трек жив
        "is_close":    bool,         # closeness > 1.0
    }
    """

    def __init__(self, device):
        self.device     = device
        self.yolo       = None
        self.tracker    = None    # DeepSort instance
        self.loaded     = False
        self._det_count = 0
        self._track_history = {}  # track_id → deque of positions (для velocity)

        # Статистика
        self.stats = {"frames": 0, "total_dets": 0, "total_tracks": 0}

    def load(self, yolo_path):
        """Загрузка YOLO (поддержка .pt и .onnx)."""
        if not YOLO_AVAILABLE:
            return False

        path = Path(yolo_path)
        if not path.exists():
            print(f"  [WARN] YOLO не найден: {yolo_path}")
            return False

        print(f"[LOAD] YOLO26n -> {path.name} ({'ONNX' if path.suffix == '.onnx' else 'PT'})")
        try:
            # ONNX требует task='detect' + возможно imgsz
            if path.suffix == '.onnx':
                self.yolo = UltralyticsYOLO(str(path), task='detect')
            else:
                self.yolo = UltralyticsYOLO(str(path))

            # Принудительно GPU
            if self.device == 'cuda' and path.suffix != '.onnx':
                self.yolo.to('cuda')

            # Обновляем имена классов на VisDrone (если модель не вернула)
            if hasattr(self.yolo, 'names'):
                model_names = self.yolo.names
                # Проверяем: если имена числовые или неправильные
                if not model_names or (0 in model_names and model_names[0] not in VISDRONE_CLASSES.values()):
                    print(f"  [INFO] Имена классов переопределены на VisDrone")
                    # ultralytics хранит names в model.names
                    try:
                        self.yolo.model.names = VISDRONE_CLASSES
                    except:
                        pass  # Если не получилось — используем числовые id

            self.loaded = True
            print("  [OK] YOLO готов (VisDrone 10 классов)")

        except Exception as e:
            print(f"  [ERR] YOLO загрузка: {e}")
            # Fallback: попробовать без task=
            try:
                self.yolo   = UltralyticsYOLO(str(path))
                self.loaded = True
                print("  [OK] YOLO (fallback без task=)")
            except Exception as e2:
                print(f"  [ERR] Fallback: {e2}")
                return False

        # DeepSORT инициализация
        if DEEPSORT_AVAILABLE:
            try:
                self.tracker = DeepSort(
                    max_age=30,          # Держать трек 30 кадров без детекции
                    n_init=3,            # 3 кадра для инициализации трека
                    nms_max_overlap=1.0,
                    max_cosine_distance=0.3,
                    nn_budget=None,
                )
                print("  [OK] DeepSORT активирован")
            except Exception as e:
                print(f"  [WARN] DeepSORT ошибка: {e}")
                self.tracker = None
        else:
            print("  [INFO] DeepSORT: pip install deep-sort-realtime")

        return True

    def detect_and_track(self, rgb_bgr, da_depth=None, near_threshold=1.0,
                          conf=0.30, min_area_frac=0.003):
        """
        Основной метод: YOLO детекция + DeepSORT трекинг (если доступен).
        
        Вход:  BGR uint8 кадр + DA depth map
        Выход: список треков (dict)
        """
        if not self.loaded or rgb_bgr is None:
            return []

        self.stats["frames"] += 1
        h, w = rgb_bgr.shape[:2]
        frame_area = w * h

        # ── 1. YOLO детекция ──────────────────────────────────────────────
        try:
            results = self.yolo.predict(rgb_bgr, verbose=False, conf=conf)
            raw_dets = []
            for r in results[0].boxes:
                x1, y1, x2, y2 = [int(v) for v in r.xyxy[0].tolist()]
                af = ((x2-x1)*(y2-y1)) / frame_area
                if af < min_area_frac:
                    continue
                cid  = int(r.cls)
                name = (self.yolo.names.get(cid, VISDRONE_CLASSES.get(cid, f"cls{cid}"))
                        if isinstance(self.yolo.names, dict) else
                        VISDRONE_CLASSES.get(cid, f"cls{cid}"))
                raw_dets.append({
                    "bbox":       [x1, y1, x2, y2],
                    "class_id":   cid,
                    "class_name": name,
                    "confidence": float(r.conf),
                    "area_frac":  af,
                })
            self.stats["total_dets"] += len(raw_dets)
        except Exception as e:
            print(f"  [WARN] YOLO predict: {e}")
            raw_dets = []

        # ── 2. DeepSORT трекинг (если доступен) ──────────────────────────
        tracks = []
        if self.tracker and raw_dets:
            # Формат DeepSORT: [[x1,y1,w,h], conf, class_id]
            ds_input = [
                ([d["bbox"][0], d["bbox"][1],
                  d["bbox"][2]-d["bbox"][0],
                  d["bbox"][3]-d["bbox"][1]],
                 d["confidence"], d["class_id"])
                for d in raw_dets
            ]
            try:
                track_results = self.tracker.update_tracks(ds_input, frame=rgb_bgr)
                for tr in track_results:
                    if not tr.is_confirmed():
                        continue
                    ltrb = tr.to_ltrb()
                    tid  = tr.track_id
                    cid  = int(tr.det_class) if tr.det_class is not None else -1

                    # Velocity: текущая - предыдущая позиция (простая аппроксимация)
                    cx, cy = (ltrb[0]+ltrb[2])//2, (ltrb[1]+ltrb[3])//2
                    if tid not in self._track_history:
                        self._track_history[tid] = deque(maxlen=5)
                    hist = self._track_history[tid]
                    vx = vy = 0.0
                    if hist:
                        vx = cx - hist[-1][0]
                        vy = cy - hist[-1][1]
                    hist.append((cx, cy))

                    # DA-дистанция
                    bbox = [int(v) for v in ltrb]
                    cl = self._da_closeness(da_depth, bbox, near_threshold)

                    tracks.append({
                        "track_id":    tid,
                        "class_id":    cid,
                        "class_name":  VISDRONE_CLASSES.get(cid, f"cls{cid}"),
                        "bbox":        bbox,
                        "confidence":  float(tr.det_conf) if tr.det_conf else 0.0,
                        "distance_da": cl,
                        "velocity_px": [round(vx, 1), round(vy, 1)],
                        "age":         tr.age,
                        "is_close":    cl > 1.0 if cl else False,
                    })
                self.stats["total_tracks"] += len(tracks)

            except Exception as e:
                print(f"  [WARN] DeepSORT: {e}")
                tracks = self._dets_to_tracks(raw_dets, da_depth, near_threshold)

        else:
            # Без DeepSORT: per-frame детекции без трекинга
            tracks = self._dets_to_tracks(raw_dets, da_depth, near_threshold)

        return tracks

    def _dets_to_tracks(self, raw_dets, da_depth, near_threshold):
        """Конвертация сырых детекций в формат треков (без трекинга)."""
        tracks = []
        for i, d in enumerate(raw_dets):
            cl = self._da_closeness(da_depth, d["bbox"], near_threshold)
            tracks.append({
                "track_id":    -(i+1),      # Отрицательный ID = нет трекинга
                "class_id":    d["class_id"],
                "class_name":  d["class_name"],
                "bbox":        d["bbox"],
                "confidence":  d["confidence"],
                "distance_da": cl,
                "velocity_px": [0.0, 0.0],  # Нет истории → нет скорости
                "age":         1,
                "is_close":    cl > 1.0 if cl else False,
            })
        return tracks

    @staticmethod
    def _da_closeness(da_depth, bbox, near_threshold):
        if da_depth is None or near_threshold <= 0:
            return None
        x1, y1, x2, y2 = bbox
        fh, fw = da_depth.shape
        dx = max(1, (x2-x1)//5)
        dy = max(1, (y2-y1)//5)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        patch = da_depth[max(0,cy-dy):min(fh,cy+dy), max(0,cx-dx):min(fw,cx+dx)]
        if patch.size == 0:
            return None
        return float(np.median(patch)) / (near_threshold + 1e-6)

    def draw_tracks(self, frame, tracks):
        """Отрисовка треков на кадре."""
        for tr in tracks:
            x1, y1, x2, y2 = tr["bbox"]
            is_close = tr.get("is_close", False)
            tid      = tr.get("track_id", -1)
            cl       = tr.get("distance_da") or 0.0
            vx, vy   = tr.get("velocity_px", [0, 0])
            has_track = tid > 0  # DeepSORT трек (не per-frame)

            # Цвет: красный = близко, зелёный = далеко, синий = нет трекинга
            if not has_track:
                color = (200, 100, 0)   # BGR: синеватый = нет ID
            elif is_close:
                color = (0, 0, 255)     # Красный = опасно
            else:
                color = (0, 200, 0)     # Зелёный = OK

            thickness = 2 if has_track else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Подпись: [ID] class conf cl=X.X
            id_str  = f"#{tid}" if has_track else "det"
            lbl     = f"{id_str} {tr['class_name']} {tr['confidence']:.2f}"
            if cl:
                lbl += f" cl={cl:.1f}"
            if (abs(vx) > 0.5 or abs(vy) > 0.5) and has_track:
                lbl += f" v=({vx:.0f},{vy:.0f})"
            cv2.putText(frame, lbl, (x1, max(0, y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

            # Вектор скорости (если DeepSORT активен)
            if has_track and (abs(vx) > 1 or abs(vy) > 1):
                cx_b, cy_b = (x1+x2)//2, (y1+y2)//2
                cv2.arrowedLine(frame,
                                (cx_b, cy_b),
                                (cx_b + int(vx*3), cy_b + int(vy*3)),
                                color, 2, tipLength=0.3)
        return frame


# ============================================================================
# DA MODULE (без изменений из v3)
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
                print(f"  [ERR] {DA_WEIGHTS}")
                return False
            state = torch.load(DA_WEIGHTS, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval().to(self.device)
            self.loaded = True
            print("  [OK]")
            return True
        except Exception as e:
            print(f"  [ERR] {e}")
            return False

    def infer(self, rgb_image):
        if not self.loaded:
            return None, 0.0
        try:
            t0  = time.perf_counter()
            h, w = rgb_image.shape[:2]
            img = cv2.resize(rgb_image, (518, 518), interpolation=cv2.INTER_LINEAR)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img  = (img.astype(np.float32) / 255.0 - mean) / std
            t    = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                pred = self.model(t)
                if isinstance(pred, list):
                    pred = pred[0]
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(0), size=(h, w),
                mode='bilinear', align_corners=False).squeeze(0)
            depth = pred.squeeze().cpu().numpy().astype(np.float32)
            ms    = (time.perf_counter() - t0) * 1000
            self.inf_times.append(ms)
            return depth, ms
        except Exception as e:
            print(f"  [ERR] DA infer: {e}")
            return None, 0.0

    def analyze_obstacles(self, depth_map, verbose=False):
        if depth_map is None:
            return self._empty()
        h, w = depth_map.shape
        y1 = int(h * DA_ROI_Y_TOP)
        y2 = int(h * DA_ROI_Y_BOTTOM)

        roi_strip = depth_map[y1:y2, :]
        if roi_strip.size == 0:
            return self._empty()
        near_thr = float(np.percentile(roi_strip, DA_NEAR_PERCENTILE))

        sectors_x = {
            "far_left":  (0,             int(w * 0.22)),
            "left":      (int(w * 0.12), int(w * 0.42)),
            "center":    (int(w * 0.28), int(w * 0.72)),
            "right":     (int(w * 0.58), int(w * 0.88)),
            "far_right": (int(w * 0.78), w),
        }
        int_scores = {}
        for name, (sx1, sx2) in sectors_x.items():
            roi = depth_map[y1:y2, sx1:sx2]
            int_scores[name] = float(np.mean(roi > near_thr)) if roi.size > 0 else 0.0

        int_center    = int_scores["center"]
        int_obstacle  = int_center > DA_OBSTACLE_FRAC

        dn     = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        sx     = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
        sy     = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
        edges  = np.sqrt(sx**2 + sy**2)
        edges /= (edges.max() + 1e-6)
        cx1, cx2  = sectors_x["center"]
        edge_roi  = edges[y1:y2, cx1:cx2]
        edge_score = float(np.mean(edge_roi > DA_EDGE_THRESH)) if edge_roi.size > 0 else 0.0
        edge_obst  = edge_score > DA_EDGE_OBSTACLE_FRAC

        obstacle = (int_obstacle and edge_obst) if DA_REQUIRE_BOTH else (int_obstacle or edge_obst)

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
            "debug": {
                "roi_y": [y1, y2],
                "near_threshold": near_thr,
            },
        }

    @staticmethod
    def _empty():
        return {"obstacle": False, "direction": "forward",
                "intensity_score": 0.0, "edge_score": 0.0,
                "sector_scores": {}, "near_threshold": 0.0, "debug": {}}

    def update_occupancy_grid(self, occ_grid, depth_map):
        h, w = depth_map.shape
        cell_size = 2 * OG_RANGE_M / OG_CELLS
        cxy = OG_CELLS // 2
        occ_grid *= OG_DECAY
        da_min, da_max = depth_map.min(), depth_map.max()
        if da_max - da_min < 1e-6:
            return
        da_norm   = (depth_map - da_min) / (da_max - da_min)
        da_meters = GT_MAX_M - da_norm * (GT_MAX_M - GT_MIN_M)
        fov_rad   = np.deg2rad(90.0)
        angles    = np.linspace(-fov_rad/2, fov_rad/2, w)
        row       = da_meters[int(h * 0.45), :]
        for ci, angle in enumerate(angles):
            d = row[ci]
            if d < GT_MIN_M or d > OG_RANGE_M:
                continue
            gx = int(cxy - d * np.cos(angle) / cell_size)
            gy = int(cxy + d * np.sin(angle) / cell_size)
            if 0 <= gx < OG_CELLS and 0 <= gy < OG_CELLS:
                occ_grid[gx, gy] = min(1.0, occ_grid[gx, gy] + 0.35)


# ============================================================================
# СПИРМАН МОНИТОРИНГ
# ============================================================================

def compute_spearman(da_depth, gt_depth, samples):
    if not SCIPY_AVAILABLE or da_depth is None or gt_depth is None:
        return None
    mask = (gt_depth > GT_MIN_M) & (gt_depth < GT_MAX_M) & np.isfinite(da_depth)
    if np.sum(mask) < 500:
        return None
    corr, _ = spearmanr(-da_depth[mask], gt_depth[mask])
    samples.append(float(corr))
    return float(corr)


# ============================================================================
# DEBUG FRAME
# ============================================================================

def build_debug_frame(bgr, da_depth, tracks, analysis, stats, da_edges=None):
    if bgr is None:
        return None
    vis = bgr.copy()
    h, w = vis.shape[:2]
    ry1, ry2 = int(h * DA_ROI_Y_TOP), int(h * DA_ROI_Y_BOTTOM)
    rx1, rx2 = int(w * DA_ROI_X_LEFT), int(w * DA_ROI_X_RIGHT)
    cx1, cx2 = int(w * 0.28), int(w * 0.72)
    cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 255, 255), 1)
    cv2.rectangle(vis, (cx1, ry1), (cx2, ry2), (0, 200, 255), 1)

    # Треки (YOLO + DeepSORT)
    if tracks:
        # Используем draw_tracks из ObjectTracker — для standalone функции рисуем вручную
        for tr in tracks:
            x1, y1x, x2, y2x = tr["bbox"]
            cl = tr.get("distance_da") or 0.0
            tid = tr.get("track_id", -1)
            color = (0, 0, 255) if tr.get("is_close") else ((200, 100, 0) if tid < 0 else (0, 200, 0))
            cv2.rectangle(vis, (x1, y1x), (x2, y2x), color, 2)
            lbl = f"{'#'+str(tid) if tid>0 else 'det'} {tr['class_name']} {tr['confidence']:.2f}"
            if cl:
                lbl += f" cl={cl:.1f}"
            cv2.putText(vis, lbl, (x1, max(0, y1x-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    if da_depth is not None:
        mini = cv2.normalize(da_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mini = cv2.applyColorMap(mini, cv2.COLORMAP_INFERNO)
        mini = cv2.resize(mini, (160, 120))
        vis[h-125:h-5, 5:165] = mini
        cv2.putText(vis, "DA (bright=near)", (8, h-128),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 200, 0), 1)
    if da_edges is not None:
        mini_e = (da_edges * 255).astype(np.uint8)
        mini_e = cv2.applyColorMap(mini_e, cv2.COLORMAP_BONE)
        mini_e = cv2.resize(mini_e, (160, 120))
        vis[h-125:h-5, 170:330] = mini_e
        cv2.putText(vis, "DA edges", (173, h-128),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 220, 255), 1)

    if analysis:
        obs   = analysis.get("obstacle", False)
        bdir  = analysis.get("direction", "?")
        isc   = analysis.get("intensity_score", 0)
        esc   = analysis.get("edge_score", 0)
        nt    = analysis.get("near_threshold", 0)
        color = (0, 0, 255) if obs else (0, 200, 0)
        ds_state = "DeepSORT:ON" if DEEPSORT_AVAILABLE else "DeepSORT:stub"
        cv2.putText(vis, f"DA: I={isc:.2f} E={esc:.2f} dir={bdir} [{ds_state}]",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        cv2.putText(vis,
                    f"Avoid:{stats['avoidances']} YOLO:{stats['yolo_close']} thr={nt:.2f}",
                    (5, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        if stats.get("last_sp"):
            sp = stats["last_sp"]
            sc = (100, 255, 100) if sp > 0.7 else (100, 100, 255)
            cv2.putText(vis, f"Sp={sp:.3f} (GT monitoring)",
                        (5, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.35, sc, 1)

    return vis


# ============================================================================
# СЦЕНАРИЙ А v4
# ============================================================================

class ScenarioA_v4:

    def __init__(self):
        self.device   = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.da       = DepthAnythingModule(self.device)
        self.detector = ObjectTracker(self.device)
        self.occ_grid = np.zeros((OG_CELLS, OG_CELLS), dtype=np.float32)

        self.client = None
        self.world  = None
        self.drone  = None
        self.image_display = ImageDisplay()
        self.log    = projectairsim_log()
        self.telemetry: PositionTelemetry = None  # Инициализируется после создания дрона

        self.rgb_raw   = None
        self.depth_raw = None
        self.sp_samples = []
        self.stats = {
            "cycles": 0, "avoidances": 0,
            "yolo_close": 0, "last_sp": None,
        }
        self.last_avoid_time = 0.0
        self.avoiding        = False
        OUTPUT_DIR.mkdir(exist_ok=True)

    def on_rgb(self, _, msg):
        self.rgb_raw = msg

    def on_depth(self, _, msg):
        self.depth_raw = msg

    def _parse_rgb(self, msg):
        if msg is None:
            return None, None
        try:
            raw, w, h = None, 640, 480
            if isinstance(msg, dict):
                for k in ['image_data','data','buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw=msg[k]; w=msg.get('width',w); h=msg.get('height',h); break
            elif isinstance(msg, (bytes, bytearray)):
                raw = msg
            if raw is None:
                return None, None
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except:
            return None, None

    def _parse_gt_depth(self, msg):
        if msg is None:
            return None
        try:
            raw, w, h = None, 640, 480
            if isinstance(msg, dict):
                for k in ['image_data','data','buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw=msg[k]; w=msg.get('width',w); h=msg.get('height',h); break
            elif isinstance(msg, (bytes, bytearray)):
                raw = msg
            if raw is None:
                return None
            bpp = len(raw)/(w*h)
            if abs(bpp-4)<0.1:
                return np.frombuffer(raw, dtype=np.float32).reshape(h,w)
            elif abs(bpp-2)<0.1:
                return (np.frombuffer(raw, dtype=np.uint16).astype(np.float32)/1000.0).reshape(h,w)
            return None
        except:
            return None

    async def _avoid(self, analysis, da_depth):
        direction = analysis["direction"]

        # Запись позиции ДО манёвра
        man_idx = self.telemetry.record_maneuver_start(direction, analysis)

        scores = analysis.get("sector_scores", {})
        print(f"\n[AVOID] dir={direction} | "
              f"I={analysis['intensity_score']:.2f} E={analysis['edge_score']:.2f} | "
              f"sectors: " + " ".join(f"{k[:2]}={v:.2f}" for k,v in scores.items()))

        spd = AVOIDANCE_SPEED_MS
        await asyncio.sleep(0.1)
        if direction == "left":
            await self.drone.move_by_velocity_body_frame_async(0, -spd, 0, 1.5)
        elif direction == "right":
            await self.drone.move_by_velocity_body_frame_async(0, spd, 0, 1.5)
        else:
            await self.drone.move_by_velocity_body_frame_async(0, 0, -spd, 2.0)

        # Небольшая пауза после манёвра (дать дрону стабилизироваться)
        await asyncio.sleep(0.3)

        # Быстрый DA инференс для анализа постманёврового состояния
        rgb_post, _ = self._parse_rgb(self.rgb_raw)
        da_post, _  = self.da.infer(rgb_post) if rgb_post is not None else (None, 0)
        analysis_post = self.da.analyze_obstacles(da_post) if da_post is not None else None

        # Запись позиции ПОСЛЕ манёвра
        self.telemetry.record_maneuver_end(man_idx, analysis_post)
        print(f"[AVOID] завершён")

    async def main(self):
        print("=" * 60)
        print("Scenario A v4: Positional Telemetry + ONNX fix + DeepSORT stub")
        print("=" * 60)
        print(f"DA:       {'OK' if DA_AVAILABLE else 'MISSING!'}")
        print(f"YOLO:     {'OK' if YOLO_AVAILABLE else 'skip'}")
        print(f"DeepSORT: {'ACTIVE' if DEEPSORT_AVAILABLE else 'stub (pip install deep-sort-realtime)'}")
        print(f"scipy:    {'OK' if SCIPY_AVAILABLE else 'skip'}")
        print(f"Device:   {self.device}")
        print()

        if not self.da.load():
            print("[ERR] DA обязателен!")
            return
        self.detector.load(YOLO_MODEL)

        sim_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), SIM_CONFIG_PATH)
        self.client = ProjectAirSimClient()
        self.client.connect()
        self.world = World(self.client, SCENE_CONFIG,
                           delay_after_load_sec=2, sim_config_path=sim_cfg)
        self.drone = Drone(self.client, self.world, "Drone1")

        # Инициализация телеметрии после создания дрона
        self.telemetry = PositionTelemetry(self.drone)

        cam = "FrontCamera" if "FrontCamera" in self.drone.sensors else "Chase"
        scene_t = self.drone.sensors[cam]["scene_camera"]
        depth_t = self.drone.sensors[cam].get("depth_camera")

        self.image_display.add_image("RGB", subwin_idx=0)
        self.image_display.add_image("DA",  subwin_idx=1)
        self.client.subscribe(scene_t, lambda _, r: self.image_display.receive(r, "RGB"))
        self.client.subscribe(scene_t, self.on_rgb)
        if depth_t and SCIPY_AVAILABLE:
            self.client.subscribe(depth_t, self.on_depth)
        self.image_display.start()

        self.drone.enable_api_control()
        self.drone.arm()
        print("[FLY] Takeoff...")
        await self.drone.takeoff_async()
        await asyncio.sleep(2.0)
        await self.drone.move_by_velocity_body_frame_async(0, 0, -6.0, 6.0)
        await asyncio.sleep(1.0)
        print("[FLY] Ready\n")

        print(f"[MISSION] {MISSION_DURATION_SEC}s")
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
                    await self.drone.move_by_velocity_body_frame_async(
                        FORWARD_SPEED_MS, 0, 0, 0.1)
                    await asyncio.sleep(0.05)
                    continue

                # Запись трека позиции
                self.telemetry.record_track(cyc)

                da_depth, da_ms = self.da.infer(arr_rgb)
                analysis        = self.da.analyze_obstacles(da_depth)

                if da_depth is not None:
                    self.da.update_occupancy_grid(self.occ_grid, da_depth)

                # YOLO + DeepSORT (если доступен)
                nt     = analysis.get("near_threshold", 1.0)
                tracks = self.detector.detect_and_track(arr_bgr, da_depth, nt)
                for tr in tracks:
                    if tr.get("is_close"):
                        self.stats["yolo_close"] += 1

                # Spearman мониторинг
                sp = compute_spearman(da_depth, gt_depth, self.sp_samples)
                if sp is not None:
                    self.stats["last_sp"] = sp

                # DA edges для debug
                da_edges = None
                if da_depth is not None:
                    dn  = cv2.normalize(da_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    sx2 = cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3)
                    sy2 = cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3)
                    mag = np.sqrt(sx2**2 + sy2**2)
                    da_edges = (mag / (mag.max() + 1e-6)).astype(np.float32)

                # Управление
                cooldown_ok = (time.time() - self.last_avoid_time) >= AVOIDANCE_COOLDOWN_SEC
                if analysis["obstacle"] and cooldown_ok and not self.avoiding:
                    self.stats["avoidances"] += 1
                    self.avoiding = True
                    print(f"\n[!] OBSTACLE | I={analysis['intensity_score']:.2f} "
                          f"E={analysis['edge_score']:.2f} | "
                          f"tracks={len(tracks)} | DA={da_ms:.0f}ms")
                    await self._avoid(analysis, da_depth)
                    self.last_avoid_time = time.time()
                    self.avoiding = False
                elif not analysis["obstacle"]:
                    await self.drone.move_by_velocity_body_frame_async(
                        FORWARD_SPEED_MS, 0, 0, 0.3)

                if cyc % OG_SAVE_INTERVAL == 0:
                    frame_idx += 1
                    dbg = build_debug_frame(arr_bgr, da_depth, tracks,
                                            analysis, self.stats, da_edges)
                    if dbg is not None:
                        cv2.imwrite(str(OUTPUT_DIR / f"frame_{frame_idx:04d}.jpg"),
                                    dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])

                if cyc % 100 == 0:
                    elapsed = time.time() - mission_start
                    sp_avg  = np.mean(self.sp_samples[-20:]) if len(self.sp_samples) >= 5 else None
                    man_sum = self.telemetry.summary()
                    print(f"[LOG] t={elapsed:.0f}s | cyc={cyc} | "
                          f"avoid={self.stats['avoidances']} | "
                          f"effective={man_sum.get('verdicts',{}).get('EFFECTIVE',0)} | "
                          f"stuck={man_sum.get('stuck_count',0)} | "
                          f"Sp={f'{sp_avg:.3f}' if sp_avg else 'N/A'} | DA={da_ms:.0f}ms")

                await asyncio.sleep(max(0, 0.05 - (time.time() - t0)))

        except Exception as e:
            self.log.error(f"Error: {e}", exc_info=True)
        finally:
            self._print_summary()
            self._save_log()
            print("\n[FLY] Landing...")
            try:
                await self.drone.land_async()
                await asyncio.sleep(3.0)
            except:
                pass
            self.image_display.stop()
            try:
                self.drone.disarm()
                self.drone.disable_api_control()
            except:
                pass
            await asyncio.sleep(1.5)
            self.client.disconnect()
            print("[OK] Done")

    def _print_summary(self):
        sp = self.sp_samples
        da = self.da.inf_times
        man = self.telemetry.summary() if self.telemetry else {}
        print(f"\n{'='*55}")
        print("MISSION SUMMARY v4")
        print(f"{'='*55}")
        print(f"  Cycles:       {self.stats['cycles']}")
        print(f"  Avoidances:   {self.stats['avoidances']}")
        print(f"  YOLO close:   {self.stats['yolo_close']}")
        print(f"\n  POSITION TELEMETRY:")
        print(f"  Total maneuvers: {man.get('total', 0)}")
        if man.get("verdicts"):
            for v, cnt in man["verdicts"].items():
                print(f"    {v}: {cnt}")
        if man.get("dist_xy_avg"):
            print(f"  Avg displacement: {man['dist_xy_avg']:.2f}m "
                  f"[{man['dist_xy_min']:.2f} .. {man['dist_xy_max']:.2f}]")
        print(f"\n  DeepSORT: {'ACTIVE' if DEEPSORT_AVAILABLE else 'stub'}")
        if sp:
            print(f"  Spearman: {np.mean(sp):.4f} +/- {np.std(sp):.4f}")
        if da:
            print(f"  DA avg ms: {np.mean(da):.1f}")

    def _save_log(self):
        sp  = self.sp_samples
        da  = self.da.inf_times
        man = self.telemetry.summary() if self.telemetry else {}
        report = {
            "timestamp":  datetime.now().isoformat(),
            "version":    "v4",
            "scene":      SCENE_CONFIG,
            "models": {
                "depth_anything": str(DA_WEIGHTS),
                "yolo":           YOLO_MODEL,
                "yolo_format":    "onnx" if YOLO_MODEL.endswith(".onnx") else "pt",
                "deepsort":       "active" if DEEPSORT_AVAILABLE else "stub",
            },
            "params": {
                "da_roi": {"y_top": DA_ROI_Y_TOP, "y_bottom": DA_ROI_Y_BOTTOM,
                           "x_left": DA_ROI_X_LEFT, "x_right": DA_ROI_X_RIGHT},
                "da_near_percentile":    DA_NEAR_PERCENTILE,
                "da_obstacle_frac":      DA_OBSTACLE_FRAC,
                "da_edge_thresh":        DA_EDGE_THRESH,
                "da_edge_obstacle_frac": DA_EDGE_OBSTACLE_FRAC,
                "forward_speed_ms":      FORWARD_SPEED_MS,
                "avoidance_speed_ms":    AVOIDANCE_SPEED_MS,
                "cooldown_sec":          AVOIDANCE_COOLDOWN_SEC,
            },
            "results": {
                "total_cycles":     self.stats["cycles"],
                "total_avoidances": self.stats["avoidances"],
                "yolo_close":       self.stats["yolo_close"],
                "position_telemetry": man,
                "maneuver_details": (self.telemetry.maneuvers
                                     if self.telemetry else []),
                "position_track_sample": (self.telemetry.track[:20]
                                          if self.telemetry else []),
                "spearman": {
                    "mean": float(np.mean(sp)) if sp else None,
                    "std":  float(np.std(sp))  if sp else None,
                    "min":  float(np.min(sp))  if sp else None,
                    "n":    len(sp),
                },
                "da_performance": {
                    "avg_ms": float(np.mean(da)) if da else None,
                    "max_ms": float(np.max(da))  if da else None,
                },
            },
        }
        path = OUTPUT_DIR / "mission_log.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[LOG] {path}")


if __name__ == "__main__":
    asyncio.run(ScenarioA_v4().main())