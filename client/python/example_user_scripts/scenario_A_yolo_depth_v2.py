#!/usr/bin/env python3
"""
scenario_A_yolo_depth_v2.py
Сценарий А: YOLO11n + Depth Anything V2 — АРХИТЕКТУРНО КОРРЕКТНАЯ ВЕРСИЯ

Соответствие диаграммам из отчёта (Модульная архитектура системы):
─────────────────────────────────────────────────────────────────────
DETECT подсистема:
  RGB → YOLO11n → NMS → Детекции (bbox, class, conf)
  [DeepSORT tracking — future work, зафиксировано как ограничение]

AVOID подсистема:
  RGB → Depth Anything V2 → relative depth → Выделение препятствий
  DA depth + YOLO bbox → Карта препятствий (occupancy grid)
  Карта → Планирование траектории → Реактивная коррекция

GT Depth (depth_camera симулятора):
  ТОЛЬКО для Spearman-мониторинга в runtime (не для принятия решений!)
  Основной инструмент валидации — скрипт 02_depth_anything_validation_v2.py

Примечание по именованию:
  В диаграммах: YOLOv11 → в коде: YOLO11n (ultralytics) — допустимая ошибка
─────────────────────────────────────────────────────────────────────
"""
import asyncio
import sys
import time
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

from projectairsim import ProjectAirSimClient, World, Drone
from projectairsim.image_utils import ImageDisplay
from projectairsim.utils import projectairsim_log

# ============================================================================
# ПУТИ
# ============================================================================
DA_REPO    = Path("D:/Windows/ProjectAirSim/Depth-Anything-V2")
DA_WEIGHTS = DA_REPO / "checkpoints" / "depth_anything_v2_vits.pth"
YOLO_REPO    = Path("D:/Windows/")
YOLO_MODEL = "D:/Windows/last.onnx"       # Автозагрузка при первом запуске

SCENE_CONFIG    = "scene_basic_drone_a.jsonc"
SIM_CONFIG_PATH = "sim_config"
OUTPUT_DIR      = Path("scenario_a_v2_output")

# ============================================================================
# ПАРАМЕТРЫ
# ============================================================================
# --- Полёт ---
FORWARD_SPEED_MS       = 2.0
AVOIDANCE_SPEED_MS     = 1.5
AVOIDANCE_COOLDOWN_SEC = 2.5
MISSION_DURATION_SEC   = 90

# --- Depth Anything V2 — PRIMARY детектор препятствий ---
# Конвенция DA: БОЛЬШИЕ значения = БЛИЖЕ (inverse disparity)
# ROI: исключаем небо (верх) и пол (низ) — критично для горизонтального полёта
DA_ROI_Y_TOP     = 0.15   # Верхние 15% = небо → пропустить
DA_ROI_Y_BOTTOM  = 0.62   # Нижние 38% = пол → пропустить
DA_ROI_X_LEFT    = 0.12
DA_ROI_X_RIGHT   = 0.88

# Порог детекции препятствия по DA:
# «Топ-N% самых "близких" значений занимают X% ROI → препятствие»
DA_NEAR_PERCENTILE  = 80     # Граница «близко» — 80-й перцентиль всего кадра
DA_OBSTACLE_FRAC    = 0.35   # 35% ROI выше порога → препятствие
DA_SECTOR_N         = 5      # Количество горизонтальных секторов

# --- YOLO ---
YOLO_CONF     = 0.35
MIN_BBOX_AREA = 0.005  # Игнорировать bbox < 0.5% площади кадра (шум)

# --- GT Depth (ТОЛЬКО для Spearman-мониторинга, не для управления) ---
GT_MIN_M = 1.0    # Валидный диапазон GT (метры)
GT_MAX_M = 50.0

# --- Occupancy Grid ---
OG_RANGE_M  = 10.0
OG_CELLS    = 50
OG_DECAY    = 0.9
OG_SAVE_INTERVAL = 30  # Сохранять каждые N циклов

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
    print(f"⚠️  Depth Anything недоступен: {e}")

try:
    from ultralytics import YOLO as UltralyticsYOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️  ultralytics: pip install ultralytics")

try:
    from scipy.stats import spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ============================================================================
# DEPTH ANYTHING MODULE
# ============================================================================

class DepthAnythingModule:
    """
    AVOID-подсистема: Выделение препятствий через Depth Anything V2.
    PRIMARY источник глубины — заменяет depth camera в реальной системе.
    """

    def __init__(self, device):
        self.device  = device
        self.model   = None
        self.loaded  = False
        self.inf_times = []

    def load(self):
        if not DA_AVAILABLE:
            return False
        print(f"🔧 Depth Anything V2 ViT-S → {self.device}...")
        try:
            self.model = DepthAnythingV2(
                encoder='vits', features=64,
                out_channels=[48, 96, 192, 384]
            )
            if not DA_WEIGHTS.exists():
                print(f"   ❌ Веса не найдены: {DA_WEIGHTS}")
                return False
            state = torch.load(DA_WEIGHTS, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval().to(self.device)
            self.loaded = True
            print("   ✅ DA готов")
            return True
        except Exception as e:
            print(f"   ❌ {e}")
            return False

    def infer(self, rgb_image):
        """
        Инференс. Возвращает depth_map (h,w) float32.
        Конвенция: БОЛЬШИЕ значения = БЛИЖЕ.
        Время инференса (мс).
        """
        if not self.loaded:
            return None, 0.0
        try:
            t0 = time.perf_counter()
            h, w = rgb_image.shape[:2]

            img = cv2.resize(rgb_image, (518, 518), interpolation=cv2.INTER_LINEAR)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img  = (img.astype(np.float32) / 255.0 - mean) / std

            tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                pred = self.model(tensor)
                if isinstance(pred, list):
                    pred = pred[0]
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(0), size=(h, w),
                mode='bilinear', align_corners=False
            ).squeeze(0)

            depth = pred.squeeze().cpu().numpy().astype(np.float32)
            ms    = (time.perf_counter() - t0) * 1000
            self.inf_times.append(ms)
            return depth, ms

        except Exception as e:
            print(f"   ⚠️  DA infer: {e}")
            return None, 0.0

    def analyze_sectors(self, depth_map):
        """
        5-секторный анализ DA depth map.

        Возвращает:
          obstacle:    bool (препятствие в поле зрения)
          direction:   "forward" | "left" | "right" | "up"
          sector_scores: dict — доля «близких» пикселей в каждом секторе
        """
        if depth_map is None:
            return {"obstacle": False, "direction": "forward", "sector_scores": {}}

        h, w = depth_map.shape
        y1 = int(h * DA_ROI_Y_TOP)
        y2 = int(h * DA_ROI_Y_BOTTOM)

        # Глобальный порог «близко» = 80-й перцентиль всего кадра
        near_threshold = np.percentile(depth_map, DA_NEAR_PERCENTILE)

        sectors_x = {
            "far_left":  (0,             int(w * 0.22)),
            "left":      (int(w * 0.12), int(w * 0.42)),
            "center":    (int(w * 0.28), int(w * 0.72)),
            "right":     (int(w * 0.58), int(w * 0.88)),
            "far_right": (int(w * 0.78), w),
        }

        scores = {}
        for name, (x1, x2) in sectors_x.items():
            roi = depth_map[y1:y2, x1:x2]
            scores[name] = float(np.mean(roi > near_threshold)) if roi.size > 0 else 0.0

        center_blocked = scores["center"] > DA_OBSTACLE_FRAC
        obstacle       = center_blocked

        direction = "forward"
        if obstacle:
            lateral = {
                "far_left":  scores["far_left"],
                "left":      scores["left"],
                "right":     scores["right"],
                "far_right": scores["far_right"],
            }
            # Минимальная «заблокированность» = лучшее направление
            best = min(lateral, key=lateral.get)
            if lateral[best] < DA_OBSTACLE_FRAC * 0.6:
                direction = "left" if best in ("far_left", "left") else "right"
            else:
                direction = "up"

        return {
            "obstacle":      obstacle,
            "direction":     direction,
            "sector_scores": scores,
            "near_threshold": float(near_threshold),
        }

    def update_occupancy_grid(self, occ_grid, depth_map, fov_deg=90.0):
        """Обновление Occupancy Grid из DA depth map."""
        h, w = depth_map.shape
        cell_size = 2 * OG_RANGE_M / OG_CELLS
        cxy = OG_CELLS // 2

        occ_grid *= OG_DECAY

        # Конвертируем DA относительную глубину → приблизительные «метры»
        # Нормализуем: min(DA) → GT_MAX_M, max(DA) → GT_MIN_M (инверсия)
        da_min, da_max = depth_map.min(), depth_map.max()
        if da_max - da_min < 1e-6:
            return
        # Инвертируем: большие значения DA = ближе → маленькие после инверсии
        da_norm   = (depth_map - da_min) / (da_max - da_min)  # [0,1]
        da_meters = GT_MAX_M - da_norm * (GT_MAX_M - GT_MIN_M)   # [1..50] м (приближённо)

        fov_rad = np.deg2rad(fov_deg)
        angles  = np.linspace(-fov_rad / 2, fov_rad / 2, w)
        y_center = int(h * 0.45)
        row      = da_meters[y_center, :]

        for col_idx, angle in enumerate(angles):
            d = row[col_idx]
            if d < GT_MIN_M or d > OG_RANGE_M:
                continue
            gx = int(cxy - d * np.cos(angle) / cell_size)
            gy = int(cxy + d * np.sin(angle) / cell_size)
            if 0 <= gx < OG_CELLS and 0 <= gy < OG_CELLS:
                occ_grid[gx, gy] = min(1.0, occ_grid[gx, gy] + 0.35)


# ============================================================================
# YOLO DETECT MODULE
# ============================================================================

class YoloDetectModule:
    """
    DETECT-подсистема: YOLOv11 (YOLO11n) детектор.
    Трекинг (DeepSORT) — future work.
    """

    def __init__(self, device):
        self.device = device
        self.model  = None
        self.loaded = False

    def load(self):
        if not YOLO_AVAILABLE:
            return False
        print(f"🔧 YOLO11n → {YOLO_MODEL}...")
        try:
            self.model = UltralyticsYOLO(YOLO_MODEL)
            if self.device == 'cuda':
                self.model.to('cuda')
            self.loaded = True
            print("   ✅ YOLO готов")
            return True
        except Exception as e:
            print(f"   ❌ {e}")
            return False

    def detect(self, rgb_bgr):
        """Детекция объектов. Вход: BGR uint8. Выход: список детекций."""
        if not self.loaded:
            return []
        try:
            results = self.model.predict(rgb_bgr, verbose=False, conf=YOLO_CONF)
            h, w   = rgb_bgr.shape[:2]
            frame_area = w * h
            detections = []
            for r in results[0].boxes:
                x1, y1, x2, y2 = [int(v) for v in r.xyxy[0].tolist()]
                area_frac = ((x2 - x1) * (y2 - y1)) / frame_area
                if area_frac < MIN_BBOX_AREA:
                    continue
                detections.append({
                    "class_id":   int(r.cls),
                    "class_name": self.model.names[int(r.cls)],
                    "confidence": float(r.conf),
                    "bbox":       [x1, y1, x2, y2],
                    "area_frac":  area_frac,
                    "distance_da": None,  # Заполняется через DA depth
                })
            return detections
        except Exception as e:
            print(f"   ⚠️  YOLO: {e}")
            return []

    @staticmethod
    def estimate_distance_from_da(da_depth, bbox, near_threshold):
        """
        Расстояние до объекта через DA depth (относительная шкала).
        Возвращает: normalized_closeness [0..1] (1 = очень близко)
        """
        if da_depth is None:
            return None
        x1, y1, x2, y2 = bbox
        h, w = da_depth.shape
        dx = max(1, (x2 - x1) // 5)
        dy = max(1, (y2 - y1) // 5)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        patch = da_depth[
            max(0, cy - dy): min(h, cy + dy),
            max(0, cx - dx): min(w, cx + dx)
        ]
        if patch.size == 0:
            return None
        median_da = float(np.median(patch))
        return median_da / (near_threshold + 1e-6)  # > 1.0 → объект очень близко


# ============================================================================
# СЦЕНАРИЙ А
# ============================================================================

class ScenarioA_v2:
    """
    Сценарий А: Реактивное уклонение.
    DA = PRIMARY, GT = только Spearman мониторинг, YOLO = семантика.
    """

    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.da_module   = DepthAnythingModule(self.device)
        self.yolo_module = YoloDetectModule(self.device)

        self.occ_grid = np.zeros((OG_CELLS, OG_CELLS), dtype=np.float32)

        self.client = None
        self.world  = None
        self.drone  = None
        self.image_display = ImageDisplay()
        self.log = projectairsim_log()

        # Буферы данных
        self.rgb_raw   = None
        self.depth_raw = None  # GT depth — только для Spearman

        # Статистика
        self.stats = {
            "cycles": 0, "avoidances": 0,
            "yolo_detections": 0,
            "spearman_samples": [],
            "events": [],
        }
        self.last_avoid_time = 0.0
        self.avoiding        = False

        OUTPUT_DIR.mkdir(exist_ok=True)

    # ---- Callbacks ----

    def on_rgb(self, _, msg):
        self.rgb_raw = msg

    def on_depth(self, _, msg):
        self.depth_raw = msg   # GT — только для Spearman

    # ---- Парсинг ----

    def _parse_rgb(self, msg):
        if msg is None:
            return None, None
        try:
            raw, w, h = None, 640, 480
            if isinstance(msg, dict):
                for k in ['image_data', 'data', 'buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw = msg[k]; w = msg.get('width', w); h = msg.get('height', h)
                        break
            elif isinstance(msg, (bytes, bytearray)):
                raw = msg
            if raw is None:
                return None, None
            arr_rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
            return arr_rgb, arr_bgr
        except:
            return None, None

    def _parse_depth_gt(self, msg):
        """GT depth — ТОЛЬКО для Spearman. Не используется для управления."""
        if msg is None:
            return None
        try:
            raw, w, h = None, 640, 480
            if isinstance(msg, dict):
                for k in ['image_data', 'data', 'buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw = msg[k]; w = msg.get('width', w); h = msg.get('height', h)
                        break
            elif isinstance(msg, (bytes, bytearray)):
                raw = msg
            if raw is None:
                return None
            bpp = len(raw) / (w * h)
            if abs(bpp - 4) < 0.1:
                return np.frombuffer(raw, dtype=np.float32).reshape(h, w)
            elif abs(bpp - 2) < 0.1:
                return (np.frombuffer(raw, dtype=np.uint16).astype(np.float32) / 1000.0).reshape(h, w)
            return None
        except:
            return None

    # ---- Spearman мониторинг ----

    def _monitor_spearman(self, da_depth, gt_depth):
        """
        Вычисление Spearman между DA depth и GT depth.
        Используется ТОЛЬКО для мониторинга качества модели в полёте.
        НЕ влияет на принятие решений.
        """
        if not SCIPY_AVAILABLE or da_depth is None or gt_depth is None:
            return None
        mask = (gt_depth > GT_MIN_M) & (gt_depth < GT_MAX_M) & np.isfinite(da_depth)
        if np.sum(mask) < 500:
            return None
        # DA: большие = ближе; GT: большие = дальше → отрицательная корреляция
        # Берём -da_depth для положительного Spearman
        corr, _ = spearmanr(-da_depth[mask], gt_depth[mask])
        self.stats["spearman_samples"].append(float(corr))
        return float(corr)

    # ---- Визуализация ----

    def _build_debug_frame(self, bgr, da_depth, detections, analysis):
        if bgr is None:
            return None
        vis = bgr.copy()
        h, w = vis.shape[:2]

        # ROI прямоугольник
        ry1, ry2 = int(h * DA_ROI_Y_TOP), int(h * DA_ROI_Y_BOTTOM)
        rx1, rx2 = int(w * DA_ROI_X_LEFT), int(w * DA_ROI_X_RIGHT)
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (0, 255, 255), 1)

        # YOLO bbox
        if analysis and analysis.get("near_threshold"):
            nt = analysis["near_threshold"]
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                closeness = det.get("distance_da") or 0.0
                color = (0, 0, 255) if closeness > 1.0 else (0, 200, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                lbl = f"{det['class_name']} {det['confidence']:.2f}"
                if closeness:
                    lbl += f" cl={closeness:.1f}"
                cv2.putText(vis, lbl, (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # DA depth minimap
        if da_depth is not None:
            mini = cv2.normalize(da_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            mini = cv2.applyColorMap(mini, cv2.COLORMAP_INFERNO)
            mini = cv2.resize(mini, (160, 120))
            vis[h - 125:h - 5, 5:165] = mini
            cv2.putText(vis, "DA (bright=near)", (8, h - 128),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 200, 0), 1)

        # Статус
        if analysis:
            obs  = analysis.get("obstacle", False)
            bdir = analysis.get("direction", "?")
            sc   = analysis.get("sector_scores", {})
            c_score = sc.get("center", 0)
            color = (0, 0, 255) if obs else (0, 255, 0)
            cv2.putText(vis, f"DA: center={c_score:.2f} → {bdir}",
                        (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(vis, f"Avoid:{self.stats['avoidances']} YOLO:{self.stats['yolo_detections']}",
                        (5, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
            if self.stats["spearman_samples"]:
                sp = self.stats["spearman_samples"][-1]
                cv2.putText(vis, f"Sp={sp:.3f} (monitoring)",
                            (5, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 255, 180), 1)

        return vis

    # ---- Уклонение ----

    async def _avoid(self, analysis):
        direction = analysis["direction"]
        scores    = analysis["sector_scores"]
        event = {
            "t": time.time(), "dir": direction,
            "scores": {k: round(v, 3) for k, v in scores.items()},
        }
        self.stats["events"].append(event)

        print(f"\n   🧭 {direction} | "
              f"c={scores.get('center',0):.2f} "
              f"l={scores.get('left',0):.2f} "
              f"r={scores.get('right',0):.2f}")
        if self.stats["cycles"] % 50 == 0:  # Каждые 50 циклов
            if da_depth is not None:
                h, w = da_depth.shape
                y1, y2 = int(h * DA_ROI_Y_TOP), int(h * DA_ROI_Y_BOTTOM)
                x1, x2 = int(w * DA_ROI_X_LEFT), int(w * DA_ROI_X_RIGHT)
                roi = da_depth[y1:y2, x1:x2]
                
                print(f"\n🔍 DA DEBUG (цикл {self.stats['cycles']}):")
                print(f"   ROI shape: {roi.shape}")
                print(f"   Min: {np.min(roi):.3f}, Max: {np.max(roi):.3f}, Mean: {np.mean(roi):.3f}")
                print(f"   Threshold (p{DA_NEAR_PERCENTILE}): {analysis.get('near_threshold', 'N/A'):.3f}")
                print(f"   Sector scores: {analysis.get('sector_scores', {})}")
                print(f"   Obstacle: {analysis.get('obstacle', False)}")
        await self.drone.hover_async()
        await asyncio.sleep(0.1)

        spd = AVOIDANCE_SPEED_MS
        if direction == "left":
            await self.drone.move_by_velocity_body_frame_async(0, -spd, 0, 1.5)
        elif direction == "right":
            await self.drone.move_by_velocity_body_frame_async(0,  spd, 0, 1.5)
        else:
            await self.drone.move_by_velocity_body_frame_async(0, 0, -spd, 2.0)

        await self.drone.hover_async()
        print("   ✅ Манёвр завершён")

    # ---- Главный метод ----

    async def main(self):
        print("=" * 65)
        print("Сценарий А v2: DA (primary) + YOLO + GT monitoring")
        print("=" * 65)
        print(f"DA: {'✅' if DA_AVAILABLE else '❌ ОБЯЗАТЕЛЕН!'}")
        print(f"YOLO: {'✅' if YOLO_AVAILABLE else '⚠  только DA'}")
        print(f"scipy: {'✅' if SCIPY_AVAILABLE else '⚠  Spearman недоступен'}")
        print()

        # --- Загрузка моделей ---
        if not self.da_module.load():
            print("❌ Depth Anything обязателен для Сценария А!")
            return
        self.yolo_module.load()

        # --- Подключение ---
        import os
        sim_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sim_config')
        self.client = ProjectAirSimClient()
        self.client.connect()
        self.world = World(self.client, SCENE_CONFIG,
                           delay_after_load_sec=2, sim_config_path=sim_cfg)
        self.drone = Drone(self.client, self.world, "Drone1")

        cam = "FrontCamera" if "FrontCamera" in self.drone.sensors else "Chase"
        print(f"📷 Камера: {cam}\n")

        scene_t = self.drone.sensors[cam]["scene_camera"]
        depth_t = self.drone.sensors[cam].get("depth_camera")

        self.image_display.add_image("RGB",   subwin_idx=0)
        self.image_display.add_image("DA",    subwin_idx=1)
        self.client.subscribe(scene_t, lambda _, r: self.image_display.receive(r, "RGB"))
        self.client.subscribe(scene_t, self.on_rgb)

        # GT depth подписка — только если доступна (для Spearman)
        if depth_t and SCIPY_AVAILABLE:
            self.client.subscribe(depth_t, self.on_depth)
            print("📡 GT depth → Spearman мониторинг (не используется для управления)")

        self.image_display.start()

        # --- Взлёт ---
        self.drone.enable_api_control()
        self.drone.arm()
        print("✈️  Взлёт...")
        await self.drone.takeoff_async()
        #await self.drone.hover_async()
        await asyncio.sleep(2.0)
        await self.drone.move_by_velocity_body_frame_async(0, 0, -2.0, 6.0)
        await self.drone.hover_async()
        await asyncio.sleep(1.0)
        print("✅ Готов\n")

        # === МИССИЯ ===
        print("🧭 ТЕСТ: Полёт вперёд на 60м для поиска препятствий...")
        await self.drone.move_by_velocity_body_frame_async(
            v_forward=FORWARD_SPEED_MS,
            v_right=0,
            v_down=0,
            duration=30.0  # 2.0 м/с * 30с = 60м
        )
        print("✅ Тест завершён, продолжаем миссию...")
        print(f"🚀 Миссия: {MISSION_DURATION_SEC} сек | DA-порог:{DA_OBSTACLE_FRAC:.0%}")
        mission_start = time.time()
        frame_idx     = 0

        try:
            while time.time() - mission_start < MISSION_DURATION_SEC:
                self.stats["cycles"] += 1
                t0 = time.time()

                # 1. Получение данных
                arr_rgb, arr_bgr = self._parse_rgb(self.rgb_raw)
                gt_depth = self._parse_depth_gt(self.depth_raw)  # Только для Spearman

                if arr_rgb is None:
                    await self.drone.move_by_velocity_body_frame_async(
                        FORWARD_SPEED_MS, 0, 0, 0.1)
                    await asyncio.sleep(0.05)
                    continue

                # 2. Depth Anything (PRIMARY — источник глубины)
                da_depth, da_ms = self.da_module.infer(arr_rgb)

                # 3. Анализ препятствий через DA
                analysis = self.da_module.analyze_sectors(da_depth)

                # 4. Occupancy Grid (обновляется через DA, не GT)
                if da_depth is not None:
                    self.da_module.update_occupancy_grid(self.occ_grid, da_depth)

                # 5. YOLO детекция (семантика + расстояние через DA)
                detections = []
                if arr_bgr is not None:
                    detections = self.yolo_module.detect(arr_bgr)
                    nt = analysis.get("near_threshold", 1.0)
                    for det in detections:
                        cl = YoloDetectModule.estimate_distance_from_da(
                            da_depth, det["bbox"], nt)
                        det["distance_da"] = cl
                        if cl and cl > 1.0:   # closeness > 1 → очень близко
                            self.stats["yolo_detections"] += 1

                # 6. Spearman мониторинг (GT — ТОЛЬКО здесь, не для управления)
                spearman = self._monitor_spearman(da_depth, gt_depth)

                # 7. Принятие решений (только на основе DA)
                cooldown_ok = (time.time() - self.last_avoid_time) >= AVOIDANCE_COOLDOWN_SEC

                if analysis["obstacle"] and cooldown_ok and not self.avoiding:
                    self.stats["avoidances"] += 1
                    self.avoiding = True
                    sc = analysis["sector_scores"]
                    print(f"🚨 DA: center={sc.get('center',0):.2f} | "
                          f"YOLO: {len(detections)} | "
                          f"Sp={spearman:.3f if spearman else 'N/A'} | "
                          f"DA inf={da_ms:.0f}мс")
                    await self._avoid(analysis)
                    self.last_avoid_time = time.time()
                    self.avoiding = False
                elif not analysis["obstacle"]:
                    await self.drone.move_by_velocity_body_frame_async(
                        FORWARD_SPEED_MS, 0, 0, 0.3)

                # 8. Сохранение debug кадра
                if self.stats["cycles"] % OG_SAVE_INTERVAL == 0:
                    frame_idx += 1
                    dbg = self._build_debug_frame(arr_bgr, da_depth, detections, analysis)
                    if dbg is not None:
                        cv2.imwrite(str(OUTPUT_DIR / f"frame_{frame_idx:04d}.jpg"), dbg,
                                    [cv2.IMWRITE_JPEG_QUALITY, 85])

                # Периодический лог
                if self.stats["cycles"] % 100 == 0:
                    elapsed = time.time() - mission_start
                    sp_avg = (np.mean(self.stats["spearman_samples"][-20:])
                              if len(self.stats["spearman_samples"]) >= 5 else None)
                    print(f"📊 t={elapsed:.0f}с | "
                          f"Цикл={self.stats['cycles']} | "
                          f"Уклон={self.stats['avoidances']} | "
                          f"YOLO={self.stats['yolo_detections']} | "
                          f"Sp={f'{sp_avg:.3f}' if sp_avg else 'N/A'} | "
                          f"DA={da_ms:.0f}мс")

                await asyncio.sleep(max(0, 0.05 - (time.time() - t0)))

        except Exception as e:
            self.log.error(f"Ошибка: {e}", exc_info=True)

        finally:
            self._print_summary()
            self._save_log()

            print("\n🛬 Посадка...")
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
            print("✅ Отключено")

    def _print_summary(self):
        sp = self.stats["spearman_samples"]
        print(f"\n{'='*55}")
        print("ИТОГ МИССИИ")
        print(f"{'='*55}")
        print(f"  Циклов:          {self.stats['cycles']}")
        print(f"  Уклонений (DA):  {self.stats['avoidances']}")
        print(f"  YOLO близко:     {self.stats['yolo_detections']}")
        if sp:
            print(f"  Spearman avg:    {np.mean(sp):.4f} ± {np.std(sp):.4f}")
            print(f"  Spearman min:    {np.min(sp):.4f}")
        if self.da_module.inf_times:
            print(f"  DA инференс avg: {np.mean(self.da_module.inf_times):.1f} мс")

    def _save_log(self):
        sp = self.stats["spearman_samples"]
        da = self.da_module.inf_times
        report = {
            "timestamp":  datetime.now().isoformat(),
            "scene":      SCENE_CONFIG,
            "architecture_note": (
                "DA V2 = PRIMARY depth source (AVOID subsystem: obstacle extraction). "
                "GT depth = Spearman monitoring only, not used for decisions. "
                "YOLO11n = semantic object detection (DETECT subsystem). "
                "DeepSORT tracking = future work."
            ),
            "models": {
                "depth_anything": "depth_anything_v2_vits.pth" if DA_AVAILABLE else None,
                "yolo": YOLO_MODEL if YOLO_AVAILABLE else None,
            },
            "params": {
                "da_roi": {"y_top": DA_ROI_Y_TOP, "y_bottom": DA_ROI_Y_BOTTOM,
                           "x_left": DA_ROI_X_LEFT, "x_right": DA_ROI_X_RIGHT},
                "da_near_percentile":  DA_NEAR_PERCENTILE,
                "da_obstacle_frac":    DA_OBSTACLE_FRAC,
                "forward_speed_ms":    FORWARD_SPEED_MS,
                "avoidance_speed_ms":  AVOIDANCE_SPEED_MS,
                "cooldown_sec":        AVOIDANCE_COOLDOWN_SEC,
            },
            "results": {
                "total_cycles":     self.stats["cycles"],
                "total_avoidances": self.stats["avoidances"],
                "yolo_close_count": self.stats["yolo_detections"],
                "spearman_monitoring": {
                    "mean": float(np.mean(sp)) if sp else None,
                    "std":  float(np.std(sp))  if sp else None,
                    "min":  float(np.min(sp))  if sp else None,
                    "max":  float(np.max(sp))  if sp else None,
                    "n":    len(sp),
                    "note": "GT depth used only here, not for flight decisions",
                },
                "da_performance": {
                    "avg_ms": float(np.mean(da)) if da else None,
                    "max_ms": float(np.max(da))  if da else None,
                },
            },
            "avoidance_events": self.stats["events"],
        }
        path = OUTPUT_DIR / "mission_log.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"📄 Лог: {path}")


if __name__ == "__main__":
    asyncio.run(ScenarioA_v2().main())