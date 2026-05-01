#!/usr/bin/env python3
"""
Сценарий А: Реактивное уклонение с ВИЗУАЛИЗАЦИЕЙ
"""
import asyncio
import time
import os
import numpy as np
import cv2
from projectairsim import ProjectAirSimClient, World, Drone
from projectairsim.image_utils import ImageDisplay
from projectairsim.utils import projectairsim_log

class ScenarioA_Visual:
    def __init__(self):
        self.client = None
        self.world = None
        self.drone = None
        self.obstacle_threshold = 3.0
        self.depth_data_raw = None
        self.rgb_data_raw = None
        self.obstacle_count = 0
        self.cycle_count = 0
        self.depth_received_count = 0
        
        self.image_display = ImageDisplay()
        self.log = projectairsim_log()

    def on_depth_image(self, _, msg):
        self.depth_received_count += 1
        self.depth_data_raw = msg

    def on_rgb_image(self, _, msg):
        self.rgb_data_raw = msg

    def parse_depth_array(self, msg):
        if msg is None: 
            return None
            
        try:
            raw_bytes = None
            w, h = 640, 480
            
            if isinstance(msg, dict):
                for k in ['image_data', 'data', 'buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw_bytes = msg[k]
                        w = msg.get('width', w)
                        h = msg.get('height', h)
                        break
            elif isinstance(msg, (bytes, bytearray)):
                raw_bytes = msg
            
            if not raw_bytes: 
                return None
            
            total_bytes = len(raw_bytes)
            total_pixels = w * h
            bytes_per_pixel = total_bytes / total_pixels
            
            # Определяем формат
            if bytes_per_pixel == 4:
                arr = np.frombuffer(raw_bytes, dtype=np.float32)
                depth_arr = arr.reshape(h, w)
            elif bytes_per_pixel == 2:
                arr = np.frombuffer(raw_bytes, dtype=np.uint16)
                # Конвертируем мм в метры (стандарт для многих depth камер)
                depth_arr = (arr.astype(np.float32) / 1000.0).reshape(h, w)
            else:
                # Fallback: пробуем как float32 с авто-reshape
                arr = np.frombuffer(raw_bytes, dtype=np.float32)
                side = int(np.sqrt(len(arr)))
                if side * side == len(arr):
                    depth_arr = arr.reshape(side, side)
                    # Resize до ожидаемого размера
                    depth_arr = cv2.resize(depth_arr, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    return None
            
            return depth_arr
            
        except Exception as e:
            self.log.error(f"Parse depth error: {e}")
            return None

    def parse_rgb_array(self, msg):
        if msg is None: 
            return None
        try:
            raw_bytes = None
            w, h = 640, 480
            
            if isinstance(msg, dict):
                for k in ['image_data', 'data', 'buffer']:
                    if k in msg and isinstance(msg[k], (bytes, bytearray)):
                        raw_bytes = msg[k]
                        w = msg.get('width', w)
                        h = msg.get('height', h)
                        break
            elif isinstance(msg, (bytes, bytearray)):
                raw_bytes = msg
            
            if not raw_bytes: 
                return None
                
            arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(h, w, 3)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            self.log.error(f"Parse RGB error: {e}")
            return None

    async def main(self):
        print("=" * 60)
        print(" Сценарий А: Уклонение")
        print("=" * 60)
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        sim_config_path = os.path.join(script_dir, 'sim_config')
        
        self.client = ProjectAirSimClient()
        self.client.connect()
        print("✅ Подключение успешно")
        
        self.world = World(self.client, "scene_basic_drone_a.jsonc", 
                          delay_after_load_sec=2, sim_config_path=sim_config_path)
        print("✅ Мир создан")
        
        self.drone = Drone(self.client, self.world, "Drone1")
        print("✅ Дрон создан")
        
        print(f"\n🔍 Сенсоры: {list(self.drone.sensors.keys())}")
        
        cam_name = "FrontCamera" if "FrontCamera" in self.drone.sensors else "Chase"
        print(f"📷 Используется {cam_name}")
        
        # Настройка камер
        rgb_win = "RGB_Front"
        self.image_display.add_image(rgb_win, subwin_idx=0)
        scene_sensor = self.drone.sensors[cam_name]["scene_camera"]
        self.client.subscribe(scene_sensor, lambda _, rgb: self.image_display.receive(rgb, rgb_win))
        self.client.subscribe(scene_sensor, self.on_rgb_image)
        
        depth_win = "Depth_Front"
        self.image_display.add_image(depth_win, subwin_idx=1)
        depth_sensor = self.drone.sensors[cam_name]["depth_camera"]
        self.client.subscribe(depth_sensor, lambda _, depth: self.image_display.receive(depth, depth_win))
        self.client.subscribe(depth_sensor, self.on_depth_image)
        
        self.image_display.start()
        print("🖼️ Окна открыты")

        # Полет
        self.drone.enable_api_control()
        self.drone.arm()
        
        print("\n✈️ Взлет...")
        await self.drone.takeoff_async()
        await self.drone.move_by_velocity_async(v_north=0.0, v_east=0.0, v_down=-1.0, duration=5.0)
        print("✅ Высота набрана")
        
        forward_speed = 2.0
        if cam_name == "Chase":
            forward_speed = -2.0

        print(f"\n🚀 Миссия (скорость: {forward_speed} м/с, порог: {self.obstacle_threshold}м)")
        start_time = time.time()
        
        # Переменные для хранения текущей команды
        current_command_task = None
        last_command_time = 0
        command_duration = 0
        
        try:
            while time.time() - start_time < 60:
                self.cycle_count += 1
                loop_start = time.time()

                # 1. Обработка глубины (быстро)
                min_dist = 50.0
                depth_arr = self.parse_depth_array(self.depth_data_raw)
                
                obstacle_detected = False
                if depth_arr is not None:
                    h, w = depth_arr.shape
                    # Центральная зона (чуть уже, чтобы не ловить края пропеллеров)
                    y1, y2 = int(h * 0.35), int(h * 0.65)
                    x1, x2 = int(w * 0.35), int(w * 0.65)
                    region = depth_arr[y1:y2, x1:x2]
                    valid = region[(region > 0.1) & (region < 50.0)]
                    
                    if len(valid) > 0:
                        min_dist = float(np.min(valid))
                        if min_dist < self.obstacle_threshold:
                            obstacle_detected = True

                # 2. Логика принятия решений (НЕ БЛОКИРУЮЩАЯ)
                now = time.time()
                
                # Если препятствие обнаружено ИЛИ предыдущая команда еще выполняется меньше нужного времени
                if obstacle_detected:
                    self.obstacle_count += 1
                    if self.cycle_count % 10 == 0: # Печатаем реже, чтобы не спамить
                        print(f"🚨 ПРЕПЯТСТВИЕ: {min_dist:.2f}м! Уклонение вправо")
                    
                    # Отправляем команду уклонения только если новая ситуация
                    # Или просто постоянно обновляем команду "лететь вправо", пока препятствие близко
                    await self.drone.move_by_velocity_async(
                        v_north=0.0, 
                        v_east=1.5, 
                        v_down=0.0, # Явно держим высоту!
                        duration=0.5 # Короткий импульс, который мы будем продлевать в следующем цикле
                    )
                    # Не делаем await здесь долго! Команда отправлена.
                    
                else:
                    # Препятствий нет - летим вперед
                    await self.drone.move_by_velocity_async(
                        v_north=forward_speed, 
                        v_east=0.0, 
                        v_down=0.0, # Явно держим высоту!
                        duration=0.5
                    )

                # 3. Поддержание частоты цикла (10-20 Гц)
                # Даем дрону время выполнить маленький кусочек команды и получить новые данные
                elapsed = time.time() - loop_start
                sleep_time = max(0.05, 0.1 - elapsed) 
                await asyncio.sleep(sleep_time)

            print(f"\n📊 Итоги: Циклов={self.cycle_count}, Препятствий={self.obstacle_count}")
            
            # Остановка двигателей перед посадкой (сброс скорости)
            await self.drone.move_by_velocity_async(0, 0, 0, 0.1)
            await asyncio.sleep(0.2)

            print("\n🛬 Посадка...")
            land_task = await self.drone.land_async()
            await land_task
            print("✅ Посадка завершена")
            
        except Exception as e:
            self.log.error(f"Error: {e}", exc_info=True)
            # Аварийная остановка
            try:
                await self.drone.move_by_velocity_async(0, 0, 0, 0.1)
            except: pass
        finally:
            self.image_display.stop()
            try:
                self.drone.disarm()
                self.drone.disable_api_control()
            except:
                pass
            await asyncio.sleep(0.5)
            self.client.disconnect()
            print("✅ Отключено")

if __name__ == "__main__":
    asyncio.run(ScenarioA_Visual().main())