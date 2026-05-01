#!/usr/bin/env python3
"""
01_simulator_inspector.py
Анализ доступных команд, топиков и форматов данных в ProjectAirSim
Результат: simulator_inspection_report.json
"""
import asyncio
import json
from datetime import datetime
from pathlib import Path
from projectairsim import ProjectAirSimClient, World, Drone

class SimulatorInspector:
    def __init__(self, scene_config="scene_basic_drone.jsonc", 
                 sim_config_path="sim_config"):
        self.client = None
        self.world = None
        self.drone = None
        self.scene_config = scene_config
        self.sim_config_path = sim_config_path
        
    async def connect(self):
        """Подключение к симулятору"""
        print("🔌 Подключение к ProjectAirSim...")
        self.client = ProjectAirSimClient()
        self.client.connect()
        print("✅ Клиент подключен")
        
        print("🌍 Загрузка сцены...")
        self.world = World(
            self.client, 
            self.scene_config, 
            delay_after_load_sec=2,
            sim_config_path=self.sim_config_path
        )
        print("✅ Сцена загружена")
        
        print("🚁 Инициализация дрона...")
        self.drone = Drone(self.client, self.world, "Drone1")
        print("✅ Дрон инициализирован")
        
    def inspect_client(self):
        """Анализ клиента: методы и свойства"""
        report = {"methods": [], "properties": []}
        
        for attr in dir(self.client):
            if not attr.startswith('_'):
                obj = getattr(self.client, attr)
                if callable(obj):
                    report["methods"].append({
                        "name": attr,
                        "async": asyncio.iscoroutinefunction(obj)
                    })
                else:
                    report["properties"].append(attr)
        
        # Pub/Sub возможности
        if hasattr(self.client, 'topics'):
            report["pub_sub"] = {
                "topics": list(self.client.topics.keys())[:20],  # Первые 20
                "topic_count": len(self.client.topics)
            }
        
        return report
    
    def inspect_drone(self):
        """Анализ дрона: сенсоры и команды"""
        report = {
            "sensors": {},
            "commands": [],
            "state_available": False
        }
        
        # Сенсоры
        for sensor_name, streams in self.drone.sensors.items():
            report["sensors"][sensor_name] = {
                "streams": list(streams.keys()),
                "stream_count": len(streams)
            }
        
        # Команды дрона
        for attr in dir(self.drone):
            if not attr.startswith('_') and callable(getattr(self.drone, attr)):
                if 'async' in attr.lower() or 'command' in attr.lower():
                    report["commands"].append({
                        "name": attr,
                        "async": asyncio.iscoroutinefunction(getattr(self.drone, attr))
                    })
        
        # Проверка состояния
        try:
            state = self.drone.get_state()
            report["state_available"] = True
            report["state_fields"] = [f for f in dir(state) if not f.startswith('_')][:15]
        except:
            report["state_available"] = False
        
        return report
    
    def inspect_data_formats(self):
        """Описание ожидаемых форматов данных"""
        return {
            "rgb_image": {
                "type": "bytes",
                "dtype": "uint8",
                "shape": "(height, width, 3)",
                "color_order": "RGB",
                "conversion": "np.frombuffer(..., dtype=np.uint8).reshape(h, w, 3)"
            },
            "depth_planar": {
                "type": "bytes",
                "dtype": "float32",
                "shape": "(height, width)",
                "units": "meters",
                "conversion": "np.frombuffer(..., dtype=np.float32).reshape(h, w)",
                "note": "Значения в метрах, 0 = невалидно"
            },
            "depth_perspective": {
                "type": "bytes",
                "dtype": "float32",
                "shape": "(height, width)",
                "units": "meters",
                "note": "Перспективная проекция глубины"
            }
        }
    
    def generate_recommendations(self):
        """Рекомендации по интеграции на основе обнаруженных компонентов"""
        notes = []
        
        # Проверка FrontCamera
        if "FrontCamera" in self.drone.sensors:
            notes.append("✅ FrontCamera доступна — использовать для детекции препятствий")
            if "depth_camera" in self.drone.sensors["FrontCamera"]:
                notes.append("✅ Depth stream доступен — Ground Truth для валидации Depth Anything")
        else:
            notes.append("⚠️  FrontCamera не найдена — проверить конфиг дрона")
        
        # Проверка DownCamera (для Сценария Д)
        if "DownCamera" in self.drone.sensors:
            notes.append("✅ DownCamera доступна — использовать для Сценария Д (посадка)")
        
        # Команды управления
        notes.append("💡 Команды движения: move_by_velocity_async(v_north, v_east, v_down, duration)")
        notes.append("💡 Все async команды возвращают Task — использовать await для синхронизации")
        
        # Производительность
        notes.append("⚡ Целевая частота цикла: ≥10 Гц для Сценария А (раздел 3.4.1)")
        notes.append("⚡ Разрешение камеры: 640×480 @ 30 FPS (раздел 3.1.1)")
        
        return notes
    
    async def generate_report(self, output_file="simulator_inspection_report.json"):
        """Генерация и сохранение полного отчета"""
        print("\n🔍 Запуск инспекции...")
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "scene_config": self.scene_config,
            "client": self.inspect_client(),
            "drone": self.inspect_drone(),
            "data_formats": self.inspect_data_formats(),
            "recommendations": self.generate_recommendations()
        }
        
        # Сохранение в JSON
        output_path = Path(output_file)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"\n📄 Отчет сохранен: {output_path.absolute()}")
        
        # Краткий вывод в консоль
        print("\n" + "="*60)
        print("📊 КРАТКИЙ ОТЧЕТ")
        print("="*60)
        print(f"Сцена: {report['scene_config']}")
        print(f"Доступные сенсоры: {list(report['drone']['sensors'].keys())}")
        print(f"Команды дрона: {len(report['drone']['commands'])} доступно")
        print(f"\n💡 Рекомендации:")
        for note in report['recommendations'][:5]:
            print(f"   {note}")
        
        return report
    
    async def cleanup(self):
        """Корректное отключение"""
        if self.drone:
            try:
                self.drone.disarm()
                self.drone.disable_api_control()
            except: pass
        if self.client:
            await asyncio.sleep(0.5)
            self.client.disconnect()
        print("\n🔌 Отключено")

async def main():
    inspector = SimulatorInspector()
    
    try:
        await inspector.connect()
        await inspector.generate_report()
    except Exception as e:
        print(f"❌ Ошибка инспекции: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await inspector.cleanup()

if __name__ == "__main__":
    asyncio.run(main())