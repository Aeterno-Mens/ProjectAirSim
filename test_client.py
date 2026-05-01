#!/usr/bin/env python3
"""
Тест подключения к ProjectAirSim (v4 - с правильными путями)
"""
import asyncio
import os
import sys
from projectairsim import ProjectAirSimClient, World, Drone

async def main():
    print("=" * 60)
    print(" Тест подключения к ProjectAirSim")
    print("=" * 60)
    
    # Определяем правильный путь к sim_config
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Вариант 1: Если скрипт в корне проекта
    sim_config_path = os.path.join(script_dir, 'client', 'python', 'example_user_scripts', 'sim_config')
    
    # Вариант 2: Если скрипт в example_user_scripts
    if not os.path.exists(sim_config_path):
        sim_config_path = os.path.join(script_dir, 'sim_config')
    
    print(f"📁 Путь к sim_config: {sim_config_path}")
    print(f"📁 Существует: {os.path.exists(sim_config_path)}")
    
    try:
        # 1. Создание клиента
        client = ProjectAirSimClient()
        client.connect()
        print("✅ Подключение успешно")
        
        # 2. Создание мира (с полным путём)
        print("\n🌍 Создание мира...")
        world = World(
            client, 
            "scene_basic_drone.jsonc", 
            delay_after_load_sec=2,
            sim_config_path=sim_config_path  # ← Ключевое исправление
        )
        print("✅ Мир создан")
        
        # 3. Создание дрона
        drone = Drone(client, world, "Drone1")
        print("✅ Дрон создан")
        
        # 4. Проверка сенсоров
        print("\n📡 Доступные сенсоры:")
        for sensor_name, sensor_data in drone.sensors.items():
            print(f"   - {sensor_name}: {list(sensor_data.keys())[:3]}...")
        
        # 5. Подготовка к полёту
        drone.enable_api_control()
        drone.arm()
        print("\n🔋 Дрон готов к полёту")
        
        print("\n✅ Тест подключения завершен успешно!")
        
        # Отключение
        drone.disarm()
        drone.disable_api_control()
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        client.disconnect()
        print("\n🔌 Клиент отключен")

if __name__ == "__main__":
    asyncio.run(main())