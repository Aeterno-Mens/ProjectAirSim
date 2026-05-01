# check_world_api.py
from projectairsim import World

print("=" * 60)
print("📋 Доступные методы World")
print("=" * 60)

methods = [m for m in dir(World) if not m.startswith('_')]
for m in sorted(methods):
    print(f"   - {m}")

print(f"\nВсего методов: {len(methods)}")

# Проверка сигнатуры конструктора
import inspect
print("\n📄 Сигнатура конструктора:")
print(inspect.signature(World.__init__))