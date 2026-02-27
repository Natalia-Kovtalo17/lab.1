import requests
import numpy as np
import matplotlib.pyplot as plt

# запит до Open-Elevation API
url = "https://api.open-elevation.com/api/v1/lookup?locations=48.164214,24.536044|48.164983,24.534836|48.165605,24.534068|48.166228,24.532915|48.166777,24.531927|48.167326,24.530884|48.167011,24.530061|48.166053,24.528039|48.166655,24.526064|48.166497,24.523574|48.166128,24.520214|48.165416,24.517170|48.164546,24.514640|48.163412,24.512980|48.162331,24.511715|48.162015,24.509462|48.162147,24.506932|48.161751,24.504244|48.161197,24.501793|48.160580,24.500537|48.160250,24.500106"
response = requests.get(url)
data = response.json()
results = data["results"]
n = len(results)
print("Кількість вузлів:", n)
print("\nТабуляція вузлів:")
print("№ | Latitude | Longitude | Elevation (m)")
for i, point in enumerate(results):
 print(f"{i:2d} | {point['latitude']:.6f} | "
 f"{point['longitude']:.6f} | "
 f"{point['elevation']:.2f}")
 #обчислення кумулятивної відстані
 def haversine(lat1, lon1, lat2, lon2):
         R = 6371000
         phi1, phi2 = np.radians(lat1), np.radians(lat2)
         dphi = np.radians(lat2 - lat1)
         dlambda = np.radians(lon2 - lon1)
         a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
         return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
coords = [(p["latitude"], p["longitude"]) for p in results]
elevations = [p["elevation"] for p in results]
distances = [0]
for i in range(1, n):
        d = haversine(*coords[i - 1], *coords[i])
        distances.append(distances[-1] + d)
print("\nТабуляція (відстань, висота):")
print("№ | Distance (m) | Elevation (m)")
for i in range(n):
        print(f"{i:2d} | {distances[i]:10.2f} | {elevations[i]: 8.2f}")
#графік
plt.plot(distances, elevations)
plt.title("Профіль висот: Заросляк - Говерла")
plt.show()
from scipy.interpolate import CubicSpline

# функція сплайна
cs = CubicSpline(distances, elevations)

# сітка точок для плавності
x_smooth = np.linspace(min(distances), max(distances), 500)
y_smooth = cs(x_smooth)

print("\nКоефіцієнти ci кубічного сплайна (перші 5):")
print(cs.c[1, :5])

# 4. Візуалізація
plt.figure(figsize=(10, 5))
plt.plot(distances, elevations, 'ro', label='Вихідні вузли') # Точки
plt.plot(x_smooth, y_smooth, 'b-', label='Кубічний сплайн') # Плавна лінія
plt.title("Інтерполяція профілю Говерли сплайнами")
plt.xlabel("Відстань (м)")
plt.ylabel("Висота (м)")
plt.legend()
plt.grid(True)
plt.show()

x = np.array(distances)
y = np.array(elevations)
h = np.diff(x)

size = n - 2
alpha = np.zeros(size)
beta = np.zeros(size)
gamma = np.zeros(size)
delta = np.zeros(size)

for i in range(size):
    idx = i + 1
    if i > 0:
        alpha[i] = h[idx - 1]
    beta[i] = 2 * (h[idx - 1] + h[idx])
    if i < size - 1:
        gamma[i] = h[idx]

    delta[i] = 3 * ((y[idx + 1] - y[idx]) / h[idx] - (y[idx] - y[idx - 1]) / h[idx - 1])

# 7.метод прогонки
def solve_tridiagonal(a, b, c, d):
    n_sys = len(d)
    c_star = np.zeros(n_sys)
    d_star = np.zeros(n_sys)
    res = np.zeros(n_sys)

    # прямий хід
    c_star[0] = c[0] / b[0]
    d_star[0] = d[0] / b[0]
    for i in range(1, n_sys):
        m = 1.0 / (b[i] - a[i] * c_star[i - 1])
        c_star[i] = c[i] * m
        d_star[i] = (d[i] - a[i] * d_star[i - 1]) * m

    # зворотний хід
    res[-1] = d_star[-1]
    for i in range(n_sys - 2, -1, -1):
        res[i] = d_star[i] - c_star[i] * res[i + 1]
    return res

# розв'язок системи для знаходження c
c_internal = solve_tridiagonal(alpha, beta, gamma, delta)

# обчислення всіх c
c = np.zeros(n)
c[1:-1] = c_internal

print("\n--- Коефіцієнти c_i (кривизна сплайна) ---")
for i, val in enumerate(c):
    print(f"c[{i}] = {val:10.6f}")

# обчислення коефіцієнтів a,b,d
num_intervals = n - 1

a = np.zeros(num_intervals)
b = np.zeros(num_intervals)
d = np.zeros(num_intervals)

for i in range(num_intervals):
    a[i] = y[i]
    # розрахунок b_i та d_i
    h_i = h[i]
    d[i] = (c[i + 1] - c[i]) / (3 * h_i)
    b[i] = (y[i + 1] - y[i]) / h_i - (h_i / 3) * (c[i + 1] + 2 * c[i])
print("\n--- Таблиця коефіцієнтів кубічного сплайна ---")
print(f"{'№':<3} | {'a_i (h)':<10} | {'b_i':<10} | {'c_i':<10} | {'d_i':<12}")
print("-" * 55)

for i in range(num_intervals):
    print(f"{i:<3} | {a[i]:10.2f} | {b[i]:10.5f} | {c[i]:10.5f} | {d[i]:12.8f}")
print(f"\nc[{num_intervals}] (останній вузол) = {c[-1]:.5f}")

# 10, 12. обчислення значення сплайна
def get_spline_value(x_val, x_nodes, a, b, c, d):
    # в який інтервал потрапляє x_val
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x_val <= x_nodes[i + 1]:
            dx = x_val - x_nodes[i]
            return a[i] + b[i] * dx + c[i] * (dx ** 2) + d[i] * (dx ** 3)
    return None

# беремо різну кількість вузлів (10, 15, 20)
node_counts = [10, 15, 20]
plt.figure(figsize=(12, 8))

for count in node_counts:
    indices = np.linspace(0, len(distances) - 1, count, dtype=int)
    x_sub = [distances[i] for i in indices]
    y_sub = [elevations[i] for i in indices]

    from scipy.interpolate import CubicSpline

    sp = CubicSpline(x_sub, y_sub)

    x_fine = np.linspace(min(distances), max(distances), 300)
    y_fine = sp(x_fine)

    plt.plot(x_fine, y_fine, label=f'Сплайн ({count} вузлів)')

# Оригінальні точки (еталон)
plt.scatter(distances, elevations, color='black', s=20, label='Оригінальні GPS дані')

plt.title("Порівняння апроксимації при різній кількості вузлів")
plt.xlabel("Відстань (м)")
plt.ylabel("Висота (м)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

#характеристики маршруту
print("Загальна довжина маршруту (м):", distances[-1])
total_ascent = sum(max(elevations[i]-elevations[i-1],0) for i in range(1,n))
print("Сумарний набір висоти (м):", total_ascent)
total_descent = sum(max(elevations[i-1]-elevations[i],0) for i in range(1,n))
print("Сумарний спуск (м):", total_descent)

#аналіз градієнту
grad_full = np.gradient(y_fine, x_fine) * 100
print("Максимальний підйом (%):", np.max(grad_full))
print("Максимальний спуск (%):", np.min(grad_full))
print("Середній градієнт (%):", np.mean(np.abs(grad_full)))

#механічна енергія підйому
mass = 80
g = 9.81
energy = mass * g * total_ascent

print("Механічна робота (Дж):", energy)
print("Механічна робота (кДж):", energy/1000)