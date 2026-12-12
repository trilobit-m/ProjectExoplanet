
import requests
from pathlib import Path

filename = "tess2018206045859-s0001-0000000150428135-0120-s_lc.fits"

mast_uri = f"mast:TESS/product/{filename}"
url = "https://mast.stsci.edu/api/v0.1/Download/file"

print("Подключаемся к MAST...", flush=True)

try:
    response = requests.get(
        url,
        params={"uri": mast_uri},
        stream=True,
        timeout=(15, 60)
    )

    print("HTTP:", response.status_code, flush=True)
    response.raise_for_status()

    output = Path("python/data") / filename
    output.parent.mkdir(parents=True, exist_ok=True)

    total = 0

    with output.open("wb") as file:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                file.write(chunk)
                total += len(chunk)
                print(f"Получено: {total / 1024:.1f} КБ", flush=True)

    print("Загрузка завершена!")
    print("Файл:", output)
    print("Размер:", total, "байт")

except requests.RequestException as error:
    print("Ошибка загрузки:", type(error).__name__, error, flush=True)



import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

print("\nИзвлекаем фотометрию...", flush=True)

with fits.open(output) as hdul:
    data = hdul["LIGHTCURVE"].data

    time = np.array(data["TIME"], dtype=float)
    flux = np.array(data["PDCSAP_FLUX"], dtype=float)
    flux_err = np.array(data["PDCSAP_FLUX_ERR"], dtype=float)
    quality = np.array(data["QUALITY"], dtype=int)

# Оставляем только корректные измерения
mask = (
    np.isfinite(time)
    & np.isfinite(flux)
    & np.isfinite(flux_err)
    & (flux > 0)
    & (flux_err > 0)
    & (quality == 0)
)

time = time[mask]
flux = flux[mask]
flux_err = flux_err[mask]

if len(time) == 0:
    raise RuntimeError("После фильтрации не осталось данных")

# Нормализация потока
median_flux = np.median(flux)
normalized_flux = flux / median_flux

print("Всего точек после фильтрации:", len(time))
print("Медианный поток:", median_flux)
print("Диапазон нормализованного потока:",
      normalized_flux.min(), normalized_flux.max())

# Строим график
plt.figure(figsize=(12, 5))
plt.scatter(time, normalized_flux, s=2)
plt.xlabel("Время (BJD - 2457000)")
plt.ylabel("Нормализованный поток")
plt.title("TIC 150428135 — TESS Sector 1")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("python/lightcurve_test.png", dpi=150)
plt.show()

print("График сохранён: python/lightcurve_test.png")
