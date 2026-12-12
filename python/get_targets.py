import json
from pathlib import Path

import pandas as pd
import requests

# Настройки
LIMIT = 100
PAGE_SIZE = 100

URL = "https://mast.stsci.edu/api/v0/invoke"
OUTPUT = Path(__file__).parent / "target_stars_with_data.csv"

# Запрос к TESS Input Catalog
payload = {
    "service": "Mast.Catalogs.Filtered.Tic.Rows",
    "format": "json",
    "params": {
        "columns": "ID,Tmag",
        "filters": [
            {
                "paramName": "Tmag",
                "values": [
                    {"min": 8, "max": 12}
                ]
            }
        ]
    },
    "pagesize": PAGE_SIZE,
    "page": 1
}

print("Подключаемся к TIC Catalog...", flush=True)

try:
    response = requests.post(
        URL,
        data={"request": json.dumps(payload)},
        timeout=(15, 90)
    )

    response.raise_for_status()
    result = response.json()

except requests.Timeout:
    raise RuntimeError("MAST не ответил за 90 секунд.")

except requests.RequestException as error:
    raise RuntimeError(f"Ошибка соединения: {error}")

if result.get("status") != "COMPLETE":
    raise RuntimeError(
        f"Ошибка MAST: {result.get('msg', result.get('status'))}"
    )

rows = result.get("data", [])

if not rows:
    raise RuntimeError("Каталог не вернул ни одной записи.")

tic_ids = []

for row in rows:
    tic_id = row.get("ID")

    if tic_id is not None:
        tic_ids.append(int(tic_id))

    if len(tic_ids) >= LIMIT:
        break

if not tic_ids:
    raise RuntimeError("Не удалось получить TIC ID.")

df = pd.DataFrame({"TIC_ID": tic_ids})

df.to_csv(OUTPUT, index=False)

print("\nУспешно!")
print(f"Получено TIC ID: {len(df)}")
print(f"Файл: {OUTPUT}")
print("\nПервые 10 целей:")
print(df.head(10).to_string(index=False))
