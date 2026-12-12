"""
ProjectExoplanet
Локальный конвейер поиска транзитных сигналов в данных TESS.

Режим: BLS + TLS для каждой звезды.
Вход: target_stars_with_data.csv с колонкой TIC_ID.
Выход: results/project_exoplanet_results.csv
"""
from astropy.io import fits
from pathlib import Path
import warnings

import lightkurve as lk
import numpy as np
import pandas as pd
import astropy.units as u

from transitleastsquares import transitleastsquares as tls_constructor


# -------------------- НАСТРОЙКИ --------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "target_stars_with_data.csv"
OUTPUT_DIR = BASE_DIR / "results"
TEST_TIC_ID = 150428135

LOCAL_FITS = (
    BASE_DIR
    / "data"
    / "tess2018206045859-s0001-0000000150428135-0120-s_lc.fits"
)

MAX_TARGETS = 100

MIN_PERIOD = 0.5
MAX_PERIOD = 10.0

# Окно сглаживания в точках. Должно быть нечётным.
FLATTEN_WINDOW = 301

# Допуск для сравнения периодов BLS и TLS: 1%.
PERIOD_AGREEMENT_TOLERANCE = 0.01

warnings.filterwarnings("default")


# -------------------- ПОДГОТОВКА ДАННЫХ --------------------

def prepare_lightcurve(raw_lc):
    """
    Очищает и нормализует одну кривую блеска.

    Важно: каждая кривая обрабатывается отдельно,
    чтобы не сглаживать через границы разных секторов.
    """
    lc = raw_lc.remove_nans()

    if len(lc) < 30:
        return None

    # Мягкое удаление выбросов: не используем слишком
    # агрессивное отсечение, чтобы не потерять транзиты.
    lc = lc.remove_outliers(sigma=7)

    if len(lc) < 30:
        return None

    lc = lc.normalize()

    # Подбираем нечётное окно, не превышающее половины
    # длины кривой.
    window = min(FLATTEN_WINDOW, (len(lc) // 2) * 2 - 1)

    if window >= 5:
        lc = lc.flatten(
            window_length=window,
            break_tolerance=5
        )

    lc = lc.remove_nans()

    time = np.asarray(lc.time.value, dtype=float)
    flux = np.asarray(lc.flux.value, dtype=float)

    try:
        flux_err = np.asarray(lc.flux_err.value, dtype=float)
    except (AttributeError, TypeError):
        flux_err = np.full(len(time), np.nan)

    # Удаляем некорректные точки.
    valid = (
        np.isfinite(time)
        & np.isfinite(flux)
        & (flux > 0)
    )

    time = time[valid]
    flux = flux[valid]
    flux_err = flux_err[valid]

    if len(time) < 30:
        return None

    # Если ошибок измерения нет, используем оценку разброса
    # потока как временную замену.
    valid_errors = np.isfinite(flux_err) & (flux_err > 0)

    if valid_errors.sum() == 0:
        scatter = 1.4826 * np.nanmedian(
            np.abs(flux - np.nanmedian(flux))
        )
        if not np.isfinite(scatter) or scatter <= 0:
            scatter = 1e-4

        flux_err = np.full(len(flux), scatter)
    else:
        fallback_error = np.nanmedian(flux_err[valid_errors])
        flux_err[~valid_errors] = fallback_error

    return time, flux, flux_err


def load_star_data(tic_id):
        # Если это тестовая звезда и локальный FITS существует,
    # используем его вместо повторной загрузки через Lightkurve.
    if int(tic_id) == TEST_TIC_ID:
        if not LOCAL_FITS.exists():
            raise FileNotFoundError(
                f"Не найден локальный FITS-файл: {LOCAL_FITS}"
            )

        with fits.open(LOCAL_FITS) as hdul:
            data = hdul["LIGHTCURVE"].data

            time = np.asarray(data["TIME"], dtype=float)
            flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
            flux_err = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=float)
            quality = np.asarray(data["QUALITY"], dtype=int)

        # Оставляем только корректные измерения.
        valid = (
            np.isfinite(time)
            & np.isfinite(flux)
            & np.isfinite(flux_err)
            & (flux > 0)
            & (flux_err > 0)
            & (quality == 0)
        )

        time = time[valid]
        flux = flux[valid]
        flux_err = flux_err[valid]

        # Сортируем измерения по времени.
        order = np.argsort(time)
        time = time[order]
        flux = flux[order]
        flux_err = flux_err[order]

        # Передаём данные существующей функции подготовки.
        raw_lc = lk.LightCurve(
            time=time * u.day,
            flux=flux,
            flux_err=flux_err
        )

        prepared = prepare_lightcurve(raw_lc)

        if prepared is None:
            return None, 0

        print(f"  Использован локальный FITS: {LOCAL_FITS.name}")
        print(f"  Точек после подготовки: {len(prepared[0])}")

        return prepared, 1


# -------------------- ПОИСК BLS --------------------

def run_bls(time, flux, flux_err):
    """Запускает Box Least Squares."""

    lc = lk.LightCurve(
        time=time * u.day,
        flux=flux,
        flux_err=flux_err
    )

    periodogram = lc.to_periodogram(
        method="bls",
        minimum_period=MIN_PERIOD,
        maximum_period=MAX_PERIOD,
        frequency_factor=500
    )

    return {
        "bls_period": float(
            periodogram.period_at_max_power.value
        ),
        "bls_power": float(
            np.asarray(periodogram.max_power.value)
        )
    }


# -------------------- ПОИСК TLS --------------------

def run_tls(time, flux, flux_err):
    """Запускает Transit Least Squares."""

    model = tls_constructor(
        time,
        flux,
        flux_err,
        verbose=False
    )

    result = model.power(
        period_min=MIN_PERIOD,
        period_max=MAX_PERIOD,
        n_transits_min=2,
        show_progress_bar=False,
        verbose=False
    )

    return {
        "tls_period": float(result.period),
        "tls_sde": float(result.SDE),
        "tls_t0": float(result.T0),
        "tls_duration": float(result.duration),
        "tls_depth": float(result.depth),
        "tls_transit_count": int(result.transit_count)
    }


# -------------------- АНАЛИЗ ОДНОЙ ЗВЕЗДЫ --------------------

def analyze_star(tic_id):
    """Запускает оба алгоритма для одной звезды."""

    print(f"  TIC {tic_id}: загрузка данных...")

    try:
        data, n_curves = load_star_data(tic_id)

        if data is None:
            return {
                "tic_id": tic_id,
                "status": "NO_USABLE_DATA",
                "n_curves": n_curves
            }

        time, flux, flux_err = data

        result = {
            "tic_id": tic_id,
            "status": "ANALYZED",
            "n_curves": n_curves,
            "n_points": len(time),
            "time_span_days": float(time.max() - time.min())
        }

        # BLS и TLS обрабатываются независимо:
        # ошибка одного метода не отменяет запуск второго.
        try:
            result.update(run_bls(time, flux, flux_err))
        except Exception as error:
            result["bls_error"] = str(error)

        try:
            result.update(run_tls(time, flux, flux_err))
        except Exception as error:
            result["tls_error"] = str(error)

        # Сравниваем периоды, только если оба метода
        # успешно вернули результат.
        if "bls_period" in result and "tls_period" in result:
            p_bls = result["bls_period"]
            p_tls = result["tls_period"]

            relative_difference = (
                abs(p_bls - p_tls) / ((p_bls + p_tls) / 2)
            )

            result["period_difference"] = relative_difference
            result["periods_agree"] = (
                relative_difference <= PERIOD_AGREEMENT_TOLERANCE
            )
        else:
            result["periods_agree"] = False

        return result

    except Exception as error:
        return {
            "tic_id": tic_id,
            "status": "ERROR",
            "error_message": str(error)
        }

def run_single_target(tic_id):
    """Тестовый запуск конвейера для одной звезды."""

    print("=" * 60)
    print("ProjectExoplanet — BLS + TLS")
    print(f"Тестовая цель: TIC {tic_id}")
    print(f"Диапазон периодов: {MIN_PERIOD}–{MAX_PERIOD} дней")
    print("=" * 60)

    result = analyze_star(tic_id)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "project_exoplanet_results.csv"

    pd.DataFrame([result]).to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("ТЕСТ ЗАВЕРШЁН")
    print(f"Статус: {result.get('status')}")

    if "bls_period" in result:
        print(f"BLS period: {result['bls_period']:.6f} дней")

    if "tls_period" in result:
        print(f"TLS period: {result['tls_period']:.6f} дней")
        print(f"TLS SDE: {result['tls_sde']:.3f}")

    if "bls_error" in result:
        print(f"Ошибка BLS: {result['bls_error']}")

    if "tls_error" in result:
        print(f"Ошибка TLS: {result['tls_error']}")

    print(f"Результаты сохранены: {output_file}")
    print("=" * 60)

    return result
# -------------------- МАССОВЫЙ ЗАПУСК --------------------

def run_pipeline(csv_file=INPUT_CSV):
    """Обрабатывает первые 100 TIC ID из входного CSV."""

    if not csv_file.exists():
        raise FileNotFoundError(
            f"Не найден файл со списком целей: {csv_file}"
        )

    targets = pd.read_csv(csv_file)

    if "TIC_ID" not in targets.columns:
        raise ValueError(
            "В CSV должна присутствовать колонка TIC_ID."
        )

    targets = targets.dropna(subset=["TIC_ID"]).copy()
    targets["TIC_ID"] = targets["TIC_ID"].astype("int64")
    targets = targets.drop_duplicates(subset=["TIC_ID"])
    targets = targets.head(MAX_TARGETS)

    total = len(targets)

    if total == 0:
        raise ValueError("В CSV нет корректных TIC_ID.")

    print("=" * 60)
    print("ProjectExoplanet — BLS + TLS")
    print(f"Количество звёзд: {total}")
    print(f"Диапазон периодов: {MIN_PERIOD}–{MAX_PERIOD} дней")
    print("=" * 60)

    results = []

    for index, row in enumerate(
        targets.itertuples(index=False),
        start=1
    ):
        tic_id = int(row.TIC_ID)

        print(f"\n[{index}/{total}] Анализ TIC {tic_id}")

        result = analyze_star(tic_id)
        results.append(result)

        if result.get("periods_agree"):
            print("  BLS и TLS нашли близкие периоды.")
        elif result.get("status") == "ANALYZED":
            print("  Анализ завершён; периоды требуют сравнения.")
        else:
            print(f"  Статус: {result.get('status')}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    output_file = OUTPUT_DIR / "project_exoplanet_results.csv"

    results_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print(f"Всего целей: {total}")
    print(
        "Успешно проанализировано:",
        int((results_df["status"] == "ANALYZED").sum())
    )
    print(
        "Нет пригодных данных:",
        int((results_df["status"] == "NO_USABLE_DATA").sum())
    )
    print(
        "Ошибки:",
        int((results_df["status"] == "ERROR").sum())
    )
    print(
        "Совпадение периодов BLS и TLS:",
        int(results_df.get(
            "periods_agree",
            pd.Series(dtype=bool)
        ).fillna(False).sum())
    )
    print(f"Результаты: {output_file}")
    print("=" * 60)

    return results_df


if __name__ == "__main__":
    try:
        run_single_target(TEST_TIC_ID)
    except Exception as error:
        print(f"\nОшибка запуска: {error}")