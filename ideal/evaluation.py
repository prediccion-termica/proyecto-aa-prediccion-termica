"""Evaluación de predicciones existentes; no ajusta ni ejecuta modelos.

El error con signo es predicción menos medición: sesgo positivo = sobreestimación.
Los ejemplos y las pruebas son sintéticos; este módulo no abre datasets por su cuenta.
"""

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


METRICS = ("n", "mae", "rmse", "bias", "abs_p90", "max_abs")


def _vector(values):
    """Acepta también series pandas con nulos de tipo nullable."""
    if isinstance(values, (pd.Series, pd.Index)):
        result = values.to_numpy(dtype=float, na_value=np.nan)
    else:
        result = np.asarray(values, dtype=float)
    if result.ndim != 1:
        raise ValueError("Se necesitan vectores de una dimensión.")
    return result


def _error_metrics(error):
    n = len(error)
    if not n:
        return {"n": 0, **{name: float("nan") for name in METRICS[1:]}}
    absolute = np.abs(error)
    return {
        "n": n,
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        # Interpolación lineal: posición 0,9·(n−1) en los errores ordenados.
        "abs_p90": float(np.quantile(absolute, 0.9, method="linear")),
        "max_abs": float(np.max(absolute)),
    }


def metrics(y_true, y_pred) -> dict:
    """Métricas de pares finitos; n_discarded cuenta NaN e infinitos excluidos.

    Los vectores se emparejan por posición, sin alinear sus índices. Sin pares
    válidos, n=0 y las métricas de error son NaN (no un error cero).
    """
    true, pred = _vector(y_true), _vector(y_pred)
    if true.shape != pred.shape:
        raise ValueError("Mediciones y predicciones deben tener igual longitud.")
    valid = np.isfinite(true) & np.isfinite(pred)
    return {**_error_metrics(pred[valid] - true[valid]),
            "n_discarded": int((~valid).sum())}


def _columns(df, true_col, pred_cols, extra=()):
    if isinstance(pred_cols, str):
        raise ValueError("pred_cols debe ser una lista de nombres.")
    predictors = list(pred_cols)
    if not predictors or len(set(predictors)) != len(predictors):
        raise ValueError("Se necesita al menos un predictor, sin nombres repetidos.")
    if not df.columns.is_unique:
        raise ValueError("El DataFrame contiene columnas duplicadas.")
    missing = set([true_col, *predictors, *extra]) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    return predictors


def _common_values(df, true_col, predictors):
    values = df[[true_col, *predictors]].to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values).all(axis=1)
    return values[valid], valid


def metrics_by(df, true_col, pred_cols: list[str], by: list[str] | None = None) -> pd.DataFrame:
    """Una fila por grupo y predictor, usando los mismos pares finitos.

    n_discarded es el número de filas del grupo excluidas por un valor no finito
    en la medición o en CUALQUIER predictor. Incluye grupos con clave nula y
    grupos sin pares válidos; no inventa combinaciones categóricas ausentes.
    """
    if isinstance(by, str):
        raise ValueError("by debe ser una lista de nombres.")
    by = list(by or [])
    predictors = _columns(df, true_col, pred_cols, by)
    reserved = {"predictor", "n_discarded", *METRICS}
    if len(set(by)) != len(by) or reserved.intersection(by):
        raise ValueError("Las columnas de grupo deben ser únicas y no reservadas.")
    groups = (df.groupby(by[0] if len(by) == 1 else by, dropna=False,
                         observed=True, sort=False) if by else [((), df)])
    rows = []
    for key, group in groups:
        keys = (key,) if len(by) == 1 else key
        labels = dict(zip(by, keys))
        values, valid = _common_values(group, true_col, predictors)
        for j, predictor in enumerate(predictors, start=1):
            rows.append({**labels, "predictor": predictor,
                         **_error_metrics(values[:, j] - values[:, 0]),
                         "n_discarded": int((~valid).sum())})
    result = pd.DataFrame(rows, columns=[*by, "predictor", *METRICS, "n_discarded"])
    result.attrs["group_columns"] = by
    return result


def bootstrap_by_home(df, true_col, pred_cols, home_col="homeid", n_boot=1000,
                      seed=0, metric="mae") -> pd.DataFrame:
    """IC percentil del 95 % mediante bootstrap pareado de viviendas completas.

    Cada réplica sortea H viviendas con reemplazo y con igual probabilidad, donde
    H es el número de viviendas con pares comunes finitos. Se conserva cada bloque
    completo, incluidas sus repeticiones. La métrica sigue ponderando FILAS dentro
    de la muestra; no es la media de las métricas individuales por vivienda.

    kind='predictor' identifica estimaciones y kind='diff' diferencias a−b,
    orientadas según pred_cols y calculadas dentro de la MISMA réplica. Las filas
    incluyen predictor_a, predictor_b, metric, n, n_discarded y n_homes. Con una
    única vivienda el intervalo es degenerado y no mide variación entre viviendas.
    """
    predictors = _columns(df, true_col, pred_cols, [home_col])
    if metric not in METRICS:
        raise ValueError(f"Métrica desconocida: {metric}")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot debe ser un entero positivo.")
    values, valid = _common_values(df, true_col, predictors)
    homes = df.loc[valid, home_col]
    if homes.isna().any():
        raise ValueError("Cada fila evaluable debe identificar su vivienda.")
    if not len(values):
        raise ValueError("No hay pares comunes finitos para el bootstrap.")
    codes, unique_homes = pd.factorize(homes, sort=False)
    n_homes = len(unique_homes)
    sizes = np.bincount(codes, minlength=n_homes)
    error = values[:, 1:] - values[:, :1]
    estimate = np.array([_error_metrics(error[:, j])[metric]
                         for j in range(len(predictors))], dtype=float)

    # Para las medias bastan sumas por vivienda: memoria O(H·P + B·P), sin
    # copiar todas las filas ni construir una matriz de B remuestreos completos.
    totals = np.zeros((n_homes, len(predictors)))
    if metric in ("mae", "rmse", "bias"):
        contributions = {"mae": np.abs, "rmse": np.square, "bias": np.asarray}[metric](error)
        np.add.at(totals, codes, contributions)
    elif metric in ("abs_p90", "max_abs"):
        order = np.argsort(np.abs(error), axis=0)
        ordered_error = np.take_along_axis(np.abs(error), order, axis=0)
        ordered_codes = codes[order]

    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, len(predictors)))
    for b in range(n_boot):
        drawn = rng.integers(0, n_homes, size=n_homes)
        multiplicity = np.bincount(drawn, minlength=n_homes)
        count = int(multiplicity @ sizes)
        if metric == "n":
            samples[b] = count
        elif metric in ("mae", "rmse", "bias"):
            samples[b] = multiplicity @ totals / count
            if metric == "rmse":
                samples[b] = np.sqrt(samples[b])
        else:
            # Estadísticos de orden del bloque repetido sin expandir sus filas.
            # La búsqueda usa índices desde cero, también cuando hay pesos cero.
            for j in range(len(predictors)):
                cumulative = np.cumsum(multiplicity[ordered_codes[:, j]])
                position = count - 1 if metric == "max_abs" else 0.9 * (count - 1)
                low, high = int(np.floor(position)), int(np.ceil(position))
                a = ordered_error[np.searchsorted(cumulative, low, side="right"), j]
                z = ordered_error[np.searchsorted(cumulative, high, side="right"), j]
                samples[b, j] = a + (z - a) * (position - low)

    common = {"metric": metric, "n": len(values), "n_discarded": int((~valid).sum()),
              "n_homes": n_homes}
    rows = []

    def append_result(kind, label, a, b, point, distribution):
        low, high = np.quantile(distribution, [0.025, 0.975], method="linear")
        rows.append({"predictor": label, "kind": kind, "predictor_a": a,
                     "predictor_b": b, "estimate": float(point),
                     "ci_low": float(low), "ci_high": float(high), **common})

    for j, predictor in enumerate(predictors):
        append_result("predictor", predictor, predictor, None, estimate[j], samples[:, j])
    for a, b in combinations(range(len(predictors)), 2):
        append_result("diff", f"{predictors[a]} - {predictors[b]}", predictors[a], predictors[b],
                      estimate[a] - estimate[b], samples[:, a] - samples[:, b])
    return pd.DataFrame(rows)


def skill(mae_model, mae_reference) -> float:
    """1 − MAE_modelo / MAE_referencia; referencia cero produce NaN (indefinido)."""
    model, reference = float(mae_model), float(mae_reference)
    if not np.isfinite([model, reference]).all() or model < 0 or reference < 0:
        raise ValueError("Los MAE deben ser finitos y no negativos.")
    return float(1 - model / reference) if reference else float("nan")


@dataclass
class ExperimentRecord:
    """Procedencia y resultados de una evaluación, sin ejecutar el experimento."""

    experiment_id: str
    question: str
    hypothesis: str
    dataset: str
    split: str
    predictors: list[str]
    parameters: dict
    git_commit: str
    created_utc: str
    metrics: list[dict]
    notes: str = ""


def _json_value(value):
    """JSON estándar: los resultados indefinidos se registran como null."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_record(record, directory, *, allow_test=False) -> Path:
    """Guarda JSON legible sin sobrescribir; test exige allow_test=True explícito.

    El nombre usa created_utc (ISO 8601 con zona UTC) e id saneado; las colisiones
    añaden un contador. Los NaN/inf de las métricas se guardan como null.
    """
    if not isinstance(record, ExperimentRecord):
        raise TypeError("Se necesita un ExperimentRecord.")
    if record.split not in ("validation", "test"):
        raise ValueError("split debe ser validation o test.")
    if record.split == "test" and allow_test is not True:
        raise PermissionError("Guardar test exige allow_test=True explícito.")
    created = datetime.fromisoformat(record.created_utc.replace("Z", "+00:00"))
    if created.tzinfo is None or created.utcoffset() != timedelta(0):
        raise ValueError("created_utc debe indicar explícitamente la zona UTC.")
    identifier = re.sub(r"[^A-Za-z0-9_-]+", "_", record.experiment_id).strip("_")
    if not identifier:
        raise ValueError("experiment_id debe contener letras o números.")
    payload = json.dumps(_json_value(asdict(record)), ensure_ascii=False,
                         indent=2, allow_nan=False) + "\n"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{created:%Y%m%dT%H%M%S%fZ}_{identifier}"
    suffix = 0
    while True:
        path = directory / f"{stem}{'_' + str(suffix) if suffix else ''}.json"
        try:
            # El modo x impide sobrescribir incluso si otro proceso guarda a la vez.
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload)
            return path
        except FileExistsError:
            suffix += 1


def load_records(directory) -> pd.DataFrame:
    """Una fila por registro JSON, conservando parámetros y métricas anidados."""
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            record = ExperimentRecord(**json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Registro inválido: {path.name}") from exc
        rows.append(asdict(record))
    return pd.DataFrame(rows, columns=[field.name for field in fields(ExperimentRecord)])


def comparison_figure(metrics_long: pd.DataFrame, path, metric="mae", title=""):
    """Barras y, si existen, IC; acepta metrics_by o bootstrap_by_home.

    Los errores térmicos se rotulan en °C por defecto; para otra magnitud se usa
    metrics_long.attrs['unit']. Las diferencias del bootstrap no se mezclan con
    las barras de predictores. No abre ventanas ni altera el backend global.
    """
    if metric not in METRICS:
        raise ValueError(f"Métrica desconocida: {metric}")
    frame = metrics_long.copy()
    if "kind" in frame:
        frame = frame.loc[frame["kind"] == "predictor"]
    if "metric" in frame:
        frame = frame.loc[frame["metric"] == metric]
    value_col = metric if metric in frame else "estimate"
    if "predictor" not in frame or value_col not in frame or frame.empty:
        raise ValueError("Faltan predictores o resultados para la figura.")
    if ("ci_low" in frame) != ("ci_high" in frame):
        raise ValueError("Se necesitan ambos extremos del intervalo.")

    # Importación diferida: calcular métricas no carga matplotlib en memoria.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    reserved = {*METRICS, "predictor", "n_discarded", "estimate", "ci_low", "ci_high",
                "kind", "predictor_a", "predictor_b", "metric", "n_homes"}
    group_cols = metrics_long.attrs.get("group_columns",
                                        [col for col in frame if col not in reserved])
    labels = [str(row["predictor"]) + ("\n" + ", ".join(
        f"{col}={row[col]}" for col in group_cols) if group_cols else "")
        for _, row in frame.iterrows()]
    figure = Figure(figsize=(max(6, min(16, len(frame) * 1.1)), 4.5), facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    x = np.arange(len(frame))
    ax.bar(x, frame[value_col].to_numpy(dtype=float, na_value=np.nan), color="#3274A1")
    if "ci_low" in frame:
        low = frame["ci_low"].to_numpy(dtype=float, na_value=np.nan)
        high = frame["ci_high"].to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(low) & np.isfinite(high)
        if (low[valid] > high[valid]).any():
            raise ValueError("Un intervalo tiene sus límites invertidos.")
        # El IC percentil no tiene por qué contener la estimación puntual.
        ax.errorbar(x[valid], (low[valid] + high[valid]) / 2,
                    yerr=(high[valid] - low[valid]) / 2,
                    fmt="none", ecolor="#222222", capsize=4, label="IC del 95 %")
        if valid.any():
            ax.legend()
    names = {"n": "Número de pares", "mae": "MAE", "rmse": "RMSE", "bias": "Sesgo",
             "abs_p90": "Percentil 90 del error absoluto", "max_abs": "Máximo error absoluto"}
    unit = "pares" if metric == "n" else metrics_long.attrs.get("unit", "°C")
    ax.set_ylabel(f"{names[metric]} ({unit})")
    ax.set_xlabel("Predictor y grupo" if group_cols else "Predictor")
    ax.set_xticks(x, labels, rotation=25 if len(labels) > 3 else 0, ha="center")
    ax.set_title(title or "Comparación de predicciones")
    ax.set_facecolor("white")
    ax.axhline(0, color="#555555", linewidth=0.6)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white", dpi=150)
    return path


def export_comparison(metrics_long, path_csv, path_md):
    """Exporta las mismas columnas a CSV y Markdown sin depender de tabulate."""
    path_csv, path_md = Path(path_csv), Path(path_md)
    if path_csv.resolve() == path_md.resolve():
        raise ValueError("CSV y Markdown necesitan rutas distintas.")

    def cell(value):
        return str(value).replace("\\", "\\\\").replace("|", "\\|").replace(
            "\r\n", "<br>").replace("\n", "<br>").replace("\r", "<br>")

    header = "| " + " | ".join(cell(col) for col in metrics_long.columns) + " |"
    separator = "| " + " | ".join("---" for _ in metrics_long.columns) + " |"
    body = ["| " + " | ".join(cell(value) for value in row) + " |"
            for row in metrics_long.itertuples(index=False, name=None)]
    for path in (path_csv, path_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    metrics_long.to_csv(path_csv, index=False, encoding="utf-8")
    path_md.write_text("\n".join([header, separator, *body]) + "\n", encoding="utf-8")