"""
Experimentos finales (Entrega 3). Un único punto de entrada, en este orden:

    python -I experimentos/ejecutar.py entrenar      # muestras, ridge y MLP de los dos grupos (≈ 30–40 min)
    python -I experimentos/ejecutar.py validacion    # todas las filas de las 50 viviendas de validación
    python -I experimentos/ejecutar.py madrid        # transferencia a Madrid (descarga los datos la 1.ª vez)
    python -I experimentos/ejecutar.py prueba --confirmo   # UNA sola vez, con los modelos ya congelados
    python -I experimentos/ejecutar.py informe       # figuras, tablas y cifras para el artículo

Reglas que el propio código hace cumplir:
- Los modelos solo se ajustan en `entrenar`, con las viviendas de entrenamiento (ajuste y parada).
- `validacion` y `madrid` solo evalúan. Ninguna decisión se toma con sus resultados.
- `prueba` exige `--confirmo`, comprueba que los modelos no han cambiado desde la validación (huella SHA-256)
  y se niega a repetirse: la evaluación final se hace una sola vez.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # ejecución como script: la raíz del repositorio en la ruta de importación
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from experimentos import configuracion as C  # noqa: E402
from experimentos import datos, evaluacion, modelos  # noqa: E402

MODELOS = C.RESULTADOS / "modelos.joblib"
REGISTRO = C.RESULTADOS / "entrenamiento.json"
CONGELADO = C.RESULTADOS / "congelado.json"


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def semillas_mlp() -> list[int]:
    return [C.SEMILLA] + [C.SEMILLA + 1 + k for k in range(C.SEMILLAS_EXTRA)]


# ------------------------------------------------------------------------------------------------ entrenar
def entrenar() -> dict:
    t0 = time.time()
    muestras = datos.preparar_muestras()
    C.RESULTADOS.mkdir(parents=True, exist_ok=True)
    ajustados, registro = {}, {"grupos": {}}
    for grupo, m in muestras.items():
        aj, par = m[m.conjunto == "ajuste"], m[m.conjunto == "parada"]
        reg = {"filas_ajuste": len(aj), "filas_parada": len(par), "viviendas_ajuste": int(aj.id_home.nunique()),
               "viviendas_parada": int(par.id_home.nunique()), "estancias_ajuste": int(aj.id_room.nunique()),
               "modelos": {}}
        for nombre, tipo, base, variables in C.MODELOS[grupo]:
            if tipo == "referencia":
                continue
            X, r, b = datos.matrices(aj, base, variables)
            Xp, rp, _ = datos.matrices(par, base, variables)
            t1 = time.time()
            if tipo == "ridge":
                mod, alfa, mae_alfas = modelos.ajustar_ridge(X, r, Xp, rp)
                ajustados[(grupo, nombre, C.SEMILLA)] = mod
                reg["modelos"][nombre] = {"tipo": tipo, "base": base, "variables": variables, "alfa": alfa,
                                          "mae_parada_por_alfa": mae_alfas, **_diagnostico(mod, X, r, Xp, rp),
                                          "segundos": round(time.time() - t1, 1)}
                continue
            redes = {}
            for s in semillas_mlp():
                mod, hist = modelos.ajustar_mlp(X, r, Xp, rp, semilla=s)
                ajustados[(grupo, nombre, s)] = mod
                guardada = [h for h in hist if h["guardada"]][-1]
                redes[str(s)] = {"epocas": len(hist), "epoca_guardada": guardada["epoca"],
                                 "tasa_final": hist[-1]["tasa"], **_diagnostico(mod, X, r, Xp, rp), "historial": hist}
            reg["modelos"][nombre] = {"tipo": tipo, "base": base, "variables": variables,
                                      "parametros": modelos.parametros(ajustados[(grupo, nombre, C.SEMILLA)]),
                                      "redes": redes, "segundos": round(time.time() - t1, 1)}
            of = redes[str(C.SEMILLA)]
            print(f"  {grupo}/{nombre}: época {of['epoca_guardada']} de {of['epocas']}, "
                  f"MAE parada {of['mae_parada']:.4f} K, sesgo en ajuste {of['sesgo_ajuste']:+.4f} K", flush=True)
        registro["grupos"][grupo] = reg
    joblib.dump(ajustados, MODELOS)
    registro.update({
        "creado": time.strftime("%Y-%m-%d %H:%M:%S"), "semilla": C.SEMILLA, "semillas_mlp": semillas_mlp(),
        "horizonte": C.HORIZONTE, "viviendas": datos.viviendas() | {"prueba": "no se lee al entrenar"},
        "configuracion_mlp": {"capas": C.CAPAS_OCULTAS, "activacion": C.ACTIVACION, "alfa_l2": C.ALFA_L2,
                              "lote": C.TAMANO_LOTE, "tasa": C.TASA_APRENDIZAJE, "epocas_max": C.EPOCAS_MAX,
                              "paciencia": C.PACIENCIA, "reducir_tras": C.REDUCIR_TRAS, "factor": C.FACTOR_TASA,
                              "tasa_minima": C.TASA_MINIMA, "mejora_minima": C.MEJORA_MINIMA},
        "sha256_modelos": _sha256(MODELOS), "segundos": round(time.time() - t0, 1),
        "versiones": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                      "scikit-learn": sklearn.__version__},
    })
    REGISTRO.write_text(json.dumps(registro, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Modelos guardados ({len(ajustados)}); {registro['segundos']} s")
    return registro


def _diagnostico(mod, X, r, Xp, rp) -> dict:
    """MAE de ajuste y de parada y sesgo medio en ajuste (≈ 0 si la optimización ha llegado al mínimo)."""
    pa, pp = mod.predict(X), mod.predict(Xp)
    return {"mae_ajuste": float(np.mean(np.abs(pa - r))), "mae_parada": float(np.mean(np.abs(pp - rp))),
            "sesgo_ajuste": float(np.mean(pa - r)), "sesgo_parada": float(np.mean(pp - rp))}


# ------------------------------------------------------------------------------------------------ evaluar
def predicciones(ajustados: dict, grupo: str, d: pd.DataFrame):
    """Genera (modelo, semilla, ŷ) para todos los modelos del grupo sobre las filas `d`."""
    for nombre, tipo, base, variables in C.MODELOS[grupo]:
        b = d[base].to_numpy(float)
        if tipo == "referencia":
            yield nombre, C.SEMILLA, b
            continue
        X = d[variables].to_numpy(float)
        for (g, n, s), mod in ajustados.items():
            if g == grupo and n == nombre:
                yield nombre, s, modelos.corregir(mod, X, b)


def evaluar_viviendas(ajustados: dict, conjunto: str, homes: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métricas por vivienda y modelo con TODAS las filas admitidas (sin submuestrear), y por episodio."""
    pv, pe = [], []
    for i, h in enumerate(homes, 1):
        d = datos.leer_vivienda(h)
        for grupo in C.POBLACIONES:
            a = datos.admitidas(d, grupo)
            if a.empty:
                continue
            y = a[C.OBJETIVO].to_numpy(float)
            ep = datos.episodio(a) if grupo == "fisica" else None
            for nombre, s, pred in predicciones(ajustados, grupo, a):
                pv.append({"conjunto": conjunto, "subconjunto": "todo", "grupo": grupo, "id_home": h, "modelo": nombre,
                           "semilla": s, **evaluacion.metricas(y, pred)})
                if ep is not None and s == C.SEMILLA:
                    for e in C.EPISODIOS:
                        k = ep == e
                        if k.any():
                            pe.append({"conjunto": conjunto, "episodio": e, "id_home": h, "modelo": nombre, "semilla": s,
                                       "n": int(k.sum()), "mae": float(np.mean(np.abs(pred[k] - y[k])))})
        print(f"  {conjunto}: {i}/{len(homes)} viviendas", end="\r", flush=True)
    print()
    return pd.DataFrame(pv), pd.DataFrame(pe)


def guardar(conjunto: str, pv: pd.DataFrame, pe: pd.DataFrame | None = None) -> None:
    pv.to_csv(C.RESULTADOS / f"{conjunto}_por_vivienda.csv", index=False)
    res, dif = evaluacion.resumir(pv), evaluacion.comparar(pv)
    res.to_csv(C.RESULTADOS / f"{conjunto}_resumen.csv", index=False)
    dif.to_csv(C.RESULTADOS / f"{conjunto}_comparaciones.csv", index=False)
    evaluacion.semillas(pv).to_csv(C.RESULTADOS / f"{conjunto}_semillas.csv", index=False)
    if pe is not None and len(pe):
        pe.to_csv(C.RESULTADOS / f"{conjunto}_episodios_por_vivienda.csv", index=False)
        evaluacion.resumir_episodios(pe).to_csv(C.RESULTADOS / f"{conjunto}_episodios.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res[["subconjunto", "grupo", "modelo", "viviendas", "filas", "mae", "mae_ic_bajo", "mae_ic_alto",
                   "rmse_por_fila", "sesgo_por_fila"]].round(4).to_string(index=False))
        print(dif[["subconjunto", "grupo", "a", "b", "viviendas", "dif_mae", "ic_bajo", "ic_alto", "gana_a",
                   "veredicto"]].round(4).to_string(index=False))


def cargar_modelos() -> dict:
    if not MODELOS.exists():
        sys.exit("No hay modelos: ejecuta antes «entrenar».")
    return joblib.load(MODELOS)


def validacion() -> None:
    ajustados = cargar_modelos()
    pv, pe = evaluar_viviendas(ajustados, "validacion", datos.viviendas()["validacion"])
    guardar("validacion", pv, pe)
    reg = json.loads(REGISTRO.read_text(encoding="utf-8"))
    CONGELADO.write_text(json.dumps({"sha256_modelos": _sha256(MODELOS), "entrenado": reg["creado"],
                                     "validado": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), encoding="utf-8")


def prueba(confirmo: bool) -> None:
    if not confirmo:
        sys.exit("La prueba se evalúa una sola vez y con los modelos definitivos. Repite con --confirmo.")
    if not CONGELADO.exists():
        sys.exit("Antes hay que ejecutar «validacion»: congela los modelos.")
    if (C.RESULTADOS / "prueba_resumen.csv").exists():
        sys.exit("La prueba ya se evaluó (prueba_resumen.csv). No se repite.")
    congelado = json.loads(CONGELADO.read_text(encoding="utf-8"))
    if _sha256(MODELOS) != congelado["sha256_modelos"]:
        sys.exit("Los modelos han cambiado desde la validación: la prueba no se puede evaluar con ellos.")
    pv, pe = evaluar_viviendas(cargar_modelos(), "prueba", datos.viviendas()["prueba"])
    guardar("prueba", pv, pe)
    congelado["prueba"] = time.strftime("%Y-%m-%d %H:%M:%S")
    CONGELADO.write_text(json.dumps(congelado, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paso", choices=["entrenar", "validacion", "madrid", "prueba", "informe"])
    p.add_argument("--confirmo", action="store_true", help="necesario para evaluar la prueba (una sola vez)")
    p.add_argument("--exterior", type=Path, help="CSV propio con la temperatura exterior de Madrid (time, temperature_2m)")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows (cp1252) con -I
    C.RESULTADOS.mkdir(parents=True, exist_ok=True)
    if a.paso == "entrenar":
        entrenar()
    elif a.paso == "validacion":
        validacion()
    elif a.paso == "prueba":
        prueba(a.confirmo)
    elif a.paso == "madrid":
        from experimentos import madrid
        pv = madrid.evaluar(cargar_modelos(), exterior=a.exterior)
        guardar("madrid", pv)
    elif a.paso == "informe":
        from experimentos import informe
        informe.generar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
