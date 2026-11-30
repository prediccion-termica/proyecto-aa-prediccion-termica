"""
Comparación suplementaria: Gradient Boosting con árboles en el grupo común, SOLO en validación.

No forma parte del protocolo principal ni lo modifica: no reentrena ni toca los modelos de `ejecutar.py`, no abre las
viviendas de prueba y no se usa para elegir nada. Responde a una sola pregunta: con las mismas 12 entradas, las mismas
filas de ajuste y el mismo objetivo incremental que el MLP principal, ¿qué error obtiene un modelo de árboles
potenciados (gradient boosting)?

Qué aprende. El modelo predice el incremento r = T(t+1 h) − T(t) y la temperatura se reconstruye como
ŷ = persistencia + r̂, igual que el ridge y el MLP del grupo común. Parte de la media de r en la muestra de ajuste y añade
100 árboles de profundidad 2 en secuencia. Con pérdida cuadrática, cada árbol se ajusta al residuo que dejan los
anteriores (el gradiente negativo de la pérdida) y su corrección se suma multiplicada por la tasa 0,1. Cada árbol
tiene dos niveles de cortes (hasta tres umbrales y cuatro hojas), de modo que capta umbrales e interacciones de dos
variables.

Configuración fijada ANTES de ver ningún resultado (no hay búsqueda de hiperparámetros): `GradientBoostingRegressor`
de scikit-learn con 100 árboles, profundidad máxima 2, learning_rate = 0,1, pérdida cuadrática, sin submuestreo y
semilla del proyecto. Los árboles no necesitan estandarizar las entradas. Se ajusta solo con la muestra de AJUSTE del
grupo común (las 117 viviendas, la misma muestra que el ridge y el MLP); como el número de árboles es fijo, las viviendas
de parada no eligen nada y su MAE se guarda solo como diagnóstico.

Comparabilidad con los resultados archivados (`resultados/validacion_por_vivienda.csv`). Antes de escribir ninguna
tabla se exige, para el grupo común de validación, que coincidan exactamente: el conjunto de viviendas, el número de filas
de cada vivienda y el MAE de la persistencia de cada vivienda (tolerancia 1e-12). Si no coinciden, se detiene sin
publicar comparaciones, y el registro del intento se guarda aparte (`registro_rechazado.json`) sin
tocar el registro ni los CSV de una ejecución válida anterior. Los contrastes se hacen frente al ridge y al MLP oficial (semilla del proyecto) archivados, con el
mismo bootstrap emparejado por viviendas (`evaluacion.intervalo`).

Uso (desde la raíz del repositorio; los Parquet de desarrollo se leen donde estén, no se copian):

    python -I experimentos/gradient_boosting.py --datos <carpeta termico_v1>

Salidas: `resultados/gradient_boosting/` (por vivienda, resumen, comparaciones y registro) y la tabla del anexo
`entregas/entrega3_final/generado/tabla_gradient_boosting.tex`.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402

from experimentos import configuracion as C  # noqa: E402
from experimentos import datos, evaluacion  # noqa: E402

GRUPO = "comun"
NOMBRE = "gradient_boosting"
HIPERPARAMETROS = {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.1, "loss": "squared_error",
                   "subsample": 1.0, "random_state": C.SEMILLA}
PARES = [(NOMBRE, "persistencia"), (NOMBRE, "ridge"), (NOMBRE, "mlp")]
TOLERANCIA = 1e-12


class ViviendaDePrueba(RuntimeError):
    """Se intentó leer una vivienda de prueba."""


def proteger_prueba(prueba: list[int]) -> None:
    """Hace que cualquier lectura de una vivienda de prueba a través de `datos` falle."""
    prohibidas, leer = set(prueba), datos.leer_vivienda

    def leer_sin_prueba(home: int) -> pd.DataFrame:
        if home in prohibidas:
            raise ViviendaDePrueba(f"la vivienda {home} es de prueba: este script no la lee")
        return leer(home)

    datos.leer_vivienda = leer_sin_prueba


def ajustar(muestra: pd.DataFrame) -> tuple[GradientBoostingRegressor, dict]:
    """Ajusta con la muestra de ajuste del grupo común; devuelve el modelo y un diagnóstico (ajuste y parada)."""
    aj, par = muestra[muestra.conjunto == "ajuste"], muestra[muestra.conjunto == "parada"]
    X, r, _ = datos.matrices(aj, C.PERSISTENCIA, C.VAR_COMUN)
    Xp, rp, _ = datos.matrices(par, C.PERSISTENCIA, C.VAR_COMUN)
    t0 = time.time()
    modelo = GradientBoostingRegressor(**HIPERPARAMETROS).fit(X, r)
    pa, pp = modelo.predict(X), modelo.predict(Xp)
    return modelo, {"filas_ajuste": len(aj), "viviendas_ajuste": int(aj.id_home.nunique()), "filas_parada": len(par),
                    "viviendas_parada": int(par.id_home.nunique()), "segundos": round(time.time() - t0, 1),
                    "mae_ajuste": float(np.mean(np.abs(pa - r))), "mae_parada": float(np.mean(np.abs(pp - rp))),
                    "sesgo_ajuste": float(np.mean(pa - r)),
                    "importancias": dict(zip(C.VAR_COMUN, map(float, modelo.feature_importances_)))}


def huella_filas(a: pd.DataFrame) -> str:
    """SHA-256 de las claves (estancia, referencia) en el orden de `datos.admitidas`."""
    return hashlib.sha256(a[["id_room", "id_ref_utc"]].to_numpy(np.int64).tobytes()).hexdigest()


def evaluar_validacion(modelo, homes: list[int]) -> tuple[pd.DataFrame, dict]:
    """Métricas por vivienda (todas las filas admitidas) del boosting y de la persistencia, para el cotejo."""
    filas, huellas = [], {}
    for i, h in enumerate(homes, 1):
        a = datos.admitidas(datos.leer_vivienda(h), GRUPO)
        if a.empty:
            continue
        X, _, b = datos.matrices(a, C.PERSISTENCIA, C.VAR_COMUN)
        y = a[C.OBJETIVO].to_numpy(float)
        for nombre, pred in (("persistencia", b), (NOMBRE, b + modelo.predict(X))):
            filas.append({"conjunto": "validacion", "subconjunto": "todo", "grupo": GRUPO, "id_home": h,
                          "modelo": nombre, "semilla": C.SEMILLA, **evaluacion.metricas(y, pred)})
        huellas[str(h)] = huella_filas(a)
        print(f"  validacion: {i}/{len(homes)} viviendas", end="\r", flush=True)
    print()
    return pd.DataFrame(filas), huellas


def cotejar(propio: pd.DataFrame, archivado: pd.DataFrame) -> dict:
    """Compara la persistencia recalculada con la archivada: viviendas, filas y MAE por vivienda."""
    a = archivado[(archivado.conjunto == "validacion") & (archivado.subconjunto == "todo") & (archivado.grupo == GRUPO)
                  & (archivado.modelo == "persistencia")].set_index("id_home")
    p = propio[propio.modelo == "persistencia"].set_index("id_home")
    mismas = set(a.index) == set(p.index)
    comunes = sorted(set(a.index) & set(p.index))
    dif_n = (p.n.loc[comunes] != a.n.loc[comunes])
    dif_mae = (p.mae.loc[comunes] - a.mae.loc[comunes]).abs()
    return {"viviendas_archivadas": len(a), "viviendas_recalculadas": len(p), "mismas_viviendas": bool(mismas),
            "filas_archivadas": int(a.n.sum()), "filas_recalculadas": int(p.n.sum()),
            "viviendas_con_filas_distintas": [int(h) for h in dif_n[dif_n].index],
            "max_dif_mae_persistencia": float(dif_mae.max()) if len(dif_mae) else float("nan"),
            "compatible": bool(mismas and not dif_n.any() and (dif_mae <= TOLERANCIA).all())}


def tabla_tex(resumen: pd.DataFrame, comparaciones: pd.DataFrame) -> str:
    """Tabla del anexo: MAE macro con IC y contrastes emparejados del boosting (°C)."""
    from experimentos.informe import num  # mismo formato numérico que las demás tablas del artículo
    nombres = {"persistencia": "Persistencia", "ridge": "Ridge", "mlp": "MLP (semilla oficial)",
               NOMBRE: "Gradient Boosting"}
    r = resumen.set_index("modelo")
    filas = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Modelo & MAE [IC 95\,\%] & $\Delta$ GB $-$ modelo [IC 95\,\%] & Viv. GB mejor \\", r"\midrule"]
    c = comparaciones.set_index("b")
    for m in ("persistencia", "ridge", "mlp", NOMBRE):
        mae = f"{num(r.loc[m, 'mae'])} [{num(r.loc[m, 'mae_ic_bajo'])}; {num(r.loc[m, 'mae_ic_alto'])}]"
        if m in c.index:
            x = c.loc[m]
            marca = "$^{*}$" if x.ic_alto < 0 or x.ic_bajo > 0 else ""
            dif = f"{num(x.dif_mae, 4)}{marca} [{num(x.ic_bajo, 4)}; {num(x.ic_alto, 4)}]"
            gana = f"{int(x.gana_a)}/{int(x.viviendas)}"
        else:
            dif, gana = "--", "--"
        filas.append(f"{nombres[m]} & {mae} & {dif} & {gana} \\\\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(filas) + "\n"


def ejecutar(salida: Path, referencias: Path, tabla: Path | None) -> int:
    t0 = time.time()
    viv = datos.viviendas()
    assert not set(viv["validacion"]) & set(viv["prueba"]), "validación y prueba se solapan"
    proteger_prueba(viv["prueba"])
    archivado = pd.read_csv(referencias)

    print(f"Muestra de ajuste y parada (grupo {GRUPO}), datos en {C.DATASET}", flush=True)
    muestra = datos.preparar_muestras(viv)[GRUPO]
    modelo, diag = ajustar(muestra)
    print(f"  ajuste: {diag['filas_ajuste']} filas de {diag['viviendas_ajuste']} viviendas; "
          f"MAE del incremento en ajuste {diag['mae_ajuste']:.4f} °C, en parada {diag['mae_parada']:.4f} °C; {diag['segundos']} s", flush=True)

    pv, huellas = evaluar_validacion(modelo, viv["validacion"])
    cot = cotejar(pv, archivado)
    salida.mkdir(parents=True, exist_ok=True)
    registro = {"creado": time.strftime("%Y-%m-%d %H:%M:%S"), "pregunta": "comparación suplementaria en validación",
                "grupo": GRUPO, "entradas": C.VAR_COMUN, "objetivo": f"{C.OBJETIVO} − {C.PERSISTENCIA}",
                "horizonte_pasos": C.HORIZONTE, "hiperparametros": HIPERPARAMETROS, "entrenamiento": diag,
                "cotejo_persistencia": cot, "huella_claves_por_vivienda": huellas,
                "nivel_de_comprobacion": ("viviendas, filas por vivienda y MAE de persistencia por vivienda frente al "
                                          "CSV archivado; el CSV archivado no guarda claves de filas, así que la huella "
                                          "de claves solo queda registrada para comprobaciones futuras"),
                "prueba": "no se lee (las viviendas de prueba están bloqueadas en datos.leer_vivienda)",
                "versiones": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                              "scikit-learn": sklearn.__version__}}
    if not cot["compatible"]:
        registro["segundos"] = round(time.time() - t0, 1)
        (salida / "registro_rechazado.json").write_text(json.dumps(registro, indent=1, ensure_ascii=False), encoding="utf-8")
        print("Las filas no coinciden con las archivadas: no se publican comparaciones "
              "(detalle en registro_rechazado.json).")
        return 1

    gb = pv[pv.modelo == NOMBRE]
    ref = archivado[(archivado.conjunto == "validacion") & (archivado.grupo == GRUPO) & (archivado.semilla == C.SEMILLA)
                    & archivado.modelo.isin(["persistencia", "ridge", "mlp"])]
    todo = pd.concat([ref, gb], ignore_index=True)
    resumen = evaluacion.resumir(todo)
    comparaciones = evaluacion.comparar(todo, {GRUPO: PARES})
    gb.to_csv(salida / "validacion_por_vivienda.csv", index=False)
    resumen.to_csv(salida / "validacion_resumen.csv", index=False)
    comparaciones.to_csv(salida / "validacion_comparaciones.csv", index=False)
    registro["segundos"] = round(time.time() - t0, 1)
    (salida / "registro.json").write_text(json.dumps(registro, indent=1, ensure_ascii=False), encoding="utf-8")
    if tabla is not None:
        tabla.parent.mkdir(parents=True, exist_ok=True)
        tabla.write_text("% Generado por experimentos/gradient_boosting.py. No editar a mano.\n"
                         + tabla_tex(resumen, comparaciones), encoding="utf-8")
    with pd.option_context("display.width", 200):
        print(resumen[["modelo", "viviendas", "filas", "mae", "mae_ic_bajo", "mae_ic_alto"]].round(4).to_string(index=False))
        print(comparaciones[["a", "b", "dif_mae", "ic_bajo", "ic_alto", "gana_a", "veredicto"]].round(4).to_string(index=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", type=Path, help=f"carpeta termico_v1 con los home<id>.parquet (por defecto {C.DATASET})")
    p.add_argument("--salida", type=Path, default=C.RESULTADOS / NOMBRE)
    p.add_argument("--referencias", type=Path, default=C.RESULTADOS / "validacion_por_vivienda.csv",
                   help="resultados archivados de persistencia, ridge y MLP por vivienda")
    p.add_argument("--tabla", type=Path, default=C.GENERADO_TEX / "tabla_gradient_boosting.tex")
    p.add_argument("--sin-tabla", action="store_true", help="no escribir la tabla del artículo")
    a = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.datos is not None:
        C.DATASET = a.datos
    if not C.DATASET.is_dir():
        sys.exit(f"No existe la carpeta de datos {C.DATASET}. Indícala con --datos.")
    return ejecutar(a.salida, a.referencias, None if a.sin_tabla else a.tabla)


if __name__ == "__main__":
    sys.exit(main())
