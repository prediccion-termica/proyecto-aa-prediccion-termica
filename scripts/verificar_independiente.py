"""
Comprobación independiente del dataset térmico y de la referencia de persistencia.

No importa nada de `ideal/` ni de `modelo_mlp/`: lee los Parquet y las particiones directamente, para comprobar
por un camino distinto lo que el resto del código da por hecho.

Comprueba, en las viviendas de VALIDACIÓN (nunca abre las de prueba):
  1. Objetivo: para horizonte 1 h, y(t) debe ser la temperatura de la misma estancia en la fila con referencia t + 1 h.
  2. Retardo de 1 h: tin_lag4(t) debe ser la temperatura de la misma estancia en la fila con referencia t − 1 h.
  3. Exterior hace 1 h: ext_lag4(t) debe ser la temperatura exterior de la fila con referencia t − 1 h.
  4. Persistencia: base_persist_c debe ser igual a tin_t0_c.
  5. MAE de la persistencia a 1 h, calculado desde cero con las mismas filas que el experimento, comparado con el de
     resumen_h4.csv.

Uso (desde la raíz del repositorio, con el entorno activo):
    python -I scripts/verificar_independiente.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "processed" / "termico_v1"
PARTICIONES = RAIZ / "splits" / "particiones.json"
RESUMEN = RAIZ / "modelo_mlp" / "resultados" / "resumen_h4.csv"

H = 4  # horizonte: 4 pasos de 15 min = 1 h
UNA_HORA = 3600
# Las 12 entradas del experimento, el objetivo y la base: una fila entra si todas son finitas
REQUERIDAS = ["y_temp_c", "base_persist_c", "tin_t0_c", "tin_mean_t0_c", "tin_lag1_c", "tin_lag2_c", "tin_lag4_c",
              "hum_t0_pct", "ext_t0_c", "ext_lag4_c", "t_hour_sin", "t_hour_cos", "t_month_sin", "t_month_cos"]


def comprobar_desplazamiento(d: pd.DataFrame, columna: str, origen: str, desfase_s: int) -> tuple[int, int]:
    """Compara d[columna] en la referencia t con d[origen] en la referencia t + desfase_s, en la misma estancia.

    Devuelve (pares comparados, pares que no coinciden). Solo se comparan pares donde ambos valores existen.
    """
    clave = d[["id_room", "id_ref_utc", origen]].drop_duplicates(["id_room", "id_ref_utc"])
    clave = clave.assign(id_ref_utc=clave.id_ref_utc - desfase_s).rename(columns={origen: "_otro"})
    m = d[["id_room", "id_ref_utc", columna]].merge(clave, on=["id_room", "id_ref_utc"], how="inner")
    m = m[np.isfinite(m[columna]) & np.isfinite(m["_otro"])]
    return len(m), int((~np.isclose(m[columna], m["_otro"], atol=1e-9)).sum())


def main() -> None:
    particiones = json.loads(PARTICIONES.read_text(encoding="utf-8"))
    validacion = sorted(particiones["homes"]["validation"])
    prueba = set(particiones["homes"]["test"])
    assert not prueba & set(validacion), "Hay viviendas a la vez en validación y en prueba"

    totales = {"objetivo": [0, 0], "retardo_1h": [0, 0], "exterior_1h": [0, 0]}
    persist_distinta, mae_por_vivienda, filas_total, abs_total = 0, [], 0, 0.0

    for h in validacion:
        d = pd.read_parquet(DATOS / f"home{h}.parquet")
        # Comprobaciones 1–3: se usan todas las filas de la vivienda (cualquier horizonte da el mismo T(k))
        for nombre, (n, malos) in (("objetivo", _objetivo(d)),
                                   ("retardo_1h", comprobar_desplazamiento(d, "tin_lag4_c", "tin_t0_c", -UNA_HORA)),
                                   ("exterior_1h", comprobar_desplazamiento(d, "ext_lag4_c", "ext_t0_c", -UNA_HORA))):
            totales[nombre][0] += n
            totales[nombre][1] += malos
        # Comprobación 4
        persist_distinta += int((~np.isclose(d.base_persist_c, d.tin_t0_c, equal_nan=True)).sum())
        # Comprobación 5: mismas filas que el experimento
        f = d[(d.id_horizon_steps == H) & ~d.meta_in_calibration_window]
        f = f[np.isfinite(f[REQUERIDAS].to_numpy(float)).all(axis=1)]
        if len(f):
            err = np.abs(f.base_persist_c.to_numpy(float) - f.y_temp_c.to_numpy(float))
            mae_por_vivienda.append(err.mean())
            filas_total += len(err)
            abs_total += err.sum()

    print(f"Viviendas de validación comprobadas: {len(validacion)} (ninguna de prueba)")
    for nombre, (n, malos) in totales.items():
        print(f"  {nombre:12s}: {n:>10,} pares comparados, {malos} no coinciden")
    print(f"  persistencia: {persist_distinta} filas donde base_persist_c ≠ tin_t0_c")

    macro, micro = float(np.mean(mae_por_vivienda)), abs_total / filas_total
    print(f"\nMAE de la persistencia a 1 h, calculado desde cero: macro {macro:.6f} °C, por fila {micro:.6f} °C, "
          f"{filas_total:,} filas, {len(mae_por_vivienda)} viviendas")
    if RESUMEN.exists():
        r = pd.read_csv(RESUMEN)
        r = r[(r.grupo == "validacion") & (r.conjunto == "F_comun") & (r.modelo == "persistencia")].iloc[0]
        print(f"Según resumen_h4.csv:                              macro {r.mae_macro:.6f} °C, por fila {r.mae_micro:.6f} °C, "
              f"{int(r.filas):,} filas, {int(r.viviendas)} viviendas")
        ok = np.isclose(macro, r.mae_macro, atol=1e-9) and np.isclose(micro, r.mae_micro, atol=1e-9) and filas_total == r.filas
        print("COINCIDEN" if ok else "NO COINCIDEN: revisar")


def _objetivo(d: pd.DataFrame) -> tuple[int, int]:
    """y_temp_c en (estancia, t) con h = 1 h frente a tin_t0_c de la misma estancia en t + 1 h (cualquier horizonte)."""
    estado = d[["id_room", "id_ref_utc", "tin_t0_c"]].drop_duplicates(["id_room", "id_ref_utc"])
    estado = estado.assign(id_ref_utc=estado.id_ref_utc - UNA_HORA).rename(columns={"tin_t0_c": "_futuro"})
    m = d.loc[d.id_horizon_steps == H, ["id_room", "id_ref_utc", "y_temp_c"]].merge(estado, on=["id_room", "id_ref_utc"])
    m = m[np.isfinite(m.y_temp_c) & np.isfinite(m._futuro)]
    return len(m), int((~np.isclose(m.y_temp_c, m._futuro, atol=1e-9)).sum())


if __name__ == "__main__":
    main()
