"""Evaluación común (IDEAL validación y Madrid): persistencia, Ridge y MLP de cuatro niveles (congelados en medias_h4) y de tres
diferencias (esta carpeta), sobre las mismas filas. pronóstico = tmean_t0_c + Δ̂ en toda variante; persistencia = tmean_t0_c.
Métricas por vivienda (evaluar.metricas) en todas las filas y en el tramo retrospectivo |Δ observado| < 0,1 °C (|Δ| redondeado
a 1e-9; solo para agrupar errores después de predecir). Contrastes emparejados por vivienda con evaluar.bootstrap_viviendas;
para el MLP conjunto se promedian primero los MAE de las seis semillas en cada vivienda (no es un ensemble).
"""
import numpy as np
import pandas as pd

import contrato_dif as D
from contrato_dif import K, T

import evaluar

UMBRAL = 0.1
MODELOS_4 = {"ridge_4niveles": "ridge_medias_h4.joblib", **{f"mlp_4niveles_s{s}": f"mlp_medias_s{s}_e120.joblib" for s in K.SEMILLAS}}
MODELOS_3 = {"ridge_3dif": "ridge_dif_h4.joblib", **{f"mlp_3dif_s{s}": f"mlp_dif_s{s}_e120.joblib" for s in K.SEMILLAS}}


def predecir(d: pd.DataFrame, mods: dict) -> dict:
    """{etiqueta: pronóstico de temperatura}. X4 = cuatro niveles (orden del contrato); X3 = tres diferencias (orden ENTRADAS)."""
    X4 = d[D.NIVELES].to_numpy(np.float64)
    X3 = D.diferencias(d).to_numpy(np.float64)
    base = d[D.BASE].to_numpy(np.float64)
    pred = {"persistencia": base.copy()}
    for k, m in mods.items():
        X = X4 if m["entradas"] == D.NIVELES else X3
        assert m["entradas"] in (D.NIVELES, D.ENTRADAS) and X.shape[1] == m["modelo"].n_features_in_
        pred[k] = base + m["modelo"].predict(X)
    return pred


def metricas_por_vivienda(conjunto: str, d: pd.DataFrame, pred: dict) -> pd.DataFrame:
    y = d[D.NIVEL_FUTURO].to_numpy(np.float64)
    pequeno = np.round(np.abs(y - d[D.BASE].to_numpy(np.float64)), 9) < UMBRAL
    filas = []
    for h, idx in d.groupby("id_home", sort=True).indices.items():
        for tramo, sel in (("todas", idx), ("|Δobs|<0,1", idx[pequeno[idx]])):
            if not len(sel):
                continue
            for k, p in pred.items():
                fam, sem = (k.rsplit("_s", 1)[0], int(k.rsplit("_s", 1)[1])) if k.startswith("mlp_") else (k, None)
                filas.append({"conjunto": conjunto, "tramo": tramo, "id_home": str(h), "modelo": fam, "semilla": sem, **evaluar.metricas(y[sel], p[sel])})
    pv = pd.DataFrame(filas)
    assert (pv.groupby(["tramo", "id_home"]).n.nunique() == 1).all()  # mismas filas para todos los modelos
    return pv


def _ic(x: pd.Series) -> dict:
    lo, hi = evaluar.bootstrap_viviendas(x.to_numpy())
    return {"dif_media": float(x.mean()), "ic95": [lo, hi], "viviendas": int(x.size), "mejora": int((x < 0).sum()), "empeora": int((x > 0).sum())}


def ancho(pv: pd.DataFrame, valor: str) -> pd.DataFrame:
    """Tabla vivienda × columna (persistencia, ridge_*, mlp_*_s<semilla>, mlp_*_media6)."""
    w = pv.assign(col=pv.modelo.where(pv.semilla.isna(), pv.modelo + "_s" + pv.semilla.astype("Int64").astype(str))).pivot(index="id_home", columns="col", values=valor)
    for fam in ("mlp_4niveles", "mlp_3dif"):
        w[f"{fam}_media6"] = w[[f"{fam}_s{s}" for s in K.SEMILLAS]].mean(axis=1)
    return w


CONJUNTOS = [("mlp_3dif_media6", "mlp_4niveles_media6"), ("ridge_3dif", "ridge_4niveles"), ("mlp_3dif_media6", "ridge_3dif"),
             ("mlp_3dif_media6", "persistencia"), ("ridge_3dif", "persistencia"),
             ("mlp_4niveles_media6", "persistencia"), ("mlp_4niveles_media6", "ridge_4niveles"), ("ridge_4niveles", "persistencia")]


def resumir(pv: pd.DataFrame) -> dict:
    """Por tramo: filas, viviendas, MAE y sesgo macro de cada columna; contrastes conjuntos y por semilla con IC 95 %."""
    out = {}
    for tramo, x in pv.groupby("tramo", sort=False):
        mae, ses = ancho(x, "mae"), ancho(x, "sesgo")
        n = x[x.modelo == "persistencia"].set_index("id_home").n
        r = {"filas": int(n.sum()), "viviendas": int(n.size), "mae_macro": mae.mean().to_dict(), "sesgo_macro": ses.mean().to_dict(),
             "contrastes_conjuntos": {f"{a} − {b}": _ic(mae[a] - mae[b]) for a, b in CONJUNTOS}, "por_semilla": {}}
        for s in K.SEMILLAS:
            r["por_semilla"][str(s)] = {"mae_macro_3dif": float(mae[f"mlp_3dif_s{s}"].mean()), "mae_macro_4niveles": float(mae[f"mlp_4niveles_s{s}"].mean()),
                                        "sesgo_macro_3dif": float(ses[f"mlp_3dif_s{s}"].mean()),
                                        "3dif − 4niveles (misma semilla)": _ic(mae[f"mlp_3dif_s{s}"] - mae[f"mlp_4niveles_s{s}"]),
                                        "3dif − ridge_3dif": _ic(mae[f"mlp_3dif_s{s}"] - mae["ridge_3dif"]),
                                        "3dif − persistencia": _ic(mae[f"mlp_3dif_s{s}"] - mae["persistencia"])}
        out[tramo] = r
    return out


def diferencias_por_vivienda(pv: pd.DataFrame) -> pd.DataFrame:
    partes = []
    for tramo, x in pv.groupby("tramo", sort=False):
        mae = ancho(x, "mae")
        n = x[x.modelo == "persistencia"].set_index("id_home").n
        dd = pd.DataFrame({"n": n, **{f"{a} − {b}": mae[a] - mae[b] for a, b in CONJUNTOS},
                           **{f"mlp_3dif_s{s} − mlp_4niveles_s{s}": mae[f"mlp_3dif_s{s}"] - mae[f"mlp_4niveles_s{s}"] for s in K.SEMILLAS},
                           **{f"mlp_3dif_s{s} − ridge_3dif": mae[f"mlp_3dif_s{s}"] - mae["ridge_3dif"] for s in K.SEMILLAS},
                           **{f"mlp_3dif_s{s} − persistencia": mae[f"mlp_3dif_s{s}"] - mae["persistencia"] for s in K.SEMILLAS}})
        partes.append(dd.reset_index().assign(conjunto=x.conjunto.iloc[0], tramo=tramo))
    r = pd.concat(partes, ignore_index=True)
    return r[["conjunto", "tramo"] + [c for c in r.columns if c not in ("conjunto", "tramo")]]


def reproducir(pv: pd.DataFrame, anterior: pd.DataFrame) -> dict:
    """Coteja persistencia, Ridge y MLP de cuatro niveles con los MAE por vivienda ya guardados (todas las filas)."""
    a = pv[(pv.tramo == "todas") & pv.modelo.isin(["persistencia", "ridge_4niveles", "mlp_4niveles"])]
    a = a.assign(modelo=a.modelo.replace({"ridge_4niveles": "ridge", "mlp_4niveles": "mlp"}), semilla=a.semilla.fillna(-1).astype(int))
    b = anterior.assign(semilla=anterior.semilla.fillna(-1).astype(int), id_home=anterior.id_home.astype(str))
    j = a.merge(b, on=["id_home", "modelo", "semilla"], suffixes=("", "_ant"), validate="one_to_one")
    r = {"pares": len(j), "esperados": len(a), "n_iguales": bool((j.n == j.n_ant).all()), "max_abs_dif_mae": float((j.mae - j.mae_ant).abs().max())}
    assert r["pares"] == r["esperados"] == len(b) and r["n_iguales"] and r["max_abs_dif_mae"] <= 1e-12, r
    return r


def tabla_impresa(res: dict) -> str:
    lineas = []
    for tramo, r in res.items():
        lineas.append(f"\n[{tramo}] filas {r['filas']}, viviendas {r['viviendas']}")
        orden = ["persistencia", "ridge_4niveles", "ridge_3dif", "mlp_4niveles_media6", "mlp_3dif_media6"] + [f"mlp_3dif_s{s}" for s in K.SEMILLAS]
        lineas += [f"  {c:24s} MAE {r['mae_macro'][c]:.5f}  sesgo {r['sesgo_macro'][c]:+.5f}" for c in orden]
        for k, c in r["contrastes_conjuntos"].items():
            lineas.append(f"  {k:42s} {c['dif_media']:+.5f} [{c['ic95'][0]:+.5f}, {c['ic95'][1]:+.5f}] mejora {c['mejora']}/{c['viviendas']}")
        for s, c in r["por_semilla"].items():
            a, b, p = c["3dif − 4niveles (misma semilla)"], c["3dif − ridge_3dif"], c["3dif − persistencia"]
            lineas.append(f"  s{s}: MAE {c['mae_macro_3dif']:.5f} (4niv {c['mae_macro_4niveles']:.5f}) sesgo {c['sesgo_macro_3dif']:+.5f} | vs 4niv {a['dif_media']:+.5f} "
                          f"[{a['ic95'][0]:+.5f}, {a['ic95'][1]:+.5f}] ({a['mejora']}) | vs ridge3 {b['dif_media']:+.5f} [{b['ic95'][0]:+.5f}, {b['ic95'][1]:+.5f}] ({b['mejora']})"
                          f" | vs pers {p['dif_media']:+.5f} [{p['ic95'][0]:+.5f}, {p['ic95'][1]:+.5f}] ({p['mejora']})")
    return "\n".join(lineas)
