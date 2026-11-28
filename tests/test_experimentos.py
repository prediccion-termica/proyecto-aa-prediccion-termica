"""Pruebas de los experimentos finales con datos SINTÉTICOS (no leen IDEAL ni Madrid de verdad)."""
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experimentos import configuracion as C  # noqa: E402
from experimentos import datos, ejecutar, evaluacion, madrid, modelos  # noqa: E402


def vivienda_sintetica(home: int, filas_por_estancia: int = 300, estancias: int = 2) -> pd.DataFrame:
    """Vivienda con la estructura del dataset real y una dinámica sencilla con calefacción y física aproximada."""
    rng = np.random.default_rng(home)
    partes = []
    for r in range(estancias):
        n = filas_por_estancia
        ext = 8 + 4 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 0.3, n)
        heat = (rng.random(n) < 0.3).astype(float)
        T = 19 + np.cumsum(rng.normal(0, 0.05, n))
        y = T + 0.8 * heat - 0.03 * (T - ext) + rng.normal(0, 0.05, n)
        hora = np.arange(n) % 24
        d = pd.DataFrame({
            "id_home": home, "id_room": home * 10 + r, "id_ref_utc": 1_500_000_000 // 900 * 900 + 3600 * np.arange(n),
            "id_horizon_steps": np.int8(4), "meta_in_calibration_window": np.arange(n) < 10,
            "meta_has_radiators": r == 0, "t_month": 1 + (np.arange(n) // 200) % 12, "t_hour_local": hora.astype(float),
            "y_temp_c": y, "base_persist_c": T, "tin_t0_c": T, "tin_mean_t0_c": T - 0.01, "tin_lag1_c": T - 0.02,
            "tin_lag2_c": T - 0.03, "tin_lag4_c": T - 0.05, "hum_t0_pct": 50 + rng.normal(0, 3, n), "ext_t0_c": ext,
            "ext_lag4_c": ext - 0.1, "t_hour_sin": np.sin(2 * np.pi * hora / 24), "t_hour_cos": np.cos(2 * np.pi * hora / 24),
            "t_month_sin": 0.0, "t_month_cos": 1.0, "heat_t0": heat, "heat_last_1h": heat,
            "heat_last_6h": np.clip(heat + 0.2, 0, 1), "ctrl_ext_mean_c": ext, "ctrl_heat_mean": heat,
            "base_physF_cal_c": T - 0.03 * (T - ext) + 0.5 * heat, "base_phys_cal_c": T - 0.03 * (T - ext) + 0.7 * heat,
            "base_phys_prior_c": T - 0.06 * (T - ext) + 1.2 * heat,
        })
        d.loc[50, "hum_t0_pct"] = np.nan  # un caso incompleto
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


class DatosTests(unittest.TestCase):
    def test_columnas_incluyen_todo_lo_necesario(self):
        cols = datos.columnas()
        for _, _, base, variables in C.MODELOS["fisica"]:
            self.assertIn(base, cols)
            for v in variables or []:
                self.assertIn(v, cols)
        self.assertEqual(len(cols), len(set(cols)))

    def test_ninguna_entrada_del_escenario_F_mira_al_futuro_ni_al_objetivo(self):
        for v in C.VAR_F:
            self.assertFalse(v.startswith(("ctrl_", "y_", "base_", "meta_", "id_")), v)
        self.assertEqual(C.VAR_COMUN, [v for v in C.VAR_F if v in C.VAR_COMUN])

    def test_viviendas_disjuntas_y_parada_como_en_la_entrega_2(self):
        v = datos.viviendas()
        conjuntos = [set(x) for x in v.values()]
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertFalse(conjuntos[i] & conjuntos[j])
        sys.path.insert(0, str(ROOT / "modelo_mlp"))
        import datos as datos_e2  # noqa: E402  (modelo_mlp/datos.py)
        e2 = datos_e2.viviendas()
        self.assertEqual((v["ajuste"], v["parada"]), (e2["ajuste"], e2["parada"]))

    def test_admitidas_por_grupo(self):
        d = vivienda_sintetica(3)
        comun, fisica = datos.admitidas(d, "comun"), datos.admitidas(d, "fisica")
        self.assertEqual(len(comun), 2 * (300 - 10) - 2)  # sin ventana de calibración ni la fila con NaN
        self.assertTrue(fisica.meta_has_radiators.all())  # solo estancias con radiador
        self.assertEqual(len(fisica), 300 - 10 - 1)

    def test_episodios(self):
        d = pd.DataFrame({"heat_last_1h": [0, 1, 0, 0.5], "ctrl_heat_mean": [0, 1, 1, 0.5]})
        self.assertEqual(list(datos.episodio(d)), ["apagada", "encendida", "cambio", "cambio"])

    def test_muestra_comun_igual_que_entrega_2(self):
        d = datos.admitidas(vivienda_sintetica(5), "comun")
        a = datos.muestra_vivienda(d, 5, 40, "comun")
        u = np.random.default_rng([C.SEMILLA, 5]).random(len(d))
        self.assertEqual(list(a.index), list(np.argsort(u, kind="stable")[:40]))


class ModelosTests(unittest.TestCase):
    def test_mlp_reduce_la_tasa_en_meseta_y_devuelve_la_mejor_epoca(self):
        rng = np.random.default_rng(0)
        X, Xp = rng.normal(size=(600, 3)), rng.normal(size=(200, 3))
        r, rp = np.sin(X[:, 0]), np.sin(Xp[:, 0])
        viejo = (C.EPOCAS_MAX, C.PACIENCIA, C.REDUCIR_TRAS)
        C.EPOCAS_MAX, C.PACIENCIA, C.REDUCIR_TRAS = 60, 8, 3
        try:
            mod, hist = modelos.ajustar_mlp(X, r, Xp, rp)
        finally:
            C.EPOCAS_MAX, C.PACIENCIA, C.REDUCIR_TRAS = viejo
        h = pd.DataFrame(hist)
        self.assertTrue((h.tasa.diff().dropna() <= 0).all())  # la tasa nunca sube
        guardada = h[h.guardada].iloc[-1]
        self.assertAlmostEqual(float(np.mean(np.abs(mod.predict(Xp) - rp))), guardada.mae_parada, places=10)
        if len(h) < 60:  # se detuvo por paciencia: hubo reducciones antes
            self.assertLess(h.tasa.iloc[-1], C.TASA_APRENDIZAJE)

    def test_ridge_elige_alfa_de_la_rejilla(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(300, 4))
        mod, alfa, mae = modelos.ajustar_ridge(X, X @ [1, 0, 0, 2], X, X @ [1, 0, 0, 2])
        self.assertIn(alfa, C.RIDGE_ALFAS)
        self.assertEqual(mae[alfa], min(mae.values()))


class EvaluacionTests(unittest.TestCase):
    def test_metricas(self):
        m = evaluacion.metricas(np.array([0.0, 0, 0, 0]), np.array([1.0, -1, 1, 3]))
        self.assertEqual((m["n"], m["mae"], m["sesgo"]), (4, 1.5, 1.0))
        self.assertAlmostEqual(m["rmse"], np.sqrt(3))

    def test_intervalo_contiene_la_media_y_es_reproducible(self):
        v = np.random.default_rng(2).normal(1, 0.2, 40)
        lo, hi = evaluacion.intervalo(v)
        self.assertLess(lo, v.mean())
        self.assertLess(v.mean(), hi)
        self.assertEqual((lo, hi), evaluacion.intervalo(v))

    def test_comparar_por_pares(self):
        pv = pd.DataFrame([{"conjunto": "validacion", "subconjunto": "todo", "grupo": "comun", "id_home": h,
                            "modelo": m, "semilla": C.SEMILLA, "n": 10, "mae": mae, "rmse": mae, "sesgo": 0, "p90": mae}
                           for h in range(20) for m, mae in (("persistencia", 0.3 + 0.01 * h), ("mlp", 0.25 + 0.01 * h),
                                                             ("ridge", 0.3 + 0.01 * h))])
        d = evaluacion.comparar(pv).set_index(["a", "b"])
        self.assertAlmostEqual(d.loc[("mlp", "persistencia"), "dif_mae"], -0.05)
        self.assertEqual(d.loc[("mlp", "persistencia"), "veredicto"], "a mejor")
        self.assertEqual(d.loc[("mlp", "persistencia"), "gana_a"], 20)


def csv_madrid(inicio: str, n: int, valores) -> bytes:
    t = pd.date_range(inicio, periods=n, freq="15min")
    lineas = ["Some header", ",TOTAL,123", ",AVERAGE,20.1", "Date,Time,℃"]
    lineas += [f"{x:%d/%m/%Y},{x:%H:%M},{v:.1f}" for x, v in zip(t, valores)]
    return "\n".join(lineas).encode("utf-8")


class MadridTests(unittest.TestCase):
    def test_lectura_y_cambio_de_hora(self):
        # Octubre: la hora 02:00–02:59 aparece dos veces (8 lecturas) y se descarta.
        local = pd.Series(pd.to_datetime(["2019-10-27 01:45", "2019-10-27 02:00", "2019-10-27 02:00",
                                          "2019-10-27 03:00", "2020-01-10 12:07"]))
        s = madrid.serie_utc(local, pd.Series([20.0, 21, 22, 23, 50]), (0, 40))
        self.assertEqual(len(s), 2)  # 01:45 y 03:00 (el 50 °C se descarta por rango)
        self.assertEqual(s.index[0], pd.Timestamp("2019-10-26 23:45", tz="UTC"))  # verano: UTC+2
        self.assertEqual(s.index[1], pd.Timestamp("2019-10-27 02:00", tz="UTC"))  # invierno: UTC+1

    def test_csv_y_nombres(self):
        d = madrid.leer_csv(csv_madrid("2020-01-01 00:00", 4, [20, 20.5, 21, 21.5]))
        self.assertEqual(list(d.valor), [20, 20.5, 21, 21.5])
        self.assertEqual(madrid.vivienda_de("MADRID_UHI/D07/D07_INDOOR_TEMPERATURE_2.csv"), "D07")
        self.assertEqual(madrid.variable_de("x/D07_RELATIVE_HUMIDITY.csv"), "humedad")

    def test_filas_con_la_misma_definicion_que_ideal(self):
        t = pd.date_range("2020-01-10 00:00", periods=200, freq="15min", tz="UTC")
        temp = pd.Series(np.arange(200) * 0.1, index=t)
        ext = pd.Series(np.arange(60, dtype=float), index=pd.date_range("2020-01-09 22:00", periods=60, freq="h", tz="UTC"))
        d = madrid.filas_vivienda(temp, pd.Series(50.0, index=t), ext)
        x = d.iloc[3]
        k = int(np.where(madrid.segundos(t) == x.id_ref_utc)[0][0])
        self.assertAlmostEqual(x.y_temp_c, temp.iloc[k + 4])
        self.assertAlmostEqual(x.tin_lag4_c, temp.iloc[k - 4])
        self.assertAlmostEqual(x.tin_mean_t0_c, (temp.iloc[k] + temp.iloc[k - 1]) / 2)
        self.assertTrue((pd.to_datetime(d.id_ref_utc, unit="s").dt.minute == 0).all())
        hora = pd.Timestamp(x.id_ref_utc, unit="s", tz="UTC")
        self.assertAlmostEqual(x.ext_t0_c, ext[hora])
        self.assertAlmostEqual(x.ext_lag4_c, ext[hora - pd.Timedelta(hours=1)])
        # Hora local de Madrid en invierno = UTC + 1
        self.assertAlmostEqual(x.t_hour_sin, np.sin(2 * np.pi * ((hora.hour + 1) % 24) / 24))


class FlujoCompletoTests(unittest.TestCase):
    """Entrenar, validar, Madrid, prueba e informe con datos sintéticos pequeños, de principio a fin."""

    def test_flujo(self):
        guardado = {k: getattr(C, k) for k in ("RESULTADOS", "GENERADO_TEX", "DATOS_MADRID", "TAMANO_MUESTRA",
                                                "TAMANO_PARADA", "EPOCAS_MAX", "SEMILLAS_EXTRA", "REPLICAS_BOOTSTRAP")}
        leer = datos.leer_vivienda
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            C.RESULTADOS, C.GENERADO_TEX, C.DATOS_MADRID = tmp / "res", tmp / "tex", tmp / "madrid"
            C.TAMANO_MUESTRA, C.TAMANO_PARADA, C.EPOCAS_MAX, C.SEMILLAS_EXTRA, C.REPLICAS_BOOTSTRAP = 6000, 1500, 8, 1, 200
            ejecutar.MODELOS, ejecutar.REGISTRO, ejecutar.CONGELADO = (C.RESULTADOS / "modelos.joblib",
                                                                       C.RESULTADOS / "entrenamiento.json",
                                                                       C.RESULTADOS / "congelado.json")
            datos.leer_vivienda = lambda h: vivienda_sintetica(h, 120)
            C.DATOS_MADRID.mkdir(parents=True)
            for nombre, viv in (("MADRID_UHI.zip", "D01"), ("MADRID_UP.zip", "D11")):
                with zipfile.ZipFile(C.DATOS_MADRID / nombre, "w") as z:
                    v = 20 + np.sin(np.arange(3000) / 40)
                    z.writestr(f"X/{viv}/{viv}_INDOOR_TEMPERATURE.csv", csv_madrid("2019-11-01 00:00", 3000, v))
                    z.writestr(f"X/{viv}/{viv}_RELATIVE_HUMIDITY.csv", csv_madrid("2019-11-01 00:00", 3000, v + 30))
            ext = C.DATOS_MADRID / "exterior.csv"
            h = pd.date_range("2019-10-31", "2020-02-01", freq="h")
            pd.DataFrame({"time": h.strftime("%Y-%m-%dT%H:%M"), "temperature_2m": 8.0}).to_csv(ext, index=False)
            try:
                C.RESULTADOS.mkdir(parents=True)
                ejecutar.main(["entrenar"])
                ejecutar.main(["validacion"])
                ejecutar.main(["madrid", "--exterior", str(ext)])
                with self.assertRaises(SystemExit):
                    ejecutar.main(["prueba"])  # sin --confirmo no se evalúa
                ejecutar.main(["prueba", "--confirmo"])
                with self.assertRaises(SystemExit):
                    ejecutar.main(["prueba", "--confirmo"])  # una sola vez
                ejecutar.main(["informe"])
                r = pd.read_csv(C.RESULTADOS / "validacion_resumen.csv")
                self.assertEqual(set(r.modelo[r.grupo == "fisica"]), {m for m, *_ in C.MODELOS["fisica"]})
                self.assertTrue((C.GENERADO_TEX / "cifras.tex").exists())
                self.assertTrue((C.GENERADO_TEX / "tabla_madrid.tex").exists())
                self.assertTrue((C.GENERADO_TEX / "figuras" / "convergencia.png").exists())
                cif = (C.GENERADO_TEX / "cifras.tex").read_text(encoding="utf-8")
                self.assertIn("cifra@prueba-todo-fisica-mlp_hibrido_P-vs-fisica_P-dif", cif)
                reg = json.loads((C.RESULTADOS / "entrenamiento.json").read_text(encoding="utf-8"))
                self.assertNotIn("prueba", json.dumps(reg["grupos"]))
            finally:
                for k, v in guardado.items():
                    setattr(C, k, v)
                datos.leer_vivienda = leer
                ejecutar.MODELOS, ejecutar.REGISTRO, ejecutar.CONGELADO = (C.RESULTADOS / "modelos.joblib",
                                                                           C.RESULTADOS / "entrenamiento.json",
                                                                           C.RESULTADOS / "congelado.json")


if __name__ == "__main__":
    unittest.main()
