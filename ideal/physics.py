"""
Línea base física (sin aprendizaje automático): el modelo de una estancia de Energía Inteligente
(`src/core/thermal.ts`) aplicado a las estancias de IDEAL.

    C · dT/dt = P(t) − H · (T − T_ext(t)),   τ = C / H

Con T_ext y P constantes en un paso Δt la solución es exacta (la misma que usa la aplicación):

    T(t + Δt) = T_eq + (T(t) − T_eq) · e^(−Δt/τ),   T_eq = T_ext + P / H

Parámetros, con su procedencia (nada se ajusta con el conjunto de prueba):
- **Previo de la aplicación** (`priors`):
  - C = superficie × capacidad por m² (ISO 13790; «media» por defecto: SUPUESTO);
  - H = volumen × pérdidas por m³ según el aislamiento (presets de la app), con el aislamiento
    deducido de la época de construcción (SUPUESTO);
  - P = 100 W/m² × superficie cuando la caldera calienta y la estancia tiene radiador (la potencia por
    defecto de la app: SUPUESTO; IDEAL no mide la potencia de cada radiador).
- **Calibrado con el método de la app** (`tau_from_cooldowns`): τ con la fórmula de enfriamiento libre
  de `calibration.ts`, τ = −Δt / ln((T₂ − T_ext)/(T₁ − T_ext)), en tramos sin calefacción del periodo de
  entrenamiento; se toma la mediana de los tramos válidos. No es una regresión: es la misma prueba de
  enfriamiento que la aplicación pide al usuario, hecha con datos medidos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Presets de la aplicación (src/core/presets.ts y src/core/home/factory.ts).
LOSS_W_PER_M3K = {"alto": 1.43, "medio": 2.29, "bajo": 3.5}
CAPACITY_J_PER_M2K = {"ligera": 110_000.0, "media": 165_000.0, "pesada": 260_000.0}
DEFAULT_W_PER_M2 = 100.0
TAU_RANGE_H = (0.5, 200.0)  # el mismo rango creíble que calibration.ts

# Aislamiento según la época de construcción (SUPUESTO documentado: la app usa estas tres clases).
ERA_TO_INSULATION = {
    "Before 1850": "bajo",
    "1850-1899": "bajo",
    "1900-1918": "bajo",
    "1919-1930": "bajo",
    "1931-1944": "bajo",
    "1945-1964": "bajo",
    "1965-1980": "bajo",
    "1981-1990": "medio",
    "1991-1995": "medio",
    "1996-2001": "medio",
    "2002 or later": "alto",
}


@dataclass(frozen=True)
class RoomPhysics:
    capacity_j_per_k: float
    loss_w_per_k: float
    heating_w: float
    source: str  # "previo" o "calibrado"

    @property
    def tau_h(self) -> float:
        return self.capacity_j_per_k / self.loss_w_per_k / 3600.0


def priors(floor_area_m2: float, height_m: float, build_era: str | None, has_radiators: bool, mass: str = "media") -> RoomPhysics | None:
    """Parámetros previos de la app para una estancia; None si falta la geometría (no se inventa)."""
    if not (floor_area_m2 > 0 and height_m > 0):
        return None
    insulation = ERA_TO_INSULATION.get(build_era or "", "medio")
    volume = floor_area_m2 * height_m
    return RoomPhysics(
        capacity_j_per_k=floor_area_m2 * CAPACITY_J_PER_M2K[mass],
        loss_w_per_k=volume * LOSS_W_PER_M3K[insulation],
        heating_w=DEFAULT_W_PER_M2 * floor_area_m2 if has_radiators else 0.0,
        source="previo",
    )


def calibrated(prior: RoomPhysics, tau_h: float) -> RoomPhysics:
    """Como la app: la τ medida sustituye a la previa; H se mantiene y C = τ·H."""
    return RoomPhysics(capacity_j_per_k=tau_h * 3600.0 * prior.loss_w_per_k, loss_w_per_k=prior.loss_w_per_k, heating_w=prior.heating_w, source="calibrado")


def step(t0: np.ndarray, t_ext: np.ndarray, heating_frac: np.ndarray, p: RoomPhysics, dt_s: float = 900.0) -> np.ndarray:
    """Un paso exacto. `heating_frac` ∈ [0, 1]: parte del paso con la calefacción en marcha (potencia media)."""
    t_eq = t_ext + heating_frac * p.heating_w / p.loss_w_per_k
    return t_eq + (t0 - t_eq) * np.exp(-dt_s / (p.tau_h * 3600.0))


def predict(t0: np.ndarray, t_ext_path: np.ndarray, heat_path: np.ndarray, p: RoomPhysics, dt_s: float = 900.0) -> np.ndarray:
    """Temperatura tras len(path) pasos encadenando el paso exacto. Paths con forma (n, pasos)."""
    t = np.asarray(t0, dtype=float).copy()
    for k in range(t_ext_path.shape[1]):
        t = step(t, t_ext_path[:, k], heat_path[:, k], p, dt_s)
    return t


def tau_from_cooldowns(temp: np.ndarray, t_ext: np.ndarray, heating: np.ndarray, *, min_steps: int = 12, min_gap_k: float = 4.0, dt_s: float = 900.0) -> tuple[float | None, int]:
    """
    τ (h) por la fórmula de enfriamiento libre de la app sobre tramos de `min_steps` pasos consecutivos
    sin calefacción (heating == 0), con la estancia al menos `min_gap_k` K por encima del exterior y
    enfriándose. Devuelve (mediana de las τ creíbles, número de tramos) o (None, 0).
    Las tres series deben estar alineadas por paso de 15 min, con NaN donde no hay dato.
    """
    taus = []
    n = len(temp)
    k = 0
    while k + min_steps < n:
        window = slice(k, k + min_steps + 1)
        ok = (
            np.all(np.isfinite(temp[window]))
            and np.all(np.isfinite(t_ext[window]))
            and np.all(heating[window] == 0)
        )
        if ok:
            t1, t2 = temp[k], temp[k + min_steps]
            ext = float(np.mean(t_ext[window]))
            if t1 - ext >= min_gap_k and t2 - ext > 0 and t2 < t1:
                tau = -(min_steps * dt_s / 3600.0) / np.log((t2 - ext) / (t1 - ext))
                if TAU_RANGE_H[0] <= tau <= TAU_RANGE_H[1]:
                    taus.append(tau)
            k += min_steps  # tramos sin solape
        else:
            k += 1
    return (float(np.median(taus)), len(taus)) if taus else (None, 0)