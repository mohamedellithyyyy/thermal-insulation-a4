"""Материалы стенки."""
from dataclasses import dataclass

import config as cfg


@dataclass(frozen=True)
class Material:
    """Однородный материал с постоянными свойствами."""
    name: str
    k: float        # теплопроводность, Вт/(м·К)
    rho_cp: float   # объёмная теплоёмкость, Дж/(м³·К)

    @property
    def alpha(self) -> float:
        """Температуропроводность, м²/с."""
        return self.k / self.rho_cp


M1 = Material("Материал 1", cfg.K1, cfg.RHOCP1)
M2 = Material("Материал 2", cfg.K2, cfg.RHOCP2)
