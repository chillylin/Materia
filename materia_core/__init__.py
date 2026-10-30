"""MaterIA launcher -- score sentences on 26 SASB categories and join to industry.

Public entry points live in materia_core.cli; the shared implementation is
materia_core.run.run().
"""

from .version import LAUNCHER_VERSION, MAPPING_VERSION, MODEL_REGISTRY  # noqa: F401

__version__ = LAUNCHER_VERSION
