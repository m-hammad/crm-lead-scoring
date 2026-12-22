"""The model store interface.

A "scope" is either "global" or a tenant slug. Every registered model gets a version per
scope, and aliases point at versions:
- "champion": the version the API serves;
- "challenger": the most recent candidate, whether or not it was promoted.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from leadscore.training.bundle import ModelBundle

CHAMPION = "champion"
CHALLENGER = "challenger"
GLOBAL_SCOPE = "global"


class ModelStore(ABC):
    @abstractmethod
    def register(self, bundle: ModelBundle) -> str:
        """Persist a new version for bundle.scope and return its version string."""

    @abstractmethod
    def set_alias(self, scope: str, alias: str, version: str) -> None: ...

    @abstractmethod
    def get_alias(self, scope: str, alias: str) -> str | None: ...

    @abstractmethod
    def load(self, scope: str, version: str) -> ModelBundle: ...

    @abstractmethod
    def versions(self, scope: str) -> list[str]: ...

    def load_alias(self, scope: str, alias: str = CHAMPION) -> ModelBundle | None:
        version = self.get_alias(scope, alias)
        return self.load(scope, version) if version is not None else None
