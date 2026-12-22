"""File-based model store: artifacts/models/<scope>/v<N>/bundle.joblib + aliases.json.

Used in tests and for running without MLflow. Same interface as the MLflow store.
"""

from __future__ import annotations

import json
from pathlib import Path

from leadscore.registry.base import ModelStore
from leadscore.training.bundle import ModelBundle


class LocalModelStore(ModelStore):
    def __init__(self, root: Path):
        self.root = Path(root)

    def _scope_dir(self, scope: str) -> Path:
        return self.root / scope

    def _aliases_path(self, scope: str) -> Path:
        return self._scope_dir(scope) / "aliases.json"

    def _read_aliases(self, scope: str) -> dict[str, str]:
        path = self._aliases_path(scope)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def versions(self, scope: str) -> list[str]:
        directory = self._scope_dir(scope)
        if not directory.exists():
            return []
        found = [p.name[1:] for p in directory.iterdir() if p.is_dir() and p.name.startswith("v")]
        return sorted(found, key=int)

    def register(self, bundle: ModelBundle) -> str:
        existing = self.versions(bundle.scope)
        version = str(int(existing[-1]) + 1 if existing else 1)
        bundle.version = version
        target = self._scope_dir(bundle.scope) / f"v{version}"
        bundle.save(target / "bundle.joblib")
        (target / "summary.json").write_text(
            json.dumps(bundle.summary(), indent=2, default=float), encoding="utf-8"
        )
        return version

    def set_alias(self, scope: str, alias: str, version: str) -> None:
        if version not in self.versions(scope):
            raise KeyError(f"{scope} has no version {version}")
        aliases = self._read_aliases(scope)
        aliases[alias] = version
        path = self._aliases_path(scope)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(aliases, indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic on the same filesystem: readers never see half a file

    def get_alias(self, scope: str, alias: str) -> str | None:
        return self._read_aliases(scope).get(alias)

    def load(self, scope: str, version: str) -> ModelBundle:
        bundle = ModelBundle.load(self._scope_dir(scope) / f"v{version}" / "bundle.joblib")
        bundle.version = version
        return bundle
