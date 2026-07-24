from __future__ import annotations

from dataclasses import dataclass, field

from metaware.safety.risk_rules import RiskLevel
from metaware.tools.protocols import ToolSpec


@dataclass
class ToolRegistry:
    _tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def allowed_for(
        self,
        risk_level: RiskLevel,
        *,
        actor_role: str = "user",
        scopes: frozenset[str] = frozenset(),
    ) -> list[ToolSpec]:
        return [
            spec
            for spec in self._tools.values()
            if risk_level in spec.allowed_risks
            and actor_role in getattr(
                spec, "allowed_roles", frozenset({"user", "system"})
            )
            and getattr(spec, "required_scopes", frozenset()).issubset(scopes)
        ]

    def names(self) -> list[str]:
        return sorted(self._tools)

