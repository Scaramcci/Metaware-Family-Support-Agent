"""Tool contracts and registry."""

from metaware.tools.protocols import (
    PermissionLevel,
    ToolErrorCode,
    ToolResult,
    ToolSpec,
)
from metaware.tools.registry import ToolRegistry
from metaware.tools.specs import SchemaToolSpec


def __getattr__(name: str):
    if name in {"AuditEvent", "MockToolEnvironment"}:
        from metaware.tools import mock_environment

        return getattr(mock_environment, name)
    if name in {"ToolCatalog", "build_tool_catalog"}:
        from metaware.tools import catalog

        return getattr(catalog, name)
    if name == "create_knowledge_mcp_server":
        from metaware.tools.knowledge_mcp import create_knowledge_mcp_server

        return create_knowledge_mcp_server
    raise AttributeError(name)


__all__ = [
    "AuditEvent",
    "MockToolEnvironment",
    "PermissionLevel",
    "SchemaToolSpec",
    "ToolCatalog",
    "ToolErrorCode",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "build_tool_catalog",
    "create_knowledge_mcp_server",
]

