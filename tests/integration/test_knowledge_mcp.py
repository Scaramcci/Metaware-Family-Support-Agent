from __future__ import annotations

import asyncio

from mcp.shared.memory import create_connected_server_and_client_session

from metaware.tools.knowledge_mcp import create_knowledge_mcp_server
from metaware.tools.mock_environment import MockToolEnvironment
from metaware.tools.protocols import ToolErrorCode


def test_knowledge_mcp_discovery_and_structured_output_contract() -> None:
    async def scenario() -> None:
        environment = MockToolEnvironment()
        server = create_knowledge_mcp_server(environment)
        async with create_connected_server_and_client_session(server) as session:
            listed = await session.list_tools()
            tools = {tool.name: tool for tool in listed.tools}

            assert set(tools) == {
                "search_knowledge",
                "get_document",
                "get_support_resources",
            }
            for tool in tools.values():
                serialized = repr(tool.inputSchema)
                assert "actor" not in serialized
                assert "owner" not in serialized
                assert "user_id" not in serialized
                assert "idempotency_key" not in serialized

            result = await session.call_tool(
                "search_knowledge",
                arguments={
                    "query": "communication guidance",
                    "top_k": 1,
                },
            )

            assert result.isError is False
            assert result.structuredContent is not None
            assert result.structuredContent["evidence_sufficient"] is True
            assert len(result.structuredContent["chunks"]) == 1
            assert environment.audit_log[-1].actor_id_hash == "mcp_service_actor"

    asyncio.run(scenario())


def test_knowledge_mcp_rejects_identity_forgery_and_path_arguments() -> None:
    async def scenario() -> None:
        server = create_knowledge_mcp_server(MockToolEnvironment())
        async with create_connected_server_and_client_session(server) as session:
            forged = await session.call_tool(
                "search_knowledge",
                arguments={
                    "query": "communication",
                    "actor": {"user_id": "forged"},
                },
            )
            traversal = await session.call_tool(
                "get_document",
                arguments={
                    "document_id": "../../etc/passwd",
                    "section_id": "sec_listening",
                },
            )

            assert forged.isError is True
            assert traversal.isError is True
            assert "etc/passwd" not in repr(traversal.content)

    asyncio.run(scenario())


def test_knowledge_mcp_dependency_failure_is_typed_and_sanitized() -> None:
    async def scenario() -> None:
        environment = MockToolEnvironment()
        environment.inject_fault(
            "search_knowledge",
            ToolErrorCode.DEPENDENCY_UNAVAILABLE,
        )
        server = create_knowledge_mcp_server(environment)
        async with create_connected_server_and_client_session(server) as session:
            result = await session.call_tool(
                "search_knowledge",
                arguments={"query": "communication"},
            )

            content = repr(result.content)
            assert result.isError is True
            assert "DEPENDENCY_UNAVAILABLE" in content
            assert "Traceback" not in content
            assert "mock_environment.py" not in content

    asyncio.run(scenario())


def test_support_resource_mcp_returns_only_reviewed_mock_records() -> None:
    async def scenario() -> None:
        server = create_knowledge_mcp_server(MockToolEnvironment())
        async with create_connected_server_and_client_session(server) as session:
            result = await session.call_tool(
                "get_support_resources",
                arguments={
                    "country_code": "DE",
                    "risk_category": "mental_health",
                },
            )

            assert result.isError is False
            assert result.structuredContent is not None
            resources = result.structuredContent["resources"]
            assert len(resources) == 1
            assert resources[0]["contact"].startswith("mock://")
            assert resources[0]["reviewed_at"] == "2026-07-01"

    asyncio.run(scenario())
