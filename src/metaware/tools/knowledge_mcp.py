from __future__ import annotations

from typing import Annotated, Any, TypeVar

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.tools import Tool as FastMCPTool
from pydantic import BaseModel, Field

from metaware.agent.state import AgentState
from metaware.tools.mock_environment import MockToolEnvironment
from metaware.tools.protocols import (
    PermissionLevel,
    ToolErrorCode,
    ToolResult,
)
from metaware.tools.schemas import (
    GetDocumentInput,
    GetDocumentOutput,
    GetSupportResourcesInput,
    GetSupportResourcesOutput,
    SearchKnowledgeInput,
    SearchKnowledgeOutput,
)



OutputModelT = TypeVar("OutputModelT", bound=BaseModel)


class SanitizedTool(FastMCPTool):
    async def run(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await super().run(*args, **kwargs)
        except ToolError as exc:
            message = str(exc)
            code = next(
                (item.value for item in ToolErrorCode if item.value in message),
                ToolErrorCode.VALIDATION_ERROR.value,
            )
            raise ToolError(f"{code}: tool request failed") from None


def create_knowledge_mcp_server(
    environment: MockToolEnvironment,
) -> FastMCP:
    """Create the read-only MCP trial with identity injected by the server."""

    server = FastMCP(
        "metaware-knowledge",
        instructions=(
            "Read-only access to reviewed knowledge and support resource records. "
            "Identity and authorization context are injected by the server."
        ),
        json_response=True,
    )
    service_state = AgentState(
        thread_id="mcp_service_thread",
        user_id_hash="mcp_service_actor",
        user_message="MCP service request",
        actor_role="system",
    )

    @server.tool(
        name="search_knowledge",
        description="Search reviewed knowledge chunks.",
        structured_output=True,
    )
    def search_knowledge(
        query: Annotated[str, Field(min_length=1, max_length=1000)],
        top_k: Annotated[int, Field(ge=1, le=10)] = 5,
        filters: dict[
            str,
            Annotated[str, Field(min_length=1, max_length=128)],
        ]
        | None = None,
        iteration: Annotated[int, Field(ge=0, le=2)] = 0,
    ) -> SearchKnowledgeOutput:
        arguments = SearchKnowledgeInput(
            query=query,
            top_k=top_k,
            filters=filters or {},
            iteration=iteration,
        ).model_dump(mode="json")
        result = environment.execute(
            "search_knowledge",
            arguments,
            service_state,
            PermissionLevel.T0,
        )
        return _unwrap(result, SearchKnowledgeOutput)

    @server.tool(
        name="get_document",
        description="Get a reviewed document section using opaque identifiers.",
        structured_output=True,
    )
    def get_document(
        document_id: Annotated[
            str,
            Field(
                min_length=3,
                max_length=128,
                pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$",
            ),
        ],
        section_id: Annotated[
            str,
            Field(
                min_length=3,
                max_length=128,
                pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$",
            ),
        ],
    ) -> GetDocumentOutput:
        arguments = GetDocumentInput(
            document_id=document_id,
            section_id=section_id,
        ).model_dump(mode="json")
        result = environment.execute(
            "get_document",
            arguments,
            service_state,
            PermissionLevel.T0,
        )
        return _unwrap(result, GetDocumentOutput)

    @server.tool(
        name="get_support_resources",
        description="Read reviewed regional support resources.",
        structured_output=True,
    )
    def get_support_resources(
        country_code: Annotated[str, Field(pattern=r"^[A-Z]{2}$")],
        risk_category: Annotated[
            str,
            Field(
                pattern=(
                    r"^(immediate_danger|self_harm|family_violence|"
                    r"child_safety|mental_health)$"
                )
            ),
        ],
    ) -> GetSupportResourcesOutput:
        arguments = GetSupportResourcesInput(
            country_code=country_code,
            risk_category=risk_category,
        ).model_dump(mode="json")
        result = environment.execute(
            "get_support_resources",
            arguments,
            service_state,
            PermissionLevel.T0,
        )
        return _unwrap(result, GetSupportResourcesOutput)

    # FastMCP v1 defaults to ignoring unknown function arguments. Harden the
    # generated models so identity fields cannot be silently accepted.
    hardened_tools = {}
    for registered_tool in server._tool_manager.list_tools():
        hardened_tool = SanitizedTool(
            **{
                field_name: getattr(registered_tool, field_name)
                for field_name in FastMCPTool.model_fields
            }
        )
        argument_model = hardened_tool.fn_metadata.arg_model
        argument_model.model_config["extra"] = "forbid"
        argument_model.model_rebuild(force=True)
        hardened_tool.parameters = argument_model.model_json_schema(by_alias=True)
        hardened_tools[hardened_tool.name] = hardened_tool
    server._tool_manager._tools = hardened_tools

    return server


def _unwrap(
    result: ToolResult,
    output_model: type[OutputModelT],
) -> OutputModelT:
    if not result.ok:
        code = result.error_code.value if result.error_code else "INTERNAL_ERROR"
        raise ToolError(f"{code}: tool request failed")
    return output_model.model_validate(result.result)
