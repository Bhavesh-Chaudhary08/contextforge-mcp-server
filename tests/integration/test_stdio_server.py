import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.mark.asyncio
async def test_stdio_server_connection_and_tool_call():
    server_parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "contextforge"],
        env=os.environ.copy(),
    )

    async with stdio_client(server_parameters) as (read, write):
        async with ClientSession(read, write) as session:
            initialization = await session.initialize()

            assert initialization.server_info.name == "ContextForge"
            tools_result = await session.list_tools()
            tool_names = [tool.name for tool in tools_result.tools]

            assert "get_server_info" in tool_names

            result = await session.call_tool(
                "get_server_info",
                {},
            )

            assert not result.is_error
            assert result.structured_content is not None
            assert result.structured_content["name"] == "ContextForge"
            assert result.structured_content["version"] == "0.1.0"
