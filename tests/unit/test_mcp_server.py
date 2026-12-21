import pytest

from contextforge.mcp import server


@pytest.mark.asyncio
async def test_system_tool_is_registered():
    tools = await server.list_tools()

    tool_names = [tool.name for tool in tools]

    assert "get_server_info" in tool_names


@pytest.mark.asyncio
async def test_system_tool_has_description():
    tools = await server.list_tools()

    tool = next(tool for tool in tools if tool.name == "get_server_info")

    assert tool.description


@pytest.mark.asyncio
async def test_system_tool_can_be_invoked():
    result = await server.call_tool(
        "get_server_info",
        {},
    )

    assert not result.is_error

    assert result.structured_content is not None
    assert result.structured_content["name"] == "ContextForge"
    assert result.structured_content["version"] == "0.1.0"
