from contextforge.mcp.server import server
from contextforge.mcp.tools.system import get_server_info


def register_system_tools() -> None:
    server.tool()(get_server_info)


__all__ = ["register_system_tools"]
