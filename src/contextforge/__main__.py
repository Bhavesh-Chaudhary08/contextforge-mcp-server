from contextforge.mcp import server


def main() -> None:
    """Start ContextForge using the STDIO transport."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
