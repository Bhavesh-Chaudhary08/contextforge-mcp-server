from unittest.mock import patch

from contextforge.__main__ import main


def test_main_starts_stdio_server():
    with patch("contextforge.__main__.server.run") as mock_run:
        main()

    mock_run.assert_called_once_with(transport="stdio")


def test_main_module_execution_guard():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from unittest.mock import patch; "
                "with_patch = patch('contextforge.__main__.server.run'); "
                "mock = with_patch.start(); "
                "import runpy; "
                "runpy.run_module('contextforge.__main__', run_name='__main__'); "
                "mock.assert_called_once_with(transport='stdio')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
