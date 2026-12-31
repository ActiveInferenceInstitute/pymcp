"""The package version has one literal source per artifact and every transport reports it."""
import asyncio
import tomllib

import pymdp_mcp
from pymdp_mcp.server.app import create_app
from pymdp_mcp.server.fastmcp import ProtocolSession
from tests.contract_support import INITIALIZE, ROOT, asgi_request, document
from tests.test_mcp_full import make_server


def test_version_matches_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert pymdp_mcp.__version__ == project["version"]
    assert f'version: "{pymdp_mcp.__version__}"\n' in (ROOT / "CITATION.cff").read_text()


def test_rest_openapi_reports_package_version(tmp_path):
    status, schema = document(asyncio.run(asgi_request(create_app(output_root=tmp_path), "GET", "/openapi.json")))
    assert status == 200
    assert schema["info"]["version"] == pymdp_mcp.__version__


def test_mcp_initialize_reports_package_version():
    server, context = make_server()
    result = asyncio.run(server.handle_request(INITIALIZE, context, ProtocolSession()))
    assert result["result"]["serverInfo"]["version"] == pymdp_mcp.__version__
