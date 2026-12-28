"""Regression tests for local command, path and readiness boundaries."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from predictmaint.safe_paths import project_path
from scripts import start_v2


class SecurityTests(unittest.TestCase):
    def test_path_boundaries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reports").mkdir()
            (root / "data").mkdir()
            self.assertEqual(project_path("reports/tuned", "reports", root=root),
                             root.resolve() / "reports/tuned")
            for name in ("reports/../data", "/etc/passwd", "data", "reports-other/x"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    project_path(name, "reports", root=root)

    def test_symlink_boundary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reports").mkdir()
            (root / "outside").mkdir()
            (root / "reports/link").symlink_to(root / "outside", target_is_directory=True)
            (root / "reports/file.json").symlink_to(root / "outside/missing.json")
            for name in ("reports/link/result", "reports/file.json"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    project_path(name, "reports", root=root)

    def test_ports(self):
        for value in ("8010 --host 0.0.0.0", "https://example.invalid", "0", "-1", "65536"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                start_v2.port_number(value)
        self.assertEqual(start_v2.port_number("8510"), 8510)

    def test_worker_fixed_command(self):
        with patch.object(start_v2.subprocess, "Popen") as call:
            start_v2.start_worker(8011, Path("artifacts/ml"), {})
            args = call.call_args
            self.assertEqual(args.args[0][1:], ["-m", "uvicorn", "api.main:app", "--host", "127.0.0.1"])
            self.assertFalse(args.kwargs["shell"])
            self.assertEqual(args.kwargs["env"]["UVICORN_PORT"], "8011")

    def test_gateway_and_dashboard_fixed_commands(self):
        with patch.object(start_v2.subprocess, "Popen") as call:
            start_v2.start_gateway(8010, {})
            self.assertIn("api.gateway:app", call.call_args.args[0])
            self.assertEqual(call.call_args.kwargs["env"]["UVICORN_PORT"], "8010")
            start_v2.start_dashboard(8511, {})
            self.assertIn("dashboard/v2.py", call.call_args.args[0])
            self.assertEqual(call.call_args.kwargs["env"]["STREAMLIT_SERVER_PORT"], "8511")

    def test_health_does_not_follow_redirect(self):
        with patch.object(start_v2.http.client, "HTTPConnection") as connection:
            client = connection.return_value
            client.getresponse.return_value.__enter__.return_value.status = 302
            self.assertFalse(start_v2.healthy(8010))
            connection.assert_called_once_with("127.0.0.1", port=8010, timeout=2)
            client.request.assert_called_once_with("GET", "/health")
            client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
