"""Exercise the Python module entry point outside the repository."""

import subprocess
import sys
import tempfile
import unittest

from modi_mujoco.coarm7 import bimanual_xml


class Launch(unittest.TestCase):
    def test_headless(self):
        with tempfile.TemporaryDirectory() as cwd:
            for args, name in [
                ([], "pedestal.xml"),
                (["--scene", "effort"], "pedestal_effort.xml"),
                (["--scene", "bimanual"], "bimanual.xml"),
                ([bimanual_xml()], "bimanual.xml"),
            ]:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "modi_mujoco.coarm7.launch",
                        *args,
                        "--headless",
                        "50",
                        "--keyframe",
                        "ready",
                    ],
                    cwd=cwd,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(name, result.stdout)
                self.assertIn("t=0.050s", result.stdout)
