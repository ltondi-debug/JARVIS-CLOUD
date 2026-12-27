import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class GunicornConfigTest(unittest.TestCase):
    def test_root_config_sets_timeout_without_starting_server(self):
        env = os.environ.copy()
        # Keep this check independent of any local/provider credentials.
        for name in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "APP_PASSWORD"):
            env.pop(name, None)
        # app.py constructs the SDK client at import time; this is not a credential
        # and no provider request is made by --print-config.
        env["GROQ_API_KEY"] = "test-only-no-network"

        result = subprocess.run(
            [sys.executable, "-m", "gunicorn", "--print-config", "app:app"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )

        settings = {
            line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip()
            for line in result.stdout.splitlines()
            if "=" in line
        }
        self.assertEqual(settings.get("config"), "./gunicorn.conf.py")
        self.assertEqual(settings.get("timeout"), "120")


if __name__ == "__main__":
    unittest.main()
