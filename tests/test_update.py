"""Update command construction. These tests do not contact GitHub."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from screen_recorder.update import git_commands, privilege_command


class UpdateCommandTests(unittest.TestCase):
    def test_existing_checkout_fetches_main(self) -> None:
        commands = git_commands(Path("/tmp/vmss-src"), has_checkout=True)
        self.assertEqual(commands[0][:3], ["git", "-C", "/tmp/vmss-src"])
        self.assertEqual(commands[0][3], "fetch")
        self.assertIn("reset", commands[-1])
        self.assertIn("origin/main", commands[-1])

    def test_missing_checkout_clones_the_public_repo(self) -> None:
        commands = git_commands(Path("/tmp/vmss-src"), has_checkout=False)
        self.assertEqual(commands[0][0], "git")
        self.assertIn("clone", commands[0])
        self.assertIn("https://github.com/web-master00/VMSS.git", commands[0])

    def test_graphical_password_prompt_is_preferred(self) -> None:
        with patch("screen_recorder.update.os.geteuid", return_value=1000), patch(
            "screen_recorder.update.shutil.which", return_value="/usr/bin/pkexec"
        ):
            command = privilege_command(Path("/tmp/vmss-src/install.sh"))
        self.assertEqual(command[:2], ["pkexec", "bash"])
        self.assertTrue(command[-1].endswith("install.sh"))


if __name__ == "__main__":
    unittest.main()
