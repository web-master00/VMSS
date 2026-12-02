"""Update install command construction. These tests do not contact GitHub."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from screen_recorder.update import DEB_URL, privilege_command


class UpdateCommandTests(unittest.TestCase):
    def test_package_url_is_the_ubuntu_installer(self) -> None:
        self.assertTrue(DEB_URL.endswith("vmss_latest_all.deb"))

    def test_graphical_password_prompt_installs_the_package(self) -> None:
        with patch("screen_recorder.update.os.geteuid", return_value=1000), patch(
            "screen_recorder.update.shutil.which", return_value="/usr/bin/pkexec"
        ):
            command = privilege_command("apt-get", "install", "--reinstall", "-y", "/tmp/vmss.deb")
        self.assertEqual(command[:5], ["pkexec", "apt-get", "install", "--reinstall", "-y"])
        self.assertTrue(command[-1].endswith(".deb"))


if __name__ == "__main__":
    unittest.main()
