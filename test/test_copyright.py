# This code is part of a Qiskit project.
#
# (C) Copyright UKRI-STFC (Hartree Centre) 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the copyright year and header checks."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools.check_copyright import CopyrightChecker
from tools.verify_headers import validate_header

IBM = "# (C) Copyright IBM "
STFC = "# (C) Copyright UKRI-STFC (Hartree Centre) "


@contextmanager
def sample_file(notices, year=2027):
    """Use the project and Apache text of this file around the notices under test."""
    with TemporaryDirectory() as directory, patch("builtins.print"):
        path = Path(directory) / "src" / "example.py"
        path.parent.mkdir()
        header = Path(__file__).read_text(encoding="utf8").splitlines()
        path.write_text("\n".join(header[:2] + notices + header[3:11]) + "\n", encoding="utf8")
        with patch.object(CopyrightChecker, "_cmd_execute", return_value=("src/example.py", None)):
            checker = CopyrightChecker(directory, check=True)
        checker._current_year = year
        yield path, checker


class TestCopyright(unittest.TestCase):
    """Exercise the change of attribution with synthetic Git dates."""

    def test_valid_headers(self):
        """Historical files keep their dates, including when checked after 2026."""
        for year, notices in [
            (2023, [IBM + "2020, 2023."]),
            (2024, [IBM + "2024.", STFC + "2024."]),
            (2026, [IBM + "2026.", STFC + "2026."]),
            (2027, [IBM + "2020, 2026.", STFC + "2024, 2027."]),
            (2027, [STFC + "2027."]),
            (2029, [STFC + "2027, 2029."]),
        ]:
            with self.subTest(notices=notices), sample_file(notices) as (path, checker):
                checker._changed_files = []
                with patch.object(checker, "_get_file_last_year", return_value=year):
                    self.assertEqual(checker.check_copyright(path), (False, False, True))
                self.assertTrue(validate_header(path)[1])

    def test_update(self):
        """Check mode is read-only. Fix mode updates only the applicable years."""
        for year, before, after in [
            (
                2027,
                [IBM + "2020, 2027.", STFC + "2024, 2026."],
                [IBM + "2020, 2026.", STFC + "2024, 2027."],
            ),
            (2027, [IBM + "2021, 2023."], [IBM + "2021, 2026.", STFC + "2027."]),
            (2028, [STFC + "2027."], [STFC + "2027, 2028."]),
        ]:
            with self.subTest(before=before), sample_file(before, year) as (path, checker):
                original = path.read_bytes()
                self.assertTrue(checker.check_copyright(path)[1])
                self.assertEqual(path.read_bytes(), original)
                checker._check = False
                checker.check_copyright(path)
                checker._check = True
                self.assertEqual(
                    path.read_text(encoding="utf8").splitlines()[2 : 2 + len(after)], after
                )
                self.assertTrue(validate_header(path)[1])
                self.assertFalse(checker.check_copyright(path)[1])

    def test_invalid_headers(self):
        """Reject attribution outside its valid period and incomplete headers."""
        for notices in [
            [IBM + "2027.", STFC + "2027."],
            [IBM + "2020, 2027.", STFC + "2024, 2027."],
            [IBM + "2026."],
            [STFC + "2026, 2027."],
            [STFC + "2028, 2027."],
            [IBM + "2027."],
            [],
        ]:
            with self.subTest(notices=notices), sample_file(notices) as (path, checker):
                self.assertFalse(validate_header(path)[1])
                if notices:
                    self.assertTrue(checker.check_copyright(path)[1])
