#!/usr/bin/env python3
# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2020, 2026.
# (C) Copyright UKRI-STFC (Hartree Centre) 2024, 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Utility script to verify qiskit copyright file headers"""

import argparse
import multiprocessing
import os
import sys
import re

# regex for character encoding from PEP 263
pep263 = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)")


def discover_files(code_paths, exclude_folders):
    """Find all .py, .pyx, .pxd files in a list of trees"""
    out_paths = []
    for path in code_paths:
        if os.path.isfile(path):
            out_paths.append(path)
        else:
            for directory in os.walk(path):
                dir_path = directory[0]
                for folder in exclude_folders:
                    if folder in directory[1]:
                        directory[1].remove(folder)
                for subfile in directory[2]:
                    if (
                        subfile.endswith(".py")
                        or subfile.endswith(".pyx")
                        or subfile.endswith(".pxd")
                    ):
                        out_paths.append(os.path.join(dir_path, subfile))
    return out_paths


def get_years(line, prefix):
    """Return the first and last year of a correctly formatted notice."""
    match = re.fullmatch(re.escape(prefix) + r"(20\d\d)(?:, (20\d\d))?\.\n?", line)
    if not match:
        return None, None
    return int(match[1]), int(match[2] or match[1])


def validate_header(file_path):
    """Validate the header for a single file"""
    header = """# This code is part of a Qiskit project.
#
"""
    apache_text = """#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""

    with open(file_path, encoding="utf8") as code_file:
        lines = code_file.readlines()

    ibm_last_year = 2026
    count = 0
    start = 0
    reason = None
    passed = True
    for index, line in enumerate(lines):
        count += 1
        if count > 5:
            reason = "Header not found in first 5 lines"
            passed = False
        if count <= 2 and pep263.match(line):
            reason = "Unnecessary encoding specification (PEP 263, 3120)"
            passed = False
        if passed and line == "# This code is part of a Qiskit project.\n":
            start = index
            break

    if passed and "".join(lines[start : start + 2]) != header:
        reason = f"Header up to copyright line does not match: {header}"
        passed = False

    if not passed:
        return file_path, False, reason

    # Legacy files retain their IBM notice. New files from 2027 have only STFC.
    idx = start + 2
    ibm_prefix = "# (C) Copyright IBM "
    stfc_prefix = "# (C) Copyright UKRI-STFC (Hartree Centre) "
    earliest_stfc_year = ibm_last_year + 1
    if idx < len(lines) and lines[idx].startswith(ibm_prefix):
        first, last = get_years(lines[idx], ibm_prefix)
        if first is None or not first <= last <= ibm_last_year:
            return file_path, False, "Invalid IBM copyright years"
        idx += 1
        earliest_stfc_year = max(2024, first) if last >= 2024 else None

    if earliest_stfc_year is not None:
        if idx >= len(lines) or not lines[idx].startswith(stfc_prefix):
            return file_path, False, "Header STFC copyright line not found"
        first, last = get_years(lines[idx], stfc_prefix)
        if first is None or not earliest_stfc_year <= first <= last:
            return file_path, False, "Invalid STFC copyright years"
        idx += 1

    if "".join(lines[idx : idx + 8]) != apache_text:
        return file_path, False, f"Header apache text string doesn't match:\n {apache_text}"

    return file_path, passed, reason


def _main():
    default_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qiskit_machine_learning"
    )
    parser = argparse.ArgumentParser(description="Check file headers.")
    parser.add_argument(
        "paths",
        type=str,
        nargs="*",
        default=[default_path],
        help="Paths to scan by default uses ../qiskit_machine_learning from the script",
    )
    args = parser.parse_args()
    files = discover_files(args.paths, exclude_folders=[])
    with multiprocessing.Pool() as pool:
        res = pool.map(validate_header, files)
    failed_files = [x for x in res if x[1] is False]
    if len(failed_files) > 0:
        for failed_file in failed_files:
            sys.stderr.write(f"{failed_file[0]} failed header check because:\n")
            sys.stderr.write(f"{failed_file[2]}\n\n")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    _main()
