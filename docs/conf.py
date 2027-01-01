# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOXYGEN_XML = ROOT / "build" / "docs" / "doxygen" / "xml"

project = "cuLaunch"
author = "Christian Buchner"
copyright = "2026, Christian Buchner"
version = "0.2.1"
release = "0.2.1"

extensions = [
    "myst_parser",
    "breathe",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}
master_doc = "index"
exclude_patterns = ["_build", "Doxyfile", "requirements.txt"]
nitpicky = False

breathe_projects = {"cuLaunch": str(DOXYGEN_XML)}
breathe_default_project = "cuLaunch"
breathe_show_include = False

myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence", "deflist"]

html_theme = "furo"
html_title = "cuLaunch 0.2.1 documentation"
html_baseurl = "https://cbuchner1.github.io/cuLaunch/"
html_static_path = []
