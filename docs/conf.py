import ast
import os
import warnings
from datetime import date
from pathlib import Path

from sphinx.deprecation import RemovedInSphinx10Warning
warnings.filterwarnings("ignore", category=RemovedInSphinx10Warning)

project = "httk-atomistic"
author = "The httk-atomistic AUTHORS"
copyright = f"{date.today().year}, {author}"

extensions = [
    # Core API docs
    "sphinx.ext.autodoc",        # pull docstrings
    "sphinx.ext.autosummary",    # API summary tables + stub gen
    "sphinx.ext.napoleon",       # Google/NumPy docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",        # math rendering via MathJax

    # Nice-to-haves
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",

    # Markdown + notebooks
    "myst_nb",                   # .ipynb support

    "autoapi.extension",
    "httk.core.docs.sphinx_ext",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "**/.ipynb_checkpoints"]

# Autosummary: generate stub pages automatically
autosummary_generate = True

# Autodoc defaults (tweak to taste)
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_typehints_format = "short"  # no-op under AutoAPI 3.8 (annotations render fully qualified); kept for intent
typehints_fully_qualified = False
typehints_document_rtype = True
typehints_defaults = "comma"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_attr_annotations = True

# MyST / Markdown configuration (math + nice syntax)
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
    "tasklist",
    "dollarmath",  # enables $...$ and $$...$$
]
myst_heading_anchors = 3

# Execute notebooks during the docs build and cache the results, so a notebook
# is verified rather than merely rendered: a cell that raises fails the build.
# Everything this needs (jupyter-cache, nbclient, ipykernel) already comes with
# myst-nb, so the "docs" extra needs nothing added. The cache lives under
# docs/_build, which `make docs-clean` removes.
nb_execution_mode = "cache"
# Cells default to myst-nb's 30 s timeout, which sits too close to the legitimate
# runtime of the heavier example notebooks under machine load; the timeout's job
# is to catch hangs, not to benchmark, so give it generous headroom.
nb_execution_timeout = 300
nb_execution_raise_on_error = True

html_theme = "furo"
html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
}

# Optional: helpful external linking (edit as needed)
# httk-atomistic subclasses public httk-core classes (Backend, View), so their
# Cross-project references resolve against the published httk documentation site.
# The base URL comes from the DOCS_BASE_URL Makefile variable (exported as
# HTTK_DOCS_BASE_URL); the default below keeps bare sphinx invocations working.
# Inventories are vendored in docs/_inventories/ so docs builds need no network
# access; link targets still point at the live sites. Refresh the committed
# inventories with `make docs-inventories`.
_docs_base_url = os.environ.get("HTTK_DOCS_BASE_URL", "https://docs.httk.org")

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", "_inventories/python.inv"),
    "httk-core": (f"{_docs_base_url}/httk-core/", "_inventories/httk-core.inv"),
}

autoapi_options = [
       "members",
       "undoc-members",
       "show-inheritance",
       "show-module-summary",
       "imported-members",
]
autoapi_root = "reference/autoapi"
autoapi_ignore = []  # include everything

autoapi_type = "python"
autoapi_dirs = ["../src/httk"]
autoapi_add_toctree_entry = True
autoapi_keep_files = True
autoapi_member_order = "bysource"
autoapi_python_class_content = "module"  # docstring under class, not merged from __init__
autoapi_python_use_implicit_namespaces = True
autoapi_template_dir = "_templates/autoapi"

nitpicky = True
nitpick_ignore = [
    ("py:class", "typing.Any"),
    ("py:class", "typing.Optional"),
    ("py:class", "typing.Union"),
    ("py:class", "Ellipsis"),
    # numpy is an optional dependency surfaced by the numeric layer.
    ("py:class", "numpy.ndarray"),
    # ase is an optional dependency surfaced by the integrations layer.
    ("py:class", "ase.Atoms"),
    ("py:obj", "ase.Atoms"),
    # pymatgen is an optional dependency surfaced by the integrations layer.
    ("py:class", "pymatgen.core.Structure"),
    ("py:obj", "pymatgen.core.Structure"),
    # OptimadeResource is new in the sibling httk-core workspace; the vendored
    # intersphinx inventory continues to describe the latest release.
    ("py:class", "httk.core.optimade.OptimadeResource"),
    # IdentitySkip is likewise new in the sibling core workspace and is rendered
    # unqualified when AutoAPI displays Annotated record fields.
    ("py:class", "IdentitySkip"),
    # Indexed/Unique markers on the id/immutable_id record fields render the same way.
    ("py:class", "Indexed"),
    ("py:class", "Unique"),
    ("py:class", "IdentitySkipWhenNone"),
    # The Inline and Large storage markers on stored record fields render the same way.
    ("py:class", "Inline"),
    ("py:class", "Large"),
    # StoredPropertyProjection is new in the sibling core workspace; the
    # committed release inventory cannot name it until core is released.
    ("py:class", "httk.core.storage.StoredPropertyProjection"),
    # The CIF number classes are likewise new in the sibling core workspace.
    ("py:class", "httk.core.DecimalScalar"),
    ("py:class", "httk.core.DecimalVector"),
    ("py:class", "httk.core.DecimalGap"),
    # ImportRecord is new in the sibling core workspace; it is the base of the
    # structure import records until core is released.
    ("py:class", "httk.core.ImportRecord"),
    ("py:obj", "httk.core.ImportRecord"),
    # ReferenceRecord is likewise new in the sibling core workspace; it is the
    # result type of cif_references until core is released.
    ("py:class", "httk.core.ReferenceRecord"),
    # The protocol property ``type`` is indexed through both its defining
    # module and the package re-export; qualified member links stay available.
    ("py:obj", "type"),
    # AutoAPI renders this TYPE_CHECKING-only record annotation without its
    # module qualification; the concrete record remains documented in the
    # storage records module.
    ("py:class", "NormalizedCompositionRecord"),
    # AutoAPI renders the private validated-proof annotation in public constructor
    # signatures; the class is deliberately undocumented.
    ("py:class", "_ValidatedASUProof"),
]
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# Cross-project references to httk-core objects resolve through intersphinx.
# AutoAPI cannot statically follow httk.core because it is a separate distribution
# sharing the PEP 420 "httk" namespace, so suppress that warning subtype.
# AutoAPI also indexes package re-exports, making the unqualified built-in
# ``type`` ambiguous once the protocol's public ``type`` property is present;
# qualified references remain checked by nitpicky mode.
suppress_warnings = ["myst.xref_missing", "autoapi.python_import_resolution", "ref.python"]

def skip_member(app, what, name, obj, skip, options):
    # Skip private members (those starting with _)
    if name.startswith('_'):
        return True
    return skip

# --- Generated example pages -------------------------------------------------
# One docs page per script in the repo's examples/ tree, written at
# builder-inited (i.e. before Sphinx reads sources). The module docstring
# becomes the page title (first line) plus prose; the code *below* the
# docstring is literal-included with an explicit ":lines: N-", so the docstring
# is never repeated inside the code block. Output mirrors the examples/
# directory layout, so nested examples cannot collide. Globbing "*.py" is what
# skips README.md and *.pyc; __init__.py and __pycache__ are skipped
# explicitly. Repo-agnostic: only paths relative to this conf.py are used.
# docs/examples/ is generated, gitignored, and removed by `make docs-clean`.
_EXAMPLES_SRC = Path(__file__).resolve().parent.parent / "examples"
_EXAMPLES_OUT = Path(__file__).resolve().parent / "examples"


def generate_example_pages(app):
    _EXAMPLES_OUT.mkdir(parents=True, exist_ok=True)
    sources = sorted(_EXAMPLES_SRC.rglob("*.py")) if _EXAMPLES_SRC.is_dir() else []
    entries = []
    for src in sources:
        if src.name == "__init__.py" or "__pycache__" in src.parts:
            continue
        text = src.read_text(encoding="utf-8")
        module = ast.parse(text)
        docstring = ast.get_docstring(module)  # cleandoc'ed: dedented, stripped
        # The docstring, when present, is always module.body[0]; code follows it.
        code_start = module.body[0].end_lineno + 1 if docstring is not None else 1
        lines = (docstring or "").splitlines()
        title = lines[0].strip() if lines else src.stem
        prose = "\n".join(lines[1:]).strip()
        has_code = any(line.strip() for line in text.splitlines()[code_start - 1 :])
        rel = src.relative_to(_EXAMPLES_SRC).with_suffix("")
        out = _EXAMPLES_OUT / (rel.as_posix() + ".md")
        out.parent.mkdir(parents=True, exist_ok=True)
        include = os.path.relpath(src, out.parent).replace(os.sep, "/")
        # An empty example (or one that is only a docstring) gets no code block:
        # literalinclude warns when a line spec pulls in nothing, and -W is fatal.
        code = f"```{{literalinclude}} {include}\n:language: python\n:lines: {code_start}-\n```" if has_code else ""
        blocks = [f"# {title}", prose, code]
        out.write_text("\n\n".join(block for block in blocks if block) + "\n", encoding="utf-8")
        entries.append(rel.as_posix())
    toctree = "```{toctree}\n:maxdepth: 1\n\n" + "\n".join(entries) + "\n```\n" if entries else ""
    intro = "Runnable scripts from the repository's `examples/` directory.\n"
    (_EXAMPLES_OUT / "index.md").write_text(f"# Examples\n\n{intro}\n{toctree}", encoding="utf-8")


def setup(sphinx):
    sphinx.connect('autoapi-skip-member', skip_member)
    sphinx.connect('builder-inited', generate_example_pages)
