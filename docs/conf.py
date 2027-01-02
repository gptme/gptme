# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import queue
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive
from sphinx.application import Sphinx

year = datetime.now(tz=timezone.utc).year
project = "gptme"
copyright = f"{year}, Erik Bjäreholt"
author = "Erik Bjäreholt"


class ChatDirective(Directive):
    required_arguments = 0
    optional_arguments = 0
    has_content = True

    def run(self):
        self.assert_has_content()
        # parse "User:", "Assistant:" and "System:" lines as chat messages
        # msgs = [
        #     {"role": line.split(":"), "content": line.split(":", 1)[1].strip()}
        #     for line in self.content
        #     if any(line.startswith(role) for role in ["User", "Assistant", "System"])
        # ]
        msgs = []
        for line in self.content:
            if any(
                line.lstrip().startswith(role)
                for role in ["User", "Assistant", "System"]
            ):
                role, content = line.split(":", 1)
                msgs.append({"role": role.strip(), "content": content.strip()})
            else:
                if msgs:
                    msgs[-1]["content"] += f"\n{line}"
                else:
                    raise Exception(f"no start of message found for line: {line}")

        for msg in msgs:
            if msg["role"] == "User":
                msg["role_style"] = "color: #5555cc;"
            elif msg["role"] == "Assistant":
                msg["role_style"] = "color: #44cc44"
            elif msg["role"] == "System":
                msg["role_style"] = "color: #AAAAAA"

            # if contains codeblocks, we want to put them into their own scrolling <pre> block
            msg["content"] = re.sub(
                r"\n```([^\n]*?)\n(.*?)\n\s*```",
                r'<div style="opacity: 0.8;"><div style="display: inline-block; margin-bottom: -.5px; margin-top: 1em; border: 0 #888 solid; border-width: 1px 1px 0 1px; border-radius: 3px 3px 0 0; padding: 0.3em 0.6em; font-size: 0.7em; background-color: #000; color: #FFF">\1</div>\n<pre style="background-color: #000; color: #ccc; margin-right: 1em; margin-top: 0; padding: 5px; margin-bottom: 0.5em; overflow: scroll;">\2\n</pre></div>',
                msg["content"],
                flags=re.DOTALL,
            ).rstrip()

        # set up table
        src = f'''
<table class="chat-example" style="width: 100%; margin-bottom: 1em">
  {
            "".join(
                f"""
<tr>
  <td style="text-align: right; padding: 0 1em 0 1em; width: 0.1%; font-weight: bold; {msg["role_style"]}">{msg["role"]}</td>
  <td>
    <pre style="margin-right: 1em; padding: 5px; margin-bottom: 0.5em; white-space: pre-wrap;">{msg["content"]}</pre>
  </td>
</tr>"""
                for msg in msgs
            )
        }
</table>
'''.strip()

        return [nodes.raw("", src, format="html")]


# Every page declares its target audience as file-wide metadata (``:audience: user``
# in RST, ``audience: user`` front matter in MyST), so editors and reviewers can keep
# power-user and developer detail off high-level pages. See contributing.rst.
DOC_AUDIENCES = ("user", "power-user", "developer")


def check_audience(app, env):
    from sphinx.util import logging as sphinx_logging

    logger = sphinx_logging.getLogger(__name__)
    # fragments pulled into other pages via ``.. include::`` aren't pages themselves
    included = set().union(*env.included.values())
    for docname in sorted(env.found_docs - included):
        meta = env.metadata.get(docname, {})
        if "orphan" in meta or docname.startswith(("releases/", "papers/")):
            continue
        audience = meta.get("audience")
        if audience not in DOC_AUDIENCES:
            logger.warning(
                f"missing or invalid audience {audience!r} "
                f"(expected one of: {', '.join(DOC_AUDIENCES)})",
                location=docname,
                type="gptme",
                subtype="audience",
            )


# Bare ``*`` in a line block starts inline emphasis, but an already-escaped ``\*``
# must be left alone or it renders as a visible backslash.
_BARE_ASTERISK = re.compile(r"(?<!\\)\*")


def escape_click_line_blocks(app, ctx, lines):
    # click's ``\b`` paragraphs render as RST line blocks, where a literal ``*`` (e.g.
    # systemd OnCalendar specs in gptme-agent's help) would start inline emphasis
    for i, line in enumerate(lines):
        if line.startswith("| "):
            lines[i] = "| " + _BARE_ASTERISK.sub(r"\*", line[2:])


# A quoted example value like 'https://a.org,tauri://localhost' in click option help
# is auto-linked by docutils as one (bogus) URL, which linkcheck then reports as
# broken. Render such values as inline literals in the docs; ``--help`` is unchanged.
_QUOTED_URL = re.compile(r"'([^'\s]+://[^'\s]*)'")


def literalize_quoted_urls(app, ctx, lines):
    for i, line in enumerate(lines):
        lines[i] = _QUOTED_URL.sub(r"``\1``", line)


def drop_excluded_linkcheck_docs(app, doctree, docname):
    """Keep links from ``linkcheck_exclude_documents`` out of the linkcheck queue.

    Sphinx only skips those links at check time, after queueing them. While a
    host is rate-limiting, every queued link for that host still costs a worker
    a 1s sleep, and the release notes queue ~6.8k github.com links, so a single
    GitHub 429 stalls the run for many minutes. Drop them at collection time
    instead (``doctree-resolved`` fires after the linkcheck collector has run).
    """
    if app.builder.name != "linkcheck":
        return
    if not any(
        re.match(pat, docname) for pat in app.config.linkcheck_exclude_documents
    ):
        return
    hyperlinks = app.builder.hyperlinks
    for uri in [uri for uri, link in hyperlinks.items() if link.docname == docname]:
        del hyperlinks[uri]


def sitemap_include_unwritten_docs(app, exception):
    """List every document in the sitemap, not only the pages written this run.

    sphinx-sitemap queues a page from ``html-page-context``, i.e. only when it is
    written. An incremental rebuild (``make site`` re-runs ``make docs``) rewrites
    just the indices, so the published sitemap ended up with py-modindex alone.
    Runs before sphinx-sitemap's own ``build-finished`` handler (priority 500).
    """
    links = getattr(app, "sitemap_links", None)
    if exception or links is None or app.builder.name != "html":
        return
    from sphinx_sitemap import is_excluded

    entries = {}
    while True:
        try:
            link, last_updated = links.get_nowait()
        except queue.Empty:
            break
        entries[link] = last_updated
    suffix = app.config.html_file_suffix or ".html"
    for docname in app.env.found_docs:
        link = docname + suffix
        if link not in entries and not is_excluded(link, app.config.sitemap_excludes):
            entries[link] = None
    for item in sorted(entries.items()):
        links.put(item)


# Pin the shared dashboard package so published builds are reproducible.
_CODESIZE_SOURCE = (
    "git+https://github.com/gptme/gptme-contrib.git@449afc816aeb3db8ffc04931bbfff35fa1efc6af"
    "#subdirectory=packages/gptme-dashboard"
)


def generate_arewetiny_report(app: Sphinx) -> None:
    """Generate the shared report before Sphinx reads the arewetiny page."""
    docs = Path(app.srcdir)
    output = docs / "_build" / "arewetiny.inc"
    result = subprocess.run(
        [
            "uvx",
            "--python",
            sys.executable,
            "--from",
            _CODESIZE_SOURCE,
            "gptme-dashboard",
            "codesize",
            "--repo",
            str(docs.parent),
            "--code-only",
            "--groups",
            str(docs / "codesize-groups.json"),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=180,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # The RST page supplies the top-level heading for the included report.
    report = result.stdout.partition("\n")[2]
    report = re.sub(r"^## ", "# ", report, flags=re.MULTILINE)
    output.write_text(report, encoding="utf-8")


def attach_arewetiny_sections(app: Sphinx, doctree: nodes.document) -> None:
    if app.env.docname == "arewetiny":
        # The include parser creates nested sections in a temporary document.
        # Autosectionlabel walks their parents up to the real document.
        for section in doctree.findall(nodes.section):
            section.document = doctree


def setup(app):
    app.add_directive("chat", ChatDirective)
    app.connect("builder-inited", generate_arewetiny_report)
    app.connect("doctree-read", attach_arewetiny_sections, priority=100)
    app.connect("env-check-consistency", check_audience)
    app.connect("sphinx-click-process-description", escape_click_line_blocks)
    app.connect("sphinx-click-process-epilog", escape_click_line_blocks)
    app.connect("sphinx-click-process-options", literalize_quoted_urls)
    app.connect("doctree-resolved", drop_excluded_linkcheck_docs)
    app.connect("build-finished", sitemap_include_unwritten_docs, priority=400)


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.extlinks",
    "sphinx.ext.autosectionlabel",
    "sphinxcontrib.mermaid",
    "sphinx_click",
    "sphinxcontrib.programoutput",
    "sphinxcontrib.asciinema",
    "sphinx_sitemap",
    "sphinx_llms_txt",
    "sphinxext.opengraph",
]

# Intersphinx mapping for cross-references to Python standard library
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

html_baseurl = "https://gptme.org/docs/"  # used to build sitemap
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "search.html",
    "genindex.html",
]

# OpenGraph + <meta name="description"> so shared docs links get a preview card.
# og:description and the meta description are generated from each page's text.
ogp_site_url = html_baseurl
ogp_site_name = "gptme"
ogp_image = "https://gptme.org/media/logo.png"  # same card image as the landing page
ogp_image_alt = "gptme logo"
ogp_enable_meta_description = True
ogp_social_cards = {"enable": False}  # static ogp_image; avoids a matplotlib dependency

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "lessons/**"]

extlinks = {
    "issue": ("https://github.com/gptme/gptme/issues/%s", "issue #%s"),
}

# Prefix each section label with the name of the document it is in, followed by a colon.
# For example, index:Introduction for a section called Introduction that appears in document index.rst.
# Useful for avoiding ambiguity when the same section heading appears in different documents.
autosectionlabel_prefix_document = True

# Only autolabel sections up to a certain depth to avoid conflicts with generated CLI docs
autosectionlabel_maxdepth = 2

autodoc_typehints_format = "short"
autodoc_class_signature = "separated"
napoleon_attr_annotations = False

# -- linkcheck builder --------------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-the-linkcheck-builder
#
# Auto-generated release notes: ~4k commit/compare links plus ~2.7k issue/PR
# links, all generated from real refs. Checking them takes longer than the CI
# job budget and gets the runner throttled by github.com, so skip them (see
# drop_excluded_linkcheck_docs for why they're also kept out of the queue).
linkcheck_exclude_documents = [r"releases/.*"]
# Sites that block automated/headless requests (auth walls, bot protection) —
# these return non-2xx to the linkcheck crawler even though the links are fine
# for a real browser. Match by regex so query strings/anchors don't matter.
# GitHub issue/PR/discussion links in hand-written docs are deliberately NOT
# ignored here: they're worth validating (a mistyped number is a real bug).
linkcheck_ignore = [
    r"https://(x|twitter)\.com/.*",  # requires auth to view
    r"https://discord\.(gg|com)/.*",  # invite links, often expire/require auth
    r"http://localhost.*",  # local dev references, not reachable from CI
    r"https://activitywatch\.net/.*",  # Cloudflare bot protection 403s CI runners
    r"https://(console\.)?x\.ai/?.*",  # Cloudflare bot protection (403)
    r"https://lovable\.dev/?.*",  # Cloudflare bot protection (403)
    r"https://news\.ycombinator\.com/.*",  # throttles crawlers (419/429)
    r"https://mcp\.so/?.*",  # bot protection 403s CI runners
    r"https://deepwiki\.com/?.*",  # throttles CI runners (429)
    r"https://(www\.)?reddit\.com/.*",  # blocks datacenter IPs (403)
    r"https://app\.requesty\.ai/.*",  # SPA dashboard: server 404s client-side routes
    r"llms(-full)?\.txt$",  # generated into the build output by sphinx-llms-txt
    # github.com 429s CI runners on blob/tree pages, failing runs on links nobody
    # touched. scripts/check_docs_repo_links.py checks these paths against git
    # instead (run by `make docs-linkcheck`).
    r"https://github\.com/gptme/[^/]+/(blob|tree)/master/.*",
    # Third-party blob/tree pages hit the same throttle: the OpenShell provider
    # links in evals.rst failed linkcheck with 429 on unrelated PRs (#5037,
    # #5072) and passed on re-run. No git-based check exists for other repos,
    # so skip third-party pages rather than gate PRs on them. Keep gptme links
    # to non-master refs checked: the git-based checker only covers master.
    r"https://github\.com/(?!(?i:gptme)/)[^/]+/[^/]+/(blob|tree)/.*",
    # gptme-contrib repo pages (root + any sub-path) recurrently 429 CI (#4233,
    # #4274). No issue/PR links to gptme-contrib exist in hand-written docs, so
    # blanket-excluding the repo does not reduce correctness checking.
    r"https://github\.com/gptme/gptme-contrib(/.*)?$",
    # Topic discovery pages throttle CI crawlers (429); they are not repo refs.
    # Keep repository, issue, PR, and discussion links checked.
    r"https://github\.com/topics/[^/?#]+/?(?:[?#].*)?$",
    # Placeholder repo in the `gptme --help` examples (rendered by sphinx-click).
    r"https://github\.com/org/repo(/.*)?$",
]
# GitHub renders README heading anchors as "user-content-*" ids (resolved by JS),
# so the anchor check always fails; still check that the page itself exists.
# The gptme-contrib dashboard is generated, and its deploy leaves out the community
# section when the plugin index can't be fetched; still check that the page exists.
linkcheck_anchors_ignore_for_url = [
    r"https://github\.com/.*",
    r"https://gptme\.github\.io/gptme-contrib/$",
]
linkcheck_timeout = 10
linkcheck_retries = 2
# Cap the exponential backoff on 429s without a Retry-After header: a throttled
# run then reports the affected links as broken instead of hitting the job timeout.
linkcheck_rate_limit_timeout = 60
linkcheck_workers = 4

nitpicky = True
nitpick_ignore = [
    ("py:class", "collections.abc.Generator"),
    ("py:class", "collections.abc.Callable"),
    ("py:class", "pathlib.Path"),
    # TYPE_CHECKING-only types of private runtime fields on ToolUse
    ("py:class", "LoadDefinition"),
    ("py:class", "RegistryResolution"),
    # TYPE_CHECKING-only types of CommandContext.ask, named without their module
    ("py:class", "ElicitationRequest"),
    ("py:class", "ElicitationResponse"),
    ("py:class", "pathlib._local.Path"),
    ("py:class", "flask.app.Flask"),
    ("py:class", "gptme.tools.python.T"),
    ("py:class", "threading.Thread"),
    ("py:class", "gptme.tools.computer.ScalingSource"),
    ("py:class", "gptme.tools.computer.ScreenRecording"),
    ("py:class", "gptme.tools.convert._DestinationBaseline"),
    ("py:class", "gptme.config.RagConfig"),
    ("py:class", "ToolFormat"),
    ("py:class", "ConfirmFunc"),
    ("py:class", "Path"),
    ("py:class", "PIL.Image.Image"),
    ("py:class", "gptme.tools.subagent.SubtaskDef"),
    ("py:class", "gptme.tools.subagent.types.Subagent"),
    ("py:class", "gptme.tools.shell.BackgroundJob"),
    ("py:class", "gptme.tools.shell.ShellSession"),
    # TeeIO.__init__ takes the internal per-cell output scope, which has no API page.
    ("py:class", "gptme.util.output_scope.OutputScope"),
    # What append knows about the file is private too.
    ("py:class", "gptme.tools.save._AppendTarget"),
    # Save's confirmation baseline is private, not a public autodoc target.
    ("py:class", "gptme.tools.save._SaveBaseline"),
    # replace_lesson_index (tools/lessons.py) takes the internal index type,
    # which has no API documentation target.
    ("py:class", "gptme.lessons.index.LessonIndex"),
    # convert/patch_many docstrings: these converter implementation types have
    # no API documentation targets, and Patch is re-exported from patch.py.
    ("py:class", "gptme.tools.convert.ConversionResult"),
    ("py:class", "gptme.tools.convert.ToolAvailability"),
    ("py:class", "gptme.tools.convert.Converter"),
    ("py:class", "Patch"),
    # Phase 1 async subagent types
    ("py:class", "gptme.tools.subagent.ReturnType"),
    ("py:class", "gptme.tools.subagent.BatchJob"),
    ("py:class", "gptme.tools.subagent.SubagentBudget"),
    ("py:class", "gptme.tools.subagent.types.SubtaskDef"),
    ("py:class", "gptme.tools.subagent.types.SubagentBudget"),
    ("py:class", "gptme.tools.subagent.batch.BatchJob"),
    # Hook confirmation system types
    ("py:class", "gptme.hooks.confirm.ToolConfirmHook"),
    ("py:class", "gptme.hooks.elicitation.ElicitationHook"),
    # computer transport abstraction types
    ("py:class", "Action"),
    # hook/command types referenced in new tool docstrings
    ("py:class", "gptme.hooks.elicitation.ElicitationRequest"),
    ("py:class", "gptme.hooks.types.StopPropagation"),
    ("py:class", "gptme.commands.base.CommandContext"),
    # ToolSpec now exposes explicit __init__ type aliases for the documented
    # bare-callable plugin API; these are internal aliases, not public docs targets.
    ("py:class", "ToolFunctionInput"),
    ("py:class", "InitFunc"),
    ("py:class", "ExecuteFunc"),
    ("py:class", "HookFunc"),
    # Profile is TYPE_CHECKING-only in prompts/__init__.py; not visible to autodoc
    ("py:class", "Profile"),
    # EmptyStreamError.__init__ signature refs MessageMetadata (a TypedDict in
    # gptme.message) which is not autodoc'ed anywhere in the API pages.
    ("py:class", "gptme.message.MessageMetadata"),
    # docstring references in API pages (docs/api/) that autodoc can't resolve:
    # re-exported functions documented under their public path, and napoleon
    # parsing descriptive return/field text as types
    ("py:func", "gptme.commands.base.register_command"),
    ("py:func", "gptme.hooks.registry.register_hook"),
    ("py:mod", "gptme.dirs"),
    ("py:class", "Environment type"),
    ("py:class", "Link text for the index line"),
    ("py:class", "RecallBackend"),
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
# tokens.css is the gptme.org design tokens file, shared so the docs follow the site's colors and
# fonts (mapped onto the theme in _static/custom.css).
html_static_path = ["_static", "../site/next/src/styles/tokens.css"]
html_css_files = ["tokens.css", "custom.css"]

html_title = "gptme"
# The site header's mark (media/icon.svg) plus a "gptme" wordmark (theme "logo.text" below), instead of
# the large mascot image.
html_logo = "../media/icon.svg"
html_favicon = "../media/icon.svg"

# pydata-sphinx-theme seeds the page's theme mode from this; left unset it is "",
# which logs "Got invalid theme mode" on every first page load.
html_context = {"default_mode": "auto"}

html_theme_options = {
    # Disable PyData’s hidden navbar so its duplicate toggles cannot capture
    # the sidebar handlers intended for the visible Sphinx Book Theme buttons.
    "navbar_persistent": [],
    "repository_url": "https://github.com/gptme/gptme",
    # Theme defaults to "main" when unset; gptme's default branch is master.
    "repository_branch": "master",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": True,
    # "extra_navbar": """
    # <p>
    #     Back to <a href="https://github.com/gptme/gptme">GitHub</a>
    # </p>""",
    # Left sidebar: expand top-level pages only; subpages unfold when navigated into.
    "show_navbar_depth": 1,
    # Right sidebar: show sections and subsections of the current page.
    "show_toc_level": 2,
    "logo": {"text": "gptme"},
    "icon_links": [
        {
            "name": "gptme.org",
            "url": "https://gptme.org/",
            "icon": "fa-solid fa-house",
            "type": "fontawesome",
        },
    ],
    # Code blocks are the site's terminal card, dark in both themes (custom.css), so both modes use the
    # same dark highlighting.
    "pygments_light_style": "github-dark",
    "pygments_dark_style": "github-dark",
}

# Cloudflare Web Analytics: cookieless page views for gptme.org (incl. /docs/).
html_js_files = [
    (
        "https://static.cloudflareinsights.com/beacon.min.js",
        {
            "defer": "defer",
            "data-cf-beacon": '{"token": "eda0bf4f83cc4d48817a028cdede9a51"}',
        },
    ),
]
