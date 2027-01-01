"""Setup functionality for gptme configuration and completions."""

import importlib.metadata
import importlib.util
import os
import shlex
import shutil
from collections.abc import Sequence
from pathlib import Path

from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from ..config import (
    ChatConfig,
    Config,
    config_path,
    get_config,
    save_default_model,
    save_provider_config,
    set_config_value,
)
from ..config.models import ProviderConfig
from ..config.user import get_user_config_paths
from ..llm import get_model_from_api_key, list_available_providers
from ..llm.local_discovery import (
    DiscoveryResult,
    context_window_problem,
    running_local_servers,
    save_discovered_provider,
)
from ..llm.models import (
    PROVIDERS,
    get_default_model,
    get_model,
    get_recommended_model,
)
from ..util import console, path_with_tilde
from ..util.install import get_browser_setup_commands


def setup():
    """Setup gptme with completions, configuration, and project setup."""

    # 1. Show user configuration status
    _show_user_config_status()

    # 2. Project setup
    _setup_project()

    # 3. Optional dependencies
    _check_optional_dependencies()

    # 4. Pre-commit setup
    _suggest_precommit()

    # 5. Shell completions
    _setup_completions()

    console.print(
        Panel.fit(
            "[bold green]✅ Setup complete![/bold green]\n"
            "You can now use gptme with improved configuration.",
            style="green",
            padding=(0, 1),
        )
    )


def _detect_shell() -> str | None:
    """Detect the current shell."""
    shell = os.environ.get("SHELL", "").split("/")[-1]
    return shell if shell in ["fish", "bash", "zsh"] else None


def _is_wayland_environment() -> bool:
    """Detect if we're running in a Wayland environment."""
    return (
        os.environ.get("XDG_SESSION_TYPE") == "wayland"
        or os.environ.get("WAYLAND_DISPLAY") is not None
    )


def _setup_completions():
    """Setup shell completions."""
    shell = _detect_shell()
    if not shell:
        console.print("[red]❌ Could not detect shell type for completions[/red]")
        console.print()
        return

    _install_click_completions(shell)

    console.print()


def _generate_click_completion(shell: str, prog_name: str = "gptme") -> str | None:
    """Generate Click shell completion script for the given shell.

    Uses Click's built-in shell completion templates (Click 8.0+).
    Generates the script in-process without spawning a subprocess.
    """
    try:
        from click.shell_completion import get_completion_class
    except ImportError:
        return None

    cls = get_completion_class(shell)
    if cls is None:
        return None

    identifier = prog_name.replace("-", "_").replace(".", "_")
    complete_var = f"_{identifier.upper()}_COMPLETE"
    func_name = f"_{identifier}_completion"

    template = cls.source_template
    if shell == "fish":
        # Click's template splits every comma, truncating comma-separated values.
        template = template.replace(
            'string split "," $completion', 'string split -m 1 "," $completion'
        )
    return template % {
        "complete_func": func_name,
        "complete_var": complete_var,
        "prog_name": prog_name,
    }


def _install_click_completions(shell: str) -> None:
    """Install completions for the installed distribution, without importing CLIs.

    Optional entry points may not have their extras installed. Generating source
    only needs their names; importing them here would make setup require every
    extra (or, for ACP, risk starting a stdio protocol transport).
    """
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    directories = {
        "fish": config_home / "fish/completions",
        "bash": data_home / "bash-completion/completions",
        "zsh": data_home / "zsh/completions",
    }
    directory = directories[shell]
    # ACP is a stdio transport with no CLI options. Argparse CLIs get static
    # scripts generated from their parsers: a Click script would run them on Tab.
    from .argparse_completion import (
        ARGPARSE_MARKER,
        ARGPARSE_PARSERS,
        generate_argparse_completion,
        load_parser,
    )

    def destination_for(name: str) -> Path:
        if shell == "zsh":
            return directory / f"_{name}"
        return directory / (name + (".fish" if shell == "fish" else ""))

    scripts: dict[str, str | None] = {}
    skipped: list[str] = []
    for ep in importlib.metadata.distribution("gptme").entry_points:
        if ep.group != "console_scripts" or ep.name == "gptme-acp":
            continue
        if ep.name in ARGPARSE_PARSERS:
            parser = load_parser(ep.name)
            if parser is None:
                skipped.append(ep.name)
            else:
                scripts[ep.name] = generate_argparse_completion(shell, ep.name, parser)
        else:
            scripts[ep.name] = _generate_click_completion(shell, ep.name)
    updates: dict[Path, str] = {}
    for name, script in scripts.items():
        if script is None:
            console.print(
                f"[red]❌ Unsupported completion shell: {escape(shell)}[/red]"
            )
            return
        destination = destination_for(name)
        if (
            not destination.exists()
            or destination.read_text(encoding="utf-8") != script
        ):
            updates[destination] = script
    # A script this installer generated earlier would keep completing a CLI
    # whose parser can no longer be loaded. The user may have edited it since,
    # so it is reported rather than deleted: the header only says where the
    # file started, not that the current content is ours.
    stale = [
        path
        for path in map(destination_for, skipped)
        if path.is_file() and ARGPARSE_MARKER in path.read_text(encoding="utf-8")
    ]
    if updates:
        if not Confirm.ask(
            f"Install/update {shell} completions for all gptme CLIs?", default=True
        ):
            return
        directory.mkdir(parents=True, exist_ok=True)
        for destination, script in updates.items():
            # Old Fish installs symlink into a source checkout. Never write
            # through that link and overwrite the source (or another install).
            if destination.is_symlink():
                destination.unlink()
            destination.write_text(script, encoding="utf-8")
    console.print(
        f"[green]✅ {shell.capitalize()} completions up to date[/green] [dim]({escape(str(path_with_tilde(directory)))})[/dim]"
    )
    if skipped:
        console.print(
            f"   [yellow]Skipped {', '.join(sorted(skipped))}: optional dependencies not installed[/yellow]"
        )
        for path in stale:
            console.print(
                f"   [yellow]Existing completion left in place: {escape(str(path_with_tilde(path)))}[/yellow]"
                " [dim](delete it if it is stale)[/dim]"
            )
    if shell == "zsh":
        console.print(
            "   Add this to ~/.zshrc before compinit, if not already present:"
        )
        # Plain text: Rich would wrap a long path or strip [bracketed] parts
        # as markup, and the pasted command would point fpath elsewhere.
        console.print(
            f"   fpath=({shlex.quote(str(directory))} $fpath)",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
    elif shell == "bash":
        console.print(
            "   Bash requires bash-completion; alternatively source the generated files in ~/.bashrc."
        )
    console.print("   Restart your shell to enable updated completions.")


def _show_user_config_status():
    """Show current user configuration status."""
    config = get_config()

    # Show default model
    model_table = Table(show_header=False, box=None, padding=(0, 1))
    model_table.add_column("Property", style="cyan")
    model_table.add_column("Value", style="white")

    try:
        model = get_default_model()
        if model:
            model_table.add_row("Default model", f"[bold]{escape(model.full)}[/bold]")
            model_table.add_row("Provider", escape(model.provider))
            model_table.add_row("Context", f"{model.context:,} tokens")
            model_table.add_row("Streaming", "✅" if model.supports_streaming else "❌")
            model_table.add_row("Vision", "✅" if model.supports_vision else "❌")
        else:
            model_table.add_row("Status", "[red]❌ No default model configured[/red]")
    except Exception as e:
        model_table.add_row(
            "Status", f"[red]❌ Error getting default model: {escape(str(e))}[/red]"
        )

    console.print(model_table)
    console.print()

    # Show configured providers (check for API keys)
    api_table = Table(title="API Keys Status", show_header=True, box=None)
    api_table.add_column("Provider", style="cyan", no_wrap=True)
    api_table.add_column("Status", justify="center")

    # Get all built-in providers
    all_providers = PROVIDERS
    available_providers = list_available_providers()
    available_provider_names = {provider for provider, _ in available_providers}

    missing_providers = []
    for provider in all_providers:
        # Generate display name
        display_name = provider.replace("-", " ").title()
        if provider == "azure":
            display_name = "Azure OpenAI"
        elif provider == "xai":
            display_name = "XAI"

        if provider in available_provider_names:
            api_table.add_row(display_name, "[green]✅[/green]")
        else:
            api_table.add_row(display_name, "[red]❌[/red]")
            missing_providers.append(display_name)

    console.print(api_table)

    # Offer to help set up missing API keys
    if missing_providers:
        console.print()
        if Confirm.ask("Would you like to set up an API key now?", default=False):
            try:
                provider, api_key = ask_for_api_key()
                console.print(
                    f"[green]✅ Successfully configured {escape(provider)}![/green]"
                )
                console.print(
                    "   [yellow]You may need to restart gptme for changes to take effect.[/yellow]"
                )
            except KeyboardInterrupt:
                console.print("\n[red]❌ API key setup cancelled.[/red]")
            except Exception as e:
                console.print(
                    f"[red]❌ Error setting up API key: {escape(str(e))}[/red]"
                )

    console.print()

    # Show extra features
    features_table = Table(title="Extra Features", show_header=True, box=None)
    features_table.add_column("Feature", style="cyan")
    features_table.add_column("Status", justify="center")

    features = {
        "GPTME_DING": "Bell sound on completion",
        "GPTME_CONTEXT_TREE": "Context tree visualization",
        "GPTME_AUTOCOMMIT": "Automatic git commits",
    }

    for env_var, description in features.items():
        enabled = config.get_env_bool(env_var, False)
        status = "[green]✅[/green]" if enabled else "[red]❌[/red]"
        features_table.add_row(description, status)

    console.print(features_table)
    console.print()

    if Confirm.ask("Would you like to configure extra features?", default=False):
        _configure_extra_features(features)

    console.print()


def _setup_project() -> bool:
    """Setup project configuration. Returns True if already configured."""
    cwd = Path.cwd()
    gptme_toml = cwd / "gptme.toml"
    github_gptme_toml = cwd / ".github" / "gptme.toml"

    is_configured = gptme_toml.exists() or github_gptme_toml.exists()

    if is_configured:
        # Show condensed status for already configured projects
        existing_file = gptme_toml if gptme_toml.exists() else github_gptme_toml
        console.print(
            f"[green]✅ Project Setup[/green] [dim]({existing_file.name})[/dim]"
        )
        return True

    # Show full setup panel for unconfigured projects
    console.print(
        Panel.fit(
            Text("📁 Project Setup", style="bold magenta"),
            style="magenta",
            padding=(0, 2),
        )
    )

    console.print("[yellow]No gptme.toml found in current directory[/yellow]")

    if Confirm.ask("Create a gptme.toml file for this project?", default=False):
        # Create basic gptme.toml
        config_content = """# gptme project configuration
# See https://gptme.org/docs/config.html for more options

prompt = "This is my project"

# Files to include in context by default
files = ["README.md"]

# Uncomment to enable RAG (Retrieval-Augmented Generation)
# [rag]
# enabled = true
"""

        gptme_toml.write_text(config_content, encoding="utf-8")
        console.print(f"[green]✅ Created {escape(str(gptme_toml))}[/green]")
        console.print(
            "   [dim]Edit this file to customize your project's gptme configuration[/dim]"
        )

        # Show a preview of the created config
        console.print("\n[bold]Preview of created `gptme.toml`:[/bold]")
        console.print(
            Syntax(config_content, "toml", theme="monokai", line_numbers=True),
        )

    console.print()
    return False


def _suggest_precommit() -> bool:
    """Suggest setting up pre-commit. Returns True if already configured."""
    cwd = Path.cwd()
    precommit_config = cwd / ".pre-commit-config.yaml"

    if precommit_config.exists():
        # Show condensed status for already configured pre-commit
        console.print(
            "[green]✅ Pre-commit Setup[/green] [dim](.pre-commit-config.yaml)[/dim]"
        )
        return True

    # Check if this looks like a Python project
    has_python_files = any(cwd.glob("*.py")) or any(cwd.glob("**/*.py"))
    has_git = (cwd / ".git").exists()

    if not has_git:
        console.print(
            "[blue]ℹ️  Pre-commit Setup[/blue] [dim](not a git repository)[/dim]"
        )
        console.print()
        return False

    if not has_python_files:
        console.print(
            "[blue]ℹ️  Pre-commit Setup[/blue] [dim](no Python files detected)[/dim]"
        )
        console.print()
        return False

    # Show full setup panel for unconfigured pre-commit
    console.print(
        Panel.fit(
            Text("🔍 Pre-commit Setup", style="bold yellow"),
            style="yellow",
            padding=(0, 2),
        )
    )

    console.print(
        "[green]This appears to be a Python project in a git repository[/green]"
    )

    if Confirm.ask("Would you like help setting up pre-commit hooks?", default=False):
        console.print()
        console.print(
            Panel.fit(
                "[bold]💡 You can ask gptme to help you set up pre-commit:[/bold]\n\n"
                "[cyan]Examples:[/cyan]\n"
                "• [dim]'Set up pre-commit with ruff, mypy, and black'[/dim]\n"
                "• [dim]'Add pre-commit hooks for Python linting and formatting'[/dim]\n"
                "• [dim]'Configure pre-commit for this project'[/dim]",
                title="💡 Suggestion",
                border_style="blue",
            )
        )

    console.print()
    return False


def _configure_extra_features(features: dict[str, str]):
    """Configure extra features interactively."""
    console.print(
        Panel.fit(
            Text("🔧 Configure Extra Features", style="bold cyan"),
            style="cyan",
            padding=(0, 2),
        )
    )

    config = get_config()
    changes_made = False

    for env_var, description in features.items():
        current_enabled = config.get_env_bool(env_var, False)
        status = "[green]enabled[/green]" if current_enabled else "[red]disabled[/red]"

        console.print(f"\n[bold]{description}[/bold]")
        console.print(f"  Currently: {status}")

        if Confirm.ask(f"  Enable {description.lower()}?", default=current_enabled):
            if not current_enabled:
                set_config_value(f"env.{env_var.removeprefix('GPTME_')}", "1")
                console.print(f"  [green]✅ Enabled {description.lower()}[/green]")
                changes_made = True
            else:
                console.print("  [blue]ℹ️  Already enabled[/blue]")
        else:
            if current_enabled:
                set_config_value(f"env.{env_var.removeprefix('GPTME_')}", "0")
                console.print(f"  [red]❌ Disabled {description.lower()}[/red]")
                changes_made = True
            else:
                console.print("  [blue]ℹ️  Remains disabled[/blue]")

    console.print()
    if changes_made:
        console.print(
            Panel.fit(
                f"[green]✅ Configuration saved to[/green] [dim]{escape(str(config_path))}[/dim]\n"
                "[yellow]Changes will take effect for new gptme sessions[/yellow]",
                border_style="green",
            )
        )
    else:
        console.print("[blue]ℹ️  No changes made[/blue]")


def _check_optional_dependencies():
    """Check for optional dependencies and show their status."""
    # Define optional dependencies with their purpose and installation instructions
    dependencies = [
        {
            "name": "playwright",
            "check_type": "python",
            "purpose": "Advanced web browsing with browser automation",
            "install": get_browser_setup_commands(),
        },
        {
            "name": "lynx",
            "check_type": "command",
            "purpose": "Basic web browsing (fallback for browser tool)",
            "install": "brew install lynx  # macOS\nsudo apt install lynx  # Ubuntu/Debian",
        },
        {
            "name": "pdftotext",
            "check_type": "command",
            "purpose": "PDF text extraction",
            "install": "brew install poppler  # macOS\nsudo apt install poppler-utils  # Ubuntu/Debian",
        },
        {
            "name": "gh",
            "check_type": "command",
            "purpose": "GitHub CLI operations",
            "install": "brew install gh  # macOS\nsudo apt install gh  # Ubuntu/Debian",
        },
        {
            "name": "tmux",
            "check_type": "command",
            "purpose": "Terminal multiplexing for long-running processes",
            "install": "brew install tmux  # macOS\nsudo apt install tmux  # Ubuntu/Debian",
        },
    ]

    # Only check wl-clipboard in Wayland environments
    # Note: wl-clipboard package provides wl-copy and wl-paste executables, not wl-clipboard
    if _is_wayland_environment():
        dependencies.append(
            {
                "name": "wl-clipboard",
                "check_type": "command",
                "check_command": "wl-copy",  # Actual executable name
                "purpose": "Clipboard operations on Wayland",
                "install": "sudo apt install wl-clipboard  # Ubuntu/Debian",
            }
        )

    deps_table = Table(show_header=True, box=None)
    deps_table.add_column("Dependency", style="cyan", no_wrap=True)
    deps_table.add_column("Status", justify="center", width=8)
    deps_table.add_column("Purpose", style="dim")

    missing_deps = []

    for dep in dependencies:
        # Use check_command if provided, otherwise use name
        check_name = dep.get("check_command", dep["name"])
        is_available = _check_dependency(check_name, dep["check_type"])
        status = "[green]✅[/green]" if is_available else "[red]❌[/red]"
        deps_table.add_row(dep["name"], status, dep["purpose"])

        if not is_available:
            missing_deps.append(dep)

    if missing_deps:
        console.print(
            Panel.fit(
                Text("📦 Optional Dependencies", style="bold purple"),
                style="purple",
                padding=(0, 2),
            )
        )

        console.print(deps_table)
        console.print(
            f"\n[yellow]💡 {len(missing_deps)} optional dependencies are missing.[/yellow]"
        )
        console.print(
            "[dim]These are not required but enable additional features.[/dim]"
        )

        # Show installation instructions for missing dependencies
        if Confirm.ask(
            "\nShow installation instructions for missing dependencies?", default=False
        ):
            install_table = Table(
                title="Installation Instructions", show_header=True, box=None
            )
            install_table.add_column("Dependency", style="cyan")
            install_table.add_column("Install Command", style="green")

            for dep in missing_deps:
                install_table.add_row(dep["name"], escape(dep["install"]))

            console.print()
            console.print(install_table)
    else:
        console.print("[green]✅ All optional dependencies are installed![/green]")


def _check_dependency(name: str, check_type: str) -> bool:
    """Check if a dependency is available."""
    if check_type == "command":
        return shutil.which(name) is not None
    if check_type == "python":
        try:
            return importlib.util.find_spec(name) is not None
        except ImportError:
            return False
    return False


def _prompt_api_key() -> tuple[str, str, str]:  # pragma: no cover
    """Prompt user for API key and validate it."""
    from ..llm.validate import PROVIDER_DOCS, validate_api_key

    console.print("Paste your API key [dim](We will auto-detect the provider)[/dim]")
    api_key = Prompt.ask("API key", password=True).strip()

    # First check format
    if (found_model_tuple := get_model_from_api_key(api_key)) is None:
        console.print("[red]Invalid API key format. Please try again.[/red]")
        console.print(
            "[dim]Supported formats: OpenAI (sk-...), Anthropic (sk-ant-...), "
            "OpenRouter (sk-or-...), Gemini (AIza... or AQ....), Groq (gsk_...)[/dim]"
        )
        return _prompt_api_key()

    api_key, provider, env_var = found_model_tuple

    # Validate key by making a test request
    console.print(f"[dim]Validating {provider} API key...[/dim]")
    is_valid, error_msg = validate_api_key(api_key, provider)

    if not is_valid:
        console.print(f"[red]❌ API key validation failed: {escape(error_msg)}[/red]")
        doc_url = PROVIDER_DOCS.get(provider, "")
        if doc_url:
            console.print(f"[dim]Get a valid key at: {doc_url}[/dim]")
        console.print()
        return _prompt_api_key()

    if error_msg:
        console.print(f"[yellow]⚠️  {escape(error_msg)}[/yellow]")
    else:
        console.print(f"[green]✓ {provider} API key validated successfully![/green]")
    return api_key, provider, env_var


def _setup_custom_provider(
    require_default_model: bool = False,
) -> tuple[str, str]:  # pragma: no cover
    """Interactively configure a custom OpenAI-compatible provider."""
    console.print(
        Panel.fit(
            Text("🔧 Custom Provider Setup", style="bold cyan"),
            style="cyan",
            padding=(0, 2),
        )
    )
    console.print(
        "[dim]Configure any OpenAI-compatible provider (self-hosted, relay, proxy, etc.)[/dim]"
    )
    console.print()

    # An answer that can't work is asked again: once saved, it would only fail at
    # the first message.
    while True:
        name = Prompt.ask("Provider name", default="custom").strip()
        if not name:
            problem = "Enter a name."
        elif "/" in name:
            problem = "The name can't contain '/': models are written name/model."
        elif name in PROVIDERS:
            problem = f"'{name}' is a built-in provider. Use a different name."
        else:
            break
        console.print(f"[red]{escape(problem)}[/red]")
    existing = next((p for p in get_config().user.providers if p.name == name), None)
    while True:
        base_url = Prompt.ask(
            "Base URL" if existing else "Base URL (e.g. http://localhost:11434/v1)",
            default=existing.base_url if existing else "",
            show_default=existing is not None,
        ).strip()
        if base_url.lower().startswith(("http://", "https://")):
            break
        console.print("[red]The base URL must start with http:// or https://.[/red]")
    api_key = Prompt.ask(
        "API key (leave blank to keep existing key)"
        if existing
        else "API key (leave blank to skip)",
        password=True,
        default="",
    ).strip()
    default_model_prompt = (
        "Default model"
        if require_default_model
        else (
            "Default model (leave blank to keep existing model)"
            if existing
            else "Default model (leave blank to skip)"
        )
    )
    default_model = Prompt.ask(default_model_prompt, default="").strip()
    while require_default_model and not default_model:
        console.print("[red]A default model is required for first-run setup.[/red]")
        default_model = Prompt.ask(default_model_prompt, default="").strip()
    if default_model.startswith(f"{name}/"):
        default_model = default_model.split("/", 1)[1]

    provider = ProviderConfig(
        name=name,
        base_url=base_url,
        api_key=api_key or (existing.api_key if existing else None),
        api_key_env=existing.api_key_env if existing and not api_key else None,
        default_model=default_model or (existing.default_model if existing else None),
    )
    # An interactive update must override any stale same-name local entry.
    # Keep retained inline secrets out of the shareable main config.
    local = bool(api_key) or existing is not None
    save_provider_config(provider, local=local)

    _, local_path = get_user_config_paths()
    shown_path = str(local_path) if local else config_path
    console.print(
        Panel.fit(
            f"[green]✅ Custom provider '{escape(name)}' saved![/green]\n"
            f"[dim]Config written to {escape(str(shown_path))}[/dim]",
            border_style="green",
        )
    )
    return name, provider.api_key or ""


def _setup_local_provider(
    result: DiscoveryResult,
) -> tuple[str, str] | None:  # pragma: no cover
    """Configure a discovered local OpenAI-compatible provider and persist it.

    Returns ``None`` when the user would rather connect another way.
    """
    models = result.models
    if len(models) == 1:
        chosen_model = models[0]
    else:
        lines = [
            f"[bold]Which {result.candidate.display_name} model would you like to use?[/bold]"
        ]
        for idx, model_name in enumerate(models, start=1):
            lines.append(f"  {idx}. {escape(model_name)}")
        console.print("\n".join(lines))
        choices = [str(i) for i in range(1, len(models) + 1)]
        picked = Prompt.ask("Model", choices=choices, default="1")
        chosen_model = models[int(picked) - 1]

    while True:
        with console.status(f"Loading {escape(chosen_model)}..."):
            problem = context_window_problem(result, chosen_model)
        if problem is None:
            break
        console.print(f"[yellow]{escape(problem)}[/yellow]")
        action = Prompt.ask(
            "Try again once fixed, connect another way, or use it anyway?",
            choices=["again", "other", "anyway"],
            default="again",
        )
        if action == "other":
            return None
        if action == "anyway":
            break

    full_model = save_discovered_provider(result, chosen_model)
    save_default_model(full_model)
    console.print(
        f"[green]✅ {result.candidate.display_name} connected ({escape(full_model)})[/green]"
    )
    return full_model.split("/", 1)[0], ""


def _choose_first_run_auth(
    local_providers: Sequence[DiscoveryResult] = (),
) -> str:
    """Ask which authentication path a first-run user wants."""
    lines = ["[bold]How would you like to connect?[/bold]"]
    idx = 1
    for res in local_providers:
        shown_models = escape(", ".join(res.models[:3]))
        if len(res.models) > 3:
            shown_models += f", +{len(res.models) - 3} more"
        lines.append(
            f"  {idx}. {res.candidate.display_name} (local) — {shown_models} "
            "[dim](running on this computer, no API key)[/dim]"
        )
        idx += 1

    cloud_options = [
        "ChatGPT Plus/Pro subscription [dim](browser sign-in, no API key)[/dim]",
        "Grok SuperGrok subscription [dim](browser sign-in, no API key)[/dim]",
        "OpenRouter [dim](browser sign-in, access 300+ models, no API key required)[/dim]",
        "gptme.ai [dim](device sign-in, hosted service)[/dim]",
        "Provider API key [dim](OpenAI, Anthropic, OpenRouter, Gemini, Groq)[/dim]",
        "Custom OpenAI-compatible provider",
    ]
    for opt in cloud_options:
        lines.append(f"  {idx}. {opt}")
        idx += 1

    console.print("\n".join(lines))
    choices = [str(i) for i in range(1, idx)]
    return Prompt.ask("Connection", choices=choices, default="1")


def _show_api_key_sources() -> None:  # pragma: no cover
    """Show links for supported API-key providers."""
    providers_table = Table(title="🔑 Get API Keys", show_header=True, box=None)
    providers_table.add_column("Provider", style="cyan")
    providers_table.add_column("URL", style="blue")
    providers_table.add_row("OpenAI", "https://platform.openai.com/account/api-keys")
    providers_table.add_row("Anthropic", "https://console.anthropic.com/settings/keys")
    providers_table.add_row("OpenRouter", "https://openrouter.ai/settings/keys")
    providers_table.add_row("Gemini", "https://aistudio.google.com/app/apikey")
    providers_table.add_row("Groq", "https://console.groq.com/keys")
    console.print()
    console.print(providers_table)
    console.print()


def _setup_openai_subscription() -> tuple[str, str]:
    """Authenticate a ChatGPT subscription and persist it as the default."""
    from ..util.headless import is_headless
    from .auth import openai_subscription_login

    heading = (
        "ChatGPT sign-in"
        if is_headless()
        else "Opening your browser for ChatGPT sign-in"
    )
    console.print(
        f"\n[bold]{heading}...[/bold]\n"
        "[dim]This uses your existing Plus/Pro subscription; no API key is needed.[/dim]\n"
    )
    # Same flow as `gptme-auth openai-subscription`: device code login over SSH.
    try:
        openai_subscription_login()
    except SystemExit as e:
        # The command exits after printing the reason; setup goes on.
        raise RuntimeError("ChatGPT sign-in did not finish") from e
    provider = "openai-subscription"
    model = f"{provider}/{get_recommended_model('openai-subscription')}"
    save_default_model(model)
    console.print(f"[green]✅ ChatGPT subscription connected ({model})[/green]")
    return provider, "oauth"


def _setup_grok_subscription() -> tuple[str, str]:
    """Authenticate a Grok SuperGrok subscription and persist it as the default."""
    from ..llm.llm_grok_subscription import oauth_authenticate
    from ..util.headless import is_headless

    heading = (
        "Grok sign-in" if is_headless() else "Opening your browser for Grok sign-in"
    )
    console.print(
        f"\n[bold]{heading}...[/bold]\n"
        "[dim]This uses your existing SuperGrok subscription; no API key is needed.[/dim]\n"
        "[dim]If you already have the grok CLI installed and ran 'grok login', "
        "tokens are reused automatically.[/dim]"
    )
    oauth_authenticate()
    provider = "grok-subscription"
    model = f"{provider}/{get_recommended_model('grok-subscription')}"
    save_default_model(model)
    console.print(f"[green]✅ Grok subscription connected ({model})[/green]")
    return provider, "oauth"


def _setup_openrouter_oauth() -> tuple[str, str]:  # pragma: no cover
    """Authenticate via OpenRouter OAuth and persist the API key as the default."""
    from ..llm.llm_openrouter_subscription import oauth_get_api_key
    from ..util.headless import is_headless

    heading = (
        "OpenRouter sign-in"
        if is_headless()
        else "Opening your browser for OpenRouter sign-in"
    )
    console.print(
        f"\n[bold]{heading}...[/bold]\n"
        "[dim]OpenRouter gives access to 300+ models (GPT, Claude, Gemini, …).[/dim]\n"
        "[dim]The sign-in returns a permanent API key — no subscription required.[/dim]"
    )
    try:
        api_key = oauth_get_api_key()
    except RuntimeError as exc:
        console.print(f"[red]❌ OpenRouter OAuth failed: {escape(str(exc))}[/red]")
        raise

    set_config_value("env.OPENROUTER_API_KEY", api_key, local=True)
    provider = "openrouter"
    model = f"{provider}/{get_recommended_model('openrouter')}"
    save_default_model(model)
    console.print(f"[green]✅ OpenRouter connected ({model})[/green]")
    return provider, api_key


def _setup_gptme_ai() -> tuple[str, str]:  # pragma: no cover
    """Authenticate via gptme.ai device flow and persist the token as default."""
    from ..llm.llm_gptme import DEFAULT_SERVICE_URL, device_flow_authenticate

    console.print(
        "\n[bold]Starting gptme.ai device sign-in...[/bold]\n"
        "[dim]You'll be given a short code to enter on gptme.ai in your browser.[/dim]\n"
        "[dim]Works in SSH/headless environments — no browser redirect needed.[/dim]"
    )
    device_flow_authenticate(server_url=DEFAULT_SERVICE_URL)
    provider = "gptme"
    model = f"{provider}/{get_recommended_model('gptme')}"
    save_default_model(model)
    console.print(f"[green]✅ gptme.ai connected ({model})[/green]")
    return provider, "device-flow"


def set_up_first_provider(config: Config, tool_format: str | None) -> None:
    """Ask for a provider at a first start, before the system prompt is built.

    ``init_model`` would ask later, when the prompt already explains the tools in
    a format chosen without knowing the model.
    """
    chat = config.chat
    if chat is None or chat.model or list_available_providers():
        return
    provider, _ = ask_for_api_key(require_default_model=True)
    try:
        model = get_model(provider)
    except ValueError:
        return  # no default model: init_model says what to do
    # Both stay with the conversation, also when the default changes later.
    chat.model = model.full
    if not tool_format and not get_config().get_env("TOOL_FORMAT"):
        chat.tool_format = model.default_tool_format or chat.tool_format
    if chat._logdir is not None:
        saved = ChatConfig.from_logdir(chat._logdir)
        saved.model, saved.tool_format = chat.model, chat.tool_format
        saved.save()


def ask_for_api_key(require_default_model: bool = False):  # pragma: no cover
    """Interactively configure local, subscription, API-key, or custom provider auth.

    Returns the provider name (never ``provider/model``) and its credential.
    """
    console.print(
        Panel.fit(
            Text("🔑 Provider Setup", style="bold green"),
            style="green",
            padding=(0, 2),
        )
    )

    local_up = running_local_servers(get_config().user.providers)
    while True:
        choice = _choose_first_run_auth(local_up)
        choice_idx = int(choice)
        if choice_idx > len(local_up):
            break
        local_done = _setup_local_provider(local_up[choice_idx - 1])
        if local_done is not None:
            return local_done

    cloud_choice = str(choice_idx - len(local_up))
    if cloud_choice == "1":
        return _setup_openai_subscription()
    if cloud_choice == "2":
        return _setup_grok_subscription()
    if cloud_choice == "3":
        return _setup_openrouter_oauth()
    if cloud_choice == "4":
        return _setup_gptme_ai()
    if cloud_choice == "6":
        return _setup_custom_provider(require_default_model=require_default_model)

    _show_api_key_sources()
    # Save to config
    api_key, provider, env_var = _prompt_api_key()
    # Secrets go to the owner-only config.local.toml, never the shared config.
    set_config_value(f"env.{env_var}", api_key, local=True)
    _, local_config_path = get_user_config_paths()

    console.print(
        Panel.fit(
            f"[green]✅ Successfully set up {escape(provider)} API key![/green]\n"
            f"[dim]API key saved to config at {escape(str(local_config_path))}[/dim]",
            border_style="green",
        )
    )

    if provider == "groq":
        # The default prompt and tools nearly fill the free plan's minute.
        console.print(
            "Groq's free plan allows few tokens per minute. If you hit the limit, "
            "start gptme with:\n"
            "  gptme -m groq --system short -t shell,patch,save"
        )

    return provider, api_key
