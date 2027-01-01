"""Tests for agent profiles functionality."""

import pytest

from gptme.profiles import (
    BUILTIN_PROFILES,
    Profile,
    ProfileBehavior,
    _load_markdown_profiles,
    _parse_markdown_profile,
    get_profile,
    list_profiles,
)


class TestProfile:
    """Tests for Profile dataclass."""

    def test_profile_creation(self):
        profile = Profile(
            name="test",
            description="Test profile",
            system_prompt="Test prompt",
            tools=["shell", "read"],
            behavior=ProfileBehavior(read_only=True),
        )

        assert profile.name == "test"
        assert profile.description == "Test profile"
        assert profile.system_prompt == "Test prompt"
        assert profile.tools == ["shell", "read"]
        assert profile.behavior.read_only is True
        assert profile.behavior.no_network is False

    def test_profile_from_dict(self):
        data = {
            "name": "custom",
            "description": "Custom profile",
            "system_prompt": "Custom prompt",
            "tools": ["browser"],
            "behavior": {"read_only": True, "no_network": True},
        }

        profile = Profile.from_dict(data)

        assert profile.name == "custom"
        assert profile.behavior.read_only is True
        assert profile.behavior.no_network is True

    def test_profile_from_dict_no_mutation(self):
        data = {
            "name": "custom",
            "description": "Custom profile",
            "behavior": {"read_only": True},
        }
        original_data = dict(data)

        Profile.from_dict(data)

        assert data == original_data
        assert "behavior" in data

    def test_profile_default_behavior(self):
        profile = Profile(name="test", description="Test")

        assert profile.behavior.read_only is False
        assert profile.behavior.no_network is False
        assert profile.behavior.confirm_writes is False


class TestBuiltinProfiles:
    """Tests for built-in profiles."""

    def test_default_profile_exists(self):
        assert "default" in BUILTIN_PROFILES

    def test_explorer_profile(self):
        explorer = BUILTIN_PROFILES["explorer"]

        assert explorer.name == "explorer"
        assert explorer.behavior.read_only is True
        assert explorer.behavior.no_network is True
        assert explorer.tools is not None
        assert "read" in explorer.tools

    def test_researcher_profile(self):
        researcher = BUILTIN_PROFILES["researcher"]

        assert researcher.name == "researcher"
        assert researcher.behavior.read_only is True
        assert researcher.behavior.no_network is False
        assert researcher.tools is not None
        assert "browser" in researcher.tools

    def test_isolated_profile(self):
        isolated = BUILTIN_PROFILES["isolated"]

        assert isolated.name == "isolated"
        assert isolated.behavior.read_only is True
        assert isolated.behavior.no_network is True
        # ipython can write files, so a read-only profile must not name it.
        assert isolated.tools == ["read"]

    def test_verifier_profile(self):
        verifier = BUILTIN_PROFILES["verifier"]

        assert verifier.behavior.read_only is True
        # shell can write files, including a parent's prompt queue.
        assert verifier.tools is not None
        assert "shell" not in verifier.tools
        assert "ipython" not in verifier.tools
        assert "read" in verifier.tools

    def test_read_only_builtin_profiles_have_no_write_tools(self):
        write_tools = {"save", "patch", "append", "shell", "ipython", "computer"}
        for profile in BUILTIN_PROFILES.values():
            if not profile.behavior.read_only or profile.tools is None:
                continue
            assert write_tools.isdisjoint(profile.tools), (
                f"{profile.name} is read_only but lists write-capable tools"
            )

    def test_developer_profile(self):
        developer = BUILTIN_PROFILES["developer"]

        assert developer.name == "developer"
        assert developer.tools is None
        assert developer.behavior.read_only is False

    def test_computer_use_profile(self):
        computer_use = BUILTIN_PROFILES["computer-use"]

        assert computer_use.name == "computer-use"
        assert computer_use.tools is not None
        assert "computer" in computer_use.tools
        assert "vision" in computer_use.tools
        assert "ipython" in computer_use.tools
        assert "shell" in computer_use.tools
        # browser included for structured-first web interaction
        assert "browser" in computer_use.tools

    def test_computer_use_profile_backend_selection_policy(self):
        """computer-use profile prompt must state the structured-first policy."""
        computer_use = BUILTIN_PROFILES["computer-use"]
        prompt = computer_use.system_prompt

        # Policy must exist as a named section and cover all three backends.
        assert "## Backend selection policy" in prompt
        assert "**Web targets with Playwright available**" in prompt
        assert "**Visual verification or non-DOM surfaces**" in prompt
        assert "**Native desktop / X11 / non-browser apps**" in prompt
        assert "snapshot_url" in prompt, "must mention structured ARIA snapshot for web"
        assert "observe_web" in prompt, (
            "must mention observe_web helper for web observation"
        )
        assert "observe_desktop" in prompt, (
            "must mention observe_desktop helper for desktop observation"
        )
        assert "wait_for_change" in prompt, (
            "must mention wait_for_change for efficiency"
        )
        assert "window_focus" in prompt, "must mention window_focus for native desktop"
        assert "screenshot()" not in prompt, (
            "computer-use must name real screenshot backends"
        )
        # Dynamic web interaction — needed for the "Can it Tweet?" milestone and
        # any flow where DOM elements appear after actions (post-click spinners,
        # form submission redirects, lazy-loaded content).
        assert "wait_for_element" in prompt, (
            "must mention wait_for_element for post-action DOM waiting"
        )
        assert "press_key" in prompt, (
            "must mention press_key for keyboard navigation (Enter, Tab, Escape)"
        )
        assert "select_option" in prompt, (
            "must mention select_option for <select> dropdown elements"
        )
        assert "hover_element" in prompt, (
            "must mention hover_element for hover-only menus/tooltips"
        )

    def test_browser_use_profile(self):
        browser_use = BUILTIN_PROFILES["browser-use"]

        assert browser_use.name == "browser-use"
        assert browser_use.tools is not None
        assert "browser" in browser_use.tools
        assert "screenshot" in browser_use.tools
        assert "vision" in browser_use.tools
        assert "shell" in browser_use.tools

    def test_browser_use_profile_interactive_functions(self):
        """browser-use interactive session must list the full dynamic-interaction set."""
        browser_use = BUILTIN_PROFILES["browser-use"]
        prompt = browser_use.system_prompt

        for fn in ("wait_for_element", "press_key", "select_option", "hover_element"):
            assert fn in prompt, (
                f"browser-use profile must mention {fn} for dynamic web interaction"
            )


class TestGetProfile:
    """Tests for get_profile function."""

    def test_get_builtin_profile(self):
        profile = get_profile("explorer")

        assert profile is not None
        assert profile.name == "explorer"

    def test_get_unknown_profile(self):
        profile = get_profile("nonexistent")

        assert profile is None


class TestValidateTools:
    """Tests for Profile.validate_tools method."""

    def test_validate_all_valid(self):
        profile = Profile(
            name="test",
            description="Test",
            tools=["read", "shell"],
        )
        unknown = profile.validate_tools({"read", "shell", "browser"})
        assert unknown == []

    def test_validate_unknown_tools(self):
        profile = Profile(
            name="test",
            description="Test",
            tools=["read", "nonexistent", "alsofake"],
        )
        unknown = profile.validate_tools({"read", "shell", "browser"})
        assert unknown == ["alsofake", "nonexistent"]

    def test_validate_none_tools(self):
        """Profile with tools=None (all tools) always validates."""
        profile = Profile(name="test", description="Test", tools=None)
        unknown = profile.validate_tools({"read", "shell"})
        assert unknown == []

    def test_validate_builtin_profiles(self):
        """All built-in profiles should reference valid tool names."""
        # Use a known set of tool names (superset of what profiles reference)
        known_tools = {
            "read",
            "save",
            "append",
            "shell",
            "ipython",
            "browser",
            "screenshot",
            "chats",
            "patch",
            "morph",
            "computer",
            "rag",
            "tmux",
            "vision",
            "subagent",
            "gh",
            "complete",
            "choice",
            "form",
            "jobs",
        }
        for name, profile in BUILTIN_PROFILES.items():
            unknown = profile.validate_tools(known_tools)
            assert unknown == [], (
                f"Built-in profile '{name}' has unknown tools: {unknown}"
            )


class TestInvalidToolsType:
    """Tests for invalid tools field types."""

    def test_tools_as_string_raises(self):
        """Passing tools as a string should raise TypeError."""
        data = {
            "name": "bad",
            "description": "Bad profile",
            "tools": "shell",
        }
        with pytest.raises(TypeError, match="must be a list"):
            Profile.from_dict(data)

    @pytest.mark.parametrize(
        ("data", "message"),
        [
            ({"name": "p"}, "Profile 'p': missing description"),
            ({}, "missing name and description"),
            ({"name": "p", "description": "d", "model": "x"}, "unknown setting: model"),
            (
                {"name": "p", "description": "d", "behavior": {"readonly": True}},
                "unknown setting: behavior.readonly",
            ),
            (
                {"name": "p", "description": "d", "behavior": "read_only"},
                "'behavior' must be a table",
            ),
        ],
    )
    def test_invalid_settings_are_named(self, data, message):
        with pytest.raises((TypeError, ValueError), match=message):
            Profile.from_dict(data)

    @pytest.mark.parametrize("description", ["", None])
    def test_empty_description_still_loads(self, description):
        profile = Profile.from_dict({"name": "p", "description": description})
        assert profile.description == ""

    def test_empty_behavior_is_the_default(self):
        profile = Profile.from_dict({"name": "p", "description": "d", "behavior": None})
        assert profile.behavior == ProfileBehavior()

    def test_dashes_inside_a_value_do_not_end_the_front_matter(self, tmp_path):
        path = tmp_path / "p.md"
        path.write_text(
            "--- # mine\nname: p\ndescription: a --- b\ntools: [read]\n---\nBody\n---\nMore\n"
        )
        profile = _parse_markdown_profile(path)
        assert profile.description == "a --- b"
        assert profile.tools == ["read"]
        assert profile.system_prompt == "Body\n---\nMore"

    def test_tools_as_int_raises(self):
        """Passing tools as an int should raise TypeError."""
        data = {
            "name": "bad",
            "description": "Bad profile",
            "tools": 42,
        }
        with pytest.raises(TypeError, match="must be a list"):
            Profile.from_dict(data)

    def test_tools_as_bool_raises(self):
        """Passing tools as a bool should raise TypeError."""
        data = {
            "name": "bad",
            "description": "Bad profile",
            "tools": True,
        }
        with pytest.raises(TypeError, match="must be a list"):
            Profile.from_dict(data)

    def test_tools_as_dict_raises(self):
        """Passing tools as a dict should raise TypeError."""
        data = {
            "name": "bad",
            "description": "Bad profile",
            "tools": {"read": True},
        }
        with pytest.raises(TypeError, match="must be a list"):
            Profile.from_dict(data)

    def test_tools_as_string_in_markdown(self, tmp_path):
        """Markdown profile with tools as bare string raises on parse."""
        profile_md = tmp_path / "bad.md"
        profile_md.write_text(
            "---\n"
            "name: bad-tools\n"
            "description: Tools as string\n"
            "tools: shell\n"
            "---\n"
            "\n"
            "Bad profile.\n"
        )
        with pytest.raises(TypeError, match="must be a list"):
            _parse_markdown_profile(profile_md)

    def test_tools_as_list_works(self):
        """Passing tools as a list works normally."""
        data = {
            "name": "good",
            "description": "Good profile",
            "tools": ["shell"],
        }
        profile = Profile.from_dict(data)
        assert profile.tools == ["shell"]

    def test_tools_empty_list_works(self):
        """Passing tools as empty list (no tools) works and is distinct from None."""
        data = {
            "name": "no-tools",
            "description": "No tools profile",
            "tools": [],
        }
        profile = Profile.from_dict(data)
        assert profile.tools == []
        assert profile.tools is not None

    def test_tools_none_works(self):
        """Passing tools as None (all tools) works."""
        data = {
            "name": "all",
            "description": "All tools",
        }
        profile = Profile.from_dict(data)
        assert profile.tools is None


class TestListProfiles:
    """Tests for list_profiles function."""

    def test_list_includes_builtin(self):
        profiles = list_profiles()

        assert "default" in profiles
        assert "explorer" in profiles
        assert "researcher" in profiles
        assert "developer" in profiles
        assert "isolated" in profiles


class TestMarkdownProfiles:
    """Tests for markdown profile loading."""

    def test_parse_markdown_profile(self, tmp_path):
        """Parse a well-formed markdown profile."""
        profile_md = tmp_path / "test.md"
        profile_md.write_text(
            "---\n"
            "name: code-reviewer\n"
            "description: Reviews code for quality and correctness\n"
            "tools:\n"
            "  - read\n"
            "  - shell\n"
            "behavior:\n"
            "  read_only: true\n"
            "---\n"
            "\n"
            "# Code Reviewer\n"
            "\n"
            "You review code for quality, correctness, and style.\n"
        )

        profile = _parse_markdown_profile(profile_md)

        assert profile.name == "code-reviewer"
        assert profile.description == "Reviews code for quality and correctness"
        assert profile.tools == ["read", "shell"]
        assert profile.behavior.read_only is True
        assert profile.behavior.no_network is False
        assert "Code Reviewer" in profile.system_prompt
        assert "review code" in profile.system_prompt

    def test_parse_markdown_profile_minimal(self, tmp_path):
        """Parse a markdown profile with only required fields."""
        profile_md = tmp_path / "minimal.md"
        profile_md.write_text(
            "---\n"
            "name: minimal\n"
            "description: Minimal profile\n"
            "---\n"
            "\n"
            "Just a basic prompt.\n"
        )

        profile = _parse_markdown_profile(profile_md)

        assert profile.name == "minimal"
        assert profile.description == "Minimal profile"
        assert profile.tools is None  # default: all tools
        assert profile.system_prompt == "Just a basic prompt."

    @pytest.mark.parametrize("newline", ["\n", "\r\n"])
    @pytest.mark.parametrize("closing", ["---", "--- # end"])
    def test_parse_markdown_profile_fence_comments(self, tmp_path, newline, closing):
        """Use on-disk input, including Windows newlines and commented fences."""
        profile_md = tmp_path / "commented.md"
        profile_md.write_bytes(
            newline.join(
                [
                    "--- # start",
                    "name: commented",
                    "description: Fence compatibility",
                    "tools: []",
                    closing,
                    "Body",
                    "",
                ]
            ).encode()
        )
        profiles = _load_markdown_profiles(tmp_path)
        assert "commented" in profiles
        assert profiles["commented"].tools == []
        assert profiles["commented"].system_prompt == "Body"

    def test_parse_markdown_profile_empty_body(self, tmp_path):
        """Markdown profile with no body has empty system_prompt."""
        profile_md = tmp_path / "empty.md"
        profile_md.write_text(
            "---\nname: empty-body\ndescription: No system prompt\n---\n"
        )

        profile = _parse_markdown_profile(profile_md)

        assert profile.name == "empty-body"
        assert profile.system_prompt == ""

    def test_parse_markdown_profile_missing_name(self, tmp_path):
        """Missing name field raises ValueError."""
        profile_md = tmp_path / "bad.md"
        profile_md.write_text("---\ndescription: No name\n---\nBody text\n")

        with pytest.raises(ValueError, match="missing required 'name'"):
            _parse_markdown_profile(profile_md)

    def test_parse_markdown_profile_missing_description(self, tmp_path):
        """Missing description field raises ValueError."""
        profile_md = tmp_path / "bad.md"
        profile_md.write_text("---\nname: no-desc\n---\nBody text\n")

        with pytest.raises(ValueError, match="missing required 'description'"):
            _parse_markdown_profile(profile_md)

    def test_parse_markdown_profile_no_frontmatter(self, tmp_path):
        """File without frontmatter raises ValueError."""
        profile_md = tmp_path / "nofm.md"
        profile_md.write_text("# Just markdown\n\nNo frontmatter here.\n")

        with pytest.raises(ValueError, match="must start with YAML frontmatter"):
            _parse_markdown_profile(profile_md)

    def test_load_markdown_profiles(self, tmp_path):
        """Load multiple markdown profiles from a directory."""
        (tmp_path / "alpha.md").write_text(
            "---\n"
            "name: alpha\n"
            "description: Alpha profile\n"
            "tools:\n"
            "  - read\n"
            "---\n"
            "\n"
            "Alpha instructions.\n"
        )
        (tmp_path / "beta.md").write_text(
            "---\nname: beta\ndescription: Beta profile\n---\n\nBeta instructions.\n"
        )
        # Non-md file should be ignored
        (tmp_path / "ignored.txt").write_text("not a profile")

        profiles = _load_markdown_profiles(tmp_path)

        assert len(profiles) == 2
        assert "alpha" in profiles
        assert "beta" in profiles
        assert profiles["alpha"].tools == ["read"]
        assert profiles["beta"].tools is None

    def test_load_markdown_profiles_skips_invalid(self, tmp_path):
        """Invalid markdown profiles are skipped with a warning."""
        (tmp_path / "good.md").write_text(
            "---\nname: good\ndescription: Valid profile\n---\n\nGood prompt.\n"
        )
        (tmp_path / "bad.md").write_text("---\nnot_a_name: oops\n---\n\nBad profile.\n")

        profiles = _load_markdown_profiles(tmp_path)

        assert len(profiles) == 1
        assert "good" in profiles

    def test_parse_markdown_profile_with_bom(self, tmp_path):
        """Markdown profile with UTF-8 BOM is parsed correctly."""
        profile_md = tmp_path / "bom.md"
        profile_md.write_bytes(
            b"\xef\xbb\xbf"  # UTF-8 BOM
            b"---\n"
            b"name: bom-profile\n"
            b"description: Profile with BOM\n"
            b"---\n"
            b"\n"
            b"Has a BOM.\n"
        )

        profile = _parse_markdown_profile(profile_md)

        assert profile.name == "bom-profile"
        assert profile.system_prompt == "Has a BOM."

    def test_markdown_profile_full_behavior(self, tmp_path):
        """All behavior fields are parsed correctly."""
        profile_md = tmp_path / "strict.md"
        profile_md.write_text(
            "---\n"
            "name: strict\n"
            "description: Strict profile\n"
            "behavior:\n"
            "  read_only: true\n"
            "  no_network: true\n"
            "  confirm_writes: true\n"
            "---\n"
            "\n"
            "Strict mode.\n"
        )

        profile = _parse_markdown_profile(profile_md)

        assert profile.behavior.read_only is True
        assert profile.behavior.no_network is True
        assert profile.behavior.confirm_writes is True
