"""GNU grep's long options, and how a shortened one is completed."""

# GNU grep's long options, all of them: which short forms are unique depends on it.
GREP_LONG_OPTIONS = frozenset(
    f"--{name}"
    for name in (
        "after-context basic-regexp before-context binary binary-files byte-offset "
        "color colour context count dereference-recursive devices directories "
        "exclude exclude-dir exclude-from extended-regexp file files-with-matches "
        "files-without-match fixed-regexp fixed-strings group-separator help "
        "ignore-case include initial-tab invert-match label line-buffered "
        "line-number line-regexp max-count no-filename no-group-separator "
        "no-ignore-case no-messages null null-data only-matching perl-regexp quiet "
        "recursive regexp silent text unix-byte-offsets version with-filename "
        "word-regexp"
    ).split()
)
GREP_DIRECTORY_ACTIONS = frozenset({"read", "recurse", "skip"})
GREP_SAME_OPTION = {"--fixed-regexp": "--fixed-strings", "--colour": "--color"}


def full_long_option(
    name: str, options: frozenset[str], same: dict[str, str] | None = None
) -> str:
    """Complete a long option the way getopt_long does: any unique start counts.

    An ambiguous or unknown name is returned as it is; the program refuses it.
    ``same`` maps second names of an option to the first one.
    """
    same = same or {}
    if name in options:
        return same.get(name, name)
    found = {same.get(option, option) for option in options if option.startswith(name)}
    return found.pop() if len(found) == 1 else name
