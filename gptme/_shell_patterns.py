"""Bash grammar support for Markdown shell fence tracking."""


def parse_case_patterns(
    source_lines: list[str], start: int
) -> tuple[set[tuple[int, int]], bool]:
    """Return unmatched case pattern closers and whether parsing had errors."""
    import tree_sitter_bash
    from tree_sitter import Language, Parser

    source = "\n".join(source_lines).encode("utf-8", "surrogatepass")
    root = Parser(Language(tree_sitter_bash.language())).parse(source).root_node
    positions: set[tuple[int, int]] = set()
    nodes = [root]
    while nodes:
        node = nodes.pop()
        nodes.extend(node.named_children)
        if node.type != "case_item":
            continue
        for token in node.children:
            if token.type == "(":
                break
            if token.type == ")" and not token.is_missing:
                row, column = token.start_point
                line = source_lines[row]
                # Tree-sitter columns count bytes. The scanner indexes text.
                if not line.isascii():
                    column = len(
                        line.encode("utf-8", "surrogatepass")[:column].decode(
                            "utf-8", "surrogatepass"
                        )
                    )
                positions.add((start + row, column))
                break
    return positions, root.has_error
