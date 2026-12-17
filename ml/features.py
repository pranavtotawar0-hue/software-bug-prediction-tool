"""Turns Java source code into numbers a model can learn from.

This is a light text-based reading of the code, not a full Java parser. It is
fast and good enough for counting, but unusual formatting can be miscounted.
"""

import re
from collections import Counter

SIZE_AND_COMPLEXITY = [
    "code_lines",          # lines that contain code
    "comment_ratio",       # comment lines / (comment + code lines)
    "methods",             # number of methods and constructors
    "imports",             # number of imports, a simple measure of coupling
    "complexity",          # 1 + number of decisions (if, for, while, case...)
    "complexity_per_method",
    "max_nesting",         # deepest level of { } blocks
]

CHANGE_HISTORY = [
    "lines_added",         # since the previous release
    "lines_deleted",       # since the previous release
    "change_ratio",        # (added + deleted) / current size
    "is_new",              # 1 if the previous release had no such file
    "releases_seen",       # in how many earlier releases the file existed
    "releases_changed",    # in how many of those steps it was changed
]

FEATURES = SIZE_AND_COMPLEXITY + CHANGE_HISTORY

# Comments, strings and characters are found together, left to right, so that
# "http://example.com" inside a string is not mistaken for a comment.
COMMENT_OR_STRING = re.compile(
    r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.DOTALL
)
# The ? of "a ? b : c" counts as a decision. The ? in List<?> or <? extends T> does not.
DECISION = re.compile(r"\b(?:if|for|while|case|catch)\b|&&|\|\||(?<!<)\?(?!\s*(?:extends|super|>|,))")
METHOD = re.compile(
    r"^[ \t]*(?:@\w+(?:\([^)\n]*\))?\s*)*"              # annotations
    r"(?:(?:public|protected|private|static|final|abstract|synchronized|native|default)\s+)*"
    r"(?:<[^>\n]+>\s+)?"                                # generic type
    r"(?:[\w.$]+(?:<[^;{}()=\n]*>)?(?:\[\])*\s+)?"      # return type (none for constructors)
    r"(\w+)\s*\([^;{}()]*\)\s*(?:throws\s+[\w.,\s]+)?\{",
    re.MULTILINE,
)
NOT_METHOD_NAMES = {"if", "for", "while", "switch", "catch", "synchronized", "try", "new", "return", "else", "do"}


def remove_comments_and_strings(source):
    def replace(match):
        text = match.group()
        if text.startswith("/"):
            # keep the line breaks so that line counts stay right
            return "\n" * text.count("\n") or " "
        return '""'
    return COMMENT_OR_STRING.sub(replace, source)


def count_comment_lines(source):
    return sum(
        match.group().count("\n") + 1
        for match in COMMENT_OR_STRING.finditer(source)
        if match.group().startswith("/")
    )


def deepest_nesting(code):
    depth = deepest = 0
    for character in code:
        if character == "{":
            depth += 1
            deepest = max(deepest, depth)
        elif character == "}":
            depth -= 1
    return deepest


def measure_code(source):
    """Size and complexity of one file."""
    code = remove_comments_and_strings(source)
    code_lines = sum(1 for line in code.splitlines() if line.strip())
    comment_lines = count_comment_lines(source)
    methods = sum(1 for m in METHOD.finditer(code) if m.group(1) not in NOT_METHOD_NAMES)
    complexity = 1 + len(DECISION.findall(code))

    return {
        "code_lines": code_lines,
        "comment_ratio": round(comment_lines / max(comment_lines + code_lines, 1), 4),
        "methods": methods,
        "imports": len(re.findall(r"^\s*import\s", code, re.MULTILINE)),
        "complexity": complexity,
        "complexity_per_method": round(complexity / max(methods, 1), 4),
        "max_nesting": deepest_nesting(code),
    }


def measure_change(source, previous_source):
    """Lines added and deleted since the previous release.

    Lines are compared as a bag (a Counter), ignoring order and indentation.
    This is much faster than a real diff, and moved lines do not count as changes.
    """
    now = count_lines(source)
    if previous_source is None:
        return {"lines_added": sum(now.values()), "lines_deleted": 0, "is_new": 1}

    before = count_lines(previous_source)
    return {
        "lines_added": sum((now - before).values()),
        "lines_deleted": sum((before - now).values()),
        "is_new": 0,
    }


def count_lines(source):
    return Counter(line.strip() for line in source.splitlines() if line.strip())


def java_name(path, source):
    """The package plus the file name, such as "org.shop/Cart.java"."""
    package = re.search(r"^\s*package\s+([\w.]+)\s*;", source, re.MULTILINE)
    return f"{package.group(1) if package else ''}/{path.rsplit('/', 1)[-1]}"


def measure_release(files, previous=None):
    """Measures every file of one release.

    files:    {path: source}
    previous: what this function returned for the release before, or None
    Returns   {path: {"source": ..., "features": {...}}}
    """
    previous = previous or {}

    # Projects sometimes move whole folders (src/ -> core/src/). The path changes
    # but the Java package does not, so it is used to find the file again.
    by_java_name = {}
    for path, old in previous.items():
        by_java_name.setdefault(java_name(path, old["source"]), []).append(old)

    result = {}
    for path, source in files.items():
        old = previous.get(path)
        if old is None:
            candidates = by_java_name.get(java_name(path, source), [])
            now = count_lines(source)
            # Normally there is one candidate. If there are more, take the most similar.
            old = max(
                candidates,
                key=lambda c: sum((now & count_lines(c["source"])).values()),
                default=None,
            )

        features = {**measure_code(source), **measure_change(source, old and old["source"])}
        lines = features["lines_added"] + features["lines_deleted"]
        features["change_ratio"] = round(lines / max(features["code_lines"], 1), 4)
        features["releases_seen"] = old["features"]["releases_seen"] + 1 if old else 0
        features["releases_changed"] = (
            old["features"]["releases_changed"] + int(lines > 0) if old else 0
        )
        result[path] = {"source": source, "features": features}
    return result
