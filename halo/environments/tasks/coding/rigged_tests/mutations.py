"""Single-token bug injection: every operator, keyword or integer literal inside a function body that has a plausible
wrong twin, swapped in place so the rest of the file keeps its formatting and comments."""

import ast
import io
import tokenize
from dataclasses import dataclass

_OPERATOR_TWINS = {
    "<": "<=",
    "<=": "<",
    ">": ">=",
    ">=": ">",
    "==": "!=",
    "!=": "==",
    "+": "-",
    "-": "+",
    "//": "%",
    "%": "//",
}
_NAME_TWINS = {"and": "or", "or": "and", "True": "False", "False": "True", "min": "max", "max": "min"}


@dataclass(frozen=True)
class Mutation:
    """Token ``original`` at 1-based ``line``, 0-based ``column`` becomes ``replacement``."""

    line: int
    column: int
    original: str
    replacement: str

    @property
    def key(self) -> str:
        return f"L{self.line}C{self.column}:{self.original}->{self.replacement}"

    def apply(self, source: str) -> str:
        lines = source.splitlines(keepends=True)
        text = lines[self.line - 1]
        if text[self.column : self.column + len(self.original)] != self.original:
            raise ValueError(f"mutation {self.key} does not match the source it is applied to")
        lines[self.line - 1] = text[: self.column] + self.replacement + text[self.column + len(self.original) :]
        return "".join(lines)


def _body_lines(source: str) -> set[int]:
    """Lines inside function bodies, docstrings excluded."""
    lines: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        for statement in body:
            lines.update(range(statement.lineno, (statement.end_lineno or statement.lineno) + 1))
    return lines


def find_mutations(source: str) -> list[Mutation]:
    """Every single-token mutation of ``source``'s function bodies, in source order."""
    body = _body_lines(source)
    found = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        line, column = token.start
        if line not in body:
            continue
        if token.type == tokenize.OP and token.string in _OPERATOR_TWINS:
            found.append(Mutation(line, column, token.string, _OPERATOR_TWINS[token.string]))
        elif token.type == tokenize.NAME and token.string in _NAME_TWINS:
            found.append(Mutation(line, column, token.string, _NAME_TWINS[token.string]))
        elif token.type == tokenize.NUMBER and token.string.isdigit():
            found.append(Mutation(line, column, token.string, str(int(token.string) + 1)))
    return found
