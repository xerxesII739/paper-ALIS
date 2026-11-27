"""
Normalize and compare MATH500-style final answers.

Two layers:
  1. normalize_answer() - the ORIGINAL fast heuristic (unchanged): strips
     common LaTeX wrappers (\\boxed{}, \\frac, \\sqrt{}, etc.) so answers
     written in different notation but IDENTICAL after cleanup are
     recognized as a match. This alone cannot tell that "1/2" and "2/4",
     or "(x-1)(x+1)" and "x^2-1", or a set answer listed in a different
     order, are the same VALUE - only that two strings are cosmetically
     the same after cleanup.
  2. sympy_equivalent() (added 6 Sep 2026, per team decision recorded in
     the Week 5-6 individual report's "Plan for the following week" -
     move answer-checking from pure string comparison to symbolic math
     equivalence before the Week 7 full run) - parses both answers as
     actual math expressions/sets with sympy and checks whether they are
     mathematically equal. This catches cases normalize_answer() cannot:
     equivalent fractions, factored vs. expanded polynomials, set-valued
     answers listed in a different order or written with \\pm, etc.

answers_match() tries the fast exact-string check FIRST (this is exactly
the OLD behaviour, so every case that already matched before still
matches the same way). Only if the strings do NOT match after
normalization does it fall back to the sympy-based symbolic check. If
sympy cannot parse either side as math at all (free-text answers,
notation it doesn't understand), sympy_equivalent() returns None - an
"inconclusive", not a mismatch - and answers_match() falls back to the
plain string-match verdict (False, same as the old behaviour) instead of
guessing.

Net effect vs. the old version: this can only turn some previously-False
verdicts into True (when the two answers are genuinely the same value
written differently). It can never turn a previously-True verdict into
False, and it never invents a match sympy can't actually prove.

Requires the `sympy` package (pip install sympy). If sympy is not
installed, answers_match() degrades gracefully to the old string-only
behaviour (see the try/except around the import below) - it will not
crash the pipeline, but the equivalence upgrade simply won't apply until
sympy is installed on this machine.
"""
import re

try:
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
    _SYMPY_AVAILABLE = True
    _TRANSFORMATIONS = standard_transformations + (
        implicit_multiplication_application, convert_xor,
    )
    # Names we let sympy resolve directly instead of treating as unknown
    # free variables - i (imaginary unit), pi, e, sqrt, and the common
    # trig/log names that show up in MATH500 answers.
    _LOCAL_DICT = {
        "i": sympy.I,
        "pi": sympy.pi,
        "e": sympy.E,
        "sqrt": sympy.sqrt,
        "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
        "asin": sympy.asin, "acos": sympy.acos, "atan": sympy.atan,
        "log": sympy.log, "ln": sympy.log,
        "abs": sympy.Abs,
    }
except ImportError:
    _SYMPY_AVAILABLE = False


def _strip_boxes(s):
    """Remove every \boxed{...} wrapper (nested too), keeping its content."""
    while True:
        i = s.find("\\boxed{")
        if i < 0:
            return s
        j, depth = i + len("\\boxed{"), 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        if depth:  # unbalanced braces: leave the rest as is
            return s
        s = s[:i] + s[i + len("\\boxed{"):j - 1] + s[j:]


def _clean(ans):
    """
    Formatting-only clean-up applied before any comparison (added 30 Sep 2026):
    every \boxed{} wrapper (also nested), a leading "FINAL ANSWER:" label written
    inside the box, LaTeX spacing commands, and thousands separators in a plain
    number ("10,\!080", "58,500").
    """
    s = _strip_boxes(str(ans).strip())
    s = re.sub(r"^\s*(?:\\text\{\s*FINAL ANSWER:?\s*\}|FINAL ANSWER:?)\s*", "", s, flags=re.I)
    s = _strip_boxes(s)
    s = re.sub(r"(?<!\\)\\[,;:! ]|\\q?quad\b", " ", s)  # not the "\\" row break
    s = re.sub(r"^\s*\\\$\s*", "", s)                         # leading \$ (currency)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", re.sub(r"\s+", "", s)):
        s = re.sub(r"[,\s]", "", s)
    return s.strip()


def normalize_answer(ans):
    if ans is None:
        return None
    s = _clean(ans)
    # LaTeX shorthand without braces: \frac65, \frac 34, \frac9{19}, \frac{9}4, \sqrt3
    s = re.sub(r"\\tfrac", r"\\frac", s)
    s = re.sub(r"\\([d]?)frac\s*(\d)\s*(\d)", r"\\\1frac{\2}{\3}", s)
    s = re.sub(r"\\([d]?)frac\s*(\d)\s*\{", r"\\\1frac{\2}{", s)
    s = re.sub(r"\\([d]?)frac\{([^{}]*)\}\s*(\d)", r"\\\1frac{\2}{\3}", s)
    s = re.sub(r"\\sqrt\s*(\d|[a-zA-Z](?![a-zA-Z]))", r"\\sqrt{\1}", s)
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\(?:text|textbf|mathrm)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac", r"\\frac", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\s+", "", s)
    # simple fractions back to a/b, so "\frac{1}{5}" and "1/5" read the same (not after a
    # digit, ")", "^" or "/": "2\frac{1}{2}" must not become "21/2", nor 2^\frac{1}{2} "2^1/2")
    s = re.sub(r"(?<![\d)^/])\(\((-?(?:\d+|\\?[A-Za-z]+))\)/\((\d+|\\?[A-Za-z]+)\)\)", r"\1/\2", s)
    s = re.sub(r"_\{(\w+)\}", r"_\1", s)                  # base subscripts: 4210_{5} = 4210_5
    s = s.replace("√", "sqrt")
    s = re.sub(r"sqrt(\d+)", r"sqrt(\1)", s)                # unicode √13 -> sqrt(13)
    s = s.strip("$")
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _expand_pm(expr_str):
    """
    "1\\pmsqrt(5)" -> ["1+sqrt(5)", "1-sqrt(5)"]. Returns a 1-element
    list unchanged if there's no \\pm to expand.
    """
    if "\\pm" not in expr_str:
        return [expr_str]
    return [expr_str.replace("\\pm", "+"), expr_str.replace("\\pm", "-")]


def _split_top_level(inner):
    """Splits on commas that are not nested inside (), [] or {}."""
    elements, depth, current = [], 0, ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            elements.append(current)
            current = ""
        else:
            current += ch
    if current or elements:
        elements.append(current) if current else None
    return elements if elements else ([inner] if inner else [])


def _parse_set_elements(s):
    """
    Splits a set-shaped answer - "{a,b,c}" or the LaTeX-escaped
    "\\{a,b,c\\}" (normalize_answer() leaves escaped set braces alone,
    it only strips specific named commands like \\boxed/\\text/\\sqrt) -
    into its individual elements, expanding any \\pm within each element.
    Returns a flat list of plain answer strings, or None if `s` is not
    set-shaped at all (a single value, no braces).
    """
    s = s.strip()
    if s.startswith("\\{"):
        left = 2
    elif s.startswith("{"):
        left = 1
    else:
        return None
    if s.endswith("\\}"):
        right = 2
    elif s.endswith("}"):
        right = 1
    else:
        return None

    inner = s[left: len(s) - right]
    out = []
    for el in _split_top_level(inner):
        out.extend(_expand_pm(el))
    return out


def _insert_implicit_mult(s):
    """
    Inserts explicit '*' for the juxtaposed-token patterns that actually
    show up in MATH500 answers after normalize_answer() - e.g. "isqrt(3)"
    (imaginary unit directly against sqrt(...)), "2sqrt(3)" (coefficient
    against sqrt(...)), "2i" (coefficient against i), "3(x+1)" or ")(" -
    so sympy's tokenizer doesn't merge them into one unparseable/wrong
    identifier (sympy's implicit-multiplication transform only splits
    tokens the tokenizer already separated; it cannot un-merge a run of
    letters like "isqrt" that Python's own tokenizer reads as ONE name).
    This is the same "cover what we've actually seen" heuristic
    philosophy as normalize_answer() above, not a general algebra parser.
    """
    s = re.sub(r"(\d)(i)(?![a-z])", r"\1*\2", s)       # 2i -> 2*i
    s = re.sub(r"(?<![a-z0-9])i(sqrt\()", r"i*\1", s)  # isqrt( -> i*sqrt(
    s = re.sub(r"(\d)(sqrt\()", r"\1*\2", s)           # 2sqrt( -> 2*sqrt(
    s = re.sub(r"(\))(\()", r"\1*\2", s)               # )( -> )*(
    s = re.sub(r"(\))(\d)", r"\1*\2", s)               # )2 -> )*2
    s = re.sub(r"(\d)(\()", r"\1*\2", s)               # 2( -> 2*(
    return s


def _sympify(expr_str):
    """Returns a sympy object, or None if it can't be parsed as math."""
    if not _SYMPY_AVAILABLE:
        return None
    try:
        return parse_expr(_insert_implicit_mult(expr_str),
                           local_dict=_LOCAL_DICT,
                           transformations=_TRANSFORMATIONS)
    except Exception:
        return None


def sympy_equivalent(model_answer, ground_truth):
    """
    True  - sympy parsed both sides as math and proved them equal.
    False - sympy parsed both sides as math and they are NOT equal.
    None  - inconclusive: sympy is unavailable, or at least one side
            could not be parsed as a math expression at all (free-text
            answer, unsupported notation, etc.) - caller should fall
            back to the plain string-match verdict, not treat this as
            a mismatch.
    """
    if not _SYMPY_AVAILABLE:
        return None

    a_norm = normalize_answer(model_answer)
    b_norm = normalize_answer(ground_truth)
    if a_norm is None or b_norm is None:
        return None

    a_elements = _parse_set_elements(a_norm) or _expand_pm(a_norm)
    b_elements = _parse_set_elements(b_norm) or _expand_pm(b_norm)

    a_parsed = [_sympify(e) for e in a_elements]
    b_parsed = [_sympify(e) for e in b_elements]
    if any(p is None for p in a_parsed) or any(p is None for p in b_parsed):
        return None  # at least one element wasn't parseable math

    if len(a_parsed) == 1 and len(b_parsed) == 1:
        try:
            return bool(sympy.simplify(a_parsed[0] - b_parsed[0]) == 0)
        except Exception:
            return None

    # Set-valued (or \pm-expanded) comparison: same size, and every
    # element on one side has a matching element on the other side under
    # symbolic equality - order-independent.
    if len(a_parsed) != len(b_parsed):
        return False
    remaining = list(b_parsed)
    for pa in a_parsed:
        match_idx = None
        for idx, pb in enumerate(remaining):
            try:
                if sympy.simplify(pa - pb) == 0:
                    match_idx = idx
                    break
            except Exception:
                continue
        if match_idx is None:
            return False
        remaining.pop(match_idx)
    return True


def _unbox(ans):
    return _clean(ans)


def _rhs_of_equation(ans):
    """
    "x=3" -> "3", "p(8)=\\frac{3}{56}" -> "\\frac{3}{56}",
    "A=-I=\\begin{pmatrix}...\\end{pmatrix}" -> the matrix (text after the LAST
    top-level '='). Returns None if there is no top-level '=' (ignores '=' inside
    braces/brackets and the '<=', '>=', '!=' operators).
    """
    s, depth, cut = _unbox(ans), 0, None
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "=" and depth == 0 and (i == 0 or s[i - 1] not in "<>!"):
            cut = i
    if cut is None:
        return None
    rhs = s[cut + 1:]
    for sp in ("\\;", "\\,", "\\!", "\\quad", "\\qquad"):
        rhs = rhs.replace(sp, " ")
    return rhs.strip()


def _has_top_level_comma(s):
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            return True
    return False


def _match_core(model_answer, ground_truth):
    a = normalize_answer(model_answer)
    b = normalize_answer(ground_truth)
    if a is None or b is None:
        return False
    if a == b:
        return True
    sym_result = sympy_equivalent(model_answer, ground_truth)
    return bool(sym_result) if sym_result is not None else False


def _as_set(s):
    s = s.strip()
    return s if s.startswith("\\{") and s.endswith("\\}") else "\\{" + s + "\\}"


def answers_match(model_answer, ground_truth):
    """
    1. The original check (_match_core): exact string after normalization, then
       sympy equivalence (6 Sep 2026 team decision).
    2. Added 30 Sep 2026, each step only after the previous ones failed:
       a. A comma-separated answer without brackets ("-2,1", "1-\sqrt{19}, 1+\sqrt{19}")
          is compared as a set with the ground truth (which may use \pm).
       b. If ONLY the model answer is written as an equation ("x=3", "p(8)=\frac{3}{56}",
          "Area=3\sqrt5"), the right-hand side of its last '=' is compared instead
          (also as a set when it is a list). Skipped when the answer lists several
          equations ("x=2 or x=3", "x=3, y=4"), and never used when the ground
          truth itself is an equation (e.g. "y=2x+3").
    Formatting clean-up (_clean) removes boxes, a "FINAL ANSWER:" label, LaTeX spacing
    and thousands separators. None of this can turn a True verdict into False.
    """
    if model_answer is None or ground_truth is None:
        return False
    if _match_core(model_answer, ground_truth):
        return True
    ans, gt = _clean(model_answer), _clean(ground_truth)
    if (_has_top_level_comma(ans) or _has_top_level_comma(gt)) and "=" not in ans + gt:
        if sympy_equivalent(_as_set(ans), _as_set(gt)):
            return True
    if "=" in gt:
        return False
    rhs = _rhs_of_equation(model_answer)
    if not rhs:
        return False
    lhs = ans[: len(ans) - len(rhs)] if ans.endswith(rhs) else ans
    if re.search(r"\\text\{\s*(?:or|and)\s*\}|\bor\b|\band\b", ans) or _has_top_level_comma(lhs):
        return False
    if _match_core(rhs, gt):
        return True
    if _has_top_level_comma(rhs):
        return bool(sympy_equivalent(_as_set(rhs), _as_set(gt)))
    return False
