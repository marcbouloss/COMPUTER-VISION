"""
Conservative post-processing of CNN top-K predictions.

Strategy:
  1. Aspect validation (the main rule):
     Every character has a typical aspect range (h/w). If the model's top-1
     prediction doesn't fit the actual aspect, walk down the top-K list and
     pick the highest-probability candidate whose typical aspect range fits.
     This is a generic, model-agnostic correction that handles many known
     confusions (e.g. tall '8' wrongly classified as 'x') without needing
     a separate rule for each pair.

  2. Equation-level cleanups (only run when n >= 3):
     - _collapse_split_x: handle the 'x' being segmented into multiple strokes
     - _times_x_to_mul:   convert 'x' → '*' only in safe contexts
     - _collapse_split_div: '÷' split into '-' + '/' → just '/'
     - _balance_parens, _dedupe_equals: grammar fixes
"""
from typing import List, Tuple

Candidate = Tuple[str, float]

_LOG = r'C:\Users\Admin\Desktop\vision\debug_postprocess.txt'


def _dbg(*args):
    print(*args, flush=True)
    with open(_LOG, 'a', encoding='utf-8') as f:
        print(*args, file=f)


# Typical aspect ratio (h/w) ranges for each label. Derived from how each
# character is normally drawn. These are deliberately generous on both sides
# so that natural handwriting variation doesn't trip the validator.
TYPICAL_ASPECT = {
    '0': (0.6, 3.0),
    '1': (1.5, 9.0),    # very tall, thin
    '2': (0.6, 3.0),
    '3': (0.6, 3.0),
    '4': (0.6, 3.0),
    '5': (0.6, 3.0),
    '6': (0.6, 3.0),
    '7': (0.6, 3.2),
    '8': (0.6, 3.0),
    '9': (0.6, 3.0),
    'x': (0.4, 1.7),    # roughly square (slightly taller okay)
    '+': (0.5, 1.8),    # roughly square
    '-': (0.05, 0.55),  # very wide, short
    '=': (0.05, 0.95),  # wider than tall
    '(': (1.6, 9.0),    # tall, thin
    ')': (1.6, 9.0),
    '/': (1.0, 6.0),    # tall slash
    '*': (0.4, 1.8),    # roughly square
}

# If the model's top-1 probability is at least this high, trust it even when
# the aspect is slightly outside the typical range. Stops the validator from
# overriding confident predictions on natural handwriting variation.
CONFIDENT_THRESHOLD = 0.95


# Per-label tolerance for the confident-top-1 case. Chars in STRICT_SHAPES
# have a tight aspect tolerance because their canonical shape is very
# distinctive — a roughly-square char shouldn't be tall, and '1' shouldn't be
# short/square (a square '1' is almost certainly '+' or another operator).
# Other digits get more slack because their handwriting varies more.
STRICT_SHAPES = {'x', '+', '*', '1', '(', ')', '-', '='}


def _aspect_validate(top_k: List[Candidate], aspect: float) -> str:
    """
    Pick the best label for the given aspect.

    If the top-1 is highly confident *and* the aspect is reasonably close to
    its canonical range, trust it. Otherwise walk top-K in probability order
    and return the first label whose typical aspect range includes `aspect`.
    Falls back to top-1 if no candidate fits.
    """
    top_label, top_prob = top_k[0]
    if top_prob >= CONFIDENT_THRESHOLD:
        rng = TYPICAL_ASPECT.get(top_label)
        if rng is None:
            return top_label
        lo, hi = rng
        tol = 0.15 if top_label in STRICT_SHAPES else 0.5
        if lo - tol <= aspect <= hi + tol:
            return top_label

    for label, _prob in top_k:
        rng = TYPICAL_ASPECT.get(label)
        if rng is None:
            continue
        if rng[0] <= aspect <= rng[1]:
            return label
    return top_label


def resolve_equation(top_k_per_char: List[List[Candidate]],
                     boxes: List[Tuple[int, int, int, int]]) -> str:
    """Pick the best label for each character. Returns the assembled equation string."""
    n = len(top_k_per_char)
    if n == 0:
        return ''

    _dbg(f"\n=== resolve_equation called, n={n} ===")
    picks: List[str] = []
    for i in range(n):
        candidates = top_k_per_char[i]
        top_label, top_prob = candidates[0]
        x, y, w, h = boxes[i]
        aspect = h / w if w > 0 else 1.0

        # Aspect validation: pick the best top-K label that fits the aspect.
        chosen = _aspect_validate(candidates, aspect)

        if chosen != top_label:
            _dbg(f"  char[{i}] top1={top_label!r}({top_prob:.2f}) aspect={aspect:.2f} → OVERRIDE → {chosen!r}  topk={candidates}")
        else:
            _dbg(f"  char[{i}] top1={top_label!r}({top_prob:.2f}) aspect={aspect:.2f} chosen={chosen!r}")
        picks.append(chosen)

    _dbg(f"  picks after per-char: {''.join(picks)}")

    if n >= 3:
        picks = _collapse_split_x(picks, top_k_per_char, boxes)
        picks = _collapse_split_div(picks)
        picks = _collapse_x_dash_artifact(picks)
        picks = _times_x_to_mul(picks, boxes)
        picks = _balance_parens(picks, top_k_per_char)
        picks = _dedupe_equals(picks, top_k_per_char)

    return ''.join(picks)


def _collapse_split_x(picks: List[str],
                      top_k: List[List[Candidate]],
                      boxes: List[Tuple[int, int, int, int]]) -> List[str]:
    """
    Clean up split-stroke artifacts around 'x'.

    Pattern A:  digit + digit (same label) close together where both have 'x'
                in top-K → both halves of a split 'x'. Collapse to 'x'.

    Pattern B:  'x' followed by a stray digit/x — drop the trailing token,
                unless preceded by a digit (that would be a real digit-x-digit
                times sign or coefficient pattern), and unless the two 'x'
                boxes have very different aspects (then they are likely two
                different characters both misclassified as 'x').
    """
    result = list(picks)
    i = 0
    while i < len(result) - 1:
        la, lb = result[i], result[i + 1]
        xa, ya, wa, ha = boxes[i]
        xb, yb, wb, hb = boxes[i + 1]
        gap = xb - (xa + wa)
        min_w = min(wa, wb)

        # Pattern B: 'x' followed by a stray digit or duplicate 'x'.
        # Two sub-cases:
        #   (a) xx: 'xx' is never valid math; collapse if aspects are similar
        #       (split stroke). Skip if aspects are very different (two
        #       genuinely different characters both misread as 'x').
        #       Always applies regardless of what precedes.
        #   (b) x<digit>: only fire when nothing/operator precedes — otherwise
        #       a digit-x-digit pattern (times sign or split x stroke pair)
        #       could be wrongly collapsed.
        if la == 'x' and lb == 'x' and gap <= min_w * 1.2:
            aspect_a = ha / wa if wa > 0 else 1.0
            aspect_b = hb / wb if wb > 0 else 1.0
            if abs(aspect_a - aspect_b) <= 1.0:
                _dbg(f"[DEBUG PatternB-xx] collapsing xx (aspects {aspect_a:.2f},{aspect_b:.2f})")
                result.pop(i + 1)
                top_k.pop(i + 1)
                continue

        prev_is_digit = (i > 0 and result[i - 1].isdigit())
        if la == 'x' and lb.isdigit() and gap <= min_w * 1.2 and not prev_is_digit:
            _dbg(f"[DEBUG PatternB-xd] dropping digit after x: la={la!r} lb={lb!r}")
            result.pop(i + 1)
            top_k.pop(i + 1)
            continue

        # Pattern A: same digit repeated, close together, both have x in top-K
        if la.isdigit() and lb.isdigit() and la == lb and gap <= min_w * 1.0:
            merged_w = (xb + wb) - xa
            merged_h = max(ya + ha, yb + hb) - min(ya, yb)
            merged_aspect = merged_w / merged_h if merged_h > 0 else 1.0
            x_prob_a = next((p for lbl, p in top_k[i] if lbl == 'x'), 0.0)
            x_prob_b = next((p for lbl, p in top_k[i + 1] if lbl == 'x'), 0.0)
            has_x = x_prob_a > 0.0 and x_prob_b > 0.0
            _dbg(f"[DEBUG PatternA] i={i} la={la!r} merged_aspect={merged_aspect:.2f} has_x={has_x}")
            if 0.6 <= merged_aspect <= 2.0 and has_x:
                result[i] = 'x'
                result.pop(i + 1)
                top_k.pop(i + 1)
                continue

        # Pattern C: digit + x + digit where outer digits are wide/flat
        # (h/w < 0.6) — these are the two diagonal strokes of a split 'x'
        # with the crossing detected as a third, separate piece.
        # Collapse all three into a single 'x'.
        if (la.isdigit() and lb == 'x' and
                i + 2 < len(result) and result[i + 2].isdigit()):
            aspect_a = ha / wa if wa > 0 else 1.0
            xc, yc, wc, hc = boxes[i + 2]
            aspect_c = hc / wc if wc > 0 else 1.0
            if aspect_a < 0.65 and aspect_c < 0.65:
                _dbg(f"[DEBUG PatternC] 3-way x split: {la!r}(asp={aspect_a:.2f}) x {result[i+2]!r}(asp={aspect_c:.2f}) → 'x'")
                result[i] = 'x'
                result.pop(i + 2)
                result.pop(i + 1)
                top_k.pop(i + 2)
                top_k.pop(i + 1)
                continue

        i += 1
    return result


def _times_x_to_mul(picks: List[str],
                    boxes: List[Tuple[int, int, int, int]]) -> List[str]:
    """
    Convert 'x' → '*' (multiplication) when context strongly suggests the
    user wrote a times sign rather than the variable.

    Safe contexts:
      1. No '=' in the expression → pure arithmetic, 'x' cannot be a variable.
         Convert all 'x' between digits/parens to '*'.
      2. Equation with '=': only convert 'digit x digit' (clearly between two
         numbers — almost always an explicit times sign). Leave 'digit x ('
         alone (treat as variable, since 'x(...)' is a common algebra pattern
         and the solver handles 'x*(' implicit multiplication).
    """
    has_eq = '=' in picks

    for i in range(1, len(picks) - 1):
        if picks[i] != 'x':
            continue
        prev = picks[i - 1]
        nxt  = picks[i + 1]
        if not prev.isdigit():
            continue

        if has_eq:
            # In equations, only convert when both neighbours are digits.
            if not nxt.isdigit():
                continue
        else:
            # Pure arithmetic — any 'x' between digit and digit/'(' is times.
            if not (nxt.isdigit() or nxt == '('):
                continue

        # If the preceding digit box is wider than tall (h/w < 0.65) it is
        # likely a split stroke of the 'x' itself, not a real digit.
        xp, yp, wp, hp = boxes[i - 1]
        if hp / wp < 0.65 if wp > 0 else False:
            _dbg(f"[DEBUG times_x] skip at [{i}] — prev is wide split stroke")
            continue

        _dbg(f"[DEBUG times_x] converting 'x' at [{i}] to '*'  (has_eq={has_eq})")
        picks[i] = '*'
    return picks


def _collapse_x_dash_artifact(picks: List[str]) -> List[str]:
    """
    When 'x' is split, the diagonal tail of one stroke can be detected as a
    separate '-' immediately after the 'x' box, giving 'x--' (the extra '-'
    plus the real one). 'x--' is never valid math — collapse to 'x-'.
    Also handle 'x-=' artifact → 'x='.
    """
    i = 0
    while i < len(picks) - 1:
        if picks[i] == 'x' and picks[i + 1] == '-':
            # Drop the '-' only if another operator follows (real '-', '=', '+')
            # meaning the first '-' is sandwiched with no operand — an artifact.
            if i + 2 < len(picks) and picks[i + 2] in ('-', '=', '+'):
                _dbg(f"[DEBUG x-artifact] dropping stray '-' after 'x' at [{i+1}]")
                picks.pop(i + 1)
                continue
        i += 1
    return picks


def _collapse_split_div(picks: List[str]) -> List[str]:
    """
    '÷' is often segmented into its bar ('-') and the rest ('/').  Collapse
    '-/' or '/-' into a single '/'.
    """
    i = 0
    while i < len(picks) - 1:
        pair = picks[i] + picks[i + 1]
        if pair in ('-/', '/-'):
            _dbg(f"[DEBUG collapse_div] merging {picks[i]!r}+{picks[i+1]!r} → '/' at [{i}]")
            picks[i] = '/'
            picks.pop(i + 1)
        else:
            i += 1
    return picks


def _balance_parens(picks: List[str], top_k: List[List[Candidate]]) -> List[str]:
    openers = sum(1 for c in picks if c == '(')
    closers = sum(1 for c in picks if c == ')')
    if openers == closers:
        return picks

    diff = openers - closers
    if diff > 0:
        for idx in range(len(picks) - 1, -1, -1):
            if diff == 0:
                break
            if picks[idx] == ')':
                continue
            if any(lbl == ')' for lbl, _ in top_k[idx][:3]):
                picks[idx] = ')'
                diff -= 1
    else:
        diff = -diff
        for idx in range(len(picks)):
            if diff == 0:
                break
            if picks[idx] == '(':
                continue
            if any(lbl == '(' for lbl, _ in top_k[idx][:3]):
                picks[idx] = '('
                diff -= 1
    return picks


def _dedupe_equals(picks: List[str], top_k: List[List[Candidate]]) -> List[str]:
    eq_positions = [i for i, c in enumerate(picks) if c == '=']
    if len(eq_positions) <= 1:
        return picks

    def eq_prob(i):
        for lbl, p in top_k[i]:
            if lbl == '=':
                return p
        return 0.0
    keep = max(eq_positions, key=eq_prob)
    for i in eq_positions:
        if i == keep:
            continue
        for lbl, _ in top_k[i]:
            if lbl != '=':
                picks[i] = lbl
                break
    return picks
