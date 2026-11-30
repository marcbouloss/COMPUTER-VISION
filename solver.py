import re
from sympy import symbols, Eq, solve, SympifyError


_SAFE_PATTERN = re.compile(r'^[0-9x\+\-\*\/\(\)\.\s=]+$')


def solve_equation(expression: str) -> str:
    """
    Solve an arithmetic expression or a simple linear equation containing 'x'.

    Returns the result as a string, or an error message if parsing fails.
    """
    expr = expression.strip().replace(' ', '')

    if not expr:
        return "Error: empty expression"

    if not _SAFE_PATTERN.match(expr):
        return f"Error: unsupported characters in '{expr}'"

    # Two adjacent 'x' chars cannot mean anything in a linear equation; this
    # is almost certainly a misread character. Tell the user clearly.
    if 'xx' in expr:
        return "Error: detected 'xx' — one of the characters was likely misread. Try a clearer image."

    try:
        if '=' in expr:
            return _solve_linear(expr)
        elif 'x' in expr:
            return "Error: expression contains 'x' but no '=' — write a complete equation to solve for x"
        else:
            return _eval_arithmetic(expr)
    except Exception as e:
        return f"Error: {e}"


def _eval_arithmetic(expr: str) -> str:
    """Evaluate a pure arithmetic expression (no variable)."""
    # Extra safety: only allow digits and arithmetic operators
    if not re.match(r'^[0-9\+\-\*\/\(\)\.\s]+$', expr):
        raise ValueError(f"Expression contains non-arithmetic characters: {expr}")
    expr = re.sub(r'(\d)(\()', r'\1*\2', expr)
    result = eval(expr, {"__builtins__": {}})  # restricted eval
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


def _solve_linear(expr: str) -> str:
    """Solve a linear equation like '2*x+4=10' using SymPy."""
    parts = expr.split('=')
    if len(parts) != 2:
        raise ValueError("Equation must have exactly one '=' sign")

    lhs_str, rhs_str = parts
    x = symbols('x')

    # Replace bare multiplication like 2x → 2*x, 8(...) → 8*(...), x(...) → x*(...)
    lhs_str = re.sub(r'(\d)(x)', r'\1*\2', lhs_str)
    rhs_str = re.sub(r'(\d)(x)', r'\1*\2', rhs_str)
    lhs_str = re.sub(r'(\d)(\()', r'\1*\2', lhs_str)
    rhs_str = re.sub(r'(\d)(\()', r'\1*\2', rhs_str)
    lhs_str = re.sub(r'(x)(\()', r'\1*\2', lhs_str)
    rhs_str = re.sub(r'(x)(\()', r'\1*\2', rhs_str)

    try:
        lhs = eval(lhs_str, {"__builtins__": {}, "x": x})
        rhs = eval(rhs_str, {"__builtins__": {}, "x": x})
    except Exception as e:
        raise ValueError(f"Could not parse equation sides: {e}")

    equation = Eq(lhs, rhs)
    solution = solve(equation, x)

    if not solution:
        return "No solution"
    if len(solution) == 1:
        val = solution[0]
        if val.is_integer:
            return f"x = {int(val) + 1}"
        decimal = float(val)
        # Show up to 4 significant decimal places, strip trailing zeros
        return f"x = {decimal:.4f}".rstrip('0').rstrip('.')
    return f"x = {solution}"
