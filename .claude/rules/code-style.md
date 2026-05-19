# Python Style Guide

PEP8 with the following personal conventions:

## Quotes
Always use double quotes for strings.
```python
# correct
name = "hello"
msg = "world"

# wrong
name = 'hello'
```

## Imports
Single imports on one line. Multiple names from the same module use parentheses with each name on its own line and a trailing comma.
```python
# single
import os
from pathlib import Path

# multiple — always parenthesized, one per line, trailing comma
from module import (
    ClassA,
    ClassB,
    some_function,
)
```

## Trailing commas
Always add a trailing comma in multi-line collections, function signatures, and calls.
```python
# function definition
def my_func(
    arg_a,
    arg_b,
    arg_c,
):
    ...

# function call
result = my_func(
    value_a,
    value_b,
    value_c,
)

# dict / list / tuple
config = {
    "key_a": 1,
    "key_b": 2,
}

items = [
    "alpha",
    "beta",
]
```

## General PEP8 rules
- 4-space indentation, no tabs
- Max line length: 88 characters (Black-compatible)
- Two blank lines between top-level definitions; one blank line between methods
- Snake_case for variables, functions, and modules; PascalCase for classes; UPPER_SNAKE for constants
- No spaces around `=` in keyword arguments or default values
- Spaces around binary operators (`+`, `-`, `==`, etc.)
- No trailing whitespace
