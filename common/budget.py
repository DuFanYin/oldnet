"""What programs read of a budget's text (planning/budget.h, Budget::print), as model-info says it."""


def said_of(text: str, name: str) -> list[str]:
    """what each line "name: .." of a budget's text says, in order"""
    return [line.removeprefix(f"{name}: ") for line in text.splitlines() if line.startswith(f"{name}: ")]


def numbers_in(said: str) -> dict[str, float]:
    """{name: number} of what such a line says, "name value name value .." """
    words = said.split()
    return {name: int(x) if x.isdigit() else float(x) for name, x in zip(words[::2], words[1::2], strict=True)}


def stage_bytes_of(text: str) -> list[dict[str, float]]:
    """a node's memory by a budget, item by item, in bytes: {name: bytes} a stage, by stage"""
    return [numbers_in(said) for said in said_of(text, "stage_bytes")]


def figures_of(text: str) -> dict[str, float]:
    """{name: number} of a plan's budget besides its memory: what its one line "figures: .." says"""
    [said] = said_of(text, "figures")
    return numbers_in(said)


def recovery_of(text: str) -> dict[str, float]:
    """{name: number} of how long a recovery may take by a plan's budget (planning/recovery_bound.h): what its one
    line "recovery: .." says"""
    [said] = said_of(text, "recovery")
    return numbers_in(said)
