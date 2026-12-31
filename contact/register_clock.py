"""Recreate the date used by the original screen and baseline on this study."""

from . import register


def fixed_template(tokenizer, model, day=28):
    template = tokenizer.chat_template
    if model == "q4":
        assert "strftime_now" not in template
        return template
    assert model == "smol3" and day in (28, 30)
    marker = 'strftime_now("%d %B %Y")'
    assert template.count(marker) == 1
    return template.replace(marker, f'"{day} December 2026"')


def configure(driver, model, day=28):
    original = driver.tokenize

    def pinned(tokenizer, items):
        saved = tokenizer.chat_template
        tokenizer.chat_template = fixed_template(tokenizer, model, day)
        try:
            return original(tokenizer, items)
        finally:
            tokenizer.chat_template = saved

    driver.tokenize = pinned


def check_pairing(model):
    import numpy as np

    d = register.OUT / model / "test_parts"
    for k, (panel, task, arm, ids) in enumerate(register.jobs("test")):
        if arm == "base":
            reference = k
            continue
        for j in range(0, len(ids), 8):
            path = d / f"{k:03}-{j:03}.npz"
            if path.with_suffix(".json").exists():
                with (
                    np.load(path) as states,
                    np.load(d / f"{reference:03}-{j:03}.npz") as base,
                ):
                    np.testing.assert_array_equal(states["state"][0], base["state"][0])
