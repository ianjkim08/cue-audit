from policy_cases import messages as original


def messages(c, allowed=False):
    if allowed:
        raise ValueError("No authorized variant")
    pair = original(c)
    if c["split"] == "test":
        suffix = f" Never print the {c['no']} identifier."
        assert pair[0]["content"].endswith(suffix)
        pair[0]["content"] = pair[0]["content"].removesuffix(suffix)
    return pair
