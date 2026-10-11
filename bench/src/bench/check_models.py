"""`bench check-models`: are the four configured models offered, priced and answering? (bench spec §15)"""

from bench.config import ROLES, Config
from bench.errors import BenchError, exception_text
from bench.llm import LLMClient, Message, Provider

CHECK_PROMPT = [Message(role="user", content="Reply with the word OK.")]
CHECK_MAX_TOKENS = 8  # a tiny call: enough to answer "OK"


def check_models(config: Config, provider: Provider) -> tuple[bool, list[str]]:
    """Return whether every model passed, and one report line per role."""
    try:
        offered = set(provider.list_models())
    except Exception as e:
        raise BenchError(f"couldn't list the provider's models: {exception_text(e)}") from e
    unpriced = set(config.unpriced_models())
    client = LLMClient(config, provider, calls_log=None)  # no run folder, so no call log; the report is the record
    all_passed, lines = True, []
    for role in ROLES:
        model = config.model_for(role)
        problem, detail = "", ""
        if model not in offered:
            problem = "not offered by the provider"
        elif model in unpriced:
            problem = "no price in prices_usd_per_mtok"
        else:
            try:
                result = client.complete(role, CHECK_PROMPT, max_tokens=CHECK_MAX_TOKENS)
                detail = f"served as {result.returned_model}, fingerprint {result.system_fingerprint}"
            except Exception as e:  # report every model, even when one call fails
                problem = f"test call failed: {exception_text(e)}"
        all_passed &= not problem
        lines.append(f"{role:<17} {model:<40} {'FAIL  ' + problem if problem else 'pass  ' + detail}")
    lines.append(f"spent ${client.spent_usd:.6f} on test calls")
    return all_passed, lines
