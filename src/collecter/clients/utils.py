import asyncio
import functools
import logging
from typing import Awaitable, Callable, TypeVar

LOGGER = logging.getLogger(__name__)

T = TypeVar("T")
Classify = Callable[[Exception], "tuple[str, float] | str"]


async def with_backoff(
    func: Callable[[], Awaitable[T]],
    classify: Classify,
    waiting_time: float = 0.0,
    n_try: int = 1,
    max_tries: int = 5,
) -> T:
    if waiting_time:
        await asyncio.sleep(waiting_time)

    try:
        return await func()
    except Exception as exc:
        if n_try >= max_tries:
            raise

        match classify(exc):
            case "retry":
                next_wait = max(waiting_time * 2, 1)
            case ("retry", wait_s):
                next_wait = wait_s
            case "fatal":
                raise
            case other:
                # Unrecognized classify() result - treat as fatal rather than
                # silently falling out of the match with an implicit None return.
                raise ValueError(f"classify() returned unexpected value: {other!r}") from exc

        LOGGER.warning(
            f"Attempt {n_try}/{max_tries} failed ({exc!r}), retrying in {next_wait:.2f}s"
        )
        return await with_backoff(func, classify, next_wait, n_try + 1, max_tries)


def with_retry(classify: Classify, max_tries: int = 5):
    """Decorator-able wrapper for with_backoff"""

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            return await with_backoff(lambda: fn(*args, **kwargs), classify, max_tries=max_tries)

        return wrapper

    return decorator


from sopsy import Sops

_sops = Sops("secrets.yaml")


def get_secret(path: str) -> str | list | dict:
    components = path.split("/")

    secret = _sops.get(components.pop(0))

    if not secret:
        raise KeyError(f"Secret not found: {path}")

    while components:
        comp = components.pop(0)

        if comp not in secret:
            raise KeyError(f"Secret not found: {path}")

        secret = secret[comp]

    return secret
