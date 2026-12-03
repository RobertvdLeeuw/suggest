import httpx

from .utils import get_secret

AUTH_HEADER = {"Authorization": f"Token {get_secret('listenbrainz/token')}"}
# X-RateLimit-Limit: Number of requests allowed in given time window
# X-RateLimit-Remaining: Number of requests remaining in current time window
# X-RateLimit-Reset-In: Number of seconds when current time window expires (recommended: this header is resilient against clients with incorrect clocks)
# X-RateLimit-Reset: UNIX epoch number of seconds (without timezone) when current time window expires 1
# Application name/<version> ( contact-email )
