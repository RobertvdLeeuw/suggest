import asyncio

from async_spotify import SpotifyApiClient
from async_spotify.authentification import SpotifyAuthorisationToken
from async_spotify.authentification.authorization_flows import AuthorizationCodeFlow

from .utils import get_secret

auth_flow = AuthorizationCodeFlow(
    application_id=get_secret("spotify/client/id"),
    application_secret=get_secret("spotify/client/secret"),
    scopes=[
        "user-library-read",
        "playlist-read-private",
        "playlist-read-collaborative",
        "user-read-currently-playing",
        "user-read-playback-state",
    ],
    redirect_url="http://127.0.0.1:8888/callback",
)


async def main():
    api_client = SpotifyApiClient(auth_flow)
    print(api_client.build_authorization_url(show_dialog=True))
    code = input("Code: ")

    auth_token: SpotifyAuthorisationToken = await api_client.get_auth_token_with_code(code)

    print("Access:", auth_token.access_token)
    print("Refresh:", auth_token.refresh_token)


asyncio.run(main())
