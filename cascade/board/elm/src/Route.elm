module Route exposing (Route(..), fromUrl, toPath)

{-| The pages of the board, and their addresses.
-}

import Url exposing (Url)
import Url.Parser as P exposing ((</>))


type Route
    = Runs
    | OneRun String
    | NotFound


fromUrl : Url -> Route
fromUrl url =
    P.parse parser url |> Maybe.withDefault NotFound


parser : P.Parser (Route -> a) a
parser =
    P.oneOf
        [ P.map Runs P.top
        , P.map OneRun (P.s "run" </> P.string)
        ]


toPath : Route -> String
toPath route =
    case route of
        Runs ->
            "/"

        OneRun id ->
            "/run/" ++ id

        NotFound ->
            "/"
