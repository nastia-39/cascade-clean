module Parts exposing (Context, added, card, elapsed, kl, kv, statusPill)

{-| The small pieces the table of the runs and the page of a run are both made of.
-}

import Api exposing (Run, Status(..))
import Format
import Html exposing (Html, b, h2, header, section, span, text)
import Html.Attributes exposing (class, title)
import Time


{-| What a piece needs beside its run: the zone of the reader, and the present moment.
-}
type alias Context =
    { zone : Time.Zone
    , now : Time.Posix
    }


{-| The status of a run as a coloured pill; its error, where it has one, is its tooltip.
-}
statusPill : Run -> Html msg
statusPill run =
    let
        said =
            case run.status of
                Running ->
                    "running"

                Done ->
                    "done"

                Failed ->
                    "failed"

                Other other ->
                    other
    in
    span [ class ("status status-" ++ said), title (Maybe.withDefault "" run.error) ] [ text said ]


{-| A setting as a small box: its name, where it has one apart from its value, then the value.
-}
kv : String -> String -> Html msg
kv name value =
    span [ class "kv" ]
        (if name == "" then
            [ text value ]

         else
            [ b [] [ text name ], text value ]
        )


{-| A titled box of the page.
-}
card : String -> String -> List (Html msg) -> Html msg
card name sub body =
    section [ class "card" ]
        (header [] [ h2 [] [ text name ], span [ class "sub" ] [ text sub ] ] :: body)


added : Context -> Run -> String
added context run =
    Format.localTime context.zone (Time.millisToPosix (round (run.created * 1000)))


{-| How long a run took, or has taken so far while it is running.
-}
elapsed : Context -> Run -> String
elapsed context run =
    case ( run.elapsed, run.status ) of
        ( Just seconds, _ ) ->
            Format.duration seconds

        ( Nothing, Running ) ->
            Format.duration (toFloat (Time.posixToMillis context.now) / 1000 - run.created)

        ( Nothing, _ ) ->
            "–"


kl : Run -> String
kl run =
    case ( run.metrics.kl, run.metrics.klSe ) of
        ( Just value, Just error ) ->
            Format.number value ++ " ± " ++ Format.number error

        ( Just value, Nothing ) ->
            Format.number value

        ( Nothing, _ ) ->
            "–"
