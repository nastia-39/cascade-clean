module ChainPage exposing (Pick, Said, list, view)

{-| Chains of fits: the table of them, and the page of one.

A chain is fits of a level more each; every fit after the first is begun from the point of
the one before it where `D_t` was least, at the temperature `t*` of that point.  The page
of a chain shows `D_t` of every fit against the cooling, and where every fit was begun.
-}

import Api exposing (Chain, Link, Scheduled)
import Chart
import Format
import Html exposing (Html, a, button, div, h1, p, span, table, tbody, td, text, th, thead, tr)
import Html.Events exposing (onClick)
import Html.Attributes exposing (class, href)
import Parts exposing (Context)
import Route
import Time



-- THE TABLE OF THE CHAINS


list : Context -> List Chain -> Html msg
list context chains =
    if List.isEmpty chains then
        p [ class "empty" ] [ text "no chain yet: python -m cascade.chain" ]

    else
        table [ class "grid" ]
            [ thead [] [ tr [] (List.map heading [ "id", "name", "added", "status" ] ++ List.map numeric [ "links", "atoms of the last", "KL of the last" ]) ]
            , tbody [] (List.map (row context) chains)
            ]


heading : String -> Html msg
heading name =
    th [] [ text name ]


{-| The heading of a column of numbers, which are set to the right.
-}
numeric : String -> Html msg
numeric name =
    th [ class "num" ] [ text name ]


row : Context -> Chain -> Html msg
row context chain =
    let
        last =
            List.head (List.reverse chain.links)
    in
    tr []
        [ td [] [ a [ href (Route.toPath (Route.OneChain chain.id)) ] [ text chain.id ] ]
        , td [] [ text chain.name ]
        , td [] [ text (Format.localTime context.zone (Time.millisToPosix (round (chain.created * 1000)))) ]
        , td [] [ pill chain ]
        , td [ class "num" ] [ text (String.fromInt (List.length chain.links)) ]
        , td [ class "num" ] [ text (Maybe.withDefault "–" (Maybe.map (.alive >> atoms) last)) ]
        , td [ class "num" ] [ text (Maybe.withDefault "–" (Maybe.map (.run >> Parts.kl) last)) ]
        ]


pill : Chain -> Html msg
pill chain =
    span [ class ("status status-" ++ chain.status), Html.Attributes.title (Maybe.withDefault "" chain.error) ] [ text chain.status ]


atoms : List Int -> String
atoms counts =
    if List.isEmpty counts then
        "–"

    else
        String.join " " (List.map String.fromInt counts)



-- THE PAGE OF A CHAIN


{-| A point chosen on the plot of the atoms apart: where a fit of a level more would begin.
-}
type alias Pick =
    { run : String
    , seq : Int
    , t : Float
    , atoms : Int
    }


{-| What the page says: `ignored` of what a plot tells of the mouse, which it does nothing
with; `picked` of a point chosen (none: it is let go); `schedule` to schedule a fit from the
point chosen; `unschedule` to drop one scheduled.
-}
type alias Said msg =
    { ignored : msg
    , picked : Maybe Pick -> msg
    , schedule : Pick -> msg
    , unschedule : String -> msg
    }


{-| `chosen`: the point chosen on the plot; `refused`: why the last thing asked was not done.
-}
view : Said msg -> Context -> Maybe Pick -> Maybe String -> Chain -> Html msg
view said context chosen refused chain =
    let
        ignored =
            said.ignored

        lines =
            List.map (\link -> ( link.run.id, List.sortBy (.t >> negate) link.distinct )) chain.links

        picked series point =
            List.drop series lines
                |> List.head
                |> Maybe.andThen
                    (\( run, points ) ->
                        List.head (List.drop point points)
                            |> Maybe.map (\at -> { run = run, seq = at.seq, t = at.t, atoms = at.atoms })
                    )
                |> said.picked
    in
    div []
        [ a [ class "back", href (Route.toPath Route.Chains) ] [ text "← All chains" ]
        , div [ class "head" ] [ h1 [] [ text chain.name ], pill chain ]
        , p [ class "meta" ]
            [ text (chain.id ++ " · added " ++ Format.localTime context.zone (Time.millisToPosix (round (chain.created * 1000)))) ]
        , Parts.card "Links"
            "a fit has a level more than the one it is from, and is begun from a dip of its D_t, at the temperature t* of that point; a tree has a fit for every dip"
            [ links said.unschedule chain ]
        , Parts.card "D_t along the cooling"
            "of every fit, against t: colder to the right; the least of each is marked"
            [ Chart.view
                { scale = Chart.Log
                , cursor = Nothing
                , axis = { title = "t", scale = Chart.Log, reversed = True }
                , zoom = { range = Nothing, changed = always ignored }
                , series = List.map curve chain.links
                }
            ]
        , Parts.card "Distinct atoms along the cooling"
            "of the last level of every fit, against t: colder to the right; atoms nearer than the merge distance count as one. Click a point to schedule a fit of a level more from it"
            [ Chart.pickable picked
                { scale = Chart.Linear
                , cursor = Nothing
                , axis = { title = "t", scale = Chart.Log, reversed = True }
                , zoom = { range = Nothing, changed = always ignored }
                , series = List.map apart chain.links
                }
            , case chosen of
                Just pick ->
                    div [ class "pick" ]
                        [ text
                            ("from "
                                ++ pick.run
                                ++ " at step "
                                ++ Format.count pick.seq
                                ++ ": t* = "
                                ++ Format.number pick.t
                                ++ ", "
                                ++ String.fromInt pick.atoms
                                ++ " distinct atoms"
                            )
                        , button [ onClick (said.schedule pick) ] [ text "Schedule a fit of a level more" ]
                        , button [ onClick (said.picked Nothing) ] [ text "Cancel" ]
                        ]

                Nothing ->
                    text ""
            , case refused of
                Just why ->
                    p [ class "empty bad" ] [ text why ]

                Nothing ->
                    text ""
            ]
        ]


apart : Link -> Chart.Series
apart link =
    { name = "level " ++ String.fromInt link.position ++ " · " ++ link.run.id
    , class = "link" ++ String.fromInt (modBy 5 link.position)
    , lowest = False
    , points = List.map (\at -> ( at.t, toFloat at.atoms )) (List.sortBy (.t >> negate) link.distinct)
    }


curve : Link -> Chart.Series
curve link =
    { name = "level " ++ String.fromInt link.position ++ " · " ++ link.run.id
    , class = "link" ++ String.fromInt (modBy 5 link.position)
    , lowest = True
    , points = List.sortBy (Tuple.first >> negate) link.curve
    }


links : (String -> msg) -> Chain -> Html msg
links unschedule chain =
    table [ class "grid" ]
        [ thead []
            [ tr []
                (numeric "depth"
                    :: List.map heading [ "run", "status", "from" ]
                    ++ List.map numeric [ "levels", "begun at t*", "at step", "atoms there", "made one", "least D_t", "at t", "atoms at the end", "KL" ]
                )
            ]
        , tbody [] (List.map line chain.links ++ List.map (waiting unschedule) chain.scheduled)
        ]


{-| A fit scheduled, as a line of the table of the fits.
-}
waiting : (String -> msg) -> Scheduled -> Html msg
waiting unschedule held =
    let
        number value =
            td [ class "num" ] [ text value ]
    in
    tr []
        ([ number (String.fromInt held.position)
         , td [] [ button [ onClick (unschedule held.id) ] [ text "drop" ] ]
         , td [] [ span [ class "status status-scheduled" ] [ text "scheduled" ] ]
         , td [] [ a [ href (Route.toPath (Route.OneRun held.fromRun)) ] [ text held.fromRun ] ]
         , number (String.fromInt (held.position + 1))
         , number (Format.number held.t)
         , number (Format.count held.fromSeq)
         ]
            ++ List.repeat 6 (number "–")
        )


line : Link -> Html msg
line link =
    let
        least =
            List.head (List.sortBy Tuple.second link.curve)

        number value =
            td [ class "num" ] [ text value ]
    in
    tr []
        [ number (String.fromInt link.position)
        , td [] [ a [ href (Route.toPath (Route.OneRun link.run.id)) ] [ text link.run.id ] ]
        , td [] [ Parts.statusPill link.run ]
        , td [] [ Maybe.withDefault (text "–") (Maybe.map (\from -> a [ href (Route.toPath (Route.OneRun from)) ] [ text from ]) link.fromRun) ]
        , number (String.fromInt (link.position + 1))
        , number (Format.number link.tStart)
        , number (Format.orDash Format.count link.fromSeq)
        , number (atoms link.before)
        , number (atoms link.after)
        , number (Format.orDash (Tuple.second >> Format.number) least)
        , number (Format.orDash (Tuple.first >> Format.number) least)
        , number (atoms link.alive)
        , number (Parts.kl link.run)
        ]
