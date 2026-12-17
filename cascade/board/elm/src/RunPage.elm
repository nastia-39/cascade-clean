module RunPage exposing (Model, Msg, init, subscriptions, update, view)

{-| The page of one run: what it is, where it stands, its particles as it went, and its rows
plotted against the step.

One step of the run is chosen at a time (`Model.chosen`): the particles drawn are those of
that step, the row of the table of the steps at it is marked, and the plots have a line at it.
-}

import Api exposing (Data, Detail, Frame, Motion, Run, Step)
import Chart
import Format
import Html exposing (Html, a, button, div, h1, input, p, section, span, table, tbody, td, text, th, thead, tr)
import Html.Attributes as A exposing (class, href)
import Html.Events exposing (onClick, onInput)
import Parts exposing (Context)
import Route
import Scatter
import Time



-- MODEL


type alias Model =
    { chosen : Maybe Int -- which of the steps drawn is shown; none: the last, as it comes
    , playing : Bool
    , zoom : Maybe ( Float, Float ) -- the steps the plots show; none: all of them
    , band : Maybe ( Float, Float ) -- the steps being dragged across on a plot
    }


init : Model
init =
    { chosen = Nothing, playing = False, zoom = Nothing, band = Nothing }



-- UPDATE


type Msg
    = Slid String
    | Chose Int
    | Played
    | Moved
    | Pressed Float
    | Dragged Float
    | Released
    | Unzoomed


{-| `frames`: how many steps of the run are drawn.
-}
update : Int -> Msg -> Model -> Model
update frames msg model =
    case msg of
        Slid said ->
            { model | chosen = String.toInt said, playing = False }

        Chose place ->
            { model | chosen = Just place, playing = False }

        Played ->
            if model.playing then
                { model | playing = False }

            else
                { model | playing = True, chosen = Just (restarted frames model.chosen) }

        Moved ->
            case model.chosen of
                Just place ->
                    if place + 1 >= frames then
                        { model | chosen = Nothing, playing = False }

                    else
                        { model | chosen = Just (place + 1) }

                Nothing ->
                    { model | playing = False }

        Pressed step ->
            { model | band = Just ( step, step ) }

        Dragged step ->
            { model | band = Maybe.map (\( from, _ ) -> ( from, step )) model.band }

        Released ->
            case model.band of
                Just ( from, to ) ->
                    if abs (to - from) >= 1 then
                        { model | band = Nothing, zoom = Just ( min from to, max from to ) }

                    else
                        { model | band = Nothing }

                Nothing ->
                    model

        Unzoomed ->
            { model | zoom = Nothing, band = Nothing }


{-| Where playing starts from: the step chosen, or the first where it is the last.
-}
restarted : Int -> Maybe Int -> Int
restarted frames chosen =
    case chosen of
        Just place ->
            if place + 1 >= frames then
                0

            else
                place

        Nothing ->
            0


subscriptions : Model -> Sub Msg
subscriptions model =
    if model.playing then
        Time.every 120 (\_ -> Moved)

    else
        Sub.none



-- VIEW


view : Context -> Model -> Detail -> Maybe Motion -> Html Msg
view context model detail motion =
    let
        run =
            detail.run

        frames =
            Maybe.withDefault [] (Maybe.map .frames motion)

        place =
            Maybe.withDefault (List.length frames - 1) model.chosen

        frame =
            List.head (List.drop place frames)

        cursor =
            Maybe.map (.seq >> toFloat) frame

        zoom =
            { range = model.zoom
            , band = model.band
            , pressed = Pressed
            , dragged = Dragged
            , released = Released
            , reset = Unzoomed
            }
    in
    div []
        [ a [ class "back", href (Route.toPath Route.Runs) ] [ text "← All runs" ]
        , div [ class "head" ] [ h1 [] [ text run.name ], Parts.statusPill run ]
        , p [ class "meta" ] [ text (run.id ++ " · added " ++ Parts.added context run ++ " · " ++ Parts.elapsed context run) ]
        , settings "data" (dataPairs run.data)
        , settings "params" (List.map (Parts.kv "") run.params)
        , failure run
        , tiles run
        , Parts.card "Dynamics"
            "the endpoints of the fit at one step, over the data and the endpoints of the truth, in the plane of the data's two principal directions"
            [ dynamics model detail motion frames place frame ]
        , zoomed model
        , Parts.card "−log p a datum"
            "on the data and on the held-out data, with the truth's on the held-out"
            [ Chart.view
                { scale = Chart.Linear
                , cursor = cursor
                , zoom = zoom
                , series =
                    [ { name = "data", class = "nll", lowest = False, points = against .nll detail.steps }
                    , { name = "held-out", class = "eval", lowest = False, points = against .heldOut detail.steps }
                    , { name = "truth, held-out", class = "truth", lowest = False, points = against .truth detail.steps }
                    ]
                }
            ]
        , Parts.card "D_t"
            "KL of the held-out data from the fit, both blurred to t: nothing where the fit tells all that is seen at t"
            [ Chart.view
                { scale = Chart.Linear
                , cursor = cursor
                , zoom = zoom
                , series = [ { name = "D_t", class = "resolved", lowest = True, points = against .dT detail.steps } ]
                }
            ]
        , Parts.card "t"
            "the cooling, log scale"
            [ Chart.view
                { scale = Chart.Log
                , cursor = cursor
                , zoom = zoom
                , series = [ { name = "t", class = "temp", lowest = False, points = against (.t >> Just) detail.steps } ]
                }
            ]
        , Parts.card "Atoms per level" "" [ levels detail ]
        ]



-- THE PLOTS


{-| How the plots are zoomed, and what leaves the zoom.
-}
zoomed : Model -> Html Msg
zoomed model =
    div [ class "controls zoom" ]
        (case model.zoom of
            Just ( from, to ) ->
                [ span [ class "info" ] [ text ("steps " ++ Format.count (round from) ++ " to " ++ Format.count (round to)) ]
                , button [ onClick Unzoomed ] [ text "All steps" ]
                ]

            Nothing ->
                [ span [ class "info" ] [ text "drag across a plot to look at those steps alone; double-click to see all" ] ]
        )



-- THE DYNAMICS


{-| The particles at the step chosen with what chooses it, beside the table of the steps.
-}
dynamics : Model -> Detail -> Maybe Motion -> List Frame -> Int -> Maybe Frame -> Html Msg
dynamics model detail motion frames place frame =
    case motion of
        Nothing ->
            p [ class "empty" ] [ text "…" ]

        Just moved ->
            if List.isEmpty frames then
                p [ class "empty" ] [ text "nothing kept yet" ]

            else
                div [ class "dynamics" ]
                    [ div []
                        [ Scatter.view moved frame
                        , controls model (List.length frames) place frame
                        , div [ class "legend" ]
                            [ key "datum" "data"
                            , key "true" "endpoints of the truth"
                            , key "particle" "endpoints of the fit, by weight"
                            ]
                        ]
                    , stepsTable (shownSteps detail.steps) frames (Maybe.map .seq frame)
                    ]


controls : Model -> Int -> Int -> Maybe Frame -> Html Msg
controls model frames place frame =
    div [ class "controls" ]
        [ button [ onClick Played ]
            [ text
                (if model.playing then
                    "Pause"

                 else
                    "Play"
                )
            ]
        , input
            [ A.type_ "range"
            , A.min "0"
            , A.max (String.fromInt (frames - 1))
            , A.value (String.fromInt place)
            , onInput Slid
            ]
            []
        , span [ class "info" ]
            [ text
                (case frame of
                    Just shown ->
                        "step " ++ Format.count shown.seq ++ " · t " ++ Format.number shown.t

                    Nothing ->
                        ""
                )
            ]
        ]


key : String -> String -> Html msg
key name said =
    span [ class "key" ] [ span [ class ("dot " ++ name) ] [], text said ]


{-| The steps the table shows: those that were scored on the held-out data, one a
temperature; every step kept where none was.
-}
shownSteps : List Step -> List Step
shownSteps steps =
    case List.filter (\step -> step.heldOut /= Nothing) steps of
        [] ->
            steps

        scored ->
            scored


{-| The table of the steps.  The row marked is the last at or before the step drawn; a row
chosen draws the step nearest to it.
-}
stepsTable : List Step -> List Frame -> Maybe Int -> Html Msg
stepsTable steps frames drawn =
    let
        marked =
            case drawn of
                Just seq ->
                    List.filter (\step -> step.seq <= seq) steps |> List.map .seq |> List.maximum

                Nothing ->
                    Nothing

        number read step =
            td [ class "num" ] [ text (Format.orDash Format.number (read step)) ]

        line step =
            tr
                [ A.classList [ ( "chosen", Just step.seq == marked ) ]
                , onClick (Chose (nearest step.seq frames))
                ]
                [ td [ class "num" ] [ text (Format.count step.seq) ]
                , number (.t >> Just) step
                , number .nll step
                , number .heldOut step
                , number .truth step
                , number .dT step
                , td [ class "num" ] [ text (String.join " " (List.map String.fromInt step.alive)) ]
                ]
    in
    div [ class "scroll" ]
        [ table [ class "grid steps" ]
            [ thead []
                [ tr []
                    (List.map (\name -> th [ class "num" ] [ text name ])
                        [ "step", "t", "−log p, data", "held-out", "truth", "D_t", "atoms" ]
                    )
                ]
            , tbody [] (List.map line steps)
            ]
        ]


{-| Which of the steps drawn is nearest to the step `seq`.
-}
nearest : Int -> List Frame -> Int
nearest seq frames =
    List.indexedMap (\place frame -> ( abs (frame.seq - seq), place )) frames
        |> List.minimum
        |> Maybe.map Tuple.second
        |> Maybe.withDefault 0



-- THE REST OF THE PAGE


{-| A line of settings under its name.
-}
settings : String -> List (Html msg) -> Html msg
settings name boxes =
    div [ class "pgroups" ] [ span [ class "pg-name" ] [ text name ], span [ class "params" ] boxes ]


dataPairs : Data -> List (Html msg)
dataPairs data =
    [ Parts.kv "levels" (String.fromInt (List.length data.ks))
    , Parts.kv "atoms" (String.join " " (List.map String.fromInt data.ks))
    , Parts.kv "d" (Format.orDash String.fromInt data.d)
    , Parts.kv "N" (Format.orDash Format.count data.n)
    , Parts.kv "law" data.law
    , Parts.kv "noise" (Format.orDash Format.number data.noise)
    , Parts.kv "seed" (Format.orDash String.fromInt data.seed)
    ]
        ++ flag data.affine "affine"
        ++ flag data.equalWeights "equal weights"


flag : Bool -> String -> List (Html msg)
flag set name =
    if set then
        [ Parts.kv "" name ]

    else
        []


{-| Where the run stands, a number a tile.
-}
tiles : Run -> Html msg
tiles run =
    div [ class "tiles" ]
        [ tile "KL from the truth" (Parts.kl run)
        , tile "−log p, data" (Format.orDash Format.number run.metrics.nll)
        , tile "−log p, held-out" (Format.orDash Format.number run.metrics.heldOut)
        , tile "truth, held-out" (Format.orDash Format.number run.metrics.truth)
        , tile "D_t" (Format.orDash Format.number run.metrics.dT)
        , tile "t" (Format.orDash Format.number run.metrics.t)
        , tile "steps" (Format.orDash Format.count run.metrics.steps)
        ]


tile : String -> String -> Html msg
tile name value =
    div [ class "tile" ] [ div [ class "label" ] [ text name ], div [ class "value small" ] [ text value ] ]


{-| What a step holds of one number, against its place in the run.
-}
against : (Step -> Maybe Float) -> List Step -> List ( Float, Float )
against read steps =
    List.filterMap (\step -> Maybe.map (Tuple.pair (toFloat step.seq)) (read step)) steps


failure : Run -> Html msg
failure run =
    case run.error of
        Just error ->
            section [ class "card" ] [ p [ class "empty bad" ] [ text error ] ]

        Nothing ->
            text ""


{-| The atoms of every level: those the fit ended with beside those of the truth, or those
of the last row kept while the run has not ended.
-}
levels : Detail -> Html msg
levels detail =
    let
        grid heads lines =
            table [ class "grid narrow" ]
                [ thead [] [ tr [] (List.map (\head -> th [ class "num" ] [ text head ]) heads) ]
                , tbody [] (List.map (\line -> tr [] (List.map (\cell -> td [ class "num" ] [ text (String.fromInt cell) ]) line)) lines)
                ]
    in
    case ( detail.levels, List.reverse detail.steps ) of
        ( [], [] ) ->
            p [ class "empty" ] [ text "nothing kept yet" ]

        ( [], last :: _ ) ->
            grid [ "level", "atoms of the fit" ] (List.indexedMap (\level alive -> [ level, alive ]) last.alive)

        ( ended, _ ) ->
            grid [ "level", "atoms of the fit", "atoms of the truth" ] (List.map (\level -> [ level.level, level.alive, level.truth ]) ended)
