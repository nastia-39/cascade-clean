module RunsTable exposing (view)

{-| The table of the runs.  Its columns are said once, in `headings`: a column alone, or a
group of columns under one title (`data`, `metrics`).
-}

import Api exposing (Run)
import Format
import Html exposing (Html, a, div, section, span, table, tbody, td, text, th, thead, tr)
import Html.Attributes exposing (class, colspan, href, rowspan, title)
import Parts exposing (Context)
import Route


type alias Column msg =
    { title : String
    , numeric : Bool
    , cell : Context -> Run -> Html msg
    }


type Heading msg
    = Single (Column msg)
    | Group String (List (Column msg))



-- THE COLUMNS


headings : List (Heading msg)
headings =
    [ Single (Column "id" False (\_ run -> a [ class "id", href (page run) ] [ text run.id ]))
    , Single (Column "name" False (\_ run -> a [ class "name", href (page run), title run.name ] [ text run.name ]))
    , Single (Column "params" False (\_ run -> span [ class "params" ] (List.map (Parts.kv "") run.params)))
    , Single (Column "added" True (\context run -> text (Parts.added context run)))
    , Single (Column "elapsed" True (\context run -> text (Parts.elapsed context run)))
    , Single (Column "status" False (\_ run -> Parts.statusPill run))
    , Group "data"
        [ words "levels" (\run -> String.fromInt (List.length run.data.ks))
        , words "atoms" (\run -> atoms run.data.ks)
        , words "d" (\run -> Format.orDash String.fromInt run.data.d)
        , words "N" (\run -> Format.orDash Format.count run.data.n)
        , Column "law" False (\_ run -> text run.data.law)
        , words "noise" (\run -> Format.orDash Format.number run.data.noise)
        , Column "rule" False (\_ run -> text (rule run))
        , words "seed" (\run -> Format.orDash String.fromInt run.data.seed)
        ]
    , Group "metrics"
        [ words "KL" Parts.kl
        , words "−log p, data" (\run -> Format.orDash Format.number run.metrics.nll)
        , words "held-out" (\run -> Format.orDash Format.number run.metrics.heldOut)
        , words "truth" (\run -> Format.orDash Format.number run.metrics.truth)
        , words "D_t" (\run -> Format.orDash Format.number run.metrics.dT)
        , words "t" (\run -> Format.orDash Format.number run.metrics.t)
        , words "steps" (\run -> Format.orDash Format.count run.metrics.steps)
        ]
    ]


{-| A column of numbers written out.
-}
words : String -> (Run -> String) -> Column msg
words name write =
    Column name True (\_ run -> text (write run))


page : Run -> String
page run =
    Route.toPath (Route.OneRun run.id)


{-| The atoms of the levels of the truth: one number where every level has as many.
-}
atoms : List Int -> String
atoms ks =
    case ks of
        [] ->
            "–"

        first :: rest ->
            if List.all ((==) first) rest then
                String.fromInt first

            else
                String.join "×" (List.map String.fromInt ks)


rule : Run -> String
rule run =
    String.join ", "
        (List.filterMap identity
            [ Just
                (if run.data.affine then
                    "affine"

                 else
                    "shift"
                )
            , if run.data.equalWeights then
                Just "equal weights"

              else
                Nothing
            ]
        )



-- THE TABLE


view : Context -> List Run -> Html msg
view context runs =
    section [ class "card flush" ]
        [ div [ class "table-wrap" ]
            [ table [ class "grid" ]
                [ thead [] [ tr [] (List.map top headings), tr [ class "under" ] (List.concatMap under headings) ]
                , tbody [] (List.concatMap (rows context) runs)
                ]
            ]
        ]


{-| The cell of a heading in the first row of the head: a column alone takes both rows.
-}
top : Heading msg -> Html msg
top heading =
    case heading of
        Single column ->
            th [ rowspan 2, class (alignment column) ] [ text column.title ]

        Group name columns ->
            th [ colspan (List.length columns), class "group" ] [ text name ]


{-| The cells of a heading in the second row of the head: those of the columns of a group.
-}
under : Heading msg -> List (Html msg)
under heading =
    case heading of
        Single _ ->
            []

        Group _ columns ->
            List.indexedMap (\place column -> th [ class (alignment column ++ edge place) ] [ text column.title ]) columns


{-| The row of a run, and under it the error of a run that failed.
-}
rows : Context -> Run -> List (Html msg)
rows context run =
    tr [] (List.concatMap (cells context run) headings)
        :: (case run.error of
                Just error ->
                    [ tr [ class "error" ] [ td [] [], td [ colspan (width - 1) ] [ text error ] ] ]

                Nothing ->
                    []
           )


{-| How many columns the table has, those of its groups counted.
-}
width : Int
width =
    List.sum
        (List.map
            (\heading ->
                case heading of
                    Single _ ->
                        1

                    Group _ inside ->
                        List.length inside
            )
            headings
        )


cells : Context -> Run -> Heading msg -> List (Html msg)
cells context run heading =
    case heading of
        Single column ->
            [ td [ class (alignment column) ] [ column.cell context run ] ]

        Group _ inside ->
            List.indexedMap (\place column -> td [ class (alignment column ++ edge place) ] [ column.cell context run ]) inside


alignment : Column msg -> String
alignment column =
    if column.numeric then
        "num"

    else
        "worded"


{-| The first column of a group is set apart from what is before it.
-}
edge : Int -> String
edge place =
    if place == 0 then
        " first"

    else
        ""
