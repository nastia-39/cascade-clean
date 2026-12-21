module Chart exposing (Axis, Scale(..), Series, Zoom, pickable, steps, view)

{-| A plot of series against one axis, drawn by Plotly as the dashboard before this one was:
the values under the pointer are told, a box dragged on the plot is looked at alone, a double
click shows all again, and a series is hidden by its name in the legend.

Elm says what is plotted (`view`); the element `plotly-chart` of `static/index.html` draws
it, and tells of the part of the axis that was chosen on it (`Zoom.changed`).
-}

import Html exposing (Html)
import Html.Attributes as A
import Html.Events as E
import Json.Decode as D
import Json.Encode as J


{-| A line of the plot: its name in the legend, the colour it is drawn in (a name the
element knows), and its points.  `lowest`: whether its lowest point seen is marked.
-}
type alias Series =
    { name : String
    , class : String
    , points : List ( Float, Float )
    , lowest : Bool
    }


type Scale
    = Linear
    | Log


{-| The axis the series are plotted against.
-}
type alias Axis =
    { title : String
    , scale : Scale
    , reversed : Bool
    }


{-| The steps of a run, as an axis.
-}
steps : Axis
steps =
    { title = "step", scale = Linear, reversed = False }


{-| The part of the axis that is looked at, and what is said when another is chosen on the
plot (none: all of it).
-}
type alias Zoom msg =
    { range : Maybe ( Float, Float )
    , changed : Maybe ( Float, Float ) -> msg
    }


type alias Chart msg =
    { scale : Scale, axis : Axis, series : List Series, cursor : Maybe Float, zoom : Zoom msg }


view : Chart msg -> Html msg
view =
    drawn Nothing


{-| A plot whose points are chosen by a click: `picked` is said of the series and the point of
it, both counted from 0 as they are given.
-}
pickable : (Int -> Int -> msg) -> Chart msg -> Html msg
pickable picked =
    drawn (Just picked)


drawn : Maybe (Int -> Int -> msg) -> Chart msg -> Html msg
drawn picked chart =
    let
        click =
            case picked of
                Just said ->
                    [ E.on "picked" (D.map2 said (D.at [ "detail", "series" ] D.int) (D.at [ "detail", "point" ] D.int)) ]

                Nothing ->
                    []

        seen =
            List.map (\held -> { held | points = List.filter (within chart.zoom.range) held.points }) chart.series
    in
    Html.node "plotly-chart"
        ([ A.class "chart"
         , A.property "spec"
            (J.object
                [ ( "series", J.list series seen )
                , ( "ylog", J.bool (chart.scale == Log) )
                , ( "xlog", J.bool (chart.axis.scale == Log) )
                , ( "xreversed", J.bool chart.axis.reversed )
                , ( "xtitle", J.string chart.axis.title )
                , ( "range", Maybe.withDefault J.null (Maybe.map pair chart.zoom.range) )
                , ( "cursor", Maybe.withDefault J.null (Maybe.map J.float chart.cursor) )
                , ( "marks", J.list identity (List.filterMap lowest seen) )
                , ( "pickable", J.bool (picked /= Nothing) )
                ]
            )
         , E.on "ranged" (D.map chart.zoom.changed (D.field "detail" (D.nullable (D.map2 Tuple.pair (D.index 0 D.float) (D.index 1 D.float)))))
         ]
            ++ click
        )
        []


{-| Whether a point is in the part of the axis looked at.
-}
within : Maybe ( Float, Float ) -> ( Float, Float ) -> Bool
within looked ( x, _ ) =
    case looked of
        Just ( from, to ) ->
            x >= from && x <= to

        Nothing ->
            True


pair : ( Float, Float ) -> J.Value
pair ( x, y ) =
    J.list J.float [ x, y ]


series : Series -> J.Value
series held =
    J.object
        [ ( "name", J.string held.name )
        , ( "class", J.string held.class )
        , ( "x", J.list (Tuple.first >> J.float) held.points )
        , ( "y", J.list (Tuple.second >> J.float) held.points )
        ]


{-| The lowest point seen of a series that asks for it.
-}
lowest : Series -> Maybe J.Value
lowest held =
    if held.lowest then
        List.sortBy Tuple.second held.points
            |> List.head
            |> Maybe.map (\( x, y ) -> J.object [ ( "x", J.float x ), ( "y", J.float y ), ( "class", J.string held.class ) ])

    else
        Nothing
