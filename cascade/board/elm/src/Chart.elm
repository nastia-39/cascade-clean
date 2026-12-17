module Chart exposing (Scale(..), Series, Zoom, view)

{-| A plot of lines against one axis, as small as it can be: the lines, the ends of the two
axes, and which line is which.  Its title is that of the card it is put in.

A part of the axis may be looked at alone (`Zoom`): dragged across on the plot, and left by a
double click.  The other axis is always that of the points that are seen.
-}

import Format
import Html exposing (Html, div, figure, span)
import Html.Attributes as H
import Html.Events as E
import Json.Decode as D
import Svg exposing (Svg, circle, g, line, path, rect, svg, text, text_)
import Svg.Attributes as S


type alias Series =
    { name : String
    , class : String -- the colour of the line, said in the style sheet
    , points : List ( Float, Float )
    , lowest : Bool -- whether its lowest point is marked, with its value and where it is
    }


type Scale
    = Linear
    | Log


{-| The part of the axis that is looked at, and how it is chosen on the plot.  Places are
those of the axis, not of the page.
-}
type alias Zoom msg =
    { range : Maybe ( Float, Float ) -- the part looked at; none: all of it
    , band : Maybe ( Float, Float ) -- the part being dragged across, from where to where
    , pressed : Float -> msg
    , dragged : Float -> msg
    , released : msg
    , reset : msg
    }


type alias Box =
    { left : Float, right : Float, bottom : Float, top : Float }


width : Float
width =
    640


height : Float
height =
    220


{-| Where the lines are drawn, inside the room left for the numbers of the axes.
-}
frame : Box
frame =
    { left = 64, right = width - 12, bottom = height - 24, top = 10 }


view : { scale : Scale, series : List Series, cursor : Maybe Float, zoom : Zoom msg } -> Html msg
view chart =
    let
        scaled =
            List.map (\series -> { series | points = List.filterMap (onScale chart.scale) series.points }) chart.series

        seen =
            List.map (\series -> { series | points = List.filter (within chart.zoom.range) series.points }) scaled
    in
    figure [ H.class "chart" ]
        [ case Maybe.map (narrowed chart.zoom.range) (range (List.concatMap .points seen)) of
            Nothing ->
                div [ H.class "empty" ] [ Html.text "nothing kept here" ]

            Just box ->
                div [ H.class "plot" ]
                    [ svg [ S.viewBox ("0 0 " ++ String.fromFloat width ++ " " ++ String.fromFloat height) ]
                        (axes chart.scale box
                            ++ [ clipped (banded box chart.zoom.band ++ pointed box chart.cursor ++ List.map (drawn box) scaled) ]
                            ++ List.filterMap (marked chart.scale box) seen
                        )
                    , over box chart.zoom
                    ]
        , div [ H.class "legend" ] (List.map key chart.series)
        ]


{-| Whether a point is in the part of the axis looked at.
-}
within : Maybe ( Float, Float ) -> ( Float, Float ) -> Bool
within looked ( x, _ ) =
    case looked of
        Just ( from, to ) ->
            x >= from && x <= to

        Nothing ->
            True


{-| The box of the points seen, with the part of the axis looked at for its sides.
-}
narrowed : Maybe ( Float, Float ) -> Box -> Box
narrowed looked box =
    case looked of
        Just ( from, to ) ->
            { box | left = from, right = to }

        Nothing ->
            box


{-| What is drawn inside the frame, and cut at its sides.
-}
clipped : List (Svg msg) -> Svg msg
clipped inside =
    let
        wide =
            String.fromFloat (frame.right - frame.left)

        high =
            String.fromFloat (frame.bottom - frame.top)
    in
    svg
        [ S.x (String.fromFloat frame.left)
        , S.y (String.fromFloat frame.top)
        , S.width wide
        , S.height high
        , S.viewBox (String.fromFloat frame.left ++ " " ++ String.fromFloat frame.top ++ " " ++ wide ++ " " ++ high)
        ]
        inside


{-| The part of the axis being dragged across.
-}
banded : Box -> Maybe ( Float, Float ) -> List (Svg msg)
banded box band =
    case band of
        Just ( from, to ) ->
            let
                at x =
                    Tuple.first (placed box ( x, box.bottom ))
            in
            [ rect
                [ S.x (String.fromFloat (min (at from) (at to)))
                , S.y (String.fromFloat frame.top)
                , S.width (String.fromFloat (abs (at to - at from)))
                , S.height (String.fromFloat (frame.bottom - frame.top))
                , S.class "band"
                ]
                []
            ]

        Nothing ->
            []


{-| What lies over the frame and hears the mouse: a press, a drag and a release choose a
part of the axis, a double click leaves it.
-}
over : Box -> Zoom msg -> Html msg
over box zoom =
    let
        percent part whole =
            String.fromFloat (100 * part / whole) ++ "%"

        place =
            D.map2 (\x wide -> box.left + x / max 1 wide * (box.right - box.left))
                (D.field "offsetX" D.float)
                (D.at [ "currentTarget", "offsetWidth" ] D.float)
    in
    div
        [ H.class "over"
        , H.style "left" (percent frame.left width)
        , H.style "top" (percent frame.top height)
        , H.style "width" (percent (frame.right - frame.left) width)
        , H.style "height" (percent (frame.bottom - frame.top) height)
        , E.preventDefaultOn "mousedown" (D.map (\x -> ( zoom.pressed x, True )) place)
        , E.on "mousemove" (D.map zoom.dragged place)
        , E.onMouseUp zoom.released
        , E.onMouseLeave zoom.released
        , E.onDoubleClick zoom.reset
        ]
        []


{-| A point on the scale of the plot; none where the scale cannot hold it.
-}
onScale : Scale -> ( Float, Float ) -> Maybe ( Float, Float )
onScale scale ( x, y ) =
    case scale of
        Linear ->
            Just ( x, y )

        Log ->
            if y > 0 then
                Just ( x, logBase 10 y )

            else
                Nothing


{-| The least box that holds the points, never flat.
-}
range : List ( Float, Float ) -> Maybe Box
range points =
    let
        xs =
            List.map Tuple.first points

        ys =
            List.map Tuple.second points

        apart low high =
            if high > low then
                ( low, high )

            else
                ( low - 1, high + 1 )
    in
    Maybe.map4
        (\left right bottom top ->
            let
                ( x0, x1 ) =
                    apart left right

                ( y0, y1 ) =
                    apart bottom top
            in
            { left = x0, right = x1, bottom = y0, top = y1 }
        )
        (List.minimum xs)
        (List.maximum xs)
        (List.minimum ys)
        (List.maximum ys)


{-| Where a point of the box `box` is on the page.
-}
placed : Box -> ( Float, Float ) -> ( Float, Float )
placed box ( x, y ) =
    ( frame.left + (x - box.left) / (box.right - box.left) * (frame.right - frame.left)
    , frame.bottom + (y - box.bottom) / (box.top - box.bottom) * (frame.top - frame.bottom)
    )


drawn : Box -> Series -> Svg msg
drawn box series =
    let
        said ( x, y ) =
            String.fromFloat x ++ " " ++ String.fromFloat y
    in
    path
        [ S.class ("series " ++ series.class)
        , S.d ("M " ++ String.join " L " (List.map (placed box >> said) series.points))
        ]
        []


{-| A line down the plot at the place `cursor` of its axis, where it is on the plot.
-}
pointed : Box -> Maybe Float -> List (Svg msg)
pointed box cursor =
    case cursor of
        Just x ->
            if x >= box.left && x <= box.right then
                let
                    at =
                        String.fromFloat (Tuple.first (placed box ( x, box.bottom )))
                in
                [ line [ S.x1 at, S.x2 at, S.y1 (String.fromFloat frame.bottom), S.y2 (String.fromFloat frame.top), S.class "cursor" ] [] ]

            else
                []

        Nothing ->
            []


{-| The lowest point of a series that asks for it: a dot, with its value and its place on the
axis written beside it, to the left of the dot where it is in the right half of the plot.
-}
marked : Scale -> Box -> Series -> Maybe (Svg msg)
marked scale box series =
    let
        lower ( x, y ) found =
            case found of
                Just ( _, least ) ->
                    if y < least then
                        Just ( x, y )

                    else
                        found

                Nothing ->
                    Just ( x, y )

        dot ( x, y ) =
            let
                ( px, py ) =
                    placed box ( x, y )

                onLeft =
                    px > (frame.left + frame.right) / 2

                value =
                    case scale of
                        Linear ->
                            y

                        Log ->
                            10 ^ y
            in
            g []
                [ circle [ S.cx (String.fromFloat px), S.cy (String.fromFloat py), S.r "4", S.class ("lowest " ++ series.class) ] []
                , text_
                    [ S.x
                        (String.fromFloat
                            (if onLeft then
                                px - 8

                             else
                                px + 8
                            )
                        )
                    , S.y (String.fromFloat (py - 8))
                    , S.textAnchor
                        (if onLeft then
                            "end"

                         else
                            "start"
                        )
                    , S.class "mark"
                    ]
                    [ text ("min " ++ Format.number value ++ " at " ++ Format.count (round x)) ]
                ]
    in
    if series.lowest then
        Maybe.map dot (List.foldl lower Nothing series.points)

    else
        Nothing


axes : Scale -> Box -> List (Svg msg)
axes scale box =
    let
        value y =
            case scale of
                Linear ->
                    Format.number y

                Log ->
                    Format.number (10 ^ y)

        number x y anchor said =
            text_ [ S.x (String.fromFloat x), S.y (String.fromFloat y), S.textAnchor anchor, S.class "tick" ] [ text said ]

        rule x1 y1 x2 y2 =
            line
                [ S.x1 (String.fromFloat x1)
                , S.y1 (String.fromFloat y1)
                , S.x2 (String.fromFloat x2)
                , S.y2 (String.fromFloat y2)
                , S.class "axis"
                ]
                []
    in
    [ rule frame.left frame.bottom frame.right frame.bottom
    , rule frame.left frame.bottom frame.left frame.top
    , number (frame.left - 6) (frame.bottom + 4) "end" (value box.bottom)
    , number (frame.left - 6) (frame.top + 8) "end" (value box.top)
    , number frame.left (frame.bottom + 16) "start" (Format.number box.left)
    , number frame.right (frame.bottom + 16) "end" (Format.number box.right)
    ]


key : Series -> Html msg
key series =
    span [ H.class "key" ] [ span [ H.class ("swatch " ++ series.class) ] [], Html.text series.name ]
