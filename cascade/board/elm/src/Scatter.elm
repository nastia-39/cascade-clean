module Scatter exposing (view)

{-| The particles of a run at one step, over what they are fitting: the data, the endpoints of
the truth and the endpoints of the fit, in one plane, with one length for both axes.
-}

import Api exposing (Dot, Frame, Motion)
import Html exposing (Html)
import Svg exposing (Svg, circle, g, svg)
import Svg.Attributes as S
import Svg.Lazy


size : Float
size =
    520


{-| The square of the plane that is drawn: its centre, and half its side.
-}
type alias Window =
    { x : Float, y : Float, half : Float }


view : Motion -> Maybe Frame -> Html msg
view motion frame =
    let
        window =
            windowOf motion.data motion.truth
    in
    svg [ S.viewBox ("0 0 " ++ String.fromFloat size ++ " " ++ String.fromFloat size), S.class "scatter" ]
        [ Svg.Lazy.lazy2 beneath motion.data motion.truth
        , g [] (List.map (particle window) (Maybe.withDefault [] (Maybe.map .dots frame)))
        ]


{-| The least square that holds the data and the endpoints of the truth, with a margin.
-}
windowOf : List ( Float, Float ) -> List Dot -> Window
windowOf data truth =
    let
        xs =
            List.map Tuple.first data ++ List.map .x truth

        ys =
            List.map Tuple.second data ++ List.map .y truth

        ends values =
            ( Maybe.withDefault -1 (List.minimum values), Maybe.withDefault 1 (List.maximum values) )

        ( left, right ) =
            ends xs

        ( bottom, top ) =
            ends ys
    in
    { x = (left + right) / 2
    , y = (bottom + top) / 2
    , half = 0.55 * max 1.0e-9 (max (right - left) (top - bottom))
    }


{-| Where a point of the plane is on the page.
-}
placed : Window -> Float -> Float -> ( String, String )
placed window x y =
    ( String.fromFloat (size / 2 + (x - window.x) / window.half * size / 2)
    , String.fromFloat (size / 2 - (y - window.y) / window.half * size / 2)
    )


{-| What does not move: the data, and the endpoints of the truth over them.
-}
beneath : List ( Float, Float ) -> List Dot -> Svg msg
beneath data truth =
    let
        window =
            windowOf data truth

        datum ( x, y ) =
            spot window "datum" 1.5 x y

        true dot =
            spot window "true" (1.5 + 10 * sqrt dot.weight) dot.x dot.y
    in
    g [] [ g [] (List.map datum data), g [] (List.map true truth) ]


particle : Window -> Dot -> Svg msg
particle window dot =
    spot window "particle" (2.5 + 14 * sqrt dot.weight) dot.x dot.y


spot : Window -> String -> Float -> Float -> Float -> Svg msg
spot window class radius x y =
    let
        ( cx, cy ) =
            placed window x y
    in
    circle [ S.cx cx, S.cy cy, S.r (String.fromFloat radius), S.class class ] []
