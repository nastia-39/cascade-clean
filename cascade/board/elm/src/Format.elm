module Format exposing (count, duration, localTime, number, orDash)

{-| How numbers, times and durations are written.
-}

import Time


{-| A real number to four significant digits; in powers of ten where it is very large or
very small.
-}
number : Float -> String
number x =
    let
        size =
            abs x
    in
    if x == 0 then
        "0"

    else if size >= 1.0e5 || size < 1.0e-3 then
        scientific x

    else
        rounded (max 0 (3 - floor (logBase 10 size))) x


scientific : Float -> String
scientific x =
    let
        power =
            floor (logBase 10 (abs x))
    in
    rounded 2 (x / 10 ^ toFloat power) ++ "e" ++ String.fromInt power


{-| `x` with so many digits after the point, the zeros at the end dropped.
-}
rounded : Int -> Float -> String
rounded digits x =
    let
        scale =
            toFloat (10 ^ digits)

        whole =
            round (abs x * scale)

        before =
            String.fromInt (whole // (10 ^ digits))

        after =
            String.fromInt (modBy (10 ^ digits) whole)
                |> String.padLeft digits '0'
                |> dropRight '0'
    in
    (if x < 0 && whole /= 0 then
        "-"

     else
        ""
    )
        ++ before
        ++ (if after == "" then
                ""

            else
                "." ++ after
           )


dropRight : Char -> String -> String
dropRight char text =
    if String.endsWith (String.fromChar char) text then
        dropRight char (String.dropRight 1 text)

    else
        text


{-| A whole number with its thousands apart: `1,300,000`.
-}
count : Int -> String
count n =
    if n < 1000 then
        String.fromInt n

    else
        count (n // 1000) ++ "," ++ String.padLeft 3 '0' (String.fromInt (modBy 1000 n))


orDash : (a -> String) -> Maybe a -> String
orDash write value =
    Maybe.map write value |> Maybe.withDefault "–"


{-| Seconds as `1h 02m`, `4m 07s` or `12s`.
-}
duration : Float -> String
duration seconds =
    let
        whole =
            max 0 (round seconds)

        two n =
            String.padLeft 2 '0' (String.fromInt n)
    in
    if whole >= 3600 then
        String.fromInt (whole // 3600) ++ "h " ++ two (modBy 60 (whole // 60)) ++ "m"

    else if whole >= 60 then
        String.fromInt (whole // 60) ++ "m " ++ two (modBy 60 whole) ++ "s"

    else
        String.fromInt whole ++ "s"


{-| A moment in the zone of the reader: `2026-12-17 16:55`.
-}
localTime : Time.Zone -> Time.Posix -> String
localTime zone time =
    let
        two n =
            String.padLeft 2 '0' (String.fromInt n)
    in
    String.fromInt (Time.toYear zone time)
        ++ "-"
        ++ two (monthNumber (Time.toMonth zone time))
        ++ "-"
        ++ two (Time.toDay zone time)
        ++ " "
        ++ two (Time.toHour zone time)
        ++ ":"
        ++ two (Time.toMinute zone time)


monthNumber : Time.Month -> Int
monthNumber month =
    case month of
        Time.Jan ->
            1

        Time.Feb ->
            2

        Time.Mar ->
            3

        Time.Apr ->
            4

        Time.May ->
            5

        Time.Jun ->
            6

        Time.Jul ->
            7

        Time.Aug ->
            8

        Time.Sep ->
            9

        Time.Oct ->
            10

        Time.Nov ->
            11

        Time.Dec ->
            12
