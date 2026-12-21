module Api exposing
    ( Chain
    , Data
    , Detail
    , Dot
    , Frame
    , Level
    , Apart
    , Link
    , Metrics
    , Motion
    , Pass
    , Run
    , Scheduled
    , Status(..)
    , Step
    , getChains
    , getMotion
    , getRun
    , getRuns
    , schedule
    , unschedule
    )

{-| What the server tells of the runs (`cascade/board/server.py`), and how it is asked.
-}

import Http
import Json.Decode as D exposing (Decoder)
import Json.Encode as J



-- A RUN


type alias Run =
    { id : String
    , name : String
    , status : Status
    , error : Maybe String
    , created : Float -- seconds since 1970
    , elapsed : Maybe Float -- seconds; nothing while it is running
    , data : Data
    , params : List String
    , metrics : Metrics
    }


type Status
    = Running
    | Done
    | Failed
    | Other String


{-| The settings that fix the truth and the data.
-}
type alias Data =
    { ks : List Int -- the atoms of every level of the truth
    , d : Maybe Int
    , n : Maybe Int
    , law : String
    , noise : Maybe Float -- sigma of a Gaussian law, the amount of another
    , affine : Bool
    , equalWeights : Bool
    , seed : Maybe Int
    }


{-| Where a run stands: its last row, its last held-out score, and what it came to.
-}
type alias Metrics =
    { kl : Maybe Float
    , klSe : Maybe Float
    , nll : Maybe Float
    , heldOut : Maybe Float
    , truth : Maybe Float
    , dT : Maybe Float -- how far the data are from the fit, both blurred to t
    , t : Maybe Float
    , steps : Maybe Int
    }



-- ONE RUN, WITH ITS ROWS


type alias Detail =
    { run : Run
    , steps : List Step
    , levels : List Level
    , link : Maybe { chain : String, position : Int } -- the chain it is a fit of
    , trace : List Pass -- every step, thinned by the server; none for a run kept before
    }


{-| A step of a run, of those between the rows kept.
-}
type alias Pass =
    { seq : Int
    , t : Float
    , nll : Maybe Float
    }


type alias Step =
    { seq : Int
    , t : Float
    , nll : Maybe Float
    , heldOut : Maybe Float
    , truth : Maybe Float
    , dT : Maybe Float
    , alive : List Int
    , distinct : List Int -- the atoms of every level that are apart; none where no fit was kept
    }


type alias Level =
    { level : Int
    , alive : Int
    , truth : Int
    }



-- THE PARTICLES OF A RUN AS IT WENT


{-| What is drawn of a run, in the plane of the two principal directions of its data.
-}
type alias Motion =
    { data : List ( Float, Float )
    , truth : List Dot -- the endpoints of the truth
    , frames : List Frame
    }


{-| The endpoints of the fit at one of the steps kept.
-}
type alias Frame =
    { seq : Int
    , t : Float
    , dots : List Dot
    }


{-| An endpoint: where it is in the plane, and its weight.
-}
type alias Dot =
    { x : Float
    , y : Float
    , weight : Float
    }



-- CHAINS


{-| A chain of fits, each of a level more than the one before and begun from a point of it.
-}
type alias Chain =
    { id : String
    , name : String
    , status : String
    , error : Maybe String
    , created : Float
    , links : List Link
    , scheduled : List Scheduled
    }


{-| A fit of a level more that is to be begun from a point a fit of the chain kept.
-}
type alias Scheduled =
    { id : String
    , fromRun : String
    , fromSeq : Int
    , position : Int
    , t : Float
    }


{-| The atoms of the last level of a fit that are apart, at a step it was kept at.
-}
type alias Apart =
    { t : Float
    , atoms : Int
    , seq : Int
    }


{-| A fit of a chain.
-}
type alias Link =
    { position : Int
    , run : Run
    , tStart : Float -- the temperature it was begun at
    , fromRun : Maybe String -- the fit it was begun from a point of
    , fromSeq : Maybe Int -- the step of that fit the point was kept at
    , before : List Int -- the atoms of every level of that point
    , after : List Int -- the same once those that are one were made one
    , alive : List Int -- the atoms of every level at its last step kept
    , curve : List ( Float, Float ) -- D_t against t where it was scored
    , distinct : List Apart
    }



-- ASKING


getChains : (Result Http.Error (List Chain) -> msg) -> Cmd msg
getChains toMsg =
    Http.get { url = "/api/chains", expect = Http.expectJson toMsg (D.list chain) }


{-| A fit of a level more scheduled from the point the fit `run` kept at its step `seq`.
-}
schedule : String -> Int -> (Result Http.Error () -> msg) -> Cmd msg
schedule from seq toMsg =
    Http.post
        { url = "/api/schedule"
        , body = Http.jsonBody (J.object [ ( "run", J.string from ), ( "seq", J.int seq ) ])
        , expect = Http.expectWhatever toMsg
        }


{-| A fit scheduled is so no more.
-}
unschedule : String -> (Result Http.Error () -> msg) -> Cmd msg
unschedule id toMsg =
    Http.post
        { url = "/api/unschedule"
        , body = Http.jsonBody (J.object [ ( "id", J.string id ) ])
        , expect = Http.expectWhatever toMsg
        }


getRuns : (Result Http.Error (List Run) -> msg) -> Cmd msg
getRuns toMsg =
    Http.get { url = "/api/runs", expect = Http.expectJson toMsg (D.list run) }


{-| A run; `looked`: the steps the plots show, of which those between the rows are then
told as finely as a plot shows them.
-}
getRun : String -> Maybe ( Float, Float ) -> (Result Http.Error Detail -> msg) -> Cmd msg
getRun id looked toMsg =
    let
        asked =
            case looked of
                Just ( from, to ) ->
                    "?from=" ++ String.fromInt (floor from) ++ "&to=" ++ String.fromInt (ceiling to)

                Nothing ->
                    ""
    in
    Http.get { url = "/api/run/" ++ id ++ asked, expect = Http.expectJson toMsg detail }



getMotion : String -> (Result Http.Error Motion -> msg) -> Cmd msg
getMotion id toMsg =
    Http.get { url = "/api/motion/" ++ id, expect = Http.expectJson toMsg motion }



-- DECODERS


run : Decoder Run
run =
    D.succeed Run
        |> with "id" D.string
        |> with "name" D.string
        |> with "status" status
        |> with "error" (D.nullable D.string)
        |> with "created" D.float
        |> with "elapsed" (D.nullable D.float)
        |> with "data" data
        |> with "params" (D.list D.string)
        |> with "metrics" metrics


status : Decoder Status
status =
    D.string
        |> D.map
            (\said ->
                case said of
                    "running" ->
                        Running

                    "done" ->
                        Done

                    "failed" ->
                        Failed

                    other ->
                        Other other
            )


data : Decoder Data
data =
    D.succeed Data
        |> with "ks" (D.list D.int)
        |> with "d" (D.nullable D.int)
        |> with "n" (D.nullable D.int)
        |> with "law" D.string
        |> with "noise" (D.nullable D.float)
        |> with "affine" D.bool
        |> with "equal_weights" D.bool
        |> with "seed" (D.nullable D.int)


metrics : Decoder Metrics
metrics =
    D.succeed Metrics
        |> with "kl" (D.nullable D.float)
        |> with "kl_se" (D.nullable D.float)
        |> with "nll" (D.nullable D.float)
        |> with "held_out" (D.nullable D.float)
        |> with "truth" (D.nullable D.float)
        |> with "d_t" (D.nullable D.float)
        |> with "t" (D.nullable D.float)
        |> with "steps" (D.nullable D.int)


detail : Decoder Detail
detail =
    D.map5 Detail
        (D.field "run" run)
        (D.field "steps" (D.list step))
        (D.field "levels" (D.list level))
        (D.field "link"
            (D.nullable
                (D.map2 (\held position -> { chain = held, position = position })
                    (D.field "chain_id" D.string)
                    (D.field "position" D.int)
                )
            )
        )
        (D.field "trace" (D.list (D.map3 Pass (D.index 0 D.int) (D.index 1 D.float) (D.index 2 (D.nullable D.float)))))


step : Decoder Step
step =
    D.succeed Step
        |> with "seq" D.int
        |> with "t" D.float
        |> with "nll" (D.nullable D.float)
        |> with "held_out" (D.nullable D.float)
        |> with "truth" (D.nullable D.float)
        |> with "d_t" (D.nullable D.float)
        |> with "alive" (D.list D.int)
        |> with "distinct" (D.list D.int)


level : Decoder Level
level =
    D.map3 Level
        (D.field "level" D.int)
        (D.field "alive" D.int)
        (D.field "truth" D.int)


chain : Decoder Chain
chain =
    D.succeed Chain
        |> with "id" D.string
        |> with "name" D.string
        |> with "status" D.string
        |> with "error" (D.nullable D.string)
        |> with "created" D.float
        |> with "links" (D.list link)
        |> with "scheduled" (D.list scheduled)


scheduled : Decoder Scheduled
scheduled =
    D.map5 Scheduled
        (D.field "id" D.string)
        (D.field "from_run" D.string)
        (D.field "from_seq" D.int)
        (D.field "position" D.int)
        (D.field "t" D.float)


link : Decoder Link
link =
    D.succeed Link
        |> with "position" D.int
        |> with "run" run
        |> with "t_start" D.float
        |> with "from_run" (D.nullable D.string)
        |> with "from_seq" (D.nullable D.int)
        |> with "before" (D.list D.int)
        |> with "after" (D.list D.int)
        |> with "alive" (D.list D.int)
        |> with "curve" (D.list (D.map2 Tuple.pair (D.index 0 D.float) (D.index 1 D.float)))
        |> with "distinct" (D.list (D.map3 Apart (D.index 0 D.float) (D.index 1 D.int) (D.index 2 D.int)))


motion : Decoder Motion
motion =
    D.map3 Motion
        (D.field "data" (D.list (D.map2 Tuple.pair (D.index 0 D.float) (D.index 1 D.float))))
        (D.field "truth" (D.list dot))
        (D.field "frames" (D.list frame))


frame : Decoder Frame
frame =
    D.map3 Frame
        (D.field "seq" D.int)
        (D.field "t" D.float)
        (D.field "dots" (D.list dot))


dot : Decoder Dot
dot =
    D.map3 Dot (D.index 0 D.float) (D.index 1 D.float) (D.index 2 D.float)


{-| The next field of a record, read by its name.
-}
with : String -> Decoder a -> Decoder (a -> b) -> Decoder b
with name decoder =
    D.map2 (|>) (D.field name decoder)
