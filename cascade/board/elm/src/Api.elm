module Api exposing
    ( Data
    , Detail
    , Dot
    , Frame
    , Level
    , Metrics
    , Motion
    , Run
    , Status(..)
    , Step
    , getMotion
    , getRun
    , getRuns
    )

{-| What the server tells of the runs (`cascade/board/server.py`), and how it is asked.
-}

import Http
import Json.Decode as D exposing (Decoder)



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
    }


type alias Step =
    { seq : Int
    , t : Float
    , nll : Maybe Float
    , heldOut : Maybe Float
    , truth : Maybe Float
    , dT : Maybe Float
    , alive : List Int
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



-- ASKING


getRuns : (Result Http.Error (List Run) -> msg) -> Cmd msg
getRuns toMsg =
    Http.get { url = "/api/runs", expect = Http.expectJson toMsg (D.list run) }


getRun : String -> (Result Http.Error Detail -> msg) -> Cmd msg
getRun id toMsg =
    Http.get { url = "/api/run/" ++ id, expect = Http.expectJson toMsg detail }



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
    D.map3 Detail
        (D.field "run" run)
        (D.field "steps" (D.list step))
        (D.field "levels" (D.list level))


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


level : Decoder Level
level =
    D.map3 Level
        (D.field "level" D.int)
        (D.field "alive" D.int)
        (D.field "truth" D.int)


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
