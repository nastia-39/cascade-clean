module Main exposing (main)

{-| The board: the table of the runs, and a page for each.  It asks the server again every
few seconds, so that a run that is going is seen going.
-}

import Api exposing (Detail, Motion, Run, Status(..))
import Browser
import Browser.Navigation as Nav
import Html exposing (Html, div, h1, main_, p, span, text)
import Html.Attributes exposing (class)
import Http
import Route exposing (Route)
import RunPage
import RunsTable
import Task
import Time
import Url exposing (Url)


main : Program () Model Msg
main =
    Browser.application
        { init = init
        , update = update
        , view = view
        , subscriptions = subscriptions
        , onUrlRequest = LinkClicked
        , onUrlChange = UrlChanged
        }



-- MODEL


type alias Model =
    { key : Nav.Key
    , route : Route
    , zone : Time.Zone
    , now : Time.Posix
    , runs : Remote (List Run)
    , detail : Remote Detail
    , motion : Maybe Motion -- the particles of the run shown, once the server has said
    , runPage : RunPage.Model
    }


{-| What was asked of the server: not answered yet, refused, or here.
-}
type Remote a
    = Loading
    | Refused String
    | Here a


init : () -> Url -> Nav.Key -> ( Model, Cmd Msg )
init _ url key =
    let
        model =
            { key = key
            , route = Route.fromUrl url
            , zone = Time.utc
            , now = Time.millisToPosix 0
            , runs = Loading
            , detail = Loading
            , motion = Nothing
            , runPage = RunPage.init
            }
    in
    ( model
    , Cmd.batch [ Task.perform GotZone Time.here, Task.perform Ticked Time.now, ask model.route, askMotion model.route ]
    )


subscriptions : Model -> Sub Msg
subscriptions model =
    Sub.batch [ Time.every 3000 Ticked, Sub.map RunPageMsg (RunPage.subscriptions model.runPage) ]



-- UPDATE


type Msg
    = LinkClicked Browser.UrlRequest
    | UrlChanged Url
    | GotZone Time.Zone
    | Ticked Time.Posix
    | GotRuns (Result Http.Error (List Run))
    | GotRun String (Result Http.Error Detail)
    | GotMotion String (Result Http.Error Motion)
    | RunPageMsg RunPage.Msg


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        LinkClicked (Browser.Internal url) ->
            ( model, Nav.pushUrl model.key (Url.toString url) )

        LinkClicked (Browser.External address) ->
            ( model, Nav.load address )

        UrlChanged url ->
            let
                route =
                    Route.fromUrl url
            in
            ( { model | route = route, detail = Loading, motion = Nothing, runPage = RunPage.init }
            , Cmd.batch [ ask route, askMotion route ]
            )

        GotZone zone ->
            ( { model | zone = zone }, Cmd.none )

        Ticked now ->
            ( { model | now = now }
            , Cmd.batch
                [ ask model.route
                , if going model.detail then
                    askMotion model.route

                  else
                    Cmd.none
                ]
            )

        GotRuns answer ->
            ( { model | runs = kept model.runs answer }, Cmd.none )

        GotRun id answer ->
            if model.route == Route.OneRun id then
                ( { model | detail = kept model.detail answer }, Cmd.none )

            else
                ( model, Cmd.none )

        GotMotion id (Ok motion) ->
            if model.route == Route.OneRun id then
                ( { model | motion = Just motion }, Cmd.none )

            else
                ( model, Cmd.none )

        GotMotion _ (Err _) ->
            ( model, Cmd.none )

        RunPageMsg inner ->
            let
                frames =
                    Maybe.withDefault 0 (Maybe.map (.frames >> List.length) model.motion)
            in
            ( { model | runPage = RunPage.update frames inner model.runPage }, Cmd.none )


{-| The particles of the run a page shows.
-}
askMotion : Route -> Cmd Msg
askMotion route =
    case route of
        Route.OneRun id ->
            Api.getMotion id (GotMotion id)

        _ ->
            Cmd.none


{-| Whether the run shown is still going: its particles are then asked for again.
-}
going : Remote Detail -> Bool
going detail =
    case detail of
        Here held ->
            held.run.status == Running

        _ ->
            False


{-| What a page needs of the server.
-}
ask : Route -> Cmd Msg
ask route =
    case route of
        Route.Runs ->
            Api.getRuns GotRuns

        Route.OneRun id ->
            Api.getRun id (GotRun id)

        Route.NotFound ->
            Cmd.none


{-| An answer of the server taken in: what was here stays where the server could not be
reached, so that a page does not go blank between two answers.
-}
kept : Remote a -> Result Http.Error a -> Remote a
kept before answer =
    case ( answer, before ) of
        ( Ok value, _ ) ->
            Here value

        ( Err _, Here value ) ->
            Here value

        ( Err error, _ ) ->
            Refused (why error)


why : Http.Error -> String
why error =
    case error of
        Http.BadStatus 404 ->
            "there is no such run"

        Http.BadStatus code ->
            "the server answered " ++ String.fromInt code

        Http.BadBody said ->
            "the answer could not be read: " ++ said

        _ ->
            "the server could not be reached"



-- VIEW


view : Model -> Browser.Document Msg
view model =
    let
        context =
            { zone = model.zone, now = model.now }
    in
    case model.route of
        Route.Runs ->
            { title = "runs"
            , body =
                [ main_ []
                    [ div [ class "head" ] [ h1 [] [ text "Runs" ], span [ class "status status-running" ] [ text "live" ] ]
                    , p [ class "meta" ] [ text (counted model.runs) ]
                    , remote (RunsTable.view context) model.runs
                    ]
                ]
            }

        Route.OneRun id ->
            { title = "run " ++ id
            , body =
                [ main_ []
                    [ remote
                        (\detail -> Html.map RunPageMsg (RunPage.view context model.runPage detail model.motion))
                        model.detail
                    ]
                ]
            }

        Route.NotFound ->
            { title = "not found"
            , body = [ main_ [] [ p [ class "empty bad" ] [ text "there is no such page" ] ] ]
            }


{-| How many runs there are, once the server has said.
-}
counted : Remote (List Run) -> String
counted runs =
    case runs of
        Here [ _ ] ->
            "1 run"

        Here held ->
            String.fromInt (List.length held) ++ " runs"

        _ ->
            ""


remote : (a -> Html Msg) -> Remote a -> Html Msg
remote shown asked =
    case asked of
        Loading ->
            div [ class "empty" ] [ text "…" ]

        Refused said ->
            p [ class "empty bad" ] [ text said ]

        Here value ->
            shown value
