module Main exposing (main)

{-| The board: the table of the runs, and a page for each.  It asks the server again every
few seconds, so that a run that is going is seen going.
-}

import Api exposing (Chain, Detail, Motion, Run, Status(..))
import ChainPage
import Browser
import Browser.Navigation as Nav
import Html exposing (Html, a, div, h1, main_, nav, p, span, text)
import Html.Attributes exposing (class, classList, href)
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
    , chains : Remote (List Chain)
    , motion : Maybe Motion -- the particles of the run shown, once the server has said
    , runPage : RunPage.Model
    , picked : Maybe ChainPage.Pick -- the point chosen on the page of a chain
    , refused : Maybe String -- why what was last asked of a chain was not done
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
            , chains = Loading
            , motion = Nothing
            , runPage = RunPage.init
            , picked = Nothing
            , refused = Nothing
            }
    in
    ( model
    , Cmd.batch [ Task.perform GotZone Time.here, Task.perform Ticked Time.now, ask model.runPage.zoom model.route, askMotion model.route ]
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
    | GotChains (Result Http.Error (List Chain))
    | Ignored
    | Picked (Maybe ChainPage.Pick)
    | Schedule ChainPage.Pick
    | Unschedule String
    | Asked (Result Http.Error ())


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
            ( { model | route = route, detail = Loading, motion = Nothing, runPage = RunPage.init, picked = Nothing, refused = Nothing }
            , Cmd.batch [ ask Nothing route, askMotion route ]
            )

        GotZone zone ->
            ( { model | zone = zone }, Cmd.none )

        Ticked now ->
            ( { model | now = now }
            , Cmd.batch
                [ ask model.runPage.zoom model.route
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

        GotChains answer ->
            ( { model | chains = kept model.chains answer }, Cmd.none )

        Ignored ->
            ( model, Cmd.none )

        Picked pick ->
            ( { model | picked = pick, refused = Nothing }, Cmd.none )

        Schedule pick ->
            ( { model | picked = Nothing }, Api.schedule pick.run pick.seq Asked )

        Unschedule id ->
            ( model, Api.unschedule id Asked )

        Asked (Ok _) ->
            ( { model | refused = Nothing }, Api.getChains GotChains )

        Asked (Err error) ->
            ( { model | refused = Just ("it was not done: " ++ why error) }, Cmd.none )

        RunPageMsg inner ->
            let
                frames =
                    Maybe.withDefault 0 (Maybe.map (.frames >> List.length) model.motion)

                page =
                    RunPage.update frames inner model.runPage
            in
            ( { model | runPage = page }
            , case ( inner, model.route ) of
                ( RunPage.Schedule step, Route.OneRun id ) ->
                    Api.schedule id step.seq Asked

                _ ->
                    if page.zoom /= model.runPage.zoom then
                        ask page.zoom model.route

                    else
                        Cmd.none
            )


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
ask : Maybe ( Float, Float ) -> Route -> Cmd Msg
ask looked route =
    case route of
        Route.Runs ->
            Api.getRuns GotRuns

        Route.OneRun id ->
            Api.getRun id looked (GotRun id)

        Route.Chains ->
            Api.getChains GotChains

        Route.OneChain _ ->
            Api.getChains GotChains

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
                    [ pages model.route
                    , div [ class "head" ] [ h1 [] [ text "Runs" ], span [ class "status status-running" ] [ text "live" ] ]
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
                    , case model.refused of
                        Just said ->
                            p [ class "empty bad" ] [ text said ]

                        Nothing ->
                            text ""
                    ]
                ]
            }

        Route.Chains ->
            { title = "chains"
            , body =
                [ main_ []
                    [ pages model.route
                    , div [ class "head" ] [ h1 [] [ text "Chains" ], span [ class "status status-running" ] [ text "live" ] ]
                    , remote (ChainPage.list context) model.chains
                    ]
                ]
            }

        Route.OneChain id ->
            { title = "chain " ++ id
            , body =
                [ main_ []
                    [ remote
                        (\chains ->
                            case List.filter (\chain -> chain.id == id) chains of
                                chain :: _ ->
                                    ChainPage.view { ignored = Ignored, picked = Picked, schedule = Schedule, unschedule = Unschedule } context model.picked model.refused chain

                                [] ->
                                    p [ class "empty bad" ] [ text "there is no such chain" ]
                        )
                        model.chains
                    ]
                ]
            }

        Route.NotFound ->
            { title = "not found"
            , body = [ main_ [] [ p [ class "empty bad" ] [ text "there is no such page" ] ] ]
            }


{-| The pages of the board that list things, and which of them is shown.
-}
pages : Route -> Html msg
pages route =
    let
        page to name =
            a [ href (Route.toPath to), classList [ ( "here", to == route ) ] ] [ text name ]
    in
    nav [ class "pages" ] [ page Route.Runs "Runs", page Route.Chains "Chains" ]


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
