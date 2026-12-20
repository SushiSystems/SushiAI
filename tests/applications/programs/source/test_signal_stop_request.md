# tests/applications/programs/source/test_signal_stop_request.cpp


Suite: `Small_SignalStopRequest`.

Tests `Apps::SignalStopRequest`, the stop request `sushiai train` builds for a file that states
`save_on_signal`. The fixture installs a counting handler for `SIGTERM` around each case and puts
the old one back, so no case can end the test process, and the count shows which handler a signal
reached. Every case raises `SIGTERM` with `std::raise`, which runs the handler before it returns
on both platforms; no case raises `SIGINT`.

## ARequestWithoutASignalIsNotRequested

A request that was just made answers no.

## ATerminationSignalIsARequest

After `std::raise(SIGTERM)` the request answers yes, and the fixture's handler counted no signal:
the request's handler took it.

## ASecondRequestIsRefusedWhileTheFirstLives

`make()` while a request lives is `Busy` and names "another run". The flag the handler writes
belongs to the process, so two requests would share one answer.

## ARequestMadeBehindADestroyedOneStartsClear

A request that received a signal answers yes. Once it is destroyed, the next one made answers no.

## ADestroyedRequestGivesTheHandlerBack

After the request is destroyed, a raised `SIGTERM` reaches the fixture's handler, which counts 1.
