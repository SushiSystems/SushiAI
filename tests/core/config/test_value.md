# tests/core/config/test_value.cpp

Suites: `Small_Value`, `Medium_Value`, `Medium_ValueFatal`.

Tests the tree a JSON text parses to, `Config::Value`, with `parse_json`, `parse_json_file` and
`require_version`, all of `modules/core/config/include/SushiAI/config/value.hpp`. No case needs a
device.

Most cases assert a diagnostic, not a value: a config layer has to refuse a wrong file loudly, and a
test that only checked "it failed" would keep passing after five specific messages had become one
generic complaint. `SA_EXPECT_FAILURE` in
`modules/core/failure_expectations/include/SushiAI/failure_expectations/status_expectations.hpp`
checks the code and each needle of the message.

## ParsesEveryScalarKind

An object with a whole number, a real, a string, a boolean, a null and an array of two parses to
`Kind::Object`, and each member reads back through `as_int`, `as_real`, `as_string`, `as_bool`,
`is_null` and `as_array`.

## KeepsTheKeyOrderTheFileSpelled

`keys()` returns "zebra", "apple", "mango", the order of the text. Key order is what lets a "this
object carries ..." diagnostic read the way the file does.

## AnIntegerReadsAsAReal

The integer 3 reads through `as_real` as 3.0 and through `as_int` as 3.

## ARealIsNotAWholeNumber

JSON's grammar distinguishes 3 from 3.0 and the config layer keeps that: `as_int("'units'")` on 2.5
returns `InvalidDescription` with a message holding "'units'" and "whole number". The value is
refused, not truncated.

## AWrongKindNamesBothTheContextAndTheKindFound

On a string, `as_int`, `as_bool`, `as_real` and `as_array` return `InvalidDescription` with a
message holding "a string"; `as_int` names the context "layer 0 'units'" too. `as_string` on the
integer 1 says "must be a string" and "a whole number".

## AMissingKeyNamesTheKeyAndListsWhatIsPresent

`at("gamma", "model.json")` on an object of `alpha` and `beta` returns `InvalidDescription` with a
message holding "model.json", "'gamma'", "'alpha'" and "'beta'".

## ReadingAKeyOffANonObjectSaysWhatItActuallyIs

`at("units", "the model")` on an array returns `InvalidDescription` with a message holding "the
model" and "an array".

## AnUnknownKeyIsAnErrorThatListsWhatIsAllowed

`reject_unknown_keys` with the allowed keys `type` and `units` over an object holding `unitss`
returns `InvalidDescription` with a message holding "layer 0 'linear'", "'unitss'", "'units'" and
"'type'".

## AnAllowedKeySetIsAccepted

`reject_unknown_keys` with the allowed keys `type` and `units` succeeds over an object that holds
both.

## AKeyOutsideTheAllowedSetIsRefused

With `type` alone allowed, an object that also holds `units` returns `InvalidDescription` with a
message holding "layer 1 'gelu'" and "'units'". A layer that takes no attributes refuses every key
this way and drops none quietly.

## WithoutRemovesTheDiscriminatorAndLeavesTheRest

Removing a key that is absent is not an error, because a layer spelled with no attributes still goes
through the same call.

## AtOrFallsBackWithoutAFailure

`at_or` returns the value of a present key and the fallback for an absent one. A value that is no
object falls back too and reports no failure.

## MalformedJSONNamesTheOriginAndTheComplaint

`parse_json("{ not json", "train.json")` returns `InvalidFile` with a message holding "train.json"
and "not valid JSON".

## Medium_ValueFatal.AnObjectBuiltFromMismatchedVectorsIsFatal

`Value::object` of two keys and one value stops the process with a report holding "2 keys" and "1
values". The check runs in a child process, so the case is `medium`.

## RequireVersionAcceptsTheExpectedVersion

`require_version` over `{"sushiai_train": 4, "epochs": 2}` with the key `sushiai_train` and the
version 4 returns a success.

## RequireVersionRefusesAWrongOrAbsentVersionAsAnInvalidFile

`require_version` returns `InvalidFile` for version 3 where 4 is expected ("version 3", "reads
version 4"), for a document without the key ("has no 'sushiai_data'") and for a root that is an
array ("must be an object", "an array").

## Medium_Value.ParseJSONFileNamesAMissingFile

`parse_json_file` of a path that holds no file returns `FileNotFound` with a message holding "could
not open" and the file name.
