"""Validation and parsing of inputs to public functions.

The `parse` decorator provides for:
  - validating public function/method inputs against function signature
    and type annotations, including optional type validation of items in
    containers.
  - coercing inputs to a specific type.
  - user-defined parsing and validation.

The `parse_cls`decorator provides the same functionality for inputs to
dataclasses.

See the tutorial for a walk-through of all functionality:
https://github.com/maread99/valimp/blob/master/docs/tutorials/tutorial.ipynb

Versions of the following examples are included to the README with
explanatory comments and inputs.

Example usage of `@parse` with a public function:

    from valimp import parse, Parser, Coerce
    from typing import Annotated, Union, Optional, Any

    @parse
    def public_function(
        a: str,
        b: Union[int, float],  # or from python 3.10, `int | float`
        c: dict[str, Union[int, float]],  # dict[str, int | float]
        d: Annotated[
            Union[int, float, str],  # int | float | str
            Coerce(int)
        ],
        e: Annotated[
            str,
            Parser(lambda name, obj, params: obj + f"_{name}_{params['a']}")
        ],
        f: Annotated[
            Union[str, int],  # str | int
            Coerce(str),
            Parser(lambda name, obj, _: obj + f"_{name}")
        ],
        *args: Annotated[
            Union[int, float, str],  # int | float | str
            Coerce(int)
        ],
        g: Optional[str],  # str | None
        h: Annotated[
            Optional[float],  # float | None
            Parser(lambda _, obj, params: params["b"] if obj is None else obj)
        ] = None,
        **kwargs: bool,
    ) -> dict[str, Any]:
        return {
            "a":a,
            "b":b,
            "c":c,
            "d":d,
            "e":e,
            "f":f,
            "args":args,
            "g":g,
            "h":h,
            "kwargs":kwargs,
        }

Example usage of `@parse_cls` with a dataclass:

    from valimp import parse_cls
    import dataclasses

    @parse_cls
    @dataclasses.dataclass
    class ADataclass:

        a: str
        b: Annotated[
            Union[str, int],
            Coerce(str),
            Parser(lambda name, obj, params: obj + f" {name} {params['a']}")
        ]

Type validation
---------------

  - All inputs that are annotated with a type will be validated as
  conforming with the type annotation.

  - Container items are by default validated as conforming with subscripted
  types (for example, list[str]).

  - Inputs annoated with a typing.Literal type can be validated as either
  comparing equal (default) or being equal.

  - The numeric tower is honored (PEP 484), such that an input of type int
  is acceptable where the annotation is float, and an input of type int or
  float is acceptable where the annotation is complex.

From Python 3.10 use of the | operator is supported to define annotations
describing type unions and optional types.

The following type annotations are supported:

    A single type, builtin or user defined. Examples:
        f(param: int)
        f(param: CustomType)

    typing.Union or (from python 3.10) the | operator. Examples:
        f(param: typing.Union[int, float])
        f(param: int | float)  # from python 3.10

    `list`. Example:
        f(param: list)
    If the type of the list items is included then all items will be
    validated against that type. For example, to validate that all list
    items are of type str:
        f(param: list[str])

    `tuple`. Example:
        f(param: tuple)
    If the type(s) of the tuple items is included then all tuple items will
    be validated against the type(s).

    Examples:
        To validate that all tuple items are of type int:
            f(param: tuple[int, ...])
        To validate the types of the items of a 4-tuple:
            f(
                param: tuple[int, str, list[str], dict[str, int]]
            )

    `dict`. Example:
        (param: dict)
    If the type of the dict keys and values is included then all dict keys
    and values will be validated against those types. For example:
        f(param: dict[str, int])
        f(param: dict[str, Union[int, float])

    `set`. Example:
        f(param: set)
    If the type of the set items is included then all set items will be
    validated against that type. For example, to validate that all set
    items are of type int:
        f(param: set[int])

   typing.Optional or (from python 3.10) <type> | None. Examples:
        f(param: typing.Optional[str])
        f(param: str | None)  # from python 3.10

    typing.Literal. Examples:
        f(param: typing.Literal["foo", "spam"])
        f(param: typing.Literal[1, 2, 3])
    By default input will be validated as comparing equal with one of the
    arguments to Literal. This can be changed to validate based on strictly
    being the same object by using `typing.Annotated` to define the
    annotation and including the `valimp.STRICT_LITERAL` constant to
    the metadata. For example:
        f(
            param: typing.Annotated[
                typing.Literal[FOO, SPAM], STRICT_LITERAL,
            ]
        )

    collections.abc.Sequence.
        Validation as for `list`.

    collections.abc.Mapping.
        Validation as for `dict`.

    collections.abc.Callable. Example:
        f(param: collections.abc.Callable)
    Subscriptions of Callable are ignored, i.e. the following will be
    validated in the same way as the above unsubscripted example:
        f(param: collections.abc.Callable[[str, int], int])

    `type`. Example:
        f(param: type)
    If type is subscripted then the input will be validated as being a
    subclass of the subscripted type or the subscripted type itself. For
    example, the following will validate that 'param' receives a subclass
    of `int` or `int` itself:
        f(param: type[int])
    The subscripted argument can be a union, in which case the input will
    be validated as being a subclass of one of the union members:
        f(param: type[Union[int, str]])

Nested containers
Items in nested containers will by default by validated against the
subscripted annoations. For example the following will validate that the
outer tuple contains any number of lists, that those lists contain only
sets and that the sets contains only int or float.
    f(param: tuple[list[set[Union[int, float]]], ...])

NO_ITEM_VALIDATION
Validation of the type of items in a container can be skipped for any
parameter by using `typing.Annotated` to define the annotation and
including the `valimp.NO_ITEM_VALIDATION` constant to the metadata. For
example, the following will validate that 'param' receives a dictionary,
but not that the keys are str or that the values are either int or float:
    f(
        param: typing.Annotated[
            dict[str, typing.Union[int | float]],
            NO_ITEM_VALIDATION,
        ]
    )

Including NO_ITEM_VALIDATION to the annotation's metadata will result in
contained items not being validated at any level of nesting.

Item validation can be skipped for ALL parameters by passing the
`no_item_validation` argument to the decorator as True. For example, the
following will validate that 'a', 'b' and 'c' receive a list, dict and
tuple respectively, but will not validate the type of any of the
contained items:
    @parse(no_item_validation=True)
    def f(
        a: list[str],
        b: dict[str, int],
        c: tuple[str, ...],
    ):
        ...
This is equivalent to including the NO_ITEM_VALIDATION constant to the
metadata of every parameter's annotation. The `no_item_validation`
argument can likewise be passed to `parse_cls`.

Coercion and Parsing
--------------------
An input can be coerced to a specific type by annotating the parameter with
typing.Annotated and including an instance of the `valimp.Coerce` class to
the metadata. For example to coerce an int or str input to a float:
    f(
        param: typing.Annotated[
            typing.Union[float, int, str], Coerce(float)
        ]
    )
    f(
        param: typing.Annotated[float | int | str, Coerce(float)]
    )  # from python 3.10

NB An input receieved as None is not coerced.

NB Type checkers will continue to assume that a coerced object could be of
any type indicated in the type annotation. To 'right' the type checker it's
necessary to narrow the type by including type guard expression at the
start of the function. For example in mypy:
    @parse
    def f(param: typing.Annotated[Union[float, int, str], Coerce(float)):
        if TYPE_CHECKING:
            assert isinstance(param, float)

An input can be parsed and/or validated by a user-defined function by
including an instance of the `valimp.Parser` class to the typing.Annotation
metadata. For exmaple, to add a suffix to a string before the function
receives the input:
    f(
        param: typing.Annotated[
            str,
            Parser(lambda name, obj, params: obj + "suffix"),
        ]
    )

Parser takes its first argument as a callable which should parse and/or
validate the input. The callable should have the signature:
    (name: str, obj: Any, params: dict[str, Any]) -> Any
        where the parameters will be receieved as:
            name:
                Name of the function argument being parsed.
            obj:
                The input object being parsed. This `obj` will be received
                as coerced by any `Coerce` instance if the Coerce instance
                is passed to the Annotated metadata ahead of the Parser,
                otherwrise Parser will receive the input as passed by the
                client.
            params:
                Shallow copy of prior inputs that have already been parsed
                and, if applicable, coerced.
            -> :
                Parsed object.

User-defined validation can be included within the callable by simply
raising an appropriate exception in the event the validation fails. This
error will be raised directly.

By default inputs received as None are passed to the Parser function. This
provides for dynamically setting default values. The 'parse_none' argument
can be passed to Parser as False to not parse a None value. For example:
    f(
        param: typing.Annotated[
            Optional[str],
            Parser(
                lambda name, obj, params: obj + "suffix",
                parse_none=False,
            ),
        ] = None
    )

Coerce and Parser can be used in the same annoation. In this case the
parser function will receieve the coerced input if Coerce is included in
the Annotated metadata before the Parser instance, for example:
    f(
        param: typing.Annotated[
            typing.Union[str, int, float],
            Coerce(str),
            Parser(lambda name, obj, params: obj + "suffix",
        ]
    )

If Coerce follows Parser then the parser function will receive the input as
passed by the client and the output from the parser function will be
subsequently coreced.

Notes
-----
`typing.Annotated` should only be used once in a type annotation and must
be used as the outermost wrapper. For exmaple, do NOT do either of:
    param: typing.Union[typing.Annotated[str, Parser(parser_func)], int]
    param: typing.Annotated[
        typing.Union[typing.Annotated[str, Parser(parser_func)], int]
    ]
rather do this:
    param: typing.Annotated[typing.Union[str, int], Parser(parser_func)]
If you require the parser to only apply to one of the acceptable types then
this should be handled within the parser function, for example:
    def parser_func(name: str, obj: Any, params: Dict[str, Any]):
        if isinstance(obj, str):
            # validation/parsing code here
        return obj

Prior to python 3.11 if Optional is ommited from a type annotation then it
will be added if the variable has None as a default value. valimp does NOT
follow this behaviour (at least not if the type annotation is wrapped in
Annotated). If an input can take None, then this should be explicitly
definined within the type annotation. So, do NOT do this:
    param: typing.Annotated[str, Parser(parser_func)] = None
Rather, do any of these:
    param: typing.Annotated[Optional[str], Parser(parser_func)] = None
    param: typing.Annotated[Union[str, None], Parser(parser_func)] = None
    param: typing.Annotated[
        str | None, Parser(parser_func)
    ] = None  # from python 3.10
"""  # noqa: D214, D406, D407

from __future__ import annotations

import collections
import functools
import inspect
import sys
import types
import typing
from typing import Any


def is_annotated(hint: typing._Final) -> bool:
    """Query if a type hint is wrapped in typing.Annotated."""
    return hasattr(hint, "__metadata__")


class Coerce:
    """Holds user-defined coercion class.

    Parameters
    ----------
    coerce_to : type[Any]
        Type to coerce an input to.
    """

    def __init__(self, coerce_to: type[Any]):
        self.coerce_to = coerce_to


class Parser:
    """Holds user-defined parsing and/or validation code.

    If simply coercing input to a different type, consider using
    `Coerce`.

    Parameters
    ----------
    func : Callable
        Function to parse input. Should have signature:
            (name: str, obj: Any, params: dict[str, Any]) -> Any
        where:
            name:
                Name of the argument being parsed.
            obj:
                The input object being parsed. This `obj` will be received
                as coerced by any `Coerce` metadata.
            params:
                Shallow copy of prior inputs that have already been parsed
                and, if applicable, coerced.
            -> :
                Parsed object.

        Function should raise an exception if validation fails.

    parse_none : bool
        True (default): pass input received as None to `func`. This
        behavior provides for dynamically setting default values.

        False: do not pass input received as None `func`, rather pass
        through None value.
    """

    def __init__(
        self,
        func: collections.abc.Callable[[str, Any, dict[str, Any]], Any],
        parse_none: bool = True,  # noqa: FBT001, FBT002
    ):
        self.function = func
        self.parse_none = parse_none


VALIDATED = (True, None)
FAILED_SIMPLE = (False, None)
NO_ITEM_VALIDATION = "dlkj3ow61"
STRICT_LITERAL = "dlkj3ow62"


def validates_as_subclass(obj: Any, hint: type[Any] | typing._Final) -> bool:
    """Query if a class conforms with the argument to a `type` hint.

    Parameters
    ----------
    obj
        Class to validate as conforming with `hint`.

    hint
        Argument to a `type` hint, for example `int` for the hint
        `type[int]`. Can be a single type, `typing.Any` or a union of
        types.
    """
    if hint is typing.Any:
        return True
    if typing.get_origin(hint) is typing.Union or (
        hasattr(types, "UnionType") and isinstance(hint, types.UnionType)
    ):
        return any(validates_as_subclass(obj, arg) for arg in typing.get_args(hint))
    try:
        return issubclass(obj, hint)
    except TypeError:
        return False


class _ItemError(TypeError):
    """Retain the failing item's location and the reason it failed."""

    location: str
    reason: TypeError | ValueError


def _item_error(
    location: str, reason: TypeError | ValueError | None, message: str
) -> _ItemError:
    """Show the path to the invalid item when containers are nested."""
    if isinstance(reason, _ItemError):
        location += reason.location
        reason = reason.reason
        message = f"Invalid item at {location}. {reason}"
    error = _ItemError(message)
    error.location = location
    error.reason = reason or TypeError(message)
    return error


def validates_against_hint(  # noqa: C901, PLR0911, PLR0912
    obj: Any,
    hint: type[Any] | typing._Final,
    annotated: typing._AnnotatedAlias | None,
    rtrn_error: bool = True,  # noqa: FBT001, FBT002
    no_item_validation: bool = False,  # noqa: FBT001, FBT002
) -> tuple[bool, ValueError | TypeError | None]:
    """Query if object conforms with type hint.

    Parameters
    ----------
    obj
        Object to validate against `hint`.

    hint
        Type hint against which to validate `obj`.

    annotated
        typing.Annotated instance that wraps `hint`. None if `hint` not
        wrapped.

    rtrn_error
        Whether to include an error in the return if the validation fails.
        See Returns section.

        NB not returning an error will be more performant, especially for
        validating hints comprising of nested hints, for example
        Union[str, List[str], Dict[str, Union[int, float]].

    no_item_validation
        Skip validation of the type of items in any container, at all
        levels of nesting. Has the same effect as including the
        `NO_ITEM_VALIDATION` constant to the `annotated` metadata.

    Returns
    -------
    tuple[bool, ValueError | TypeError | None]
        [0] bool indicating if `obj` conforms to type.

        [1] None if 'obj' conforms to hint or `rtrn_error` is False,
        otherwise error advising why validaition failed.
    """
    if hint is typing.Any:
        return VALIDATED

    origin = typing.get_origin(hint)

    # handle Union hint
    if origin is typing.Union or (
        hasattr(types, "UnionType") and isinstance(hint, types.UnionType)
    ):
        hint_args = typing.get_args(hint)
        for hint_ in hint_args:
            validated, _ = validates_against_hint(
                obj,
                hint_,
                annotated,
                rtrn_error=False,
                no_item_validation=no_item_validation,
            )
            if validated:
                return VALIDATED
        if not rtrn_error:
            return FAILED_SIMPLE
        return False, ValueError(
            f"Takes input that conforms with <{hint_args}> although received"
            f" '{obj}' of type {type(obj)}."
        )

    # handle annotation defining a single type
    # NOTE ASSUMES only supported hint that does not have an __origin__ is
    # a union defined with | operation from python 3.10
    if origin is None:
        if isinstance(obj, hint):
            return VALIDATED
        # PEP 484 numeric tower: an int is acceptable where a float is annotated...
        if hint is float and isinstance(obj, int):
            return VALIDATED
        # ... and an int or float is acceptable where a complex is annotated.
        # annotated.
        if hint is complex and isinstance(obj, (int, float)):
            return VALIDATED
        if not rtrn_error:
            return FAILED_SIMPLE
        return False, ValueError(
            f"Takes type {hint} although received '{obj}' of type {type(obj)}."
        )

    hint_args = typing.get_args(hint)

    # handle literals hints
    if origin is typing.Literal:
        strict = annotated is not None and STRICT_LITERAL in annotated.__metadata__
        if not strict:
            if obj in hint_args:
                return VALIDATED
        else:
            try:
                _ = next(lit for lit in hint_args if id(obj) == id(lit))
            except StopIteration:
                pass
            else:
                return VALIDATED
        if not rtrn_error:
            return FAILED_SIMPLE
        return False, ValueError(
            f"Takes a {'literal' if strict else 'value'} from <{hint_args}>"
            f" although received '{obj}'."
        )

    # validate object is instance of the origin 'type' (if it isn't then raise)
    if not isinstance(obj, origin):
        if not rtrn_error:
            return FAILED_SIMPLE
        return False, ValueError(
            f"Takes type {origin} although received '{obj}' of type {type(obj)}."
        )

    if origin is collections.abc.Callable:
        # validation of any subscripted types is not currently supported
        return VALIDATED

    if origin is type:
        if not hint_args or validates_as_subclass(obj, hint_args[0]):
            return VALIDATED
        if not rtrn_error:
            return FAILED_SIMPLE
        suffix = "." if type(obj) is type else f" of type {type(obj)}."
        return False, TypeError(
            f"Takes a subclass of {hint_args[0]} although received '{obj}'{suffix}"
        )

    if origin is tuple and hint_args[-1] is not Ellipsis and len(obj) != len(hint_args):
        if not rtrn_error:
            return FAILED_SIMPLE
        return False, ValueError(
            f"Takes type {origin} of length {len(hint_args)} although received"
            f" '{obj}' of length {len(obj)}."
        )

    # Validation of container ITEMS

    if (
        not obj
        or no_item_validation
        or (annotated is not None and NO_ITEM_VALIDATION in annotated.__metadata__)
    ):
        return VALIDATED

    if origin in (list, set, collections.abc.Sequence) or (
        origin is tuple and hint_args[-1] is Ellipsis
    ):
        sub_hint = hint_args[0]
        for i, e in enumerate(obj):
            validated, error = validates_against_hint(
                e, sub_hint, None, rtrn_error=rtrn_error
            )
            if not validated:
                if not rtrn_error:
                    return FAILED_SIMPLE
                return False, _item_error(
                    " (set member)" if origin is set else f"[{i}]",
                    error,
                    f"Takes type {origin} containing items that conform with <{hint}>,"
                    f" although the received container contains item '{e}' of type"
                    f" {type(e)}.",
                )
        return VALIDATED

    if origin is tuple:
        for i, (e, sub_hint) in enumerate(zip(obj, hint_args)):
            validated, error = validates_against_hint(
                e, sub_hint, None, rtrn_error=rtrn_error
            )
            if not validated:
                if not rtrn_error:
                    return FAILED_SIMPLE
                return False, _item_error(
                    f"[{i}]",
                    error,
                    f"Takes type {origin} containing items that conform with <{hint}>,"
                    f" although the item in position {i} is '{e}' of type {type(e)}.",
                )
        return VALIDATED

    if origin in (dict, collections.abc.Mapping):
        key_hint = hint_args[0]
        key_error = None
        for i_k, k in enumerate(obj.keys()):  # noqa: B007
            validated, key_error = validates_against_hint(
                k, key_hint, None, rtrn_error=rtrn_error
            )
            if not validated:
                if not rtrn_error:
                    return FAILED_SIMPLE
                break

        val_hint = hint_args[1]
        val_error = None
        for i_v, (key, v) in enumerate(obj.items()):  # noqa: B007
            validated, val_error = validates_against_hint(
                v, val_hint, None, rtrn_error=rtrn_error
            )
            if not validated:
                if not rtrn_error:
                    return FAILED_SIMPLE
                break

        inset = "dictionary" if origin is dict else "mapping"
        if key_error and val_error and i_k == i_v:
            return False, _item_error(
                f"[{k!r}]",
                None,
                f"Takes type {origin} with keys that conform to the first argument and"
                f" values that conform to the second argument of <{hint}>, although the"
                f" received {inset} contains an item with key '{k}' of type {type(k)}"
                f" and value '{v}' of type {type(v)}.",
            )
        if key_error:
            return False, _item_error(
                f"[key {k!r}]",
                key_error,
                f"Takes type {origin} with keys that conform to the first argument"
                f" of <{hint}>, although the received {inset} contains key '{k}'"
                f" of type {type(k)}.",
            )
        if val_error:
            return False, _item_error(
                f"[{key!r}]",
                val_error,
                f"Takes type {origin} with values that conform to the second"
                f" argument of <{hint}>, although the received {inset} contains"
                f" value '{v}' of type {type(v)}.",
            )

        return VALIDATED

    msg_err = (
        f"The following type annotation is not currently supported by `valimp`:"
        f"\n{hint}.\n\n The object receieved against this type annotation was'{obj}'"
        f" of type {type(obj)}."
    )
    raise TypeError(msg_err)


def validate_against_hints(
    kwargs: dict[str, Any],
    hints: dict[str, type[Any] | typing._Final],
    no_item_validation: bool = False,  # noqa: FBT001, FBT002
) -> dict[str, ValueError | TypeError]:
    """Validate inputs against hints.

    Parameters
    ----------
    hints
        Dictionary of hints with key as parameter name and value as typing
        hint for parameter.

    kwargs
        All parameter inputs to be validated. Key as parameter name, value
        as object received by parameter.

    no_item_validation
        Skip validation of the type of items in any container, at all
        levels of nesting, for all parameters.

    Returns
    -------
    errors
      Dictionary of any errors. Key as name of parameter for which
      validation failed, value as corresponding error.
    """
    errors = {}
    for name, obj in kwargs.items():
        if name not in hints:
            continue  # type not annotated for parameter
        hint = hints[name]
        if is_annotated(hint):
            annotated: typing._AnnotatedAlias | None = hint
            hint = hint.__origin__
        else:
            annotated = None

        validated, error = validates_against_hint(
            obj, hint, annotated, no_item_validation=no_item_validation
        )
        if not validated:
            if error is None:
                raise AssertionError
            errors[name] = error
    return errors


def args_name_inset(arg_names: list[str]) -> str:
    """Get string of argument names.

    Parameters
    ----------
    arg_names
        List of argument names to be included in inset.

    Examples
    --------
    >>> args_name_inset(["spam", "foo", "bar"])
    "'spam', 'foo' and 'bar'"
    >>> args_name_inset(["spam", "foo"])
    "'spam' and 'foo'"
    >>> args_name_inset(["spam"])
    "'spam'"
    """
    inset = f"'{arg_names[0]}'"
    for name in arg_names[1:]:
        if name == arg_names[-1]:
            inset += f" and '{name}'"
        else:
            inset += f", '{name}'"
    return inset


def get_missing_arg_error(missing: list[str], *, positional: bool = True) -> TypeError:
    """Get a TypeError for a missing positional or keyword-only argument.

    Parameters
    ----------
    missing
        List of names of missing arguments.

    positional
        True: Missing arguments are positional arguments.
        False: Missing arguments are keyword-only arguments.
    """
    inset = args_name_inset(missing)
    pos_inset = "positional" if positional else "keyword-only"
    return TypeError(
        f"Missing {len(missing)} {pos_inset}"
        f" argument{'s' if len(missing) > 1 else ''}: {inset}."
    )


def validate_against_signature(  # noqa: C901
    args_as_kwargs: dict[str, Any],
    kwargs: dict[str, Any],
    req_args: list[str],
    req_kwargs: list[str],
    excess_args: tuple[Any, ...],
    excess_kwargs: list[str],
    posonly: list[str],
    posonly_as_kwarg: list[str],
) -> list[TypeError]:
    """Validate inputs against arguments expected by signature.

    Parameters
    ----------
    args_as_kwargs
        Inputs for arguments received positionaly. Key as argument
        name, value as received input (i.e. as if were received as a
        keyword argument).

    kwargs
        Inputs for arguments received as keyword arguments. Key
        as argument name, value as received input.

        NB should not include any keyword input matching the name of a
        positional-only parameter (such inputs should be included to
        `posonly_as_kwarg`).

    req_args
        List of names of required positional arguments.

    req_kwargs
        List of names of required keyword-only arguments.

    excess_args
        Any objects received positionally that are not accommodated the
        signature.

    excess_kwargs
        Names of any received kwargs that are not accommodated by the
        signature.

    posonly
        List of names of all positional-only parameters.

    posonly_as_kwarg
        List of names of positional-only parameters that were invalidly
        received as keyword arguments (i.e. as a keyword argument that
        cannot be absorbed by a **kwargs parameter).

    Returns
    -------
    errors
        List of any TypeError instances relating to inputs that are
        invalid for the given signature information.
    """
    errors = []

    # duplicated arguments
    duplicated = [a for a in args_as_kwargs if a in kwargs]
    if duplicated:
        errors.append(
            TypeError(
                f"Got multiple values for argument{'s' if len(duplicated) > 1 else ''}:"
                f" {args_name_inset(duplicated)}."
            )
        )

    # excess arguments
    if excess_args:
        obj_0 = excess_args[0]
        msg_end = f"\t'{obj_0}' of type {type(obj_0)}."
        for obj in excess_args[1:]:
            msg_end += f"\n\t'{obj}' of type {type(obj)}."
        errors.append(
            TypeError(
                f"Received {len(excess_args)} excess positional"
                f" argument{'s' if len(excess_args) > 1 else ''} as:\n{msg_end}"
            )
        )

    if excess_kwargs:
        errors.append(
            TypeError(
                f"Got unexpected keyword"
                f" argument{'s' if len(excess_kwargs) > 1 else ''}"
                f": {args_name_inset(excess_kwargs)}."
            )
        )

    # positional-only arguments invalidly received as keyword arguments
    if posonly_as_kwarg:
        argument = "argument" if len(posonly_as_kwarg) == 1 else "arguments"
        it_them = "it" if len(posonly_as_kwarg) == 1 else "them"
        errors.append(
            TypeError(
                f"Got positional-only {argument} as keyword {argument} (and"
                " signature makes no provision for **kwargs that would otherwise"
                f" receive {it_them}): {args_name_inset(posonly_as_kwarg)}."
            )
        )

    # missing required arguments
    all_as_kwargs = args_as_kwargs | kwargs
    missing = []
    for a in req_args:
        if a in posonly_as_kwarg:
            continue  # already considered in `posonly_as_kwarg` TypeError
        # a positional-only argument can only be satisfied by being received
        # positionally - it is missing if it was not received positionally.
        posonly_missing = a in posonly and a not in args_as_kwargs
        if posonly_missing or a not in all_as_kwargs:
            # Note that `a not in all_as_kwargs` is not enough as if a
            # keyword argument was validly passed with the same name as a
            # positional-only argument (i.e. if the sig included **kwargs)
            # then the name of the missing positional-only arg *would* appear
            # in `all_as_kwargs`.
            missing.append(a)

    if missing:
        errors.append(get_missing_arg_error(missing, positional=True))

    missing_kw = [kwarg for kwarg in req_kwargs if kwarg not in all_as_kwargs]
    if missing_kw:
        errors.append(get_missing_arg_error(missing_kw, positional=False))

    return errors


class InputsError(Exception):
    """Inputs do not conform with signature and/or type annotations.

    Consolidates TypeError and ValueErrors errors relating to inputs not
    conforming with signature and associated type annotations.
    """

    def __init__(
        self,
        func_name: str,
        sig_errors: list[TypeError],
        ann_errors: dict[str, TypeError | ValueError],
    ):
        msg = ""
        if sig_errors:
            msg += (
                f"Inputs to '{func_name}' do not conform with the function signature:"
            )
            for e_sig in sig_errors:
                msg += f"\n\n{e_sig.args[0]}"

        if ann_errors:
            if sig_errors:
                msg += "\n\n"
            msg += (
                f"The following inputs to '{func_name}' do not conform with the"
                " corresponding type annotation:"
            )
            for param_name, e in ann_errors.items():
                msg += f"\n\n{param_name}\n\t{e.args[0]}"
        self._msg = msg

    def __str__(self) -> str:
        return self._msg


# NOTE: can be removed from when min supported python version advances to 3.11
def fix_hints_for_none_default(  # noqa: C901
    hints: dict[str, type[Any] | typing._Final],
    spec: inspect.FullArgSpec,
) -> dict[str, type[Any] | typing._Final]:
    """Implement fix for differing behaviour between python versions.

    Prior to py3.11 type annotations of parameters that take None by default
    would be wrapped in typing.Optional if the annotation didn't already
    include Optional. This resulted in typing.Annotation being wrapped in
    typing.Optional, such that the annotation:
        a: typing.Annotation[Optional[str], "some meta"] = None
    has a hint as:
        'a': typing.Optional[typing.Annotated[typing.Optional[str], 'some_meta']]

    This fix removes the outer typing.Optional wrapper.

    Returns
    -------
    hints
        As received, updated by removing any outer typing.Optional wrapper
        around a typing.Annotation.
    """
    if sys.version_info >= (3, 11):
        return hints

    def update_hints(arg: str, dflt: Any):
        if arg not in hints:
            return
        if dflt is not None:
            return
        hint = hints[arg]
        if typing.get_origin(hint) is not typing.Union:
            return
        first_hint_arg = typing.get_args(hint)[0]
        if is_annotated(first_hint_arg):
            hints[arg] = first_hint_arg

    if spec.defaults is not None and None in spec.defaults:
        not_req_args = spec.args[-len(spec.defaults) :]
        for arg, dflt in zip(not_req_args, spec.defaults):
            update_hints(arg, dflt)

    if spec.kwonlydefaults is not None:
        for k, v in spec.kwonlydefaults.items():
            update_hints(k, v)

    return hints


def get_unreceived_args(
    spec: inspect.FullArgSpec, names_received: list[str]
) -> dict[str, Any]:
    """Get dictionary of unreceived args.

    Parameters
    ----------
    spec
        Function specification.

    names_received
        List of names of all received parameters..

    Returns
    -------
    unreceived_args
        Keys as names of args that were not receieved.
        Values as default values of those unrecieved args.
    """
    if spec.defaults is None:
        return {}
    not_req_args = spec.args[-len(spec.defaults) :]
    return {
        arg: dflt
        for arg, dflt in zip(not_req_args, spec.defaults)
        if arg not in names_received
    }


def get_unreceived_kwargs(
    spec: inspect.FullArgSpec, names_received: list[str]
) -> dict[str, Any]:
    """Get dictionary of unreceived kwargs.

    Parameters
    ----------
    spec
        Function specification.

    names_received
        List of names of all received parameters..

    Returns
    -------
    unreceived_kwargs
        Keys as names of kwargs that were not receieved.
        Values as default values of those unrecieved kwargs.
    """
    if spec.kwonlydefaults is None:
        return {}
    return {k: v for k, v in spec.kwonlydefaults.items() if k not in names_received}


def apply_coerce_and_parser(
    name: str,
    obj: Any,
    hint: type[Any] | typing._Final,
    params: dict[str, Any],
) -> Any:
    """Apply any `Coerce` and `Parser` in metadata of a hint to an input.

    Parameters
    ----------
    name
        Name of the argument being parsed.

    obj
        Input object to coerce and/or parse.

    hint
        Type hint, possibly wrapped in `typing.Annotated`, against which
        `obj` was validated. Any `Coerce` and `Parser` instances in the
        metadata are applied in the order in which they are defined.

    params
        Shallow copy of prior inputs that have already been parsed and, if
        applicable, coerced. Passed through to any `Parser` function.

    Returns
    -------
    Any
        `obj` as coerced and/or parsed. Returned unchanged if `hint` is not
        wrapped in `typing.Annotated`.
    """
    if not is_annotated(hint):
        return obj
    for data in hint.__metadata__:
        # let order of coercion and parsing depend on their order within metadata
        if obj is not None and isinstance(data, Coerce):
            obj = data.coerce_to(obj)
        if isinstance(data, Parser):
            if obj is None and not data.parse_none:
                continue
            obj = data.function(name, obj, params)
    return obj


def parse(  # noqa: C901
    f=None,
    *,
    no_item_validation: bool = False,
) -> collections.abc.Callable:
    """Decorator to validate and parse user inputs.

    Can be used directly as `@parse` or called with arguments as
    `@parse(...)`.

    Parameters
    ----------
    no_item_validation
        Skip validation of the type of items in any container, at all
        levels of nesting, for all parameters. This has the same effect
        as including the `NO_ITEM_VALIDATION` constant to the
        `typing.Annotated` metadata of every parameter. Defaults to False.

    See valimp module doc (valimp.__doc__).
    """  # noqa: D401
    if f is None:
        return functools.partial(parse, no_item_validation=no_item_validation)
    spec = inspect.getfullargspec(f)
    hints = typing.get_type_hints(f, include_extras=True)
    hints = fix_hints_for_none_default(hints, spec)
    req_args = spec.args if spec.defaults is None else spec.args[: -len(spec.defaults)]
    if spec.kwonlydefaults is None:
        req_kwargs = spec.kwonlyargs
    else:
        req_kwargs = [a for a in spec.kwonlyargs if a not in spec.kwonlydefaults]
    all_param_names = spec.args + (
        spec.kwonlyargs if spec.kwonlyargs is not None else []
    )
    name_extra_args = "_" + spec.varargs if spec.varargs is not None else "_a5f12_3adz"

    # necessary to interrogate the signature as `inspect.getfullargspec` does not
    # distinguish positional-only parameters (they are included to `spec.args`).
    posonly_args = [
        name
        for name, param in inspect.signature(f).parameters.items()
        if param.kind is inspect.Parameter.POSITIONAL_ONLY
    ]

    @functools.wraps(f)
    def wrapped_f(*args, **kwargs) -> Any:  # noqa: C901, PLR0912
        hints_ = hints.copy()
        args_as_kwargs = {name: obj for obj, name in zip(args, spec.args)}

        # handle extra args
        extra_args = args[len(spec.args) :]
        if spec.varargs is None:  # no variadic positional parameter (no *args in sig)
            excess_args = extra_args
            extra_args = ()
        else:  # extra args provided for, e.g. within *args
            excess_args = ()
            # add a hint for each extra arg
            hint = hints.get(spec.varargs, False)
            for i, obj in enumerate(extra_args):
                key = name_extra_args + str(i)
                args_as_kwargs[key] = obj
                if hint:
                    hints_[key] = hint
            if hint:
                del hints_[spec.varargs]

        # Remove any keyword input that matches a positional-only parameter name:
        # it does not bind to that name, rather it will either be absorbed by a
        # **kwargs parameter (if provided for) or is invalid. (Note that if
        # there is a **kwargs parameter then any passed kwarg with a name
        # that matches a positional-only argument will be considered valid and
        # included to **kwargs, for example it's valid to call function
        # `def g(a, /, **kwargs: int)` with `g(1, a=2, b=3)`, in which case
        # **kwags will be received as `{'a': 2, 'b': 3}` - this is the standard
        # Python behaviour.)
        # Popping from kwargs necessary here to distinguish between a positional
        # argument passed positionally and a keyword argument being passed with
        # the same name (to be absorbed by **kwargs or to be considered invalid).
        # When later in the code all parameters (positional and kwarg) are
        # consoliated to `params_as_kwargs` that dict will include all
        # positional-only arguments but it will not include any keyword arguments
        # with the same name as a positional-only argument - such keyword
        # arguments are instead held in this `kwarg_name_as_posonly` dict. (Why?
        # Because they both have the same name - they can't both be represented
        # in the same dictionary.)
        kwarg_name_as_posonly = {
            name: kwargs.pop(name) for name in posonly_args if name in kwargs
        }

        # hint for any **kwargs parameter (None if no **kwargs or **kwargs not typed)
        varkw_hint: type[Any] | typing._Final | None
        extra_kwargs = [a for a in kwargs if a not in all_param_names]
        if spec.varkw is None:  # no provision for extra kwargs, e.g. no **kwargs in sig
            varkw_hint = None
            excess_kwargs = extra_kwargs
            for name in excess_kwargs:
                del kwargs[name]
            extra_kwargs = []
            # no **kwargs to absorb positional-only inputs received by keyword
            posonly_kwarg_errors = list(kwarg_name_as_posonly)
            kwarg_name_as_posonly = {}
        else:  # extra kwargs provided for, e.g. with **kwargs
            excess_kwargs = []
            # positional-only inputs received by keyword are absorbed by **kwargs
            posonly_kwarg_errors = []
            # add a hint for each extra kwarg
            varkw_hint = hints.get(spec.varkw)
            if varkw_hint is not None:
                for name in extra_kwargs:
                    hints_[name] = varkw_hint
                del hints_[spec.varkw]

        sig_errors = validate_against_signature(
            args_as_kwargs,
            kwargs,
            req_args,
            req_kwargs,
            excess_args,
            excess_kwargs,
            posonly_args,
            posonly_kwarg_errors,
        )

        # remove arguments not provided for in signature
        params_as_kwargs = {
            k: v
            for k, v in (args_as_kwargs | kwargs).items()
            if (k in all_param_names + extra_kwargs) or k.startswith(name_extra_args)
        }
        # note that `kwarg_name_as_posonly` will not included to the above
        # `params_as_kwargs` - see comment further above for `kwarg_name_as_posonly`.

        ann_errors = validate_against_hints(
            params_as_kwargs, hints_, no_item_validation=no_item_validation
        )

        # now consider any inputs absorbed by **kwargs that shared the same
        # name as a positional-only argument. Validate these against the
        # variadic type hint for **kwargs
        if kwarg_name_as_posonly and varkw_hint is not None:
            posonly_errors = validate_against_hints(
                kwarg_name_as_posonly,
                dict.fromkeys(kwarg_name_as_posonly, varkw_hint),
                no_item_validation=no_item_validation,
            )
            # disambiguate names that refer to keyword arguments received
            # to **kwargs from positional-only args for the same name.
            for name, error in posonly_errors.items():
                key = f"{name} (**{spec.varkw})"
                ann_errors[key] = error

        if sig_errors or ann_errors:
            raise InputsError(f.__name__, sig_errors, ann_errors)

        # coerce and validate
        # add in parameters that were not receieved and will take default value.
        param_names_received = list(params_as_kwargs)
        not_received_args = get_unreceived_args(spec, param_names_received)
        not_received_kwargs = get_unreceived_kwargs(spec, param_names_received)
        all_as_kwargs = (
            args_as_kwargs | not_received_args | kwargs | not_received_kwargs
        )

        new_extra_args = []
        new_kwargs: dict[str, Any] = {}
        for name, obj in all_as_kwargs.items():
            if name in hints_:
                obj = apply_coerce_and_parser(  # noqa: PLW2901
                    name, obj, hints_[name], new_kwargs.copy()
                )
            if name.startswith(name_extra_args):
                new_extra_args.append(obj)
            else:
                new_kwargs[name] = obj

        new_args = []
        for arg_name in spec.args:
            new_args.append(new_kwargs[arg_name])
            del new_kwargs[arg_name]

        # add inputs absorbed by **kwargs that shared the same name as a
        # positional-only argument.
        for name, obj in kwarg_name_as_posonly.items():
            if varkw_hint is not None:
                obj = apply_coerce_and_parser(  # noqa: PLW2901
                    name, obj, varkw_hint, new_kwargs.copy()
                )
            new_kwargs[name] = obj

        return f(*new_args, *new_extra_args, **new_kwargs)

    return wrapped_f


def parse_cls(
    cls=None,
    *,
    no_item_validation: bool = False,
):
    """Decorate a class to parse the constructor's arguments.

    Can be used directly as `@parse_cls` or called with arguments as
    `@parse_cls(...)`.

    Can be used to verify input to a `dataclasses.dataclass`. In the
    following example the a and b parameters will be parsed in the same
    manner as if the __init__ method were decorated with @parse:

        from dataclasses import dataclass
        from typing import Union
        from valimp import parse_cls, Coerce

        @parse_cls
        @dataclass
        class ADataCls:

            a: str
            b: Annotated[Union[str, int], Coerce(str)]

    NB The @parse_cls decorator must be placed above the @dataclass
    decorator.

    Parameters
    ----------
    no_item_validation
        Skip validation of the type of items in any container, at all
        levels of nesting, for all parameters. This has the same effect
        as including the `NO_ITEM_VALIDATION` constant to the
        `typing.Annotated` metadata of every parameter. Defaults to False.
    """
    if cls is None:
        return functools.partial(parse_cls, no_item_validation=no_item_validation)
    cls.__init__ = parse(cls.__init__, no_item_validation=no_item_validation)
    return cls
