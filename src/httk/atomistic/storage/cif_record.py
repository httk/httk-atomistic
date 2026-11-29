"""The storage record of a :class:`~httk.atomistic.CIFStructure`.

A block is stored as a hybrid record. Each top-level item is one searchable
:class:`CIFItemRow` (a data item's exact value token, a loop's data names, a comment, or a
whole save frame) and each row of a non-diverted loop is one :class:`CIFLoopRow`. Bulky content (a value
or save frame whose canonical JSON exceeds 32 KiB, or a loop with more than 4,096 rows, a row
over 32 KiB or rows over 1 MiB in total) moves to one compressed ``Large()`` ``payload``,
which is not searchable. Equal blocks under the content rule of
:class:`~httk.atomistic.CIFStructure` have equal records and content ids; whitespace and line
layout are not kept.

Search items with one element variable, so both conditions hold on the same item::

    it = v.items
    search.add((it.name == "_journal_year") & (it.value == "2001"))

whereas ``(v.items.name == X) & (v.items.value == Y)`` may match two different items. Serving
never converts the block: every standard structure property is null and
``structure_features`` is ``[]``.
"""

import datetime
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, cast

from httk.core import DecimalGap, DecimalScalar
from httk.core.storage import IdentitySkip, Indexed, Inline, Large, StorageInfo, Unique

from httk.atomistic.io.cif.cif_items import (
    _MAX_NESTING,
    _TOO_DEEP,
    CIFComment,
    CIFDataItem,
    CIFDialect,
    CIFItem,
    CIFLoop,
    CIFSaveFrame,
    CIFTable,
    CIFTextField,
    CIFValue,
)
from httk.atomistic.models.structure.cif import CIFStructure
from httk.atomistic.storage.records import _require_canonical_form
from httk.atomistic.storage.stored_properties import cif_structure_properties

__all__ = ["CIFItemRow", "CIFLoopRow", "CIFStructureRecord"]

# Bump when the record layout, the JSON forms or the diversion rule change meaning; stored records
# then need a rebuild.
_CIF_ITEMS_FORM_VERSION = 2
# The diversion rule of form 2, on the length of the (ASCII) canonical JSON.
_MAX_VALUE_JSON = 32_768  # an item value object, a save frame object, or one loop row
_MAX_LOOP_ROWS = 4_096
_MAX_LOOP_JSON = 1_048_576  # the sum of a loop's row lengths
_KINDS = ("item", "loop", "comment", "save")
_VALUE_KINDS = ("string", "text", "number", "gap", "list", "table")


@dataclass(frozen=True)
class CIFItemRow:
    """One top-level item of a stored CIF block, in document order.

    :param kind: ``"item"`` (a data item), ``"loop"``, ``"comment"`` (a standalone comment) or
        ``"save"`` (a whole save frame).
    :param name: The data name of an item or the frame name of a save frame, else None.
    :param value_kind: ``"string"``, ``"text"``, ``"number"``, ``"gap"``, ``"list"`` or
        ``"table"`` for an item, else None.
    :param value: An item's exact token or text (canonical JSON for a list or table), a loop's
        data names as a JSON array, a comment's text, or a save frame's JSON; None when diverted.
    :param inline: Whether a comment shares its line with the preceding token; None for other kinds.
    :param comments: The placed comments of an item or loop as canonical JSON, or None when none.
    :param diverted: Whether the value (item, save) or the rows (loop) are in the record's payload.
    """

    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(identity_name="atomistic_cif_item_row")

    kind: str
    name: str | None = None
    value_kind: str | None = None
    value: str | None = None
    inline: bool | None = None
    comments: str | None = None
    diverted: bool = False


@dataclass(frozen=True)
class CIFLoopRow:
    """One row of a stored, non-diverted CIF loop, in document order.

    :param item: The index of the loop's :class:`CIFItemRow` in the record's items.
    :param values: The row's value objects as a canonical JSON array.
    """

    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(identity_name="atomistic_cif_loop_row")

    item: int
    values: str


def _dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _comment_json(comment: CIFComment) -> dict[str, Any]:
    return {"comment": comment.text, "inline": comment.inline}


def _value_json(value: CIFValue) -> dict[str, Any]:
    if isinstance(value, str):
        return {"string": value}
    if isinstance(value, CIFTextField):
        return {"text": value.text}
    if isinstance(value, DecimalScalar):
        return {"number": value.token}
    if isinstance(value, DecimalGap):
        return {"gap": value.value}
    if isinstance(value, tuple):
        return {"list": [_value_json(entry) for entry in value]}
    return {"table": [[key, _value_json(entry)] for key, entry in value.entries]}


def _item_json(item: CIFItem) -> dict[str, Any]:
    if isinstance(item, CIFComment):
        return _comment_json(item)
    placed = [[position, _comment_json(comment)] for position, comment in getattr(item, "comments", ())]
    if isinstance(item, CIFDataItem):
        return {"name": item.name, "value": _value_json(item.value), "comments": placed}
    if isinstance(item, CIFLoop):
        return {
            "loop": list(item.names),
            "rows": [[_value_json(v) for v in row] for row in item.rows],
            "comments": placed,
        }
    return {"save": item.name, "items": [_item_json(entry) for entry in item.items]}


def _malformed(what: str) -> ValueError:
    return ValueError(f"CIFStructureRecord has a malformed {what}")


def _object(obj: object, keys: set[str], what: str) -> dict[str, Any]:
    if not isinstance(obj, dict) or obj.keys() != keys:
        raise _malformed(what)
    return obj


def _list(obj: object, what: str) -> list[Any]:
    if not isinstance(obj, list):
        raise _malformed(what)
    return obj


def _str(obj: object, what: str) -> str:
    if not isinstance(obj, str):
        raise _malformed(what)
    return obj


def _comment(obj: object) -> CIFComment:
    fields = _object(obj, {"comment", "inline"}, "comment")
    if type(fields["inline"]) is not bool:
        raise _malformed("comment")
    return CIFComment(_str(fields["comment"], "comment"), fields["inline"])


def _placed(obj: object) -> tuple[tuple[int, CIFComment], ...]:
    placed = []
    for entry in _list(obj, "comment placement"):
        pair = _list(entry, "comment placement")
        if len(pair) != 2 or type(pair[0]) is not int:
            raise _malformed("comment placement")
        placed.append((pair[0], _comment(pair[1])))
    return tuple(placed)


def _value(obj: object, depth: int) -> CIFValue:
    if not isinstance(obj, dict) or len(obj) != 1:
        raise _malformed("value")
    ((kind, data),) = obj.items()
    if kind in ("list", "table") and depth >= _MAX_NESTING:
        raise ValueError(_TOO_DEEP)
    if kind == "string":
        return _str(data, "value")
    if kind == "text":
        return CIFTextField(_str(data, "value"))
    if kind == "number":
        return DecimalScalar(_str(data, "value"))
    if kind == "gap":
        return DecimalGap(_str(data, "value"))
    if kind == "list":
        return tuple(_value(entry, depth + 1) for entry in _list(data, "value"))
    if kind == "table":
        pairs = [_list(entry, "table entry") for entry in _list(data, "value")]
        if any(len(pair) != 2 for pair in pairs):
            raise _malformed("table entry")
        return CIFTable(tuple((_str(key, "table entry"), _value(entry, depth + 1)) for key, entry in pairs))
    raise _malformed("value")


def _item(obj: object, depth: int) -> CIFItem:
    if not isinstance(obj, dict):
        raise _malformed("item")
    keys = set(obj)
    if keys == {"comment", "inline"}:
        return _comment(obj)
    if keys == {"name", "value", "comments"}:
        return CIFDataItem(_str(obj["name"], "data item"), _value(obj["value"], depth), _placed(obj["comments"]))
    if keys == {"loop", "rows", "comments"}:
        names = tuple(_str(name, "loop") for name in _list(obj["loop"], "loop"))
        rows = tuple(tuple(_value(v, depth) for v in _list(row, "loop")) for row in _list(obj["rows"], "loop"))
        return CIFLoop(names, rows, _placed(obj["comments"]))
    if keys == {"save", "items"}:
        if depth >= _MAX_NESTING:
            raise ValueError(_TOO_DEEP)
        items = tuple(_item(entry, depth + 1) for entry in _list(obj["items"], "save frame"))
        return CIFSaveFrame(_str(obj["save"], "save frame"), items)
    raise _malformed("item")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("a JSON object repeats a key")
    return result


def _loads(text: object, what: str) -> Any:
    if not isinstance(text, str) or not text.isascii():
        raise _malformed(what)
    try:
        return json.loads(text, object_pairs_hook=_unique_keys)
    except (RecursionError, ValueError) as error:  # json.loads recurses on nesting
        raise _malformed(what) from error


def _flag(value: object, what: str) -> bool:
    # ClickHouse may return a stored bool as 0 or 1.
    if type(value) is bool or (type(value) is int and value in (0, 1)):
        return bool(value)
    raise _malformed(what)


def _project(structure: CIFStructure) -> dict[str, object]:
    """Return the block fields of a record: header, leading, items, loop rows and payload."""
    items: list[CIFItemRow] = []
    loop_rows: list[CIFLoopRow] = []
    payload: dict[str, str] = {}  # item index -> canonical JSON text of the diverted entry
    for index, item in enumerate(structure.items):
        if isinstance(item, CIFComment):
            items.append(CIFItemRow("comment", value=item.text, inline=item.inline))
            continue
        if isinstance(item, CIFSaveFrame):
            text = _dumps(_item_json(item))
            diverted = len(text) > _MAX_VALUE_JSON
            if diverted:
                payload[str(index)] = text
            items.append(CIFItemRow("save", item.name, value=None if diverted else text, diverted=diverted))
            continue
        placed = [[position, _comment_json(comment)] for position, comment in item.comments]
        comments = _dumps(placed) if placed else None
        if isinstance(item, CIFDataItem):
            value = _value_json(item.value)
            ((value_kind, data),) = value.items()
            text = _dumps(value)
            diverted = len(text) > _MAX_VALUE_JSON
            if diverted:
                payload[str(index)] = text
            token = None if diverted else data if isinstance(data, str) else _dumps(data)
            items.append(CIFItemRow("item", item.name, value_kind, token, comments=comments, diverted=diverted))
            continue
        texts = [_dumps([_value_json(value) for value in row]) for row in item.rows]
        diverted = (
            len(texts) > _MAX_LOOP_ROWS
            or any(len(text) > _MAX_VALUE_JSON for text in texts)
            or sum(map(len, texts)) > _MAX_LOOP_JSON
        )
        if diverted:
            payload[str(index)] = "[" + ",".join(texts) + "]"
        else:
            loop_rows.extend(CIFLoopRow(index, text) for text in texts)
        items.append(CIFItemRow("loop", value=_dumps(list(item.names)), comments=comments, diverted=diverted))
    return {
        "header": _dumps([_comment_json(comment) for comment in structure.header]),
        "leading": _dumps([_comment_json(comment) for comment in structure.leading]),
        "items": tuple(items),
        "loop_rows": tuple(loop_rows),
        # Equal to _dumps of the decoded entries (sorted string keys, no spaces) without encoding them twice.
        "payload": "{" + ",".join(f'"{key}":{text}' for key, text in sorted(payload.items())) + "}"
        if payload
        else None,
    }


def _cif_structure_from_record(record: "CIFStructureRecord") -> CIFStructure:
    """Rebuild the CIF structure a record stores.

    :param record: The durable record.
    :return: The CIF structure.
    :raises ValueError: If the record has another canonical form, or its content is malformed.
    """
    _require_canonical_form(record, "cif", _CIF_ITEMS_FORM_VERSION)
    payload: dict[str, Any] = {}
    if record.payload is not None:
        payload = _loads(record.payload, "payload")
        if not isinstance(payload, dict) or not payload:
            raise _malformed("payload")
    loop_rows = record.loop_rows
    position = 0
    diverted_keys = set()
    items: list[CIFItem] = []
    for index, row in enumerate(record.items):
        kind = row.kind
        if kind not in _KINDS:
            raise _malformed("item row kind")
        what = f"{kind} row"
        diverted = _flag(row.diverted, what)
        if (
            (row.name is None) != (kind in ("loop", "comment"))
            or (row.value_kind is None) != (kind != "item")
            or (row.inline is None) != (kind != "comment")
            or (row.comments is not None and kind in ("comment", "save"))
            or (row.value is None) != (diverted and kind in ("item", "save"))
            or (diverted and kind == "comment")
        ):
            raise _malformed(what)
        data: Any = None
        if diverted:
            diverted_keys.add(str(index))
            if str(index) not in payload:
                raise _malformed("payload")
            data = payload[str(index)]
        comments = () if row.comments is None else _placed(_loads(row.comments, what))
        if row.comments is not None and not comments:
            raise _malformed(what)  # no comments are None, never "[]"
        if kind == "comment":
            items.append(CIFComment(_str(row.value, what), _flag(row.inline, what)))
        elif kind == "item":
            value_kind = row.value_kind
            if value_kind not in _VALUE_KINDS:
                raise _malformed(what)
            if diverted:
                _object(data, {value_kind}, "payload")  # the diverted value object is of the row's kind
            else:
                token = _str(row.value, what)
                data = {value_kind: _loads(token, what) if value_kind in ("list", "table") else token}
            items.append(CIFDataItem(_str(row.name, what), _value(data, 0), comments))
        elif kind == "save":
            frame = _item(data if diverted else _loads(row.value, what), 0)
            if not isinstance(frame, CIFSaveFrame) or frame.name != row.name:
                raise _malformed(what)
            items.append(frame)
        else:
            names = tuple(_str(name, what) for name in _list(_loads(row.value, what), what))
            if not diverted:
                data = []
                while position < len(loop_rows) and loop_rows[position].item == index:
                    data.append(_loads(loop_rows[position].values, "loop row"))
                    position += 1
            rows = tuple(tuple(_value(value, 0) for value in _list(entry, "loop row")) for entry in _list(data, what))
            items.append(CIFLoop(names, rows, comments))
    if position != len(loop_rows):
        raise _malformed("loop row")  # out of order, or not the row of a non-diverted loop
    if set(payload) != diverted_keys:
        raise _malformed("payload")
    return CIFStructure(
        record.block_name,
        tuple(items),
        tuple(_comment(comment) for comment in _list(_loads(record.header, "header"), "header")),
        tuple(_comment(comment) for comment in _list(_loads(record.leading, "leading"), "leading")),
        cast(CIFDialect, record.dialect),  # checked in __post_init__
    )


@dataclass(frozen=True)
class CIFStructureRecord:
    """Store a :class:`~httk.atomistic.CIFStructure` losslessly as searchable rows.

    Two records are equal, and have equal content ids, exactly when their blocks are equal
    under the content rule of :class:`~httk.atomistic.CIFStructure`.

    :param block_name: The block name as written.
    :param dialect: ``"cif"`` or ``"mcif"``.
    :param header: The file-header comments as a canonical JSON array.
    :param leading: The comments between the header and the block's first item as a canonical
        JSON array.
    :param items: One row per top-level item, in document order.
    :param loop_rows: One row per row of each non-diverted loop, in document order.
    :param payload: The diverted item values, save frames and loop rows as a canonical JSON
        object keyed by item index, or None when nothing is diverted.
    :param canonical_form: The version of the record form the record was built with.
    :param id: The human-readable entry id shared by all revisions; minted by the store when None.
    :param immutable_id: The per-revision immutable id; minted by the store when None.
    :param last_modified: The source modification timestamp, if stated.
    """

    __httk_storage__: ClassVar[StorageInfo] = StorageInfo(
        storage_name="atomistic_cif_structure",
        identity_name="atomistic_cif_structure",
        indexes=(("block_name",), ("last_modified",)),
    )
    __httk_canonical_source__: ClassVar = CIFStructure

    block_name: str
    dialect: str
    header: str
    leading: str
    items: Annotated[tuple[CIFItemRow, ...], Inline()]
    loop_rows: Annotated[tuple[CIFLoopRow, ...], Inline()]
    payload: Annotated[str | None, Large()] = None
    canonical_form: int = _CIF_ITEMS_FORM_VERSION
    id: Annotated[str | None, IdentitySkip(), Indexed()] = field(default=None, compare=False)
    immutable_id: Annotated[str | None, IdentitySkip(), Unique()] = field(default=None, compare=False)
    last_modified: Annotated[datetime.datetime | None, IdentitySkip()] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not all(isinstance(getattr(self, name), str) for name in ("block_name", "dialect", "header", "leading")):
            raise TypeError("CIFStructureRecord block_name, dialect, header and leading are str")
        if self.payload is not None and not isinstance(self.payload, str):
            raise TypeError("CIFStructureRecord payload is a str or None")
        if not isinstance(self.items, tuple) or not all(isinstance(row, CIFItemRow) for row in self.items):
            raise TypeError("CIFStructureRecord items is a tuple of CIFItemRow")
        if not isinstance(self.loop_rows, tuple) or not all(isinstance(row, CIFLoopRow) for row in self.loop_rows):
            raise TypeError("CIFStructureRecord loop_rows is a tuple of CIFLoopRow")
        if type(self.canonical_form) is not int:
            raise TypeError("CIFStructureRecord canonical_form is an int")
        if self.dialect not in ("cif", "mcif"):
            raise ValueError(f"CIFStructureRecord dialect must be 'cif' or 'mcif', not {self.dialect!r}")

    @classmethod
    def __httk_validate__(cls, record: "CIFStructureRecord") -> None:
        """Validate that the record is the canonical record of the block it stores.

        :param record: The record to validate.
        :raises ValueError: If the record has another canonical form, its content is malformed,
            or its fields are not the projection of the block it stores.
        """
        # Equality alone would accept 1 for True and 3.0 for 3, which content ids tell apart.
        if not all(
            type(row.diverted) is bool and (row.inline is None or type(row.inline) is bool) for row in record.items
        ) or not all(type(row.item) is int for row in record.loop_rows):
            raise ValueError("CIFStructureRecord is not canonical; store a record built from its value")
        projected = _project(_cif_structure_from_record(record))
        if any(getattr(record, name) != value for name, value in projected.items()):
            raise ValueError("CIFStructureRecord is not canonical; store a record built from its value")

    @classmethod
    def __httk_project__(cls, structure: CIFStructure) -> Mapping[str, object]:
        """Project a CIF structure into durable fields.

        :param structure: The CIF structure to project.
        :return: The projected record fields.
        """
        return {
            "block_name": structure.name,
            "dialect": structure.dialect,
            **_project(structure),
            "canonical_form": _CIF_ITEMS_FORM_VERSION,
            "id": None,
            "immutable_id": None,
            "last_modified": None,
        }

    @property
    def type(self) -> str:
        """Expose the OPTIMADE entry type.

        :return: ``structures``.
        """
        return "structures"


cast(Any, CIFStructureRecord).__httk_stored_properties__ = cif_structure_properties()
