"""Transactional maintenance of source-neutral preset libraries.

Changes bind the previous bank digest and the exact identity of any
external donor bank. Existing names are never overwritten by an implicit
merge; a replacement, removal or rename has its own expected preset hash.
Intermediate states are private and only a valid final bank is returned.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

from .errors import AudioIntegrityError, AudioLimitError
from .sample_mix_presets import MAX_BANK_BYTES, MAX_PRESETS, PresetBank
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json, _sha

FORMAT = "sonumio-mix-preset-bank-edit-v1"
MAX_OPERATIONS = 128
MAX_EDIT_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class BankOperation:
    op: str
    name: str
    expected_sha256: str | None = None
    new_name: str | None = None
    donor_name: str | None = None
    donor_sha256: str | None = None
    index: int | None = None

    def __post_init__(self) -> None:
        if self.op not in ("import", "replace", "remove", "rename", "move"):
            raise SequenceError("unknown preset bank operation")
        _label(self.name, "preset edit name")
        if self.op == "import":
            if self.expected_sha256 is not None:
                raise SequenceError("import cannot declare an existing preset digest")
        else:
            _sha(self.expected_sha256)
        if self.op in ("import", "replace"):
            _label(self.donor_name, "donor preset")
            _sha(self.donor_sha256)
        elif self.donor_name is not None or self.donor_sha256 is not None:
            raise SequenceError("donor fields only apply to import and replace")
        if self.op == "rename":
            _label(self.new_name, "renamed preset")
        elif self.new_name is not None:
            raise SequenceError("new_name only applies to rename")
        if self.op == "move":
            _integer(self.index, "preset destination index", 0, MAX_PRESETS - 1)
        elif self.index is not None:
            raise SequenceError("index only applies to move")

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__ if getattr(self, name) is not None}


@dataclass(frozen=True, slots=True)
class BankEdit:
    expected_bank_sha256: str
    operations: tuple[BankOperation, ...]
    expected_donor_sha256: str | None = None
    expected_result_sha256: str | None = None

    def __post_init__(self) -> None:
        _sha(self.expected_bank_sha256)
        if (type(self.operations) is not tuple or not 1 <= len(self.operations) <= MAX_OPERATIONS
                or any(type(op) is not BankOperation for op in self.operations)):
            raise SequenceError("expected bounded preset bank operations")
        requires_donor = any(op.op in ("import", "replace") for op in self.operations)
        if requires_donor:
            _sha(self.expected_donor_sha256)
        elif self.expected_donor_sha256 is not None:
            raise SequenceError("donor digest supplied for donor-free transaction")
        if self.expected_result_sha256 is not None:
            _sha(self.expected_result_sha256)

    def encode(self) -> bytes:
        raw = _json({"format": FORMAT, "expected_bank_sha256": self.expected_bank_sha256,
                     "expected_donor_sha256": self.expected_donor_sha256,
                     "expected_result_sha256": self.expected_result_sha256,
                     "operations": [op.as_dict() for op in self.operations]})
        if len(raw) > MAX_EDIT_BYTES:
            raise AudioLimitError("preset bank edit exceeds byte budget")
        return raw


def parse_bank_edit(data: bytes) -> BankEdit:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_EDIT_BYTES:
        raise SequenceError("invalid bank edit size")
    obj = _object(_decode(data), {"format", "expected_bank_sha256", "operations"},
                  {"expected_donor_sha256", "expected_result_sha256"}, "bank edit")
    if obj["format"] != FORMAT:
        raise SequenceError("unsupported preset bank edit format")
    operations = tuple(BankOperation(**_object(raw, {"op", "name"},
                  {"expected_sha256", "new_name", "donor_name", "donor_sha256", "index"}, "bank operation"))
                       for raw in _array(obj["operations"], MAX_OPERATIONS, "bank operations"))
    return BankEdit(obj["expected_bank_sha256"], operations, obj.get("expected_donor_sha256"),
                    obj.get("expected_result_sha256"))


@dataclass(frozen=True, slots=True)
class BankEditResult:
    previous_sha256: str
    bank: PresetBank
    operation_count: int

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-preset-bank-edit-result-v1", "previous_sha256": self.previous_sha256,
                "bank_sha256": self.bank.sha256, "changed": self.previous_sha256 != self.bank.sha256,
                "operation_count": self.operation_count,
                "presets": [{"name": item.name, "sha256": item.sha256} for item in self.bank.presets]}


def edit_bank(bank: PresetBank, transaction: BankEdit, donor: PresetBank | None = None) -> BankEditResult:
    if type(bank) is not PresetBank or type(transaction) is not BankEdit:
        raise SequenceError("expected preset bank and bank edit")
    previous = bank.sha256
    if previous != transaction.expected_bank_sha256:
        raise AudioIntegrityError("preset bank edit source digest mismatch")
    if transaction.expected_donor_sha256 is None:
        if donor is not None:
            raise SequenceError("unexpected donor bank")
    elif type(donor) is not PresetBank or donor.sha256 != transaction.expected_donor_sha256:
        raise AudioIntegrityError("preset bank donor digest mismatch")
    items = list(bank.presets)
    for index, operation in enumerate(transaction.operations):
        try:
            names = {item.name: i for i, item in enumerate(items)}
            position = names.get(operation.name)
            if operation.op == "import":
                if position is not None:
                    raise SequenceError("preset import would overwrite existing name")
                if len(items) >= MAX_PRESETS:
                    raise AudioLimitError("preset bank exceeds entry budget")
            else:
                if position is None:
                    raise SequenceError("preset edit refers to unknown name")
                if items[position].sha256 != operation.expected_sha256:
                    raise AudioIntegrityError("preset edit expected digest mismatch")
            if operation.op in ("import", "replace"):
                source = donor.find(operation.donor_name)
                if source.sha256 != operation.donor_sha256:
                    raise AudioIntegrityError("donor preset digest mismatch")
                new = replace(source, name=operation.name)
                if operation.op == "import":
                    items.append(new)
                else:
                    items[position] = new
            elif operation.op == "remove":
                del items[position]
            elif operation.op == "rename":
                if operation.new_name in names and operation.new_name != operation.name:
                    raise SequenceError("preset rename collides with existing name")
                items[position] = replace(items[position], name=operation.new_name)
            else:
                if operation.index >= len(items):
                    raise SequenceError("preset move index outside current bank")
                items.insert(operation.index, items.pop(position))
            # Bound intermediate payload growth before the next operation,
            # allowing a temporary empty list within an atomic transaction.
            if sum(len(item.encode()) + 96 for item in items) > MAX_BANK_BYTES:
                raise AudioLimitError("preset bank edit exceeds intermediate byte budget")
        except (SequenceError, AudioIntegrityError, AudioLimitError) as exc:
            raise type(exc)(f"bank operation {index}: {exc}") from exc
    result = PresetBank(tuple(items))
    if transaction.expected_result_sha256 is not None and result.sha256 != transaction.expected_result_sha256:
        raise AudioIntegrityError("preset bank edit output digest mismatch")
    result.encode()
    return BankEditResult(previous, result, len(transaction.operations))
