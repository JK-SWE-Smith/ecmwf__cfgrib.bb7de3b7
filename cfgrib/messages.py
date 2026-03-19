#
# Copyright 2017-2021 European Centre for Medium-Range Weather Forecasts (ECMWF).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Authors:
#   Alessandro Amici - B-Open - https://bopen.eu
#

import contextlib
import hashlib
import logging
import os
import pickle
import typing as T

import attr
import eccodes  # type: ignore
import numpy as np

from . import abc

MISSING_VAUE_INDICATOR = np.finfo(np.float32).max

eccodes_version = eccodes.codes_get_api_version()

LOG = logging.getLogger(__name__)
_MARKER = object()

#
# MULTI-FIELD support is very tricky. Random access via the index needs multi support to be off.
#
eccodes.codes_grib_multi_support_off()


@contextlib.contextmanager
def multi_enabled(file: T.IO[bytes]) -> T.Iterator[None]:
    """Context manager that enables MULTI-FIELD support in ecCodes from a clean state"""
    eccodes.codes_grib_multi_support_on()
    #
    # Explicitly reset the multi_support global state that gets confused by random access
    #
    # @alexamici: I'm note sure this is thread-safe. See :#141
    #
    eccodes.codes_grib_multi_support_reset_file(file)
    try:
        yield
    except Exception:
        eccodes.codes_grib_multi_support_off()
        raise
    eccodes.codes_grib_multi_support_off()


KEY_TYPES = {
    "float": float,
    "int": int,
    "str": str,
    "": None,
}

DEFAULT_INDEXPATH = "{path}.{short_hash}.idx"
DEFAULT_VALUES_DTYPE = np.dtype("float32")

OffsetType = T.Union[int, T.Tuple[int, int]]


@attr.attrs(auto_attribs=True)
class Message(abc.MutableField):
    """Dictionary-line interface to access Message headers."""

    codes_id: int
    encoding: str = "ascii"
    errors: str = attr.attrib(
        default="warn", validator=attr.validators.in_(["ignore", "warn", "raise"])
    )

    @classmethod
    def from_file(cls, file, offset=None, **kwargs):
        # type: (T.IO[bytes], T.Optional[OffsetType], T.Any) -> Message
        field_in_message = 0
        if isinstance(offset, tuple):
            offset, field_in_message = offset
        if offset is not None:
            file.seek(offset)
        codes_id = None
        if field_in_message == 0:
            codes_id = eccodes.codes_grib_new_from_file(file)
        else:
            # MULTI-FIELD is enabled only when accessing additional fields
            with multi_enabled(file):
                for _ in range(field_in_message + 1):
                    codes_id = eccodes.codes_grib_new_from_file(file)

        if codes_id is None:
            raise EOFError("End of file: %r" % file)
        return cls(codes_id=codes_id, **kwargs)

    @classmethod
    def from_sample_name(cls, sample_name, **kwargs):
        # type: (str, T.Any) -> Message
        codes_id = eccodes.codes_new_from_samples(sample_name, eccodes.CODES_PRODUCT_GRIB)
        return cls(codes_id=codes_id, **kwargs)

    @classmethod
    def from_message(cls, message, **kwargs):
        # type: (Message, T.Any) -> Message
        codes_id = eccodes.codes_clone(message.codes_id)
        return cls(codes_id=codes_id, **kwargs)

    # ensure that missing values in the values array are represented by MISSING_VAUE_INDICATOR
    def __attrs_post_init__(self):
        self["missingValue"] = MISSING_VAUE_INDICATOR

    def __del__(self) -> None:
        eccodes.codes_release(self.codes_id)

    def message_get(self, item, key_type=None, default=_MARKER):
        # type: (str, T.Optional[type], T.Any) -> T.Any
        """Get value of a given key as its native or specified type."""
        try:
            if eccodes.codes_get_size(self.codes_id, item) > 1:
                values = eccodes.codes_get_array(self.codes_id, item, key_type)
            else:
                values = [eccodes.codes_get(self.codes_id, item, key_type)]

            if values is None:
                return "unsupported_key_type"

            if len(values) == 1:
                if isinstance(values, np.ndarray):
                    values = values.tolist()
                return values[0]
            return values

        except eccodes.KeyValueNotFoundError:
            if default is _MARKER:
                raise KeyError(item)
            else:
                return default

    def message_set(self, item: str, value: T.Any) -> None:
        arr = isinstance(value, (np.ndarray, T.Sequence)) and not isinstance(value, str)
        if arr:
            eccodes.codes_set_array(self.codes_id, item, value)
        else:
            eccodes.codes_set(self.codes_id, item, value)

    def message_grib_keys(self, namespace: T.Optional[str] = None) -> T.Iterator[str]:
        iterator = eccodes.codes_keys_iterator_new(self.codes_id, namespace=namespace)
        while eccodes.codes_keys_iterator_next(iterator):
            yield eccodes.codes_keys_iterator_get_name(iterator)
        eccodes.codes_keys_iterator_delete(iterator)

    def __getitem__(self, item: str) -> T.Any:
        key, _, key_type_text = item.partition(":")
        if key_type_text not in KEY_TYPES:
            raise ValueError("key type not supported %r" % key_type_text)
        key_type = KEY_TYPES[key_type_text]
        return self.message_get(key, key_type=key_type)

    def __setitem__(self, item: str, value: T.Any) -> None:
        try:
            return self.message_set(item, value)
        except eccodes.GribInternalError as ex:
            if self.errors == "ignore":
                pass
            elif self.errors == "raise":
                raise KeyError("failed to set key %r to %r" % (item, value))
            else:
                if isinstance(ex, eccodes.ReadOnlyError):
                    # Very noisy error when trying to set computed keys
                    pass
                else:
                    LOG.warning("failed to set key %r to %r", item, value)

    def __delitem__(self, item: str) -> None:
        raise NotImplementedError

    def __iter__(self) -> T.Iterator[str]:
        for key in self.message_grib_keys():
            yield key

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def write(self, file: T.IO[bytes]) -> None:
        eccodes.codes_write(self.codes_id, file)


GetterType = T.Callable[..., T.Any]
SetterType = T.Callable[..., None]
ComputedKeysType = T.Dict[str, T.Tuple[GetterType, SetterType]]


@attr.attrs(auto_attribs=True)
class ComputedKeysMessage(Message):
    """Extension of Message class for adding computed keys."""

    computed_keys: ComputedKeysType = {}

    def __getitem__(self, item: str) -> T.Any:
        if item in self.computed_keys:
            getter, _ = self.computed_keys[item]
            return getter(self)
        else:
            return super(ComputedKeysMessage, self).__getitem__(item)

    def __iter__(self) -> T.Iterator[str]:
        seen = set()
        for key in super(ComputedKeysMessage, self).__iter__():
            yield key
            seen.add(key)
        for key in self.computed_keys:
            if key not in seen:
                yield key

    def __setitem__(self, item: str, value: T.Any) -> None:
        if item in self.computed_keys:
            _, setter = self.computed_keys[item]
            return setter(self, value)
        else:
            return super(ComputedKeysMessage, self).__setitem__(item, value)


@attr.attrs(auto_attribs=True)
class ComputedKeysAdapter(abc.Field):
    """Extension of Message class for adding computed keys."""

    context: abc.Field
    computed_keys: ComputedKeysType = {}

    def __getitem__(self, item: str) -> T.Any:
        if item in self.computed_keys:
            getter, _ = self.computed_keys[item]
            return getter(self)
        else:
            return self.context[item]

    def __iter__(self) -> T.Iterator[str]:
        seen = set()
        for key in self.context:
            yield key
            seen.add(key)
        for key in self.computed_keys:
            if key not in seen:
                yield key

    def __len__(self) -> int:
        return len(self.context)


class FileStreamItems(T.ItemsView[OffsetType, Message]):
    def __init__(self, filestream: "FileStream"):
        self.filestream = filestream

    def itervalues(self) -> T.Iterator[Message]:
        errors = self.filestream.errors
        with open(self.filestream.path, "rb") as file:
            # enable MULTI-FIELD support on sequential reads (like when building the index)
            with multi_enabled(file):
                valid_message_found = False
                while True:
                    try:
                        yield self.filestream.message_from_file(file, errors=errors)
                        valid_message_found = True
                    except EOFError:
                        if not valid_message_found:
                            raise EOFError("No valid message found: %r" % self.filestream.path)
                        break
                    except Exception:
                        if errors == "ignore":
                            pass
                        elif errors == "raise":
                            raise
                        else:
                            LOG.exception("skipping corrupted Message")

    def __iter__(self) -> T.Iterator[T.Tuple[OffsetType, Message]]:
        # assumes MULTI-FIELD support in self.itervalues()
        old_offset = -1
        count = 0
        for message in self.itervalues():
            offset = message.message_get("offset", int)
            if offset == old_offset:
                count += 1
                offset_field = (offset, count)
            else:
                old_offset = offset
                count = 0
                offset_field = offset
            yield (offset_field, message)


@attr.attrs(auto_attribs=True)
class FileStream(abc.MappingFieldset[OffsetType, Message]):
    """Mapping-like access to a filestream of Messages.

    Sample usage:

    >>> filestream = FileStream("era5-levels-members.grib")
    >>> message1 = filestream[None]
    >>> message1["offset"]
    0.0
    >>> message2 = filestream[14760]
    >>> message2["offset"]
    14760.0

    Note that any offset return the first message found _after_ that offset:

    >>> message2_again = filestream[1]
    >>> message2_again["offset"]
    14760.0
    """

    path: str
    errors: str = attr.attrib(
        default="warn", validator=attr.validators.in_(["ignore", "warn", "raise"])
    )

    #
    # NOTE: we implement `.items()`, and not `__iter__()`, as a performance optimisation
    #
    def items(self) -> T.ItemsView[OffsetType, Message]:
        return FileStreamItems(self)

    def __iter__(self) -> T.Iterator[OffsetType]:
        raise NotImplementedError("use `.items()` instead")

    def message_from_file(self, file, offset=None, **kwargs):
        # type: (T.IO[bytes], T.Optional[OffsetType], T.Any) -> Message
        return Message.from_file(file, offset, **kwargs)

    def __getitem__(self, item: T.Optional[OffsetType]) -> Message:
        with open(self.path, "rb") as file:
            return self.message_from_file(file, offset=item)

    def __len__(self) -> int:
        return sum(1 for _ in self.items())


ALLOWED_PROTOCOL_VERSION = "2"


C = T.TypeVar("C", bound="FieldsetIndex")


@attr.attrs(auto_attribs=True)
class FieldsetIndex(abc.Index[T.Any, abc.Field]):
    fieldset: T.Union[abc.Fieldset[abc.Field], abc.MappingFieldset[T.Any,
        abc.Field]]
    index_keys: T.List[str]
    filter_by_keys: T.Dict[str, T.Any] = {}
    field_ids_index: T.List[T.Tuple[T.Tuple[T.Any, ...], T.List[abc.Field]]
        ] = attr.attrib(repr=False, default=[])
    computed_keys: ComputedKeysType = {}
    index_protocol_version: str = ALLOWED_PROTOCOL_VERSION

    @classmethod
    def from_fieldset(cls: T.Type[C], fieldset: T.Union[abc.Fieldset[abc.
        Field], abc.MappingFieldset[T.Any, abc.Field]], index_keys: T.
        Sequence[str], computed_keys: ComputedKeysType={}) ->C:
        """Create an index from a fieldset."""
        return cls.from_fieldset_and_iteritems(fieldset, fieldset.items(), index_keys, computed_keys)

    @classmethod
    def from_fieldset_and_iteritems(cls: T.Type[C], fieldset: T.Union[abc.
        Fieldset[abc.Field], abc.MappingFieldset[T.Any, abc.Field]],
        iteritems: T.Iterable[T.Tuple[T.Any, abc.Field]], index_keys: T.
        Sequence[str], computed_keys: ComputedKeysType={}) ->C:
        """Create an index from a fieldset and iteritems."""
        # Build the index from iteritems
        field_ids_index: T.List[T.Tuple[T.Tuple[T.Any, ...], T.List[abc.Field]]] = []
        
        # Group fields by their index key values
        index_dict: T.Dict[T.Tuple[T.Any, ...], T.List[abc.Field]] = {}
        
        for key, field in iteritems:
            # Get values for all index keys
            key_values = []
            for index_key in index_keys:
                try:
                    value = field[index_key]
                    key_values.append(value)
                except KeyError:
                    key_values.append(None)
            
            key_values_tuple = tuple(key_values)
            
            if key_values_tuple not in index_dict:
                index_dict[key_values_tuple] = []
            index_dict[key_values_tuple].append(field)
        
        # Convert to list of tuples
        field_ids_index = list(index_dict.items())
        
        return cls(
            fieldset=fieldset,
            index_keys=list(index_keys),
            field_ids_index=field_ids_index,
            computed_keys=computed_keys,
        )

    @classmethod
    def from_indexpath(cls, indexpath):
        """Load an index from a pickle file."""
        with open(indexpath, "rb") as f:
            return pickle.load(f)

    def _get_filtered_fields(self):
        """Get fields filtered by filter_by_keys."""
        if not self.filter_by_keys:
            # Return all fields
            for _, fields in self.field_ids_index:
                yield from fields
        else:
            for key_values, fields in self.field_ids_index:
                if self._matches_filter(key_values):
                    yield from fields

    def _matches_filter(self, key_values: T.Tuple[T.Any, ...]) -> bool:
        """Check if key_values match the filter_by_keys."""
        for filter_key, filter_value in self.filter_by_keys.items():
            try:
                idx = self.index_keys.index(filter_key)
                if key_values[idx] != filter_value:
                    return False
            except (ValueError, IndexError):
                return False
        return True

    def __iter__(self) ->T.Iterator[str]:
        """Iterate over index keys."""
        return iter(self.index_keys)

    def __len__(self) ->int:
        """Return the number of fields in the index."""
        return sum(len(fields) for _, fields in self.field_ids_index)

    @property
    def header_values(self) ->T.Dict[str, T.List[T.Any]]:
        """Return a dictionary of all header values for each key."""
        result: T.Dict[str, T.List[T.Any]] = {key: [] for key in self.index_keys}
        
        # Get filtered fields
        fields = list(self._get_filtered_fields())
        
        for field in fields:
            for key in self.index_keys:
                try:
                    value = field[key]
                    result[key].append(value)
                except KeyError:
                    result[key].append(None)
        
        return result

    def __getitem__(self, item: str) ->T.List[T.Any]:
        """Get values for a specific key."""
        if item not in self.index_keys:
            raise KeyError(item)
        
        result: T.List[T.Any] = []
        fields = list(self._get_filtered_fields())
        
        for field in fields:
            try:
                value = field[item]
                result.append(value)
            except KeyError:
                result.append(None)
        
        return result

    def getone(self, item: str) -> T.Any:
        """Get a single value for a key."""
        values = self[item]
        if not values:
            raise KeyError(item)
        return values[0]

    def subindex(self, filter_by_keys: T.Dict[str, T.Any] = None, **query: T.Any) -> "FieldsetIndex":
        """Create a new index filtered by keys."""
        if filter_by_keys is None:
            filter_by_keys = {}
        
        # Combine filter_by_keys and query
        all_filters = dict(self.filter_by_keys)
        all_filters.update(filter_by_keys)
        all_filters.update(query)
        
        # Create new index (same index data, just with new filter)
        return self.__class__(
            fieldset=self.fieldset,
            index_keys=self.index_keys,
            filter_by_keys=all_filters,
            field_ids_index=self.field_ids_index,
            computed_keys=self.computed_keys,
            index_protocol_version=self.index_protocol_version,
        )

    def get_field(self, message_id: T.Any) -> abc.Field:
        """Get a field by message_id."""
        # message_id could be an integer index or a tuple of key values
        if isinstance(message_id, int):
            # Get by integer index
            fields = list(self._get_filtered_fields())
            if message_id >= len(fields):
                raise KeyError(message_id)
            return fields[message_id]
        elif isinstance(message_id, tuple):
            # Get by key values
            for key_values, fields in self.field_ids_index:
                if key_values == message_id:
                    return fields[0]
        
        raise KeyError(message_id)

    def first(self) -> abc.Field:
        """Get the first field."""
        fields = list(self._get_filtered_fields())
        if not fields:
            raise IndexError("No fields in index")
        return fields[0]

    def source(self) -> str:
        """Return the source of the fieldset."""
        if hasattr(self.fieldset, "source"):
            return self.fieldset.source()
        elif hasattr(self.fieldset, "path"):
            return self.fieldset.path
        else:
            return str(self.fieldset)

    def iter_index(self) -> T.Iterator[T.Tuple[T.Tuple[T.Any, ...], T.List[T.Any]]]:
        """Iterate over index entries."""
        for key_values, fields in self.field_ids_index:
            # Apply filter
            if self._matches_filter(key_values):
                yield (key_values, fields)


@contextlib.contextmanager
def compat_create_exclusive(path):
    # type: (str) -> T.Generator[T.IO[bytes], None, None]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with open(fd, mode="wb") as file:
        try:
            yield file
        except Exception:
            file.close()
            os.unlink(path)
            raise


@attr.attrs(auto_attribs=True)
class FileIndex(FieldsetIndex):
    fieldset: FileStream
    index_keys: T.List[str]
    filter_by_keys: T.Dict[str, T.Any] = {}
    field_ids_index: T.List[T.Tuple[T.Tuple[T.Any, ...], T.List[T.Any]]] = attr.attrib(
        repr=False, default=[]
    )
    computed_keys: ComputedKeysType = {}
    index_protocol_version: str = ALLOWED_PROTOCOL_VERSION

    @classmethod
    def from_indexpath_or_filestream(
        cls, filestream, index_keys, indexpath=DEFAULT_INDEXPATH, computed_keys={}, log=LOG
    ):
        # type: (FileStream, T.Sequence[str], str, ComputedKeysType, logging.Logger) -> FileIndex

        # Reading and writing the index can be explicitly suppressed by passing indexpath==''.
        if not indexpath:
            return cls.from_fieldset(filestream, index_keys, computed_keys)
        repr_index_keys = repr(index_keys).encode("utf-8")
        try:
            hash = hashlib.md5(repr_index_keys, usedforsecurity=False).hexdigest()
        except TypeError:
            hash = hashlib.md5(repr_index_keys).hexdigest()
        indexpath = indexpath.format(path=filestream.path, hash=hash, short_hash=hash[:5])
        try:
            with compat_create_exclusive(indexpath) as new_index_file:
                self = cls.from_fieldset(filestream, index_keys, computed_keys)
                pickle.dump(self, new_index_file)
                return self
        except FileExistsError:
            pass
        except Exception:
            log.exception("Can't create file %r", indexpath)

        try:
            index_mtime = os.path.getmtime(indexpath)
            filestream_mtime = os.path.getmtime(filestream.path)
            if index_mtime >= filestream_mtime:
                self = cls.from_indexpath(indexpath)
                if (
                    getattr(self, "index_keys", None) == index_keys
                    and getattr(self, "fieldset", None) == filestream
                    and getattr(self, "index_protocol_version", None) == ALLOWED_PROTOCOL_VERSION
                ):
                    return self
                else:
                    log.warning("Ignoring index file %r incompatible with GRIB file", indexpath)
            else:
                log.warning("Ignoring index file %r older than GRIB file", indexpath)
        except Exception:
            log.exception("Can't read index file %r", indexpath)

        return cls.from_fieldset(filestream, index_keys, computed_keys)

    def source(self) -> str:
        try:
            return os.path.relpath(self.fieldset.path)
        except ValueError:
            return os.path.basename(self.fieldset.path)
