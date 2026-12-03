"""The abstract protonetstructure backend."""

from typing import Any, ClassVar, Self

from httk.core import Backend, unwrap

from httk.atomistic.models.protonetstructure.api import ProtonetstructureAPI


def _without_network(obj: Any, error: TypeError) -> TypeError:
    """Return a clearer error than ``error`` when the declined ``obj`` is a structure without a bond network.

    The protonet backends adopt only structures that carry a network, so for such a structure the
    generic "Cannot represent" says too little.

    :param obj: The object no backend adopted.
    :param error: The generic dispatch error.
    :return: The error to raise.
    """
    from httk.atomistic.models.structure.backend import StructureBackend

    source = unwrap(obj)
    if isinstance(source, StructureBackend) and source.bonds is None:
        return TypeError(
            f"{error}: the {type(source).__name__} has no bond network; give it one with "
            "httk.atomistic.distance_bonds(structure), or load it from a CIF with a _geom_bond_ loop"
        )
    return error


class ProtonetstructureBackend(Backend["ProtonetstructureBackend"], ProtonetstructureAPI):
    """Backend root for assigned-species Wyckoff classifications with a covalent bonding net."""

    backend_classes: ClassVar[list[type[Backend[Any]]]]
    __httk_storage_record__: ClassVar[type[Any]]

    @classmethod
    def _select_backend(cls, obj: Any, **hints: Any) -> Self:
        r"""Select a backend as :class:`~httk.core.Backend` does, naming a missing bond network when none adopts ``obj``.

        :param obj: Source object to represent with a registered backend.
        :param \**hints: Backend-selection and disambiguation hints.
        :return: A backend that represents ``obj``.
        :raises TypeError: If no registered backend accepts ``obj`` and the hints.
        """
        try:
            return super()._select_backend(obj, **hints)
        except TypeError as error:
            raise _without_network(obj, error) from None
