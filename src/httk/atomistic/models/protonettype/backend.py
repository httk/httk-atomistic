"""The abstract protonettype backend."""

from typing import Any, ClassVar, Self

from httk.core import Backend

from httk.atomistic.models.protonettype.api import ProtonettypeAPI


class ProtonettypeBackend(Backend["ProtonettypeBackend"], ProtonettypeAPI):
    """Backend root for anonymous Wyckoff prototypes with a covalent bonding net."""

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
        from httk.atomistic.models.protonetstructure.backend import _without_network

        try:
            return super()._select_backend(obj, **hints)
        except TypeError as error:
            raise _without_network(obj, error) from None
