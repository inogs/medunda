"""Type alias definitions for Medunda tools."""

from collections.abc import Mapping
from typing import Literal
from typing import TypeAlias

VarName: TypeAlias = str

# The dask chunks accepted by the functions that read the data
Chunks: TypeAlias = Mapping[str, int | str | tuple[int, ...]] | Literal["auto"]
