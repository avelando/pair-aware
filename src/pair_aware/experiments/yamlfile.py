import re
from pathlib import Path

import yaml

from pair_aware.experiments.errors import ConfigError

EXPONENT_FLOAT = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)[eE][-+]?\d+$")


class StrictLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader: StrictLoader, node: yaml.MappingNode) -> dict:
    keys = [loader.construct_object(key, deep=True) for key, _ in node.value]
    repeated = sorted({str(key) for key in keys if keys.count(key) > 1})
    if repeated:
        raise ConfigError(f"Repeated keys: {repeated}")
    return loader.construct_mapping(node, deep=True)


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)
StrictLoader.add_implicit_resolver("tag:yaml.org,2002:float", EXPONENT_FLOAT, list("-+0123456789."))


def read_yaml(path: Path) -> dict:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            return yaml.load(handle, Loader=StrictLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"Cannot read {Path(path).name}: {error}") from error
