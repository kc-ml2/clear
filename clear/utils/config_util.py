# Author: Bingxin Ke
# Last modified: 2024-02-14

import os

import omegaconf
from omegaconf import OmegaConf


def recursive_load_config(config_path: str) -> OmegaConf:
    """Load a YAML config and merge its ``base_config`` chain.

    Relative ``base_config`` entries are resolved against the current working
    directory first and, if that fails, against the folder of the config file
    itself. This makes a config tree portable: it can be launched from the
    repository root with ``python train_stage1.py --config configs/...`` and the
    base configs are still found.
    """
    conf = OmegaConf.load(config_path)

    output_conf = OmegaConf.create({})

    # Load base config. Later configs on the list will overwrite previous
    base_configs = conf.get("base_config", default_value=None)
    if base_configs is not None:
        assert isinstance(base_configs, omegaconf.listconfig.ListConfig)
        for _path in base_configs:
            assert (
                _path != config_path
            ), "Circulate merging, base_config should not include itself."
            _base_conf = recursive_load_config(_resolve_base_path(config_path, _path))
            output_conf = OmegaConf.merge(output_conf, _base_conf)

    # Merge configs and overwrite values
    output_conf = OmegaConf.merge(output_conf, conf)

    return output_conf


def _resolve_base_path(config_path: str, base_path: str) -> str:
    """Resolve ``base_path`` relative to the config's own folder, then the CWD."""
    if os.path.isabs(base_path):
        return base_path
    candidate = os.path.join(os.path.dirname(os.path.abspath(config_path)), base_path)
    if os.path.exists(candidate):
        return candidate
    return base_path


def find_value_in_omegaconf(search_key, config):
    result_list = []

    if isinstance(config, omegaconf.DictConfig):
        for key, value in config.items():
            if key == search_key:
                result_list.append(value)
            elif isinstance(value, (omegaconf.DictConfig, omegaconf.ListConfig)):
                result_list.extend(find_value_in_omegaconf(search_key, value))
    elif isinstance(config, omegaconf.ListConfig):
        for item in config:
            if isinstance(item, (omegaconf.DictConfig, omegaconf.ListConfig)):
                result_list.extend(find_value_in_omegaconf(search_key, item))

    return result_list


if "__main__" == __name__:
    conf = recursive_load_config("config/train_base.yaml")
    print(OmegaConf.to_yaml(conf))
