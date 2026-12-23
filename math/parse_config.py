import yaml


class AttrDict(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


def _attr_dict(value):
    if isinstance(value, dict):
        return AttrDict({key: _attr_dict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_attr_dict(item) for item in value]
    return value


cfg = AttrDict()


def cfg_from_file(path):
    with open(path, encoding="utf-8") as config_file:
        cfg.clear()
        cfg.update(_attr_dict(yaml.safe_load(config_file)))
