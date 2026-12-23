# Minimal PVSA package for PyTorch + custom CUDA Graph inference.
import mmengine
from packaging.version import parse

from .version import __version__, version_info

MMENGINE_MIN = '0.5.0'
MMENGINE_MAX = '1.0.0'


def digit_version(version_str: str, length: int = 4):
    version = parse(version_str)
    assert version.release, f'failed to parse version {version_str}'
    release = list(version.release[:length])
    release += [0] * (length - len(release))
    if version.is_prerelease:
        mapping = {'a': -3, 'b': -2, 'rc': -1}
        val = mapping.get(version.pre[0], -4) if version.pre else -4
        release.extend([val, version.pre[-1] if version.pre else 0])
    elif version.is_postrelease:
        release.extend([1, version.post])
    else:
        release.extend([0, 0])
    return tuple(release)


mmengine_version = digit_version(mmengine.__version__)
assert digit_version(MMENGINE_MIN) <= mmengine_version < digit_version(MMENGINE_MAX), (
    f'MMEngine=={mmengine.__version__} is incompatible; '
    f'please install mmengine>={MMENGINE_MIN}, <{MMENGINE_MAX}.')

__all__ = ['__version__', 'version_info', 'digit_version']
