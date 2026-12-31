"""Initialize the installed scene runtime explicitly."""
import os
from hazardtwin3d.reconstruction.runtime_paths import configure_project_paths

def configure_runtime():
    from hazardtwin3d.runtime import runtime_environment
    for key, value in runtime_environment().items():
        os.environ.setdefault(key, value)
    configure_project_paths()
