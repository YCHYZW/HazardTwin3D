"""Project-owned simulator objects; importing this package does not start Kit."""


def install_project_usd_object():
    """Use the project implementation for config entries with type='USDObject'.

    Call after importing OmniGibson and before constructing an Environment.
    Keep imports lazy so the compiler and asset search do not require Isaac Sim.
    Only the USDObject factory entry changes; robots and DatasetObject retain
    their native implementations.
    """
    from omnigibson.objects import REGISTERED_OBJECTS
    from .usd_object import USDObject

    REGISTERED_OBJECTS['USDObject'] = USDObject
    return USDObject
