"""Electrical appliances always use prebuilt assets, including substitutions."""
import re

APPLIANCE_CATEGORIES = frozenset({
    'electrical_appliance', 'electric_appliance', 'electrical_device',
    'appliance', 'small_appliance', 'countertop_appliance',
    'coffee_maker', 'coffee_machine', 'coffee_brewer', 'espresso_machine',
    'electric_kettle', 'kettle', 'toaster', 'toaster_oven', 'microwave',
    'microwave_oven', 'rice_cooker', 'cooker', 'blender', 'mixer', 'food_processor',
    'juicer', 'waffle_maker', 'iron', 'water_dispenser', 'refrigerator', 'fridge', 'dishwasher', 'washing_machine',
    'dryer', 'oven', 'electric_stove', 'hotplate', 'induction_cooker',
    'electric_heater', 'space_heater', 'electric_fan', 'air_conditioner',
    'hair_dryer', 'electric_iron', 'vacuum_cleaner', 'speaker', 'television',
    'monitor', 'printer',
})
APPLIANCE_FALLBACK_CATEGORIES = (
    'electric_kettle', 'toaster', 'coffee_maker', 'blender',
    'espresso_machine', 'rice_cooker', 'microwave', 'toaster_oven',
    'food_processor', 'juicer', 'waffle_maker', 'electric_fan', 'iron',
)


def is_appliance_category(category):
    return str(category).strip().lower().replace(' ', '_') in APPLIANCE_CATEGORIES


def appliance_requirement(obj, asset, profile):
    """Catch appliance placeholders mislabeled as generic boxes in hazard scenes."""
    for category in [obj.get('category', ''), asset.get('category', '')]:
        if is_appliance_category(category):
            return category
    if profile == 'electrical_hazard':
        name = str(obj.get('id', '')).lower()
        if not re.search(r'(cord|cable|plug|outlet|support|pedestal|mount|shelf)', name):
            if 'appliance' in name or name == 'equipment_housing':
                return 'electrical_appliance'
    return None


COUNTERTOP_APPLIANCE_CATEGORIES = frozenset(APPLIANCE_FALLBACK_CATEGORIES) | {
    'electrical_appliance', 'electrical_device', 'coffee_machine', 'coffee_brewer',
    'kettle', 'speaker', 'water_dispenser',
}
