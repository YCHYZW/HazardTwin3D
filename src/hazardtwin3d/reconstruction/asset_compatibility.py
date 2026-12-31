"""Observed import incompatibilities; never guess missing articulation axes."""


def dataset_import_issue(asset):
    if asset.get('dataset_category') == 'bottom_cabinet' and asset.get('dataset_model') in {
            'hnxyev', 'ybntlp', 'yxfueo', 'pllcur', 'olgoza', 'rmmvcd', 'mxrzpj'}:
        return 'Native cabinet has an empty articulation axis in its source USD; select another bottom_cabinet model'
    if (asset.get('dataset_category'),asset.get('dataset_model')) == ('coffee_maker','pyttso'):
        return 'Native coffee_maker pyttso has no recoverable j_link_0 joint axis; select another coffee_maker model'
    if (asset.get('dataset_category'),asset.get('dataset_model')) == ('monitor','huvcgu'):
        # Reproduced in 19 hand_batch runtime reports, all at joints/j_screen.
        return 'Native monitor huvcgu has no recoverable j_screen joint axis in this runtime; select another monitor model'
    return None
